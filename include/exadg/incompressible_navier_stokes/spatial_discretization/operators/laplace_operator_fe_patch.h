/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#pragma once

#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/tensor_product_matrix.h>
#include <deal.II/matrix_free/evaluation_kernels.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/vector_data_exchange.h>

#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/extruded_mapping_info.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/local_shape_data.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace LaplaceOperator
{
using namespace dealii;

// defined in laplace_operator_extruded.h
template<int n_q_points_1d, int dim, typename Number>
void
compute_cell_lapl(const internal::MatrixFreeFunctions::UnivariateShapeData<Number> & shape_data,
                  const Extruded::MappingInfo<dim, Number> &                         mapping_info,
                  const unsigned int                                                 cell,
                  const Number                                                       factor_mass,
                  const Number                                                       factor_lapl,
                  const VectorizedArray<Number> *                                    quad_values,
                  VectorizedArray<Number> *                                          out_values);

namespace PatchInternal
{
// Call f(std::integral_constant<int, i>) for i = 0, ..., N - 1, unrolled at
// compile time
template<int N, typename F>
inline __attribute__((always_inline)) void
static_for(const F & f)
{
  [&]<int... I>(std::integer_sequence<int, I...>)
  {
    (f(std::integral_constant<int, I>()), ...);
  }
  (std::make_integer_sequence<int, N>());
}

// Shifts of the lanes of a patch batch, lane = Px pz + px with Px = 4 and
// Pz = L / 4, on VectorizedArray<Number>::data: for the read,
//   shift_x(a, b)[l] = (px > 0 ? a[l - 1] : b[l + Px - 1]),
//   shift_z(a, b)[l] = (pz > 0 ? a[l - Px] : b[l + (Pz - 1) Px]),
// i.e., the values of the lower neighbor in x or z from the own batch a and
// the neighbor batch b, and for the write the transpose of one part of it,
//   contribution<sxi, szi, dx, dz>(v)[l] = v[(pz + szi - Pz dz) Px + px + sxi - Px dx]
// if that lane exists and zero otherwise.
template<typename Number, int L>
struct LaneShift;

#ifdef __AVX512F__
template<typename Number, int L>
struct LaneShiftAVX512
{
  static_assert(L * sizeof(Number) == 64);
  static constexpr int Px = 4, Pz = L / Px;
  // __m512 or __m512d, taken from VectorizedArray rather than passed as a
  // template argument, which drops the vector attributes (gcc warns)
  using V     = decltype(VectorizedArray<Number, L>::data);
  using Index = std::conditional_t<std::is_same_v<Number, float>, int, long long>;
  using Mask  = std::conditional_t<std::is_same_v<Number, float>, __mmask16, __mmask8>;

  static V
  permute2(const V a, const Index * index, const V b)
  {
    const __m512i i = _mm512_loadu_si512(index);
    if constexpr(std::is_same_v<Number, float>)
      return _mm512_permutex2var_ps(a, i, b);
    else
      return _mm512_permutex2var_pd(a, i, b);
  }

  static constexpr std::array<Index, L> index_x = []() {
    std::array<Index, L> a{};
    for(int l = 0; l < L; ++l)
      a[l] = l % Px > 0 ? l - 1 : L + l + Px - 1;
    return a;
  }();
  static constexpr std::array<Index, L> index_z = []() {
    std::array<Index, L> a{};
    for(int l = 0; l < L; ++l)
      a[l] = l / Px > 0 ? l - Px : L + l + (Pz - 1) * Px;
    return a;
  }();

  static V
  shift_x(const V a, const V b)
  {
    return permute2(a, index_x.data(), b);
  }

  static V
  shift_z(const V a, const V b)
  {
    return permute2(a, index_z.data(), b);
  }

  template<int sxi, int szi, int dx, int dz>
  static V
  contribution(const V v)
  {
    static constexpr auto index = []() {
      std::pair<std::array<Index, L>, unsigned int> r{};
      for(int l = 0; l < L; ++l)
      {
        const int  sx = l % Px + sxi - Px * dx, sz = l / Px + szi - Pz * dz;
        const bool valid = sx >= 0 && sx < Px && sz >= 0 && sz < Pz;
        r.first[l]       = valid ? sz * Px + sx : 0;
        r.second |= (valid ? 1u : 0u) << l;
      }
      return r;
    }();
    const __m512i i = _mm512_loadu_si512(index.first.data());
    if constexpr(std::is_same_v<Number, float>)
      return _mm512_maskz_permutexvar_ps(Mask(index.second), i, v);
    else
      return _mm512_maskz_permutexvar_pd(Mask(index.second), i, v);
  }
};

template<>
struct LaneShift<float, 16> : LaneShiftAVX512<float, 16>
{
};

template<>
struct LaneShift<double, 8> : LaneShiftAVX512<double, 8>
{
};
#endif

#ifdef __AVX2__
// AVX2, float: patches of 4 x 2 cells; the shifts in x stay within the
// 128-bit halves (alignr), the ones in z swap the halves (permute2f128)
template<>
struct LaneShift<float, 8>
{
  using V = __m256;

  template<int bytes>
  static V
  alignr(const V high, const V low)
  {
    return _mm256_castsi256_ps(
      _mm256_alignr_epi8(_mm256_castps_si256(high), _mm256_castps_si256(low), bytes));
  }

  // per half [b3, a0, a1, a2]
  static V
  shift_x(const V a, const V b)
  {
    return alignr<12>(a, b);
  }

  // [b.hi, a.lo]
  static V
  shift_z(const V a, const V b)
  {
    return _mm256_permute2f128_ps(a, b, 0x03);
  }

  template<int sxi, int szi, int dx, int dz>
  static V
  contribution(const V v)
  {
    const V zero = _mm256_setzero_ps();
    V       r    = v;
    if constexpr(sxi == 1 && dx == 0)
      r = alignr<4>(zero, r); // per half [v1, v2, v3, 0]
    else if constexpr(sxi == 1 && dx == 1)
      r = alignr<4>(r, zero); // per half [0, 0, 0, v0]
    else
      static_assert(sxi == 0 && dx == 0);
    if constexpr(szi == 1 && dz == 0)
      r = _mm256_permute2f128_ps(r, r, 0x81); // [v.hi, 0]
    else if constexpr(szi == 1 && dz == 1)
      r = _mm256_permute2f128_ps(r, r, 0x08); // [0, v.lo]
    else if constexpr(szi == 0 && dz == 1)
      r = zero; // no source lane
    return r;
  }
};

// AVX2, double: patches of 4 x 1 cells; the neighbor in z is the same lane
// of the neighbor batch
template<>
struct LaneShift<double, 4>
{
  using V = __m256d;

  // [b3, a0, a1, a2]
  static V
  shift_x(const V a, const V b)
  {
    const V t = _mm256_permute2f128_pd(b, a, 0x21); // [b2, b3, a0, a1]
    return _mm256_shuffle_pd(t, a, 0x5);
  }

  static V
  shift_z(const V, const V b)
  {
    return b;
  }

  template<int sxi, int szi, int dx, int dz>
  static V
  contribution(const V v)
  {
    V r = v;
    if constexpr(sxi == 1 && dx == 0)
    {
      const V t = _mm256_permute2f128_pd(r, r, 0x81); // [v2, v3, 0, 0]
      r         = _mm256_shuffle_pd(r, t, 0x5);       // [v1, v2, v3, 0]
    }
    else if constexpr(sxi == 1 && dx == 1)
    {
      const V t = _mm256_permute2f128_pd(r, r, 0x08);             // [0, 0, v0, v1]
      r         = _mm256_shuffle_pd(_mm256_setzero_pd(), t, 0x0); // [0, 0, 0, v0]
    }
    else
      static_assert(sxi == 0 && dx == 0);
    // with Pz = 1, only the same lane (szi == dz) exists in z
    if constexpr(szi != dz)
      r = _mm256_setzero_pd();
    return r;
  }
};
#endif
} // namespace PatchInternal



/**
 * Layout of the finest FE level of the pressure multigrid in x-z patches,
 * see fe_patch_integration_plan.md and the prototype
 * benchmarks/laplace_fe_parts/bench_xzpatch.cc.
 *
 * A patch batch holds Px x Pz cells (Px = 4 in x, Pz = 4 for float and 2
 * for double with AVX-512, Pz = 2 for float and 1 for double with AVX2) of
 * one row of cells in y, lane = Px pz + px, on
 * the global grid of patches. The locally owned cells must form complete
 * patches. Each cell owns the box of its nodes 1..k in x and z and 1..k in
 * y (0..k in the bottom row at the wall); the process of the cell owns these
 * DoFs. The boxes of the cells of a batch are stored as one contiguous block
 * of k^2 ny vectors (ny = k, or k + 1 in the bottom row), lexicographic in
 * the nodes and interleaved over the lanes; these are the blocks of the
 * block-Jacobi preconditioner. A batch reads the boxes of its own block and
 * of the blocks of its 7 lower neighbors with plain loads and permutes.
 *
 * The vectors have a ghost range with the whole block (as stored on the
 * owner) of every remote neighbor block, so the remote blocks are read like
 * the local ones; the exchanges of the operator only send the nodes actually
 * read (Partitioner::set_ghost_indices() with a larger set). The
 * update_ghost_values() and compress() of the vectors themselves are correct
 * as well, but send the whole blocks. With shared memory, see
 * set_shared_memory(), vmult() and the block step read the blocks of the
 * owners on the same node directly from their arrays, and only the entries
 * of owners on other nodes go through the ghost range.
 *
 * The patch batches define the order of the cells for all users of the
 * level, see get_cell_level_index().
 */
template<int dim, typename Number>
class PatchLayoutFE
{
public:
  using VectorType                      = LinearAlgebra::distributed::Vector<Number>;
  using VA                              = VectorizedArray<Number>;
  static constexpr unsigned int n_lanes = VA::size();
  // the lane shifts are implemented for AVX-512 and AVX2
#if defined(__AVX512F__)
  static constexpr bool supported =
    dim == 3 && (n_lanes * sizeof(Number) == 64 || n_lanes * sizeof(Number) == 32);
#elif defined(__AVX2__)
  static constexpr bool supported = dim == 3 && n_lanes * sizeof(Number) == 32;
#else
  static constexpr bool supported = false;
#endif
  static constexpr unsigned int Px = 4;
  static constexpr unsigned int Pz = n_lanes >= Px ? n_lanes / Px : 1;

  // Set up the layout for the operator with the given MatrixFree object and
  // geometry. Returns false on all processes, with a reason in 'message', if
  // the mesh, its partition or the constraints are not supported.
  // Collective.
  template<typename OtherNumber>
  bool
  setup(const MatrixFree<dim, Number> &            matrix_free,
        const Extruded::MappingInfo<dim, Number> & mapping_info_in,
        const AffineConstraints<OtherNumber> &     constraints,
        const Number                               factor_mass_in,
        const Number                               factor_laplace_in,
        std::string &                              message)
  {
    if constexpr(!supported)
    {
      (void)matrix_free;
      (void)mapping_info_in;
      (void)constraints;
      (void)factor_mass_in;
      (void)factor_laplace_in;
      message = "needs dim = 3 and AVX-512 or AVX2";
      return false;
    }
    else
      return do_setup(
        matrix_free, mapping_info_in, constraints, factor_mass_in, factor_laplace_in, message);
  }

  const std::shared_ptr<const Utilities::MPI::Partitioner> &
  get_partitioner() const
  {
    return partitioner_large;
  }

  // Exchange with the processes on the same node through shared memory, as
  // in LaplaceOperatorFE::set_shared_memory(): 'comm_sm' is the communicator
  // of the node, in which the vectors are allocated, the other two are
  // duplicates of the global and the node communicator for the messages.
  // Call after setup().
  void
  set_shared_memory(const MPI_Comm comm_sm_in,
                    const MPI_Comm comm_exchange,
                    const MPI_Comm comm_exchange_sm)
  {
    auto part =
      std::make_shared<Utilities::MPI::Partitioner>(partitioner_large->locally_owned_range(),
                                                    comm_exchange);
    part->set_ghost_indices(partitioner_small->ghost_indices(), partitioner_large->ghost_indices());
    sm_exchange =
      std::make_shared<internal::MatrixFreeFunctions::VectorDataExchange::Full>(part,
                                                                                comm_exchange_sm);
    comm_sm        = comm_sm_in;
    n_sm_processes = Utilities::MPI::n_mpi_processes(comm_sm);
    // a reinit with the same partitioner would keep the old storage
    accumulation = VectorType();
    accumulation.reinit(partitioner_large, comm_sm);
    setup_direct_reads();
    import_storage.resize_fast(
      std::max(sm_exchange->n_import_indices(), partitioner_remote->n_import_indices()));
  }

  // node communicator of the vectors (MPI_COMM_SELF without shared memory)
  MPI_Comm
  get_communicator_sm() const
  {
    return comm_sm;
  }

  unsigned int
  n_batches() const
  {
    return batches.size();
  }

  // the cells of the patch batches as (level, index), the cell order for
  // the users of the level
  const std::vector<ndarray<unsigned int, n_lanes, 2>> &
  get_cell_level_index() const
  {
    return cell_level_index;
  }

  // none: the residual is never needed after the loop
  const std::vector<unsigned char> &
  get_block_residual_chunks() const
  {
    static const std::vector<unsigned char> none;
    return none;
  }

  // Ghost update of the entries read by the cells (the small set), into
  // the ghost range in the layout of the larger set. Does nothing if the
  // vector has its ghost values set by update_ghost_values().
  void
  update_ghost_values(const VectorType & vec) const
  {
    if(vec.has_ghost_elements())
      return;
    Number * data = const_cast<Number *>(vec.begin());
    if(sm_exchange)
    {
      // with shared memory: the entries of processes on the same node are
      // copied from their arrays, only the others are sent
      AssertThrow(vec.shared_vector_data().size() == n_sm_processes,
                  ExcMessage("The vector must be allocated in shared memory, see "
                             "LaplaceOperatorFE::initialize_dof_vector()"));
      sm_exchange->export_to_ghosted_array_start(exchange_channel,
                                                 ArrayView<const Number>(data, n_owned),
                                                 vec.shared_vector_data(),
                                                 ArrayView<Number>(data + n_owned, n_ghost_storage),
                                                 ArrayView<Number>(import_storage.data(),
                                                                   import_storage.size()),
                                                 exchange_requests);
      sm_exchange->export_to_ghosted_array_finish(ArrayView<const Number>(data, n_owned),
                                                  vec.shared_vector_data(),
                                                  ArrayView<Number>(data + n_owned,
                                                                    n_ghost_storage),
                                                  exchange_requests);
      return;
    }
    partitioner_small->export_to_ghosted_array_start<Number>(
      exchange_channel,
      ArrayView<const Number>(data, n_owned),
      ArrayView<Number>(import_storage.data(), import_storage.size()),
      ArrayView<Number>(data + n_owned, n_ghost_storage),
      exchange_requests);
    partitioner_small->export_to_ghosted_array_finish<Number>(ArrayView<Number>(data + n_owned,
                                                                                n_ghost_storage),
                                                              exchange_requests);
  }

  // Zero the ghost entries set by update_ghost_values(); the other entries
  // of the ghost range stay zero
  void
  zero_out_ghost_values(const VectorType & vec) const
  {
    if(vec.has_ghost_elements())
      return;
    Number * ghosts = const_cast<Number *>(vec.begin()) + n_owned;
    for(const auto & [begin, end] : ghost_ranges)
      std::memset(ghosts + begin, 0, (end - begin) * sizeof(Number));
  }

  // Add the entries of the ghost range read by the cells (the small set) to
  // their owners. Afterwards, the whole ghost range is zero: the exchange
  // moves the entries sent to the front, zeroing their old positions, and
  // then zeroes the front, while the entries not sent are only ever written
  // with zeros.
  void
  compress_add(VectorType & vec) const
  {
    Number * data = vec.begin();
    if(sm_exchange)
    {
      AssertThrow(vec.shared_vector_data().size() == n_sm_processes,
                  ExcMessage("The vector must be allocated in shared memory, see "
                             "LaplaceOperatorFE::initialize_dof_vector()"));
      sm_exchange->import_from_ghosted_array_start(
        VectorOperation::add,
        exchange_channel,
        ArrayView<const Number>(data, n_owned),
        vec.shared_vector_data(),
        ArrayView<Number>(data + n_owned, n_ghost_storage),
        ArrayView<Number>(import_storage.data(), import_storage.size()),
        exchange_requests);
      sm_exchange->import_from_ghosted_array_finish(
        VectorOperation::add,
        ArrayView<Number>(data, n_owned),
        vec.shared_vector_data(),
        ArrayView<Number>(data + n_owned, n_ghost_storage),
        ArrayView<const Number>(import_storage.data(), import_storage.size()),
        exchange_requests);
      return;
    }
    partitioner_small->import_from_ghosted_array_start<Number>(
      VectorOperation::add,
      exchange_channel,
      ArrayView<Number>(data + n_owned, n_ghost_storage),
      ArrayView<Number>(import_storage.data(), import_storage.size()),
      exchange_requests);
    partitioner_small->import_from_ghosted_array_finish<Number>(
      VectorOperation::add,
      ArrayView<const Number>(import_storage.data(), import_storage.size()),
      ArrayView<Number>(data, n_owned),
      ArrayView<Number>(data + n_owned, n_ghost_storage),
      exchange_requests);
  }

  // --- access to the cells of patch batch p ---

  // Read all nodes of the cells, lexicographic; src with ghost values
  template<int k>
  void
  read_cell(const unsigned int p, const Number * src, VA * values) const
  {
    const Number * ptr[8];
    for(unsigned int nb = 0; nb < 8; ++nb)
      ptr[nb] = src + batches[p].vec[nb];
    with_row_type(batches[p].row_type,
                  [&](auto RT) { read_fast<k, decltype(RT)::value>(ptr, values); });
  }

  // Add the values at all nodes of the cells into dst (including the ghost
  // range, to be compressed)
  template<int k>
  void
  add_cell(const unsigned int p, const VA * values, Number * dst) const
  {
    Number * targets[8];
    for(unsigned int nb = 0; nb < 8; ++nb)
      targets[nb] = dst + batches[p].vec[nb];
    with_row_type(batches[p].row_type,
                  [&](auto RT) { write_fast<k, decltype(RT)::value>(values, targets); });
  }

  // Like add_cell(), for a loop over all batches p = 0, 1, ... in order
  // into a vector whose owned entries need not be zero before: as in
  // vmult(), a block is stored by its own batch if that is the first one
  // writing into it, otherwise zeroed before its first write. The ghost
  // range of dst must be zero, as after compress_add() or
  // zero_out_ghost_values().
  template<int k>
  void
  add_cell_zeroing(const unsigned int p, const VA * values, Number * dst) const
  {
    for(unsigned int i = vmult_zero_index[p]; i < vmult_zero_index[p + 1]; ++i)
    {
      const Batch & t = batches[vmult_zero_list[i]];
      std::memset(dst + t.vec[0], 0, t.n_values * sizeof(Number));
    }
    const Batch & b = batches[p];
    Number *      targets[8];
    for(unsigned int nb = 0; nb < 8; ++nb)
      targets[nb] = dst + b.vec[nb];
    with_row_type(b.row_type, [&](auto RT) {
      constexpr int rt = decltype(RT)::value;
      if(b.own_first)
        write_fast<k, rt, true>(values, targets);
      else
        write_fast<k, rt>(values, targets);
    });
  }

  // Read the nodes of the own box of each cell, zero at the other nodes, or
  // add the values at these nodes into dst (add = true); each DoF belongs to
  // exactly one box
  template<int k, bool add>
  void
  access_owned(const unsigned int p, VA * values, Number * vec) const
  {
    constexpr int  n1     = k + 1;
    const bool     bottom = batches[p].row_type == 0;
    Number * const block  = vec + batches[p].vec[0];
    for(int i2 = 0, c = 0; i2 < n1; ++i2)
      for(int i1 = 0; i1 < n1; ++i1)
        for(int i0 = 0; i0 < n1; ++i0, ++c)
          if(i0 == 0 || i2 == 0 || (i1 == 0 && !bottom))
          {
            if constexpr(!add)
              values[c] = Number();
          }
          else
          {
            Number * ptr = block + owned_index(k, i0, i1, i2, bottom) * n_lanes;
            if constexpr(add)
            {
              VA v;
              v.load(ptr);
              v += values[c];
              v.store(ptr);
            }
            else
              values[c].load(ptr);
          }
  }

  // Apply the cell operation to the values of patch batch p in place
  template<int k>
  void
  cell_operation(const unsigned int p, VA * values) const
  {
    const auto & shape_data = matrix_free->get_shape_info().data[0];
    Helper::basis_change_forward<dim, k + 1, Number>(shape_data.shape_values_eo, values, values);
    compute_cell_lapl<k + 1>(
      shape_data, mapping_patch, p, factor_mass, factor_laplace, values, values);
    Helper::basis_change_backward<dim, k + 1, Number>(shape_data.shape_values_eo, values, values);
  }

  // --- operations on whole vectors ---

  // dst = A src
  void
  vmult(VectorType & dst, const VectorType & src) const
  {
    dispatch_degree([&](auto K) { do_vmult<decltype(K)::value>(dst, src); });
  }

  // dst = P^{-1} src with the block-Jacobi preconditioner
  void
  apply_block_inverse(VectorType & dst, const VectorType & src) const
  {
    dispatch_degree([&](auto K) {
      constexpr int k = decltype(K)::value;
      for(unsigned int p = 0; p < batches.size(); ++p)
        with_bottom(batches[p].row_type == 0, [&](auto B) {
          constexpr bool bottom = decltype(B)::value;
          constexpr int  n      = k * k * (k + int(bottom));
          VA             values[n];
          const Number * in  = src.begin() + batches[p].vec[0];
          Number *       out = dst.begin() + batches[p].vec[0];
          for(int i = 0; i < n; ++i)
            values[i].load(in + i * n_lanes);
          fast_diagonalization<k, bottom>(values, p);
          for(int i = 0; i < n; ++i)
            values[i].store(out + i * n_lanes);
        });
    });
  }

  // One step of the Chebyshev iteration with the block-Jacobi
  // preconditioner, see LaplaceOperatorFE::vmult_scratch_with_block_update():
  // for each block, as soon as the product is complete there,
  // after_loop(begin, end, A src) on the range of the block, then
  // target += factor P^{-1} (rhs - A src) on the block.
  template<typename AfterLoop>
  void
  vmult_with_block_update(const VectorType & src,
                          const AfterLoop &  after_loop,
                          const VectorType & rhs,
                          VectorType &       target,
                          const Number       factor) const
  {
    dispatch_degree(
      [&](auto K) { do_block_step<decltype(K)::value>(src, after_loop, rhs, target, factor); });
  }

  // A src into the internal buffer, then after_loop(0, n_owned, A src)
  template<typename AfterLoop>
  void
  vmult_after_loop(const VectorType & src, const AfterLoop & after_loop) const
  {
    vmult(accumulation, src);
    after_loop(0u, n_owned, accumulation.begin());
    // the block step expects a zero accumulation vector
    std::memset(accumulation.begin(), 0, n_owned * sizeof(Number));
  }

  // Run f(node, index) for the nodes of the own box of the cell in lane l of
  // patch batch p, with the local vector index
  template<typename F>
  void
  for_owned_nodes(const unsigned int p, const unsigned int l, const F & f) const
  {
    const int  n1     = degree + 1;
    const bool bottom = batches[p].row_type == 0;
    for(int i2 = 1; i2 < n1; ++i2)
      for(int i1 = bottom ? 0 : 1; i1 < n1; ++i1)
        for(int i0 = 1; i0 < n1; ++i0)
          f((i2 * n1 + i1) * n1 + i0,
            batches[p].vec[0] + owned_index(degree, i0, i1, i2, bottom) * n_lanes + l);
  }

  // patch batch * n_lanes + lane of a cell of the MatrixFree object, given
  // as cell batch * n_lanes + lane
  unsigned int
  patch_cell_of_matrix_free_cell(const unsigned int cell) const
  {
    return mf_to_patch[cell];
  }

  // Call f(std::integral_constant<int, degree>())
  template<typename F>
  void
  dispatch_degree(const F & f) const
  {
    if constexpr(supported)
    {
      if(degree == 2)
        f(std::integral_constant<int, 2>());
      else if(degree == 3)
        f(std::integral_constant<int, 3>());
      else if(degree == 4)
        f(std::integral_constant<int, 4>());
#ifndef DEBUG
      else if(degree == 5)
        f(std::integral_constant<int, 5>());
      else if(degree == 6)
        f(std::integral_constant<int, 6>());
      else if(degree == 7)
        f(std::integral_constant<int, 7>());
      else if(degree == 8)
        f(std::integral_constant<int, 8>());
#endif
      else
        AssertThrow(false, ExcMessage("Degree " + std::to_string(degree) + " not instantiated"));
    }
  }

  // Statistics of the layout over the processes. Collective.
  void
  print_statistics(const std::string & label) const
  {
    const MPI_Comm        comm  = partitioner_large->get_mpi_communicator();
    std::array<double, 4> local = {{double(batches.size()),
                                    double(n_ring_blocks),
                                    double(partitioner_small->n_ghost_indices()),
                                    double(n_ghost_storage)}};
    std::array<double, 4> sum, max;
    Utilities::MPI::sum(ArrayView<const double>(local), comm, ArrayView<double>(sum));
    Utilities::MPI::max(ArrayView<const double>(local), comm, ArrayView<double>(max));
    if(Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << "FE patch layout " << label << ": " << sum[0] << " patch batches of " << Px
                << "x" << Pz << " cells, " << 100. * sum[1] / sum[0]
                << "% of the blocks updated within the loop, ghost entries read " << sum[2]
                << " (max " << max[2] << "), stored " << sum[3] << " (max " << max[3] << ")"
                << std::endl;
  }

  // Accumulated wall times of the phases of the block step and the plain
  // product, see 'Phase', and the number of calls
  enum Phase
  {
    phase_source_reads,
    phase_loop,
    phase_compress,
    phase_deferred_blocks,
    n_phases
  };
  const std::array<double, n_phases> &
  get_phase_times() const
  {
    return phase_times;
  }
  double
  get_phase_calls() const
  {
    return phase_calls;
  }

private:
  struct Batch
  {
    // local vector offsets of the blocks of this batch (index 0) and of the
    // lower neighbors in x (bit 0), y (bit 1) and z (bit 2)
    std::array<unsigned int, 8> vec;
    // offsets of the accumulation targets in the block step, in the ring
    // buffer for the bits set in 'in_ring', in the vector otherwise
    std::array<unsigned int, 8> acc;
    unsigned char               in_ring   = 0;
    unsigned char               row_type  = 2; // 0: bottom row, 1: above, 2: other
    unsigned char               y_shape   = 1;
    bool                        ring      = false; // own block updated in the loop
    bool                        own_first = false; // first batch writing its own block
    unsigned int                n_values  = 0;     // entries of the own block
  };

  // 1D eigendecomposition of the surrogate on the owned nodes for h = 1:
  // vectors with rows by node and columns by eigenvalue index
  struct Shape
  {
    std::vector<Number> vectors, values;
  };

  template<typename F>
  static inline __attribute__((always_inline)) void
  with_bottom(const bool bottom, const F & f)
  {
    if(bottom)
      f(std::true_type());
    else
      f(std::false_type());
  }

  template<typename F>
  static inline __attribute__((always_inline)) void
  with_row_type(const unsigned int row_type, const F & f)
  {
    if(row_type == 0)
      f(std::integral_constant<int, 0>());
    else if(row_type == 1)
      f(std::integral_constant<int, 1>());
    else
      f(std::integral_constant<int, 2>());
  }

  // position of the owned node (a0, a1, a2) within its block
  static constexpr int
  owned_index(const int k, const int a0, const int a1, const int a2, const bool bottom)
  {
    return ((a2 - 1) * (k + int(bottom)) + a1 - 1 + int(bottom)) * k + a0 - 1;
  }

  // Read the nodes of a batch of row type rt from the blocks given by the
  // pointers per neighbor (own block at index 0)
  template<int k, int rt>
  void
  read_fast(const Number * const * ptr, VA * values) const
  {
    using S                     = PatchInternal::LaneShift<Number, n_lanes>;
    constexpr bool bottom       = rt == 0;
    constexpr bool below_bottom = rt == 1;
    constexpr int  n1           = k + 1;
    for(int i2 = 0; i2 < n1; ++i2)
    {
      const bool sz = i2 == 0;
      const int  a2 = sz ? k : i2;
      for(int i1 = 0; i1 < n1; ++i1)
      {
        const bool     sy   = i1 == 0 && !bottom;
        const int      a1   = sy ? k : i1;
        const bool     ob   = sy ? below_bottom : bottom;
        const int      row  = ((a2 - 1) * (k + int(ob)) + a1 - 1 + int(ob)) * k * int(n_lanes);
        const unsigned yb   = sy ? 2 : 0;
        const Number * own  = ptr[yb] + row;
        const Number * xm   = ptr[yb | 1] + row;
        const Number * zm   = ptr[yb | 4] + row;
        const Number * xzm  = ptr[yb | 5] + row;
        VA *           vrow = values + (i2 * n1 + i1) * n1;
        if(!sz)
          PatchInternal::static_for<n1>([&](auto I0) {
            constexpr int i0 = decltype(I0)::value;
            constexpr int o  = ((i0 == 0 ? k : i0) - 1) * n_lanes;
            VA            a;
            a.load(own + o);
            if constexpr(i0 == 0)
            {
              VA bx;
              bx.load(xm + o);
              vrow[i0].data = S::shift_x(a.data, bx.data);
            }
            else
              vrow[i0] = a;
          });
        else
          PatchInternal::static_for<n1>([&](auto I0) {
            constexpr int i0 = decltype(I0)::value;
            constexpr int o  = ((i0 == 0 ? k : i0) - 1) * n_lanes;
            VA            a, c;
            a.load(own + o);
            c.load(zm + o);
            if constexpr(i0 == 0)
            {
              VA bx, d;
              bx.load(xm + o);
              d.load(xzm + o);
              vrow[i0].data = S::shift_z(S::shift_x(a.data, bx.data), S::shift_x(c.data, d.data));
            }
            else
              vrow[i0].data = S::shift_z(a.data, c.data);
          });
      }
    }
  }

  // Add the cell values of a fast batch into the blocks given by the
  // pointers per neighbor (own block at index 0), row type rt; with
  // own_store, the values of the own block are stored instead of added,
  // which is valid if this batch is the first one writing into it (every
  // entry of the own block gets a value from the batch)
  template<int k, int rt, bool own_store = false>
  void
  write_fast(const VA * values, Number * const * ptr) const
  {
    using S                     = PatchInternal::LaneShift<Number, n_lanes>;
    constexpr bool bottom       = rt == 0;
    constexpr bool below_bottom = rt == 1;
    constexpr int  n1           = k + 1;
    PatchInternal::static_for<8>([&](auto NB) {
      constexpr int nb = decltype(NB)::value;
      constexpr int dx = nb & 1, dy = (nb >> 1) & 1, dz = nb >> 2;
      if constexpr(!(bottom && dy))
      {
        constexpr bool dest_bottom = dy ? below_bottom : bottom;
        Number *       base        = ptr[nb];
        for(int a2 = dz ? k : 1; a2 <= k; ++a2)
        {
          const bool z_top = a2 == k;
          for(int a1 = dy ? k : (dest_bottom ? 0 : 1); a1 <= k; ++a1)
          {
            const int i1 = dy ? 0 : a1;
            Number *  dst_row =
              base +
              ((a2 - 1) * (k + int(dest_bottom)) + a1 - 1 + int(dest_bottom)) * k * int(n_lanes);
            PatchInternal::static_for<k>([&](auto A0) {
              constexpr int a0 = decltype(A0)::value + 1;
              if constexpr(!(dx && a0 != k))
              {
                // contributions c = (shift in x) + 2 (shift in z)
                VA   sum;
                bool first = true;
                PatchInternal::static_for<4>([&](auto C) {
                  constexpr int  c   = decltype(C)::value;
                  constexpr int  sxi = c & 1, szi = c >> 1;
                  constexpr bool x_used = dx ? (sxi == 1 && a0 == k) : (sxi == 0 || a0 == k);
                  if constexpr(x_used)
                  {
                    const bool z_used = dz ? (szi == 1 && z_top) : (szi == 0 || z_top);
                    if(z_used)
                    {
                      constexpr int i0   = sxi ? 0 : a0;
                      const int     i2   = szi ? 0 : a2;
                      const int     node = (i2 * n1 + i1) * n1 + i0;
                      VA            v;
                      if constexpr(c == 0)
                        v = values[node];
                      else
                        v.data = S::template contribution<sxi, szi, dx, dz>(values[node].data);
                      if(first)
                        sum = v;
                      else
                        sum += v;
                      first = false;
                    }
                  }
                });
                if(!first)
                {
                  Number * p = dst_row + (a0 - 1) * n_lanes;
                  if constexpr(own_store && nb == 0)
                    sum.store(p);
                  else
                  {
                    VA tmp;
                    tmp.load(p);
                    tmp += sum;
                    tmp.store(p);
                  }
                }
              }
            });
          }
        }
      }
    });
  }

  // Set up the direct reads after set_shared_memory(), see read_sources.
  // Collective on comm_sm.
  void
  setup_direct_reads()
  {
    using global_index       = types::global_dof_index;
    const MPI_Comm     comm  = partitioner_large->get_mpi_communicator();
    const unsigned int my_sm = Utilities::MPI::this_mpi_process(comm_sm);
    AssertThrow(n_sm_processes <= 65536, ExcNotImplemented());

    // ranks in 'comm' of the processes of the node, and their range starts
    std::map<unsigned int, unsigned int> sm_rank_of;
    {
      std::vector<int> sm_ranks(n_sm_processes), ranks(n_sm_processes);
      std::iota(sm_ranks.begin(), sm_ranks.end(), 0);
      MPI_Group group_sm, group;
      int       ierr = MPI_Comm_group(comm_sm, &group_sm);
      AssertThrowMPI(ierr);
      ierr = MPI_Comm_group(comm, &group);
      AssertThrowMPI(ierr);
      ierr =
        MPI_Group_translate_ranks(group_sm, n_sm_processes, sm_ranks.data(), group, ranks.data());
      AssertThrowMPI(ierr);
      MPI_Group_free(&group_sm);
      MPI_Group_free(&group);
      for(unsigned int r = 0; r < n_sm_processes; ++r)
        sm_rank_of[ranks[r]] = r;
    }
    const std::vector<global_index> starts =
      Utilities::MPI::all_gather(comm_sm, partitioner_large->local_range().first);

    // owner of each entry of the ghost range
    std::vector<unsigned int> owner(n_ghost_storage);
    {
      unsigned int i = 0;
      for(const auto & [rank, count] : partitioner_large->ghost_targets())
        for(unsigned int c = 0; c < count; ++c)
          owner[i++] = rank;
    }

    // neighbor blocks of owners on the node are read from their arrays
    std::vector<bool> read_from(n_sm_processes, false);
    read_sources.resize(batches.size());
    for(unsigned int p = 0; p < batches.size(); ++p)
    {
      const Batch & b  = batches[p];
      ReadSource &  rs = read_sources[p];
      for(unsigned int nb = 0; nb < 8; ++nb)
      {
        rs.rank[nb]   = my_sm;
        rs.offset[nb] = b.vec[nb];
        if((b.row_type == 0 && (nb & 2)) || b.vec[nb] < n_owned)
          continue;
        const auto it = sm_rank_of.find(owner[b.vec[nb] - n_owned]);
        if(it == sm_rank_of.end())
          continue;
        rs.rank[nb]           = it->second;
        rs.offset[nb]         = partitioner_large->local_to_global(b.vec[nb]) - starts[it->second];
        read_from[it->second] = true;
      }
    }
    read_ranks.clear();
    for(unsigned int r = 0; r < n_sm_processes; ++r)
      if(read_from[r])
        read_ranks.push_back(r);
    source_bases.resize(n_sm_processes);

    // exchange of the entries read from owners on other nodes
    {
      std::vector<global_index> remote_indices;
      auto                      index = partitioner_small->ghost_indices().begin();
      for(const auto & [rank, count] : partitioner_small->ghost_targets())
        for(unsigned int c = 0; c < count; ++c, ++index)
          if(sm_rank_of.find(rank) == sm_rank_of.end())
            remote_indices.push_back(*index);
      IndexSet remote_set(partitioner_large->size());
      remote_set.add_indices(remote_indices.begin(), remote_indices.end());
      auto part =
        std::make_shared<Utilities::MPI::Partitioner>(partitioner_large->locally_owned_range(),
                                                      comm);
      part->set_ghost_indices(remote_set, partitioner_large->ghost_indices());
      partitioner_remote = part;
      ghost_ranges_remote.clear();
      for(const auto & range : part->ghost_indices_within_larger_ghost_set())
        ghost_ranges_remote.emplace_back(range.first, range.second);
    }

    // flags of the calls entered, one cache line per process
    {
      const unsigned int n_flag = 64 / sizeof(Number);
      sync_flags                = VectorType();
      sync_flags.reinit(std::make_shared<Utilities::MPI::Partitioner>(n_flag, 0, comm), comm_sm);
      flags.resize(n_sm_processes);
      for(unsigned int r = 0; r < n_sm_processes; ++r)
      {
        flags[r] = reinterpret_cast<std::uint64_t *>(
          const_cast<Number *>(sync_flags.shared_vector_data()[r].data()));
        AssertThrow(reinterpret_cast<std::uintptr_t>(flags[r]) % 8 == 0, ExcInternalError());
      }
      n_calls = 0;
      // all flags are zero before any process signals
      const int ierr = MPI_Barrier(comm_sm);
      AssertThrowMPI(ierr);
    }
  }

  // Signal that this process entered the next call of vmult() or the block
  // step, so all its writes before are visible to the other processes of
  // the node; with 'wait', wait until the processes read from entered it,
  // too. The other direction, that no process of the node still reads an
  // array of this process when it writes there again, follows from the
  // compress at the end of the call: the processes reading from a block
  // also add contributions to it, and the compress of the owner waits for
  // their signal sent after their cell loop.
  void
  signal_call(const bool wait) const
  {
    if(!partitioner_remote)
      return;
    ++n_calls;
    // also orders non-temporal stores, as used by memcpy/memset for large
    // arrays
    _mm_sfence();
    __atomic_store_n(flags[Utilities::MPI::this_mpi_process(comm_sm)], n_calls, __ATOMIC_RELEASE);
    if(wait)
      for(const unsigned int r : read_ranks)
        while(__atomic_load_n(flags[r], __ATOMIC_ACQUIRE) < n_calls)
          _mm_pause();
  }

  // Prepare the reads of src in vmult() and the block step. Returns true if
  // the blocks of the owners on the node are read directly from their
  // arrays (with shared memory and src without ghost values set by the
  // vector itself), with the ghost update only for the other entries.
  bool
  start_source_reads(const VectorType & src) const
  {
    const bool direct = partitioner_remote && !src.has_ghost_elements();
    if(!direct)
    {
      signal_call(false);
      update_ghost_values(src);
      return false;
    }
    AssertThrow(src.shared_vector_data().size() == n_sm_processes,
                ExcMessage("The vector must be allocated in shared memory, see "
                           "LaplaceOperatorFE::initialize_dof_vector()"));
    Number * data = const_cast<Number *>(src.begin());
    partitioner_remote->export_to_ghosted_array_start<Number>(
      exchange_channel,
      ArrayView<const Number>(data, n_owned),
      ArrayView<Number>(import_storage.data(), import_storage.size()),
      ArrayView<Number>(data + n_owned, n_ghost_storage),
      exchange_requests);
    signal_call(true);
    for(unsigned int r = 0; r < n_sm_processes; ++r)
      source_bases[r] = src.shared_vector_data()[r].data();
    partitioner_remote->export_to_ghosted_array_finish<Number>(ArrayView<Number>(data + n_owned,
                                                                                 n_ghost_storage),
                                                               exchange_requests);
    return true;
  }

  // Pointers to the blocks read by batch p, see start_source_reads()
  const Number * const *
  source_pointers(const bool direct, const VectorType & src, const unsigned int p) const
  {
    if(direct)
    {
      const ReadSource & rs = read_sources[p];
      for(unsigned int nb = 0; nb < 8; ++nb)
        source_ptr[nb] = source_bases[rs.rank[nb]] + rs.offset[nb];
    }
    else
      for(unsigned int nb = 0; nb < 8; ++nb)
        source_ptr[nb] = src.begin() + batches[p].vec[nb];
    return source_ptr;
  }

  // Zero the ghost entries set by start_source_reads()
  void
  finish_source_reads(const bool direct, const VectorType & src) const
  {
    if(!direct)
    {
      zero_out_ghost_values(src);
      return;
    }
    Number * ghosts = const_cast<Number *>(src.begin()) + n_owned;
    for(const auto & [begin, end] : ghost_ranges_remote)
      std::memset(ghosts + begin, 0, (end - begin) * sizeof(Number));
  }

  template<int k>
  void
  do_vmult(VectorType & dst, const VectorType & src) const
  {
    dealii::Timer timer;
    const bool    src_had_ghosts = src.has_ghost_elements();
    const bool    direct         = start_source_reads(src);
    phase_times[phase_source_reads] += timer.wall_time();
    timer.restart();

    // a ghost range filled by the vector's own update_ghost_values()
    if(dst.has_ghost_elements())
      dst.zero_out_ghost_values();
    // the ghost range of dst is zero; a block is stored by its own batch if
    // that is the first one writing into it, otherwise zeroed before its
    // first write
    constexpr int n_nodes = Utilities::pow(k + 1, dim);
    VA            values[n_nodes];
    Number *      targets[8];
    for(unsigned int p = 0; p < batches.size(); ++p)
    {
      for(unsigned int i = vmult_zero_index[p]; i < vmult_zero_index[p + 1]; ++i)
      {
        const Batch & t = batches[vmult_zero_list[i]];
        std::memset(dst.begin() + t.vec[0], 0, t.n_values * sizeof(Number));
      }
      const Batch & b = batches[p];
      for(unsigned int nb = 0; nb < 8; ++nb)
        targets[nb] = dst.begin() + b.vec[nb];
      with_row_type(b.row_type, [&](auto RT) {
        constexpr int rt = decltype(RT)::value;
        read_fast<k, rt>(source_pointers(direct, src, p), values);
        cell_operation<k>(p, values);
        if(b.own_first)
          write_fast<k, rt, true>(values, targets);
        else
          write_fast<k, rt>(values, targets);
      });
    }
    phase_times[phase_loop] += timer.wall_time();
    timer.restart();
    compress_add(dst);
    phase_times[phase_compress] += timer.wall_time();
    timer.restart();
    if(!src_had_ghosts)
      finish_source_reads(direct, src);
    phase_times[phase_deferred_blocks] += timer.wall_time();
    phase_calls += 1;
  }

  template<int k, typename AfterLoop>
  void
  do_block_step(const VectorType & src,
                const AfterLoop &  after_loop,
                const VectorType & rhs,
                VectorType &       target,
                const Number       factor) const
  {
    // the batches run in the order of the storage (rows, then z, then x),
    // which keeps the blocks in the ring buffer for about two sheets of
    // batches; the ghost update is finished before the loop and the
    // compress started after it
    dealii::Timer timer;
    const bool    src_had_ghosts = src.has_ghost_elements();
    const bool    direct         = start_source_reads(src);
    phase_times[phase_source_reads] += timer.wall_time();
    timer.restart();
    constexpr int n_nodes = Utilities::pow(k + 1, dim);
    VA            values[n_nodes];
    Number *      acc    = accumulation.begin();
    Number *      ring_p = ring.data();
    Number *      targets[8];
    for(unsigned int p = 0; p < batches.size(); ++p)
    {
      for(unsigned int i = zero_index[p]; i < zero_index[p + 1]; ++i)
      {
        const Batch & t = batches[zero_list[i]];
        std::memset(ring_p + t.acc[0], 0, t.n_values * sizeof(Number));
      }
      const Batch & b = batches[p];
      for(unsigned int nb = 0; nb < 8; ++nb)
        targets[nb] = ((b.in_ring >> nb) & 1) ? ring_p + b.acc[nb] : acc + b.acc[nb];
      with_row_type(b.row_type, [&](auto RT) {
        constexpr int rt = decltype(RT)::value;
        read_fast<k, rt>(source_pointers(direct, src, p), values);
        cell_operation<k>(p, values);
        if(b.own_first)
          write_fast<k, rt, true>(values, targets);
        else
          write_fast<k, rt>(values, targets);
      });
      for(unsigned int i = complete_index[p]; i < complete_index[p + 1]; ++i)
      {
        const unsigned int t = complete_list[i];
        update_block<k>(t, ring_p + batches[t].acc[0], after_loop, rhs, target, factor);
      }
    }
    phase_times[phase_loop] += timer.wall_time();
    timer.restart();
    compress_add(accumulation);
    phase_times[phase_compress] += timer.wall_time();
    timer.restart();
    // the blocks stored by their own batch need no zeroing for the next step
    for(const unsigned int t : deferred_blocks)
    {
      Number * a = acc + batches[t].vec[0];
      update_block<k>(t, a, after_loop, rhs, target, factor);
      if(!batches[t].own_first)
        std::memset(a, 0, batches[t].n_values * sizeof(Number));
    }
    if(!src_had_ghosts)
      finish_source_reads(direct, src);
    phase_times[phase_deferred_blocks] += timer.wall_time();
    phase_calls += 1;
  }

  template<int k, typename AfterLoop>
  void
  update_block(const unsigned int t,
               const Number *     product,
               const AfterLoop &  after_loop,
               const VectorType & rhs,
               VectorType &       target,
               const Number       factor) const
  {
    const Batch &      b     = batches[t];
    const unsigned int begin = b.vec[0];
    after_loop(begin, begin + b.n_values, product);
    with_bottom(b.row_type == 0, [&](auto B) {
      constexpr bool bottom = decltype(B)::value;
      constexpr int  n      = k * k * (k + int(bottom));
      VA             r[n];
      const Number * pr = rhs.begin() + begin;
      for(int i = 0; i < n; ++i)
      {
        VA a;
        a.load(product + i * n_lanes);
        r[i].load(pr + i * n_lanes);
        r[i] -= a;
      }
      fast_diagonalization<k, bottom>(r, t);
      Number * pt = target.begin() + begin;
      for(int i = 0; i < n; ++i)
      {
        VA x;
        x.load(pt + i * n_lanes);
        x += factor * r[i];
        x.store(pt + i * n_lanes);
      }
    });
  }

  // Apply the inverse of the surrogate blocks of batch p in place on the
  // values of its owned nodes (lexicographic, x fastest)
  template<int k, bool bottom>
  void
  fast_diagonalization(VA * data, const unsigned int p) const
  {
    constexpr int ny = k + int(bottom), n = k * k * ny;
    VA            tmp[n];
    // local copies of the 1D data, see Helper::LocalShapeData
    const Helper::LocalShapeData<k * k, Number>   local_sx(shape_xz.vectors);
    const Helper::LocalShapeData<ny * ny, Number> local_sy(shapes_y[batches[p].y_shape].vectors);
    const Helper::LocalShapeData<k, Number>       local_lx(shape_xz.values);
    const Helper::LocalShapeData<ny, Number>      local_ly(shapes_y[batches[p].y_shape].values);
    const Number *                                sx = local_sx.data;
    const Number *                                sy = local_sy.data;
    apply_1d<k, 1, n, true>(sx, data, tmp);
    apply_1d<ny, k, n, true>(sy, tmp, data);
    apply_1d<k, k * ny, n, true>(sx, data, tmp);
    const VA *     g  = geometry.data() + 4 * p;
    const Number * lx = local_lx.data;
    const Number * ly = local_ly.data;
    for(int i2 = 0, c = 0; i2 < k; ++i2)
    {
      const VA lz = lx[i2] * g[2] + factor_mass;
      for(int i1 = 0; i1 < ny; ++i1)
      {
        const VA lyz = ly[i1] * g[1] + lz;
        for(int i0 = 0; i0 < k; ++i0, ++c)
          tmp[c] = tmp[c] * g[3] / (lx[i0] * g[0] + lyz);
      }
    }
    apply_1d<k, k * ny, n, false>(sx, tmp, data);
    apply_1d<ny, k, n, false>(sy, data, tmp);
    apply_1d<k, 1, n, false>(sx, tmp, data);
  }

  // out = M in along a direction with n entries and the given stride
  // (transpose: M^T), for n_total entries in all
  template<int n, int stride, int n_total, bool transpose>
  static inline __attribute__((always_inline)) void
  apply_1d(const Number * __restrict m, const VA * __restrict in, VA * __restrict out)
  {
    for(int o = 0; o < n_total / (n * stride); ++o)
      for(int s = 0; s < stride; ++s)
      {
        const VA * i_in  = in + o * n * stride + s;
        VA *       i_out = out + o * n * stride + s;
        for(int i = 0; i < n; ++i)
        {
          VA sum = (transpose ? m[i] : m[i * n]) * i_in[0];
          for(int j = 1; j < n; ++j)
            sum += (transpose ? m[j * n + i] : m[i * n + j]) * i_in[j * stride];
          i_out[i * stride] = sum;
        }
      }
  }

  template<typename OtherNumber>
  bool
  do_setup(const MatrixFree<dim, Number> &            mf,
           const Extruded::MappingInfo<dim, Number> & mapping_info,
           const AffineConstraints<OtherNumber> &     constraints,
           const Number                               factor_mass_in,
           const Number                               factor_laplace_in,
           std::string &                              message);


  const MatrixFree<dim, Number> *    matrix_free = nullptr;
  unsigned int                       degree      = 0;
  Number                             factor_mass = 0, factor_laplace = 0;
  Extruded::MappingInfo<dim, Number> mapping_patch;

  std::vector<Batch>                             batches;
  std::vector<ndarray<unsigned int, n_lanes, 2>> cell_level_index;
  std::vector<unsigned int>                      mf_to_patch;

  // vectors: locally owned entries, ghost range of the larger set, and the
  // ranges of the small set within it
  unsigned int                                       n_owned         = 0;
  unsigned int                                       n_ghost_storage = 0;
  std::shared_ptr<const Utilities::MPI::Partitioner> partitioner_large;
  std::shared_ptr<const Utilities::MPI::Partitioner> partitioner_small;
  std::vector<std::pair<unsigned int, unsigned int>> ghost_ranges;
  static constexpr unsigned int                      exchange_channel = 7;
  // shared-memory exchange, see set_shared_memory()
  std::shared_ptr<const internal::MatrixFreeFunctions::VectorDataExchange::Full> sm_exchange;
  MPI_Comm     comm_sm        = MPI_COMM_SELF;
  unsigned int n_sm_processes = 1;
  // direct reads of the neighbor blocks on the node in vmult() and the
  // block step, see setup_direct_reads(): per batch and neighbor the rank
  // in comm_sm of the array to read from and the offset there, the
  // exchange of the entries owned on other nodes, the ranks in comm_sm
  // read from, and one flag per process in shared memory with the number
  // of the operator call entered last
  struct ReadSource
  {
    std::array<unsigned int, 8>  offset;
    std::array<std::uint16_t, 8> rank;
  };
  std::vector<ReadSource>                            read_sources;
  std::shared_ptr<const Utilities::MPI::Partitioner> partitioner_remote;
  std::vector<std::pair<unsigned int, unsigned int>> ghost_ranges_remote;
  std::vector<unsigned int>                          read_ranks;
  VectorType                                         sync_flags;
  std::vector<std::uint64_t *>                       flags;
  mutable std::uint64_t                              n_calls = 0;
  mutable std::vector<const Number *>                source_bases;
  mutable const Number *                             source_ptr[8];
  mutable AlignedVector<Number>                      import_storage;
  mutable std::vector<MPI_Request>                   exchange_requests;

  // blocks zeroed at each batch in vmult(); in the block step, the blocks
  // zeroed in the ring buffer and completed at each batch, the blocks updated
  // after the compress, and the buffers
  std::vector<unsigned int>     vmult_zero_index, vmult_zero_list;
  std::vector<unsigned int>     zero_index, zero_list, complete_index, complete_list;
  std::vector<unsigned int>     deferred_blocks;
  unsigned int                  n_ring_blocks = 0;
  mutable AlignedVector<Number> ring;

  mutable std::array<double, n_phases> phase_times = {};
  mutable double                       phase_calls = 0;
  mutable VectorType                   accumulation;

  // surrogate of the block-Jacobi preconditioner: 1D eigendecompositions for
  // h = 1 (shared by x and z, four cases in y: bottom row with upper
  // neighbor, inner, top row, single row) and per batch the lane factors
  // factor_laplace / h_d^2 (d = x, y, z) and 1 / (h_x h_y h_z)
  Shape                shape_xz;
  std::array<Shape, 4> shapes_y;
  AlignedVector<VA>    geometry;
};

template<int dim, typename Number>
template<typename OtherNumber>
bool
PatchLayoutFE<dim, Number>::do_setup(const MatrixFree<dim, Number> &            mf,
                                     const Extruded::MappingInfo<dim, Number> & mapping_info,
                                     const AffineConstraints<OtherNumber> &     constraints,
                                     const Number                               factor_mass_in,
                                     const Number                               factor_laplace_in,
                                     std::string &                              message)
{
  using global_index                     = types::global_dof_index;
  constexpr unsigned int     L           = n_lanes;
  const DoFHandler<dim> &    dof_handler = mf.get_dof_handler();
  const Triangulation<dim> & tria        = dof_handler.get_triangulation();
  const MPI_Comm             comm        = dof_handler.get_mpi_communicator();
  const int                  k           = dof_handler.get_fe().degree;

  // checks with a code per reason, agreed on over all processes
  const std::vector<std::string> reasons = {
    "",
    "degree 1",
    "hanging nodes",
    "constraints other than periodicity",
    "cells on different refinement levels",
    "coarse mesh not a structured box",
    "cell count in x not divisible by " + std::to_string(Px) + " or in z by " + std::to_string(Pz),
    "mesh not structured, periodic in x and z with walls in y",
    "lower neighbor cells missing in the ghost layer",
    "locally owned cells not forming complete patches of " + std::to_string(Px) + " x " +
      std::to_string(Pz) + " cells"};
  unsigned int failure = 0;
  const auto   check   = [&](const bool ok, const unsigned int code) {
    if(!ok && failure == 0)
      failure = code;
  };
  const auto agree = [&]() {
    const unsigned int code = Utilities::MPI::min(failure == 0 ? 1000u : failure, comm);
    if(code < 1000u)
    {
      message = reasons[code];
      return false;
    }
    return true;
  };

  check(k >= 2, 1);
  check(!tria.has_hanging_nodes(), 2);
  for(const auto & line : constraints.get_lines())
    check(line.entries.size() == 1 && std::abs(line.entries[0].second - 1.) < 1e-12 &&
            line.inhomogeneity == 0.,
          3);
  int min_level = 1000, max_level = -1;
  for(const auto & cell : tria.active_cell_iterators())
    if(!cell->is_artificial())
    {
      min_level = std::min(min_level, cell->level());
      max_level = std::max(max_level, cell->level());
    }
  min_level = Utilities::MPI::min(min_level, comm);
  max_level = Utilities::MPI::max(max_level, comm);
  check(min_level == max_level, 4);
  if(!agree())
    return false;
  const int r = max_level;

  // structured indices of the coarse cells by walking to the lower
  // boundaries; the result is the same on all processes
  const unsigned int              n_coarse = tria.n_cells(0);
  std::vector<std::array<int, 3>> coarse_index(n_coarse);
  std::array<int, 3>              n_coarse_cells = {{0, 0, 0}};
  for(auto cell = tria.begin(0); cell != tria.end(0); ++cell)
    for(unsigned int d = 0; d < 3; ++d)
    {
      int  count = 0;
      auto c     = cell;
      while(!c->at_boundary(2 * d) && count <= int(n_coarse))
      {
        check(c->neighbor_of_neighbor(2 * d) == 2 * d + 1, 5);
        c = c->neighbor(2 * d);
        ++count;
      }
      coarse_index[cell->index()][d] = count;
      n_coarse_cells[d]              = std::max(n_coarse_cells[d], count + 1);
    }
  {
    std::set<std::array<int, 3>> unique(coarse_index.begin(), coarse_index.end());
    check(unique.size() == n_coarse &&
            n_coarse == unsigned(n_coarse_cells[0] * n_coarse_cells[1] * n_coarse_cells[2]),
          5);
  }
  if(!agree())
    return false;
  const std::array<int, 3> n_cells = {
    {n_coarse_cells[0] << r, n_coarse_cells[1] << r, n_coarse_cells[2] << r}};
  check(n_cells[0] % int(Px) == 0 && n_cells[2] % int(Pz) == 0, 6);
  if(!agree())
    return false;
  const int nbx = n_cells[0] / Px, nbz = n_cells[2] / Pz;

  // structured index of an active cell from its CellId: the children of a
  // hexahedron are numbered lexicographically
  const auto structured = [&](const auto & cell) {
    typename Triangulation<dim>::cell_iterator coarse = cell;
    while(coarse->level() > 0)
      coarse = coarse->parent();
    std::array<int, 3> c        = coarse_index[coarse->index()];
    const auto         children = cell->id().get_child_indices();
    for(const auto child : children)
      for(unsigned int d = 0; d < 3; ++d)
        c[d] = 2 * c[d] + ((child >> d) & 1);
    return c;
  };
  const auto key = [&](const std::array<int, 3> & c) {
    return (std::uint64_t(c[1]) * n_cells[2] + c[2]) * n_cells[0] + c[0];
  };
  const auto shifted = [&](std::array<int, 3> c, const int dx, const int dy, const int dz) {
    c[0] = (c[0] + dx + n_cells[0]) % n_cells[0];
    c[1] += dy;
    c[2] = (c[2] + dz + n_cells[2]) % n_cells[2];
    return c;
  };

  // locally owned cells, with the check of the neighbors: periodic in x and
  // z, walls in y
  struct LocalCell
  {
    std::array<int, 3> index;
    unsigned int       batch, lane;
    std::array<int, 2> level_index;
  };
  std::vector<LocalCell>                local_cells;
  std::map<std::uint64_t, unsigned int> local_cell_of_key;
  for(const auto & cell : dof_handler.active_cell_iterators())
    if(cell->is_locally_owned())
    {
      const std::array<int, 3> c = structured(cell);
      for(unsigned int f = 0; f < 6; ++f)
      {
        const unsigned int d        = f / 2;
        const int          step     = (f % 2) ? 1 : -1;
        const bool         periodic = cell->has_periodic_neighbor(f);
        std::array<int, 3> expected = c;
        expected[d] += step;
        const bool outside = expected[d] < 0 || expected[d] >= n_cells[d];
        if(d == 1)
        {
          check(!periodic && (outside == cell->at_boundary(f)), 7);
          if(!outside && !cell->at_boundary(f))
          {
            const auto neighbor = cell->neighbor(f);
            check(neighbor->is_active() && structured(neighbor) == expected, 7);
          }
        }
        else
        {
          expected[d] = (expected[d] + n_cells[d]) % n_cells[d];
          check(outside == periodic && (cell->at_boundary(f) == periodic), 7);
          if(failure == 0)
          {
            const auto neighbor = periodic ? cell->periodic_neighbor(f) : cell->neighbor(f);
            check(neighbor->is_active() && structured(neighbor) == expected, 7);
          }
        }
      }
      local_cell_of_key[key(c)] = local_cells.size();
      local_cells.push_back({c, 0, 0, {{cell->level(), cell->index()}}});
    }
  if(!agree())
    return false;

  // patch batches in loop order: rows in y, then z, then x
  std::map<std::array<int, 3>, unsigned int> batch_of; // key (iy, bz, bx)
  for(const LocalCell & c : local_cells)
    batch_of.emplace(std::array<int, 3>{{c.index[1], c.index[2] / int(Pz), c.index[0] / int(Px)}},
                     0);
  batches.clear();
  batches.resize(batch_of.size());
  std::vector<std::array<int, 3>> batch_coordinates; // (bx, iy, bz)
  std::vector<unsigned int>       batch_lanes(batch_of.size(), 0);
  degree  = k;
  n_owned = 0;
  for(auto & [b_key, index] : batch_of)
  {
    index        = batch_coordinates.size();
    Batch &   b  = batches[index];
    const int iy = b_key[0];
    b.n_values   = k * k * (k + (iy == 0 ? 1 : 0)) * L;
    b.vec.fill(0);
    b.acc.fill(0);
    b.vec[0]   = n_owned;
    b.row_type = iy == 0 ? 0 : (iy == 1 ? 1 : 2);
    b.y_shape  = iy == 0 ? (n_cells[1] == 1 ? 3 : 0) : (iy + 1 == n_cells[1] ? 2 : 1);
    n_owned += b.n_values;
    batch_coordinates.push_back({{b_key[2], iy, b_key[1]}});
  }
  const auto lane_of = [](const std::array<int, 3> & c) {
    return Px * (c[2] % int(Pz)) + c[0] % int(Px);
  };
  for(LocalCell & c : local_cells)
  {
    c.batch = batch_of[{{c.index[1], c.index[2] / int(Pz), c.index[0] / int(Px)}}];
    c.lane  = lane_of(c.index);
    batch_lanes[c.batch] |= 1u << c.lane;
  }
  const unsigned int full_mask = L == 32 ? ~0u : (1u << L) - 1u;

  for(unsigned int p = 0; p < batches.size(); ++p)
    check(batch_lanes[p] == full_mask, 9);
  if(!agree())
    return false;

  // global numbering and exchange of the block starts with the processes
  // having the cells as ghosts
  global_index my_offset = 0, n_global = 0;
  {
    const global_index n_local = n_owned;
    int                ierr    = MPI_Exscan(
      &n_local, &my_offset, 1, Utilities::MPI::mpi_type_id_for_type<global_index>, MPI_SUM, comm);
    AssertThrowMPI(ierr);
    if(Utilities::MPI::this_mpi_process(comm) == 0)
      my_offset = 0;
    n_global = Utilities::MPI::sum(n_local, comm);
  }
  std::map<std::uint64_t, global_index> remote_blocks; // block start of remote cells
  if(dynamic_cast<const parallel::TriangulationBase<dim> *>(&tria) != nullptr)
    GridTools::exchange_cell_data_to_ghosts<global_index, DoFHandler<dim>>(
      dof_handler,
      [&](const typename DoFHandler<dim>::active_cell_iterator & cell) {
        const LocalCell & c = local_cells[local_cell_of_key.at(key(structured(cell)))];
        return std::optional<global_index>(my_offset + batches[c.batch].vec[0]);
      },
      [&](const typename DoFHandler<dim>::active_cell_iterator & cell, const global_index & block) {
        remote_blocks[key(structured(cell))] = block;
      });

  // ghost entries: the nodes read from remote boxes (small set) and the
  // whole blocks of these boxes (larger set)
  std::vector<global_index> small_indices, larger_indices;
  for(const LocalCell & c : local_cells)
    for(int nb = 1; nb < 8; ++nb)
    {
      const int dx = nb & 1, dy = (nb >> 1) & 1, dz = nb >> 2;
      if(dy && c.index[1] == 0)
        continue;
      const std::array<int, 3> o = shifted(c.index, -dx, -dy, -dz);
      if(local_cell_of_key.count(key(o)))
        continue;
      const auto it = remote_blocks.find(key(o));
      check(it != remote_blocks.end(), 8);
      if(it == remote_blocks.end())
        continue;
      const global_index block = it->second, n_values = k * k * (k + (o[1] == 0 ? 1 : 0)) * L;
      for(global_index i = 0; i < n_values; ++i)
        larger_indices.push_back(block + i);
      const global_index box = block + lane_of(o);
      for(int i2 = dz ? 0 : 1; i2 <= (dz ? 0 : k); ++i2)
        for(int i1 = dy ? 0 : (c.index[1] == 0 ? 0 : 1); i1 <= (dy ? 0 : k); ++i1)
          for(int i0 = dx ? 0 : 1; i0 <= (dx ? 0 : k); ++i0)
          {
            const int a0 = i0 == 0 ? k : i0, a1 = dy ? k : i1, a2 = i2 == 0 ? k : i2;
            small_indices.push_back(box + owned_index(k, a0, a1, a2, o[1] == 0) * L);
          }
    }
  if(!agree())
    return false;
  for(auto * v : {&small_indices, &larger_indices})
  {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }
  IndexSet owned(n_global), small_set(n_global), larger_set(n_global);
  owned.add_range(my_offset, my_offset + n_owned);
  small_set.add_indices(small_indices.begin(), small_indices.end());
  larger_set.add_indices(larger_indices.begin(), larger_indices.end());
  partitioner_large = std::make_shared<Utilities::MPI::Partitioner>(owned, larger_set, comm);
  {
    auto small = std::make_shared<Utilities::MPI::Partitioner>(owned, comm);
    small->set_ghost_indices(small_set, larger_set);
    partitioner_small = small;
  }
  n_ghost_storage = larger_set.n_elements();
  import_storage.resize_fast(partitioner_small->n_import_indices());
  ghost_ranges.clear();
  for(const auto & range : partitioner_small->ghost_indices_within_larger_ghost_set())
    ghost_ranges.emplace_back(range.first, range.second);

  // offsets of the neighbor blocks (local or in the ghost range)
  const auto block_of = [&](const std::array<int, 3> & c) -> unsigned int {
    const auto local = local_cell_of_key.find(key(c));
    if(local != local_cell_of_key.end())
      return batches[local_cells[local->second].batch].vec[0];
    return n_owned + larger_set.index_within_set(remote_blocks.at(key(c)));
  };
  for(unsigned int p = 0; p < batches.size(); ++p)
  {
    const std::array<int, 3> bc   = batch_coordinates[p];
    const std::array<int, 3> cell = {{int(Px) * bc[0], bc[1], int(Pz) * bc[2]}};
    for(int nb = 1; nb < 8; ++nb)
      if(!((nb & 2) && bc[1] == 0))
        batches[p].vec[nb] = block_of(shifted(cell, -(nb & 1), -((nb >> 1) & 1), -(nb >> 2)));
  }

  // cell order of the users of the level and the mapping from the cells of
  // the MatrixFree object
  cell_level_index.assign(batches.size(), {});
  for(const LocalCell & c : local_cells)
    for(unsigned int i = 0; i < 2; ++i)
      cell_level_index[c.batch][c.lane][i] = c.level_index[i];
  std::map<std::uint64_t, std::pair<unsigned int, unsigned int>> mf_position;
  mf_to_patch.assign(mf.n_cell_batches() * L, 0);
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
    for(unsigned int v = 0; v < mf.n_active_entries_per_cell_batch(cell); ++v)
    {
      const std::array<int, 3> c  = structured(mf.get_cell_iterator(cell, v));
      const LocalCell &        lc = local_cells[local_cell_of_key.at(key(c))];
      mf_position[key(c)]         = {cell, v};
      mf_to_patch[cell * L + v]   = lc.batch * L + lc.lane;
    }

  // geometry of the patch batches from the mapping data of the cells
  matrix_free    = &mf;
  factor_mass    = factor_mass_in;
  factor_laplace = factor_laplace_in;
  mapping_patch  = mapping_info;
  mapping_patch.mapping_data_index.assign(batches.size(), {});
  for(const LocalCell & c : local_cells)
  {
    const auto pos = mf_position.at(key(c.index));
    mapping_patch.mapping_data_index[c.batch][c.lane] =
      mapping_info.mapping_data_index[pos.first][pos.second];
  }

  // surrogate of the block-Jacobi preconditioner as in
  // LaplaceOperatorFE::setup_block_inverse()
  {
    const auto &        shape_data    = mf.get_shape_info().data[0];
    const unsigned int  nn            = k + 1;
    const unsigned int  n_q_points_1d = shape_data.n_q_points_1d;
    const unsigned int  n_q_points_2d = n_q_points_1d * n_q_points_1d;
    std::vector<double> mass_ref(nn * nn), stiffness_ref(nn * nn);
    for(unsigned int i = 0; i < nn; ++i)
      for(unsigned int j = 0; j < nn; ++j)
        for(unsigned int q = 0; q < n_q_points_1d; ++q)
        {
          const double w = mapping_info.quad_weights_z[q];
          mass_ref[i * nn + j] += w * shape_data.shape_values[i * n_q_points_1d + q] *
                                  shape_data.shape_values[j * n_q_points_1d + q];
          stiffness_ref[i * nn + j] += w * shape_data.shape_gradients[i * n_q_points_1d + q] *
                                       shape_data.shape_gradients[j * n_q_points_1d + q];
        }
    const auto make_shape = [&](const unsigned int start, const bool upper_neighbor) {
      Shape               shape;
      const unsigned int  n = nn - start;
      std::vector<double> mass(n * n), laplace(n * n), values(n), vectors(n * n);
      for(unsigned int a = 0; a < n; ++a)
        for(unsigned int b = 0; b < n; ++b)
        {
          mass[a * n + b]    = mass_ref[(a + start) * nn + b + start];
          laplace[a * n + b] = stiffness_ref[(a + start) * nn + b + start];
        }
      if(upper_neighbor)
      {
        mass[n * n - 1] += mass_ref[0];
        laplace[n * n - 1] += stiffness_ref[0];
      }
      dealii::internal::TensorProductMatrixSymmetricSum::spectral_assembly<double>(
        mass.data(), laplace.data(), n, n, values.data(), vectors.data());
      shape.vectors.assign(vectors.begin(), vectors.end());
      shape.values.assign(values.begin(), values.end());
      return shape;
    };
    shape_xz    = make_shape(1, true);
    shapes_y[0] = make_shape(0, true);
    shapes_y[1] = make_shape(1, true);
    shapes_y[2] = make_shape(1, false);
    shapes_y[3] = make_shape(0, false);

    geometry.resize_fast(4 * batches.size());
    for(unsigned int p = 0; p < batches.size(); ++p)
      for(unsigned int l = 0; l < L; ++l)
      {
        std::array<double, 3> h;
        {
          const unsigned int base = mapping_patch.mapping_data_index[p][l];
          double             h0 = 0, h1 = 0, weight_sum = 0;
          for(unsigned int q = 0; q < n_q_points_2d; ++q)
          {
            const double w   = mapping_info.quad_weights_xy[q];
            const auto & jac = mapping_info.jacobians_xy[base + q];
            h0 += w * std::sqrt(jac[0][0] * jac[0][0] + jac[1][0] * jac[1][0]);
            h1 += w * std::sqrt(jac[0][1] * jac[0][1] + jac[1][1] * jac[1][1]);
            weight_sum += w;
          }
          h = {{h0 / weight_sum,
                h1 / weight_sum,
                double(mapping_info.h_z_values[base / n_q_points_2d])}};
        }
        geometry[4 * p + 0][l] = factor_laplace / (h[0] * h[0]);
        geometry[4 * p + 1][l] = factor_laplace / (h[1] * h[1]);
        geometry[4 * p + 2][l] = factor_laplace / (h[2] * h[2]);
        geometry[4 * p + 3][l] = 1. / (h[0] * h[1] * h[2]);
      }
  }

  // schedules: zeroing of the blocks at their first write in vmult(); in the
  // block step, a block is updated within the loop (ring buffer) if all
  // batches writing into it (its own and the upper neighbors in x, y, z) are
  // local, at the last of them, otherwise after the compress
  {
    std::map<std::array<int, 3>, unsigned int> batch_at; // (bx, iy, bz)
    for(unsigned int p = 0; p < batches.size(); ++p)
      batch_at[batch_coordinates[p]] = p;
    const unsigned int n = batches.size();
    std::vector<int>   first(n, n), last(n, -1);
    for(unsigned int t = 0; t < n; ++t)
    {
      const std::array<int, 3> bc = batch_coordinates[t];
      batches[t].ring             = true;
      for(int nb = 0; nb < 8; ++nb)
      {
        const int dx = nb & 1, dy = (nb >> 1) & 1, dz = nb >> 2;
        if(bc[1] + dy >= n_cells[1])
          continue;
        const auto it = batch_at.find({{(bc[0] + dx) % nbx, bc[1] + dy, (bc[2] + dz) % nbz}});
        if(it == batch_at.end())
          batches[t].ring = false;
        else
        {
          first[t] = std::min<int>(first[t], it->second);
          last[t]  = std::max<int>(last[t], it->second);
        }
      }
    }

    // smallest ring size such that the lifetimes [first, last] of the
    // blocks sharing a slot (round robin in the order of the first use) do
    // not overlap
    std::vector<unsigned int> ring_blocks;
    for(unsigned int t = 0; t < n; ++t)
      if(batches[t].ring)
        ring_blocks.push_back(t);
    std::sort(ring_blocks.begin(),
              ring_blocks.end(),
              [&](const unsigned int a, const unsigned int b) { return first[a] < first[b]; });
    n_ring_blocks          = ring_blocks.size();
    unsigned int ring_size = 1;
    for(const unsigned int t : ring_blocks)
      ring_size = std::max(ring_size, unsigned(last[t] - first[t] + 1));
    std::vector<unsigned int> slot(n, 0);
    for(;; ++ring_size)
    {
      std::vector<int> slot_last(ring_size, -1);
      bool             ok = true;
      for(unsigned int i = 0; i < ring_blocks.size() && ok; ++i)
      {
        const unsigned int t = ring_blocks[i];
        slot[t]              = i % ring_size;
        ok                   = first[t] > slot_last[slot[t]];
        slot_last[slot[t]]   = last[t];
      }
      if(ok)
        break;
    }
    const unsigned int max_block = k * k * (k + 1) * L;
    ring.resize_fast(std::size_t(ring_size) * max_block);

    std::vector<std::vector<unsigned int>> zero_at(n), complete_at(n), vmult_zero_at(n);
    // a block is stored by its own batch if that comes first among the
    // batches writing into it (not the case for the blocks that the
    // periodic wrap in x or z gives an earlier writer), otherwise zeroed
    // at the first writer
    for(unsigned int t = 0; t < n; ++t)
      batches[t].own_first = first[t] == int(t);
    for(const unsigned int t : ring_blocks)
    {
      if(!batches[t].own_first)
        zero_at[first[t]].push_back(t);
      complete_at[last[t]].push_back(t);
    }
    for(unsigned int t = 0; t < n; ++t)
      if(!batches[t].own_first)
        vmult_zero_at[first[t]].push_back(t);
    const auto flatten = [&](const std::vector<std::vector<unsigned int>> & lists,
                             std::vector<unsigned int> &                    index,
                             std::vector<unsigned int> &                    list) {
      index.assign(n + 1, 0);
      list.clear();
      for(unsigned int p = 0; p < n; ++p)
      {
        list.insert(list.end(), lists[p].begin(), lists[p].end());
        index[p + 1] = list.size();
      }
    };
    flatten(zero_at, zero_index, zero_list);
    flatten(complete_at, complete_index, complete_list);
    flatten(vmult_zero_at, vmult_zero_index, vmult_zero_list);
    deferred_blocks.clear();
    for(unsigned int t = 0; t < n; ++t)
      if(!batches[t].ring)
        deferred_blocks.push_back(t);

    // targets of the writes in the block step
    for(unsigned int p = 0; p < n; ++p)
    {
      Batch &                  b  = batches[p];
      const std::array<int, 3> bc = batch_coordinates[p];
      b.in_ring                   = 0;
      for(int nb = 0; nb < 8; ++nb)
      {
        const int dx = nb & 1, dy = (nb >> 1) & 1, dz = nb >> 2;
        b.acc[nb] = b.vec[nb];
        if(dy && bc[1] == 0)
          continue;
        const auto it =
          batch_at.find({{(bc[0] - dx + nbx) % nbx, bc[1] - dy, (bc[2] - dz + nbz) % nbz}});
        if(it != batch_at.end() && batches[it->second].ring)
        {
          b.in_ring |= 1u << nb;
          b.acc[nb] = slot[it->second] * max_block;
        }
      }
    }
  }
  accumulation.reinit(partitioner_large);
  return true;
}

} // namespace LaplaceOperator
