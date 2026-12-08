/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by Martin Kronbichler, Shubham Goswami,
 *  Richard Schussnig
 *
 *  This file is dual-licensed under the Apache-2.0 with LLVM Exception (see
 *  https://spdx.org/licenses/Apache-2.0.html and
 *  https://spdx.org/licenses/LLVM-exception.html) and the GNU General Public
 *  License as published by the Free Software Foundation, either version 3 of
 *  the License, or (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License in the top-level LICENSE file for
 *  more details.
 *  ______________________________________________________________________
 */

#pragma once

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <exadg/solvers_and_preconditioners/preconditioners/scratch_matrix_vector_product.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace internal
{
// Detect operators that let other processes read the source vector of
// vmult_scratch() until the next call, see
// RTOperator::RaviartThomasOperator::vmult_scratch()
template<typename OperatorType, typename = void>
struct has_pending_source_reads : std::false_type
{
};

template<typename OperatorType>
struct has_pending_source_reads<
  OperatorType,
  std::void_t<decltype(std::declval<const OperatorType &>().wait_until_source_vector_free())>>
  : std::true_type
{
};

// Detect operators with the variant vmult_scratch(src, before_loop,
// after_loop) that runs 'before_loop' on the entries of src before their
// first read
template<typename OperatorType, typename = void>
struct has_vmult_scratch_with_before_loop : std::false_type
{
};

template<typename OperatorType>
struct has_vmult_scratch_with_before_loop<
  OperatorType,
  std::void_t<decltype(std::declval<const OperatorType &>().vmult_scratch(
    std::declval<const typename OperatorType::VectorType &>(),
    std::declval<void (*)(const unsigned int, const unsigned int)>(),
    std::declval<void (*)(const unsigned int,
                          const unsigned int,
                          const typename OperatorType::VectorType::value_type *)>()))>>
  : std::true_type
{
};

// Detect operators with a block-Jacobi preconditioner embedded in the cell
// loop of vmult_scratch(), see
// LaplaceOperatorFE::vmult_scratch_with_block_update()
template<typename OperatorType, typename = void>
struct has_block_update : std::false_type
{
};

template<typename OperatorType>
struct has_block_update<
  OperatorType,
  std::void_t<decltype(std::declval<const OperatorType &>().apply_block_inverse(
    std::declval<typename OperatorType::VectorType &>(),
    std::declval<const typename OperatorType::VectorType &>()))>> : std::true_type
{
};
} // namespace internal

/**
 * Round a float / VectorizedArray<float> number to the BF16 format (to
 * nearest, ties to even) and store the upper 16 bits of the result at
 * store_location. Infinity and NaN are not treated specially.
 */
template<typename Number>
void
store_float_as_bf16(const Number a, std::uint16_t * store_location)
{
  static_assert(std::is_same_v<Number, float> ||
                  std::is_same_v<Number, dealii::VectorizedArray<float>>,
                "Only conversion float -> BF16 is supported.");
  if constexpr(std::is_same_v<Number, float>)
  {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(a);
    // round to nearest, ties to even, on the upper 16 bits
    bits += 0x7fffu + ((bits >> 16) & 1u);
    store_location[0] = static_cast<std::uint16_t>(bits >> 16);
  }
  else
  {
#ifdef __AVX2__
    if constexpr(Number::size() == 8)
    {
      const __m256i bits = _mm256_castps_si256(a.data);
      const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
      const __m256i rounded =
        _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd));
      const __m256i upper = _mm256_srli_epi32(rounded, 16);
      // AVX2 has no 32->16 bit truncation; pack the two 128-bit halves, which
      // keeps the order (packus saturates, but all values are in [0, 0xffff])
      const __m128i reduced =
        _mm_packus_epi32(_mm256_castsi256_si128(upper), _mm256_extracti128_si256(upper, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(store_location), reduced);
    }
    else
#endif
#ifdef __AVX512F__
      if constexpr(Number::size() == 16)
    {
      const __m512i bits = _mm512_castps_si512(a.data);
      const __m512i odd  = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
      const __m512i rounded =
        _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), odd));
      // values are below 2^16 after the shift, so truncation is exact
      const __m256i reduced = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(store_location), reduced);
    }
    else
#endif
      for(unsigned int i = 0; i < Number::size(); ++i)
        store_float_as_bf16(a[i], store_location + i);
  }
}

/**
 * Load data item from a std::uint16_t array (representing an FP type) into a
 * float/VectorizedArray<float> field, selected by the template argument. This
 * works by a left-shift of the loaded uint-16 to the left 16 bits of a 32-bit
 * integer, which is then reinterpreted as float.
 */
template<typename Number>
Number
load_bf16_into_float(const std::uint16_t * ptr)
{
  static_assert(std::is_same_v<Number, float> ||
                  std::is_same_v<Number, dealii::VectorizedArray<float>>,
                "Only conversion BF16 -> float is supported.");

  if constexpr(std::is_same_v<Number, float>)
    return std::bit_cast<float>(static_cast<std::uint32_t>(ptr[0]) << 16);
  else
  {
    Number result;
#ifdef __AVX2__
    if constexpr(Number::size() == 8)
    {
      result.data = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr))), 16));
      return result;
    }
#endif
#ifdef __AVX512F__
    if constexpr(Number::size() == 16)
    {
      result.data = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr))), 16));
      return result;
    }
#endif
    for(unsigned int i = 0; i < Number::size(); ++i)
      result[i] = load_bf16_into_float<float>(ptr + i);
    return result;
  }
}

/**
 * Round the locally owned entries of 'diagonal' to BF16 format, store them
 * in 'diagonal_bf16', and write the rounded values back to 'diagonal'. This
 * way, both representations describe the same preconditioner, e.g. for an
 * eigenvalue estimate with the float vector before Chebyshev runs with the
 * BF16 version.
 */
inline void
round_to_bf16(dealii::LinearAlgebra::distributed::Vector<float> & diagonal,
              dealii::AlignedVector<std::uint16_t> &              diagonal_bf16)
{
  using VectorizedArrayType      = dealii::VectorizedArray<float>;
  constexpr unsigned int n_lanes = VectorizedArrayType::size();

  const unsigned int owned_size   = diagonal.locally_owned_size();
  const unsigned int regular_size = owned_size / n_lanes * n_lanes;
  float *            values       = diagonal.begin();
  diagonal_bf16.resize_fast(owned_size);
  std::uint16_t * values_bf16 = diagonal_bf16.data();
  for(unsigned int i = 0; i < regular_size; i += n_lanes)
  {
    VectorizedArrayType value;
    value.load(values + i);
    store_float_as_bf16(value, values_bf16 + i);
    load_bf16_into_float<VectorizedArrayType>(values_bf16 + i).store(values + i);
  }
  for(unsigned int i = regular_size; i < owned_size; ++i)
  {
    store_float_as_bf16(values[i], values_bf16 + i);
    values[i] = load_bf16_into_float<float>(values_bf16 + i);
  }
}



// Polynomial of the iteration in PreconditionChebyshevScratch:
// - first_kind: Chebyshev polynomial of the first kind on the interval
//   [max_eigenvalue / smoothing_range, max_eigenvalue], as in
//   dealii::PreconditionChebyshev;
// - fourth_kind: Chebyshev polynomial of the fourth kind on the interval
//   [0, max_eigenvalue] (Lottes, Numer. Linear Algebra Appl. 30:e2518,
//   2023), identical to the fourth_kind variant of
//   dealii::PreconditionChebyshev; smoothing_range is not used;
// - fourth_kind_optimized: the fourth-kind polynomial with the weights
//   beta_i optimized for multigrid smoothing by Lottes (2023), with the
//   values from PETSc's KSP_CHEBYSHEV_OPT_FOURTH, for degree <= 12. It
//   needs one additional vector to accumulate the weighted updates.
enum class ChebyshevPolynomialType
{
  first_kind,
  fourth_kind,
  fourth_kind_optimized
};



namespace internal
{
// Call f(std::bool_constant<flags>()...) with the runtime values of 'flags'
// as compile-time constants
template<typename F>
decltype(auto)
with_constants(const F & f)
{
  return f();
}

template<typename F, typename... Flags>
decltype(auto)
with_constants(const F & f, const bool flag, const Flags... flags)
{
  if(flag)
    return with_constants([&](auto... constants) { return f(std::true_type(), constants...); },
                          flags...);
  else
    return with_constants([&](auto... constants) { return f(std::false_type(), constants...); },
                          flags...);
}
} // namespace internal



/**
 * Chebyshev iteration with a point-Jacobi preconditioner and a polynomial
 * of the kind given by ChebyshevPolynomialType, with the same coefficients
 * as dealii::PreconditionChebyshev for given bounds of the eigenvalues for
 * the first and fourth kind. The difference is in the vector updates: The
 * operator provides a function template
 *
 *   vmult_scratch(src, after_loop(begin, end, values))
 *
 * that only accumulates the result of the matrix-vector product in a small
 * scratch array (see ScratchMatrixVectorProduct) and passes it to
 * 'after_loop' once all contributions to the range of entries [begin, end)
 * have been collected, where it is directly consumed by the update of the
 * solution. The new solution overwrites the solution from two iterations
 * ago, which is read at the same position, so the iteration only needs two
 * vectors and avoids the global temporary vector holding the result of the
 * matrix-vector product.
 *
 * With a block-Jacobi preconditioner (PreconditionerType::block_embedded),
 * the update is split between 'after_loop',
 * which computes the part of the new iterate without the preconditioned
 * residual, and the operator, which adds the preconditioned residual on
 * each block once the product is complete there.
 */
template<typename OperatorType>
class PreconditionChebyshevScratch
{
public:
  using VectorType = typename OperatorType::VectorType;
  using Number     = typename VectorType::value_type;

  using PolynomialType = ChebyshevPolynomialType;

  // The preconditioner P of the iteration
  enum class PreconditionerType
  {
    // point Jacobi with the inverse diagonal in AdditionalData::preconditioner
    diagonal,

    // point Jacobi with the inverse diagonal in BF16 format in
    // AdditionalData::preconditioner_bf16 (only for float)
    diagonal_bf16,

    // block Jacobi embedded in the cell loop of the operator, which
    // provides
    //   vmult_scratch_with_block_update(src, after_loop, rhs, residual,
    //                                   target, factor),
    // which passes the product to 'after_loop' like vmult_scratch() and adds
    // factor * P^{-1} (rhs - A src) into target on each block once the
    // product is complete there, get_block_residual_chunks(), and
    // apply_block_inverse(dst, src) on whole vectors, see LaplaceOperatorFE
    // (cells or patches) and LaplaceOperatorDG. The update in 'after_loop'
    // then stores the part of the new iterate without the preconditioned
    // residual, and the residual for the chunks the operator needs after
    // the loop. The optimized fourth kind is not available.
    block_embedded,

    // AdditionalData::global_preconditioner applied on whole vectors, used
    // with the plain vector-based Chebyshev iteration with the operator's
    // vmult(): a basic variant for assessing preconditioners, without the
    // scratch layout and without step_with_first_product() or the optimized
    // fourth kind
    global
  };

  struct AdditionalData
  {
    PolynomialType polynomial_type = PolynomialType::first_kind;

    PreconditionerType preconditioner_type = PreconditionerType::diagonal;

    // inverse of the diagonal for PreconditionerType::diagonal
    std::shared_ptr<dealii::DiagonalMatrix<VectorType>> preconditioner;

    // inverse of the diagonal in BF16 format for
    // PreconditionerType::diagonal_bf16, see round_to_bf16(), with one entry
    // per locally owned index
    dealii::AlignedVector<std::uint16_t> preconditioner_bf16;

    // the preconditioner dst = P^{-1} src for PreconditionerType::global
    std::function<void(VectorType &, const VectorType &)> global_preconditioner;

    // upper bound of the eigenvalues of the preconditioned matrix
    double max_eigenvalue = 1.;

    // the lower bound of the eigenvalues is max_eigenvalue/smoothing_range
    double smoothing_range = 1.;

    // number of matrix-vector products and preconditioner applications
    unsigned int degree = 1;

    // Select point Jacobi with the given inverse diagonal: for float in
    // BF16 format, with the entries of 'inverse_diagonal' rounded to the
    // same values (see round_to_bf16()), so that 'preconditioner' describes
    // the same preconditioner until initialize() releases it, e.g. for an
    // eigenvalue estimate with Preconditioner
    void
    set_inverse_diagonal(
      const std::shared_ptr<dealii::DiagonalMatrix<VectorType>> & inverse_diagonal)
    {
      preconditioner = inverse_diagonal;
      if constexpr(std::is_same_v<Number, float>)
      {
        round_to_bf16(preconditioner->get_vector(), preconditioner_bf16);
        preconditioner_type = PreconditionerType::diagonal_bf16;
      }
      else
        preconditioner_type = PreconditionerType::diagonal;
    }
  };

  // The preconditioner selected in 'data' applied on whole vectors,
  // dst = P^{-1} src, e.g. for the eigenvalue estimate with CG before
  // initialize(). The point-Jacobi variants use 'data.preconditioner', see
  // AdditionalData::set_inverse_diagonal().
  struct Preconditioner
  {
    void
    vmult(VectorType & dst, const VectorType & src) const
    {
      if(data.preconditioner_type == PreconditionerType::block_embedded)
      {
        if constexpr(internal::has_block_update<OperatorType>::value)
          matrix.apply_block_inverse(dst, src);
        else
          AssertThrow(false, dealii::ExcNotImplemented());
      }
      else if(data.preconditioner_type == PreconditionerType::global)
        data.global_preconditioner(dst, src);
      else
      {
        AssertThrow(data.preconditioner.get() != nullptr,
                    dealii::ExcMessage("Point Jacobi needs the inverse diagonal in "
                                       "AdditionalData::preconditioner"));
        data.preconditioner->vmult(dst, src);
      }
    }

    const OperatorType &   matrix;
    const AdditionalData & data;
  };

  void
  initialize(const OperatorType & matrix, const AdditionalData & additional_data)
  {
    matrix.initialize_dof_vector(solution_old);
    global_residual.reinit(0);
    global_update.reinit(0);
    store_block_residual = false;
    switch(additional_data.preconditioner_type)
    {
      case PreconditionerType::diagonal:
        AssertThrow(additional_data.preconditioner.get() != nullptr,
                    dealii::ExcMessage("Point Jacobi needs the inverse diagonal"));
        break;
      case PreconditionerType::diagonal_bf16:
        // the BF16 entries may be filled after initialize(), see apply_point()
        AssertThrow((std::is_same_v<Number, float>),
                    dealii::ExcMessage("The BF16 diagonal is only available for float"));
        break;
      case PreconditionerType::block_embedded:
        if constexpr(internal::has_block_update<OperatorType>::value)
        {
          AssertThrow(additional_data.polynomial_type != PolynomialType::fourth_kind_optimized,
                      dealii::ExcNotImplemented(
                        "Optimized fourth kind with the embedded block inverse"));
          // the residual vector is only needed if the operator reads it
          // after the loop
          const std::vector<unsigned char> & flags = matrix.get_block_residual_chunks();
          store_block_residual =
            std::any_of(flags.begin(), flags.end(), [](const unsigned char f) { return f != 0; });
          // the vector is set up collectively (with a shared-memory window),
          // so on all processes if one needs it, e.g., with processes
          // without cells
          if(dealii::Utilities::MPI::max(store_block_residual ? 1 : 0,
                                         solution_old.get_mpi_communicator()) == 1)
            matrix.initialize_dof_vector(global_residual);
        }
        else
          AssertThrow(
            false, dealii::ExcMessage("The operator does not provide an embedded block inverse"));
        break;
      case PreconditionerType::global:
        AssertThrow(additional_data.global_preconditioner,
                    dealii::ExcMessage("No global preconditioner given"));
        AssertThrow(additional_data.polynomial_type != PolynomialType::fourth_kind_optimized,
                    dealii::ExcNotImplemented(
                      "Optimized fourth kind with the global preconditioner"));
        matrix.initialize_dof_vector(global_residual);
        matrix.initialize_dof_vector(global_update);
        break;
    }
    // solution_old may hold the source vector of the last product, which
    // other processes may still read
    if constexpr(internal::has_pending_source_reads<OperatorType>::value)
      if(this->matrix != nullptr)
        this->matrix->wait_until_source_vector_free();
    this->matrix = &matrix;
    data         = additional_data;
    // keep only the data of the selected preconditioner
    if(data.preconditioner_type != PreconditionerType::diagonal)
      data.preconditioner.reset();
    if(data.preconditioner_type != PreconditionerType::diagonal_bf16)
      data.preconditioner_bf16.clear();
    if(data.preconditioner_type != PreconditionerType::global)
      data.global_preconditioner = nullptr;
    if(data.polynomial_type == PolynomialType::fourth_kind_optimized)
    {
      AssertThrow(data.degree <= max_optimized_degree,
                  dealii::ExcMessage("Optimized fourth-kind weights are only available up to "
                                     "degree " +
                                     std::to_string(max_optimized_degree)));
      matrix.initialize_dof_vector(accumulated_update);
    }
    else
      accumulated_update.reinit(0);

    // lower end of the eigenvalue range as in dealii::PreconditionChebyshev
    const double alpha = data.smoothing_range > 1. ? data.max_eigenvalue / data.smoothing_range :
                                                     0.9 * data.max_eigenvalue;
    set_eigenvalue_range(alpha, data.max_eigenvalue);
  }

  // Change the interval [lower, upper] the Chebyshev polynomial is built for,
  // without touching the vectors, so it can be called before every solve
  void
  set_eigenvalue_range(const double lower, const double upper)
  {
    Assert(lower > 0 && upper > lower,
           dealii::ExcMessage("Invalid eigenvalue range [" + std::to_string(lower) + ", " +
                              std::to_string(upper) + "]"));
    data.max_eigenvalue  = upper;
    data.smoothing_range = upper / lower;
    delta                = (upper - lower) * 0.5;
    theta                = (upper + lower) * 0.5;
  }

  void
  set_degree(const unsigned int degree)
  {
    Assert(degree > 0, dealii::ExcMessage("The degree must be positive"));
    AssertThrow(data.polynomial_type != PolynomialType::fourth_kind_optimized ||
                  degree <= max_optimized_degree,
                dealii::ExcMessage("Optimized fourth-kind weights are only available up to "
                                   "degree " +
                                   std::to_string(max_optimized_degree)));
    data.degree = degree;
  }

  static constexpr unsigned int max_optimized_degree = 12;

  // The weights beta_1, ..., beta_degree of the optimized fourth-kind
  // Chebyshev smoother of the given degree (Lottes 2023, Table in PETSc's
  // src/ksp/ksp/impls/cheby/betas.c)
  static const std::vector<double> &
  get_optimized_fourth_kind_weights(const unsigned int degree)
  {
    static const std::vector<std::vector<double>> weights = {
      {1.12500000000000},
      {1.02387287570313, 1.26408905371085},
      {1.00842544782028, 1.08867839208730, 1.33753125909618},
      {1.00391310427285, 1.04035811188593, 1.14863498546254, 1.38268869241000},
      {1.00212930146164, 1.02173711549260, 1.07872433192603, 1.19810065292663, 1.41322542791682},
      {1.00128517255940,
       1.01304293035233,
       1.04678215124113,
       1.11616489419675,
       1.23829020218444,
       1.43524297106744},
      {1.00083464397912,
       1.00843949430122,
       1.03008707768713,
       1.07408384092003,
       1.15036186707366,
       1.27116474046139,
       1.45186658649364},
      {1.00057246631197,
       1.00577427662415,
       1.02050187922941,
       1.05019803444565,
       1.10115572984941,
       1.18086042806856,
       1.29838585382576,
       1.46486073151099},
      {1.00040960072832,
       1.00412439506106,
       1.01460212148266,
       1.03561113626671,
       1.07139972529194,
       1.12688273710962,
       1.20785219140729,
       1.32121930716746,
       1.47529642820699},
      {1.00030312229652,
       1.00304840660796,
       1.01077022715387,
       1.02619011597640,
       1.05231724933755,
       1.09255743207549,
       1.15083376663972,
       1.23172250870894,
       1.34060802024460,
       1.48386124407011},
      {1.00023058595209,
       1.00231675024028,
       1.00817245396304,
       1.01982986566342,
       1.03950210235324,
       1.06965042700541,
       1.11305754295742,
       1.17290876275564,
       1.25288300576792,
       1.35725579919519,
       1.49101672564139},
      {1.00017947200828,
       1.00180189139619,
       1.00634861907307,
       1.01537864566306,
       1.03056942830760,
       1.05376019693943,
       1.08699862592072,
       1.13259183097913,
       1.19316273358172,
       1.27171293675110,
       1.37169337969799,
       1.49708418575562}};
    AssertThrow(degree >= 1 && degree <= weights.size(),
                dealii::ExcMessage("No optimized fourth-kind weights for degree " +
                                   std::to_string(degree)));
    return weights[degree - 1];
  }

  // Run the Chebyshev iteration with zero initial guess, like
  // dealii::PreconditionChebyshev::vmult()
  void
  vmult(VectorType & solution, const VectorType & rhs) const
  {
    apply(true, solution, rhs, false);
  }

  // Run the Chebyshev iteration with the content of solution as initial
  // guess, like dealii::PreconditionChebyshev::step()
  void
  step(VectorType & solution, const VectorType & rhs) const
  {
    apply(false, solution, rhs, false);
  }

  // Variant of step() where the matrix-vector product of the first
  // iteration is computed by 'first_product' instead of the operator's
  // product, e.g. to modify solution within the product before its entries
  // are read. The function is called with the arguments of the product
  // after the source vector, i.e.,
  //   first_product(after_loop)
  // in place of matrix.vmult_scratch(solution, after_loop), and
  //   first_product(after_loop, rhs, residual, target, factor)
  // in place of matrix.vmult_scratch_with_block_update(solution, ...) with
  // PreconditionerType::block_embedded. It must behave like the respective
  // product and leave the final content of the entries of solution passed
  // to 'after_loop', which is the initial guess of the iteration.
  template<typename FirstProduct>
  void
  step_with_first_product(VectorType &         solution,
                          const VectorType &   rhs,
                          const FirstProduct & first_product) const
  {
    apply(false, solution, rhs, false, &first_product);
  }

  // Run the Chebyshev iteration with zero initial guess and return the norm
  // of the residual before the last update of the solution, like
  // dealii::PreconditionChebyshev::vmult_with_last_residual_norm()
  double
  vmult_with_last_residual_norm(VectorType & solution, const VectorType & rhs) const
  {
    return apply(true, solution, rhs, true);
  }

  AdditionalData data;

private:
  // One matrix-vector product and update of the iteration, see run(): with
  // index 0 the first iteration with nonzero initial guess, otherwise the
  // update to x^{index+1}. In the first update, i.e., the first iteration
  // with nonzero initial guess (factor1 = 0) or the second iteration with
  // zero initial guess (x^0 = 0), the previous iterate x^{n-1} is not read.
  struct Step
  {
    unsigned int index;
    bool         first_update;
    bool         compute_norm;
    Number       factor1;
    Number       factor2;
  };

  // How the vector update accumulates the weighted updates of the optimized
  // fourth-kind iteration, see update()
  struct Accumulation
  {
    int    mode           = 0;
    bool   read           = false;
    Number scale_solution = 0;
    Number beta_minus_1   = 0;
  };

  // Pointers, factors and flags of the update of the point-Jacobi
  // iteration, see update()
  struct PointUpdateData
  {
    bool                  first_update;
    bool                  compute_norm;
    Number                factor1;
    Number                factor2;
    const Number *        rhs;
    const Number *        diagonal;
    const std::uint16_t * diagonal_bf16;
    const Number *        solution;
    Number *              new_solution;
    Accumulation          accumulation;
    Number *              accumulated;
  };

  // The function 'after_loop' of the point-Jacobi iteration, see update().
  // Only the format of the diagonal is a template argument, the other flags
  // are checked for each range, so that the loop of the operator is only
  // instantiated once per format.
  template<bool use_bf16>
  struct PointUpdate
  {
    const PointUpdateData & data;
    double &                residual_sqr;

    void
    operator()(const unsigned int begin, const unsigned int end, const Number * matvec) const
    {
      residual_sqr += internal::with_constants(
        [&](auto first, auto norm) {
          constexpr bool first_update = decltype(first)::value;
          constexpr bool compute_norm = decltype(norm)::value;
          if(data.accumulation.mode == 0)
            return update<first_update, compute_norm, use_bf16, 0>(begin, end, matvec, data);
          else if(data.accumulation.mode == 1)
            return update<first_update, compute_norm, use_bf16, 1>(begin, end, matvec, data);
          else
            return update<first_update, compute_norm, use_bf16, 2>(begin, end, matvec, data);
        },
        data.first_update,
        data.compute_norm);
    }
  };

  // The function 'before_loop' computing the first iteration with zero
  // initial guess within the product of the second one, see first_step()
  template<bool use_bf16>
  struct FirstStep
  {
    const PointUpdateData & data;
    Number                  factor;
    Number *                solution;

    void
    operator()(const unsigned int begin, const unsigned int end) const
    {
      first_step<use_bf16>(begin, end, factor, data, solution);
    }
  };

  // Pointers, factors and flags of the update with the embedded block
  // inverse, see block_point_update()
  struct BlockUpdateData
  {
    bool                  first_update;
    bool                  compute_norm;
    Number                factor1;
    const Number *        rhs;
    const Number *        solution;
    Number *              new_solution;
    Number *              residual;
    const unsigned char * residual_flags;
  };

  // The function 'after_loop' with the embedded block inverse, see
  // block_point_update(), with the flags checked for each range.
  //
  // Operators whose blocks are complete when a range is passed on, like the
  // cells of LaplaceOperatorDG, may instead apply the block inverse first
  // and call apply_preconditioned() with f_2 P^{-1} r^n, which completes
  // the new iterate in one pass, adding the squares of the residual with
  // add_residual_sqr() if compute_norm() is set. This requires that the
  // operator does not need the residual after the loop.
  struct BlockPointUpdate
  {
    const BlockUpdateData & data;
    double &                residual_sqr;

    bool
    compute_norm() const
    {
      return data.compute_norm;
    }

    void
    add_residual_sqr(const double value) const
    {
      residual_sqr += value;
    }

    void
    apply_preconditioned(const unsigned int begin,
                         const unsigned int end,
                         const Number *     preconditioned) const
    {
      Assert(data.residual_flags == nullptr, dealii::ExcNotImplemented());
      if(data.first_update)
        block_fused_update<true>(begin, end, preconditioned, data);
      else
        block_fused_update<false>(begin, end, preconditioned, data);
    }

    void
    operator()(const unsigned int begin, const unsigned int end, const Number * matvec) const
    {
      residual_sqr += internal::with_constants(
        [&](auto first, auto norm) {
          return block_point_update<decltype(first)::value, decltype(norm)::value>(begin,
                                                                                   end,
                                                                                   matvec,
                                                                                   data);
        },
        data.first_update,
        data.compute_norm);
    }
  };

  template<typename FirstProduct = std::nullptr_t>
  double
  apply(const bool           zero_initial_guess,
        VectorType &         solution,
        const VectorType &   rhs,
        const bool           compute_final_norm,
        const FirstProduct * first_product = nullptr) const
  {
    constexpr bool has_first_product = !std::is_same_v<FirstProduct, std::nullptr_t>;
    if constexpr(has_first_product)
      AssertThrow(!zero_initial_guess, dealii::ExcNotImplemented());
    switch(data.preconditioner_type)
    {
      case PreconditionerType::diagonal:
      case PreconditionerType::diagonal_bf16:
        return apply_point(zero_initial_guess, solution, rhs, compute_final_norm, first_product);
      case PreconditionerType::block_embedded:
        if constexpr(internal::has_block_update<OperatorType>::value)
          return apply_block(zero_initial_guess, solution, rhs, compute_final_norm, first_product);
        break;
      case PreconditionerType::global:
        if constexpr(!has_first_product)
          return apply_global(zero_initial_guess, solution, rhs, compute_final_norm);
        break;
    }
    AssertThrow(false, dealii::ExcNotImplemented());
    return 0.;
  }

  // Factor f_0 of the first iteration x^1 = x^0 + f_0 P^{-1} (b - A x^0)
  Number
  first_step_factor() const
  {
    if(data.polynomial_type == PolynomialType::first_kind)
      return 1. / theta;
    const double factor = 4. / (3. * data.max_eigenvalue);
    if(data.polynomial_type == PolynomialType::fourth_kind_optimized && data.degree == 1)
      return factor * get_optimized_fourth_kind_weights(1)[0];
    return factor;
  }

  // The Chebyshev iteration of the given degree: the first iteration
  // x^1 = x^0 + f_0 P^{-1} (b - A x^0) by 'first_step(f_0)' with zero
  // initial guess and by 'iterate(step)' otherwise, followed by the steps
  // x^{n+1} = x^n + f_1 (x^n - x^{n-1}) + f_2 P^{-1} (b - A x^n) by
  // 'iterate(step)', which returns the residual norm if step.compute_norm
  // is set. Returns the norm of the residual before the last update of the
  // solution if compute_final_norm is set.
  //
  // The fourth-kind iteration of Lottes (2023) with the vectors x, r, d,
  //   d_0 = 4/(3 rho) P^{-1} r_0,  y_{i} = y_{i-1} + d_{i-1},
  //   d_i = (2i-1)/(2i+3) d_{i-1} + (8i+4)/((2i+3) rho) P^{-1} (b - A y_i),
  // is written as the same three-term recurrence on y as for the first
  // kind, using d_{i-1} = y_i - y_{i-1}.
  template<typename FirstStepFunction, typename IterateFunction>
  double
  run(const bool                zero_initial_guess,
      const bool                compute_final_norm,
      const VectorType &        rhs,
      const FirstStepFunction & first_step,
      const IterateFunction &   iterate) const
  {
    const Number first_factor  = first_step_factor();
    double       residual_norm = 0;
    if(zero_initial_guess)
    {
      first_step(first_factor);
      if(compute_final_norm && data.degree < 2)
        residual_norm = rhs.l2_norm();
    }
    else
      residual_norm =
        iterate(Step{0, true, compute_final_norm && data.degree < 2, 0, first_factor});

    // if delta is zero, we do not need to iterate because the updates will
    // be zero
    if(data.degree < 2 || std::abs(delta) < 1e-40)
      return residual_norm;

    const bool   fourth_kind = data.polynomial_type != PolynomialType::first_kind;
    const double rho         = data.max_eigenvalue;
    double       rhok        = delta / theta;
    const double sigma       = theta / delta;
    for(unsigned int k = 0; k < data.degree - 1; ++k)
    {
      Step step{
        k + 1, zero_initial_guess && k == 0, compute_final_norm && k + 2 == data.degree, 0, 0};
      if(fourth_kind)
      {
        step.factor1 = (2. * k + 1.) / (2. * k + 5.);
        step.factor2 = (8. * k + 12.) / ((2. * k + 5.) * rho);
      }
      else
      {
        const double rhokp = 1. / (2. * sigma - rhok);
        step.factor1       = rhokp * rhok;
        step.factor2       = 2. * rhokp / delta;
        rhok               = rhokp;
      }
      residual_norm = iterate(step);
    }
    return residual_norm;
  }

  // Square root of the global sum of 'residual_sqr' if requested
  double
  reduce_norm(const bool compute_norm, const double residual_sqr) const
  {
    return compute_norm ?
             std::sqrt(
               dealii::Utilities::MPI::sum(residual_sqr, solution_old.get_mpi_communicator())) :
             0.;
  }

  // With optimized weights, the result is x = x_0 + sum_i beta_i d_{i-1} =
  // y_degree + sum_i (beta_i - 1) d_{i-1}, where the sum is accumulated in a
  // separate vector: it starts with (beta_1 - 1) d_0, which is (beta_1 - 1)
  // y_1 after the first step with zero initial guess, adds (beta_{i+1} - 1)
  // d_i in step i, and the final result is written in the last step.
  Accumulation
  get_accumulation(const Step & step, const bool zero_initial_guess) const
  {
    Accumulation accumulation;
    if(data.polynomial_type != PolynomialType::fourth_kind_optimized)
      return accumulation;
    const std::vector<double> & betas = get_optimized_fourth_kind_weights(data.degree);
    if(step.index == 0)
    {
      if(data.degree >= 2)
      {
        accumulation.mode         = 1;
        accumulation.beta_minus_1 = betas[0] - 1.;
      }
    }
    else
    {
      accumulation.mode         = step.index + 1 == data.degree ? 2 : 1;
      accumulation.beta_minus_1 = betas[step.index] - 1.;
      if(step.index == 1 && zero_initial_guess)
        accumulation.scale_solution = betas[0] - 1.;
      else
        accumulation.read = true;
    }
    return accumulation;
  }

  // Chebyshev iteration with the point-Jacobi preconditioner in
  // data.preconditioner or data.preconditioner_bf16, see update()
  template<typename FirstProduct>
  double
  apply_point(const bool           zero_initial_guess,
              VectorType &         solution,
              const VectorType &   rhs,
              const bool           compute_final_norm,
              const FirstProduct * first_product) const
  {
    PointUpdateData update_data;
    update_data.rhs = rhs.begin();
    update_data.diagonal =
      data.preconditioner ? data.preconditioner->get_vector().begin() : nullptr;
    update_data.diagonal_bf16   = data.preconditioner_bf16.data();
    update_data.accumulated     = accumulated_update.begin();
    const unsigned int n_owned  = solution.locally_owned_size();
    const bool         use_bf16 = data.preconditioner_type == PreconditionerType::diagonal_bf16;
    AssertThrow(!use_bf16 || data.preconditioner_bf16.size() == n_owned,
                dealii::ExcMessage("The BF16 diagonal has " +
                                   std::to_string(data.preconditioner_bf16.size()) +
                                   " entries, but the vector " + std::to_string(n_owned)));

    // With a zero initial guess, the first iteration x^1 = f_0 P^{-1} b
    // does not need a matrix-vector product. If the operator supports it, we
    // compute it on the fly in the matrix-vector product of the second
    // iteration, which reads x^1, before each entry is read for the first
    // time. This saves a separate pass through the vectors.
    const bool fuse_first_step =
      internal::has_vmult_scratch_with_before_loop<OperatorType>::value && zero_initial_guess &&
      data.degree >= 2 && std::abs(delta) >= 1e-40;
    const Number first_factor = first_step_factor();

    return run(
      zero_initial_guess,
      compute_final_norm,
      rhs,
      [&](const Number factor) {
        if(fuse_first_step)
          return;
        if constexpr(std::is_same_v<Number, float>)
          if(use_bf16)
          {
            first_step<true>(0, n_owned, factor, update_data, solution.begin());
            return;
          }
        first_step<false>(0, n_owned, factor, update_data, solution.begin());
      },
      [&](const Step & step) {
        update_data.first_update = step.first_update;
        update_data.compute_norm = step.compute_norm;
        update_data.factor1      = step.factor1;
        update_data.factor2      = step.factor2;
        update_data.solution     = solution.begin();
        update_data.new_solution = solution_old.begin();
        update_data.accumulation = get_accumulation(step, zero_initial_guess);
        return iterate_point(step,
                             solution,
                             update_data,
                             fuse_first_step && step.index == 1,
                             first_factor,
                             first_product);
      });
  }

  // One step of apply_point(): the product with 'after_loop' given by
  // PointUpdate, computed by 'first_product' in the first iteration with
  // nonzero initial guess, and with the first iteration with zero initial
  // guess computed within the product if 'with_first_step' is set
  template<typename FirstProduct>
  double
  iterate_point(const Step &            step,
                VectorType &            solution,
                const PointUpdateData & update_data,
                const bool              with_first_step,
                const Number            first_factor,
                const FirstProduct *    first_product) const
  {
    double residual_sqr = 0;
    if constexpr(std::is_same_v<Number, float>)
      if(update_data.diagonal == nullptr)
      {
        point_product<true>(
          step, solution, update_data, with_first_step, first_factor, first_product, residual_sqr);
        solution.swap(solution_old);
        return reduce_norm(step.compute_norm, residual_sqr);
      }
    point_product<false>(
      step, solution, update_data, with_first_step, first_factor, first_product, residual_sqr);
    solution.swap(solution_old);
    return reduce_norm(step.compute_norm, residual_sqr);
  }

  // The product of iterate_point() with the given format of the diagonal
  template<bool use_bf16, typename FirstProduct>
  void
  point_product(const Step &            step,
                VectorType &            solution,
                const PointUpdateData & update_data,
                const bool              with_first_step,
                const Number            first_factor,
                const FirstProduct *    first_product,
                double &                residual_sqr) const
  {
    const PointUpdate<use_bf16> after_loop{update_data, residual_sqr};
    if constexpr(!std::is_same_v<FirstProduct, std::nullptr_t>)
      if(step.index == 0)
      {
        (*first_product)(after_loop);
        return;
      }
    if constexpr(internal::has_vmult_scratch_with_before_loop<OperatorType>::value)
      if(with_first_step)
      {
        matrix->vmult_scratch(solution,
                              FirstStep<use_bf16>{update_data, first_factor, solution.begin()},
                              after_loop);
        return;
      }
    matrix->vmult_scratch(solution, after_loop);
  }

  // Chebyshev iteration with the block-Jacobi preconditioner embedded in the
  // cell loop of the operator: 'after_loop' stores w = x^n + f_1 (x^n -
  // x^{n-1}) over x^{n-1} (and r = b - A x^n in global_residual for the
  // chunks flagged by the operator), and the operator adds f_2 P^{-1} r on
  // each block once r is complete there, which gives x^{n+1} = w + f_2
  // P^{-1} r.
  template<typename FirstProduct>
  double
  apply_block(const bool           zero_initial_guess,
              VectorType &         solution,
              const VectorType &   rhs,
              const bool           compute_final_norm,
              const FirstProduct * first_product) const
  {
    return run(
      zero_initial_guess,
      compute_final_norm,
      rhs,
      [&](const Number factor) {
        matrix->apply_block_inverse(solution, rhs);
        solution *= factor;
      },
      [&](const Step & step) { return iterate_block(step, solution, rhs, first_product); });
  }

  // One step of apply_block(), with the product computed by 'first_product'
  // in the first iteration with nonzero initial guess
  template<typename FirstProduct>
  double
  iterate_block(const Step &         step,
                VectorType &         solution,
                const VectorType &   rhs,
                const FirstProduct * first_product) const
  {
    const BlockUpdateData  update_data{step.first_update,
                                      step.compute_norm,
                                      step.factor1,
                                      rhs.begin(),
                                      solution.begin(),
                                      solution_old.begin(),
                                      global_residual.begin(),
                                      store_block_residual ?
                                         matrix->get_block_residual_chunks().data() :
                                         nullptr};
    double                 residual_sqr = 0;
    const BlockPointUpdate after_loop{update_data, residual_sqr};
    if constexpr(!std::is_same_v<FirstProduct, std::nullptr_t>)
      if(step.index == 0)
        (*first_product)(after_loop, rhs, global_residual, solution_old, step.factor2);
      else
        matrix->vmult_scratch_with_block_update(
          solution, after_loop, rhs, global_residual, solution_old, step.factor2);
    else
      matrix->vmult_scratch_with_block_update(
        solution, after_loop, rhs, global_residual, solution_old, step.factor2);
    solution.swap(solution_old);
    return reduce_norm(step.compute_norm, residual_sqr);
  }

  // Plain Chebyshev iteration on whole vectors with the operator's vmult()
  // and data.global_preconditioner
  double
  apply_global(const bool         zero_initial_guess,
               VectorType &       solution,
               const VectorType & rhs,
               const bool         compute_final_norm) const
  {
    return run(
      zero_initial_guess,
      compute_final_norm,
      rhs,
      [&](const Number factor) {
        data.global_preconditioner(global_update, rhs);
        solution.equ(factor, global_update);
      },
      [&](const Step & step) {
        matrix->vmult(global_residual, solution);
        global_residual.sadd(-1., 1., rhs);
        const double residual_norm = step.compute_norm ? global_residual.l2_norm() : 0.;
        data.global_preconditioner(global_update, global_residual);
        // x^{n+1} = (1 + f_1) x^n - f_1 x^{n-1} + f_2 P^{-1} r^n, with
        // x^{n-1} not read in the first update
        if(step.first_update)
          solution_old.equ(1. + step.factor1, solution);
        else
          solution_old.sadd(-step.factor1, 1. + step.factor1, solution);
        solution_old.add(step.factor2, global_update);
        solution.swap(solution_old);
        return residual_norm;
      });
  }

  // Compute x^1 = f P^{-1} b on the range [begin, end), the first iteration
  // with zero initial guess, with the inverse diagonal from data
  template<bool use_bf16>
  static void
  first_step(const unsigned int      begin,
             const unsigned int      end,
             const Number            factor,
             const PointUpdateData & data,
             Number *                solution)
  {
    using VectorizedArrayType            = dealii::VectorizedArray<Number>;
    constexpr unsigned int n_lanes       = VectorizedArrayType::size();
    const Number *         rhs           = data.rhs;
    const Number *         diagonal      = data.diagonal;
    const std::uint16_t *  diagonal_bf16 = data.diagonal_bf16;
    const unsigned int     end_regular   = begin + (end - begin) / n_lanes * n_lanes;
    for(unsigned int i = begin; i < end_regular; i += n_lanes)
    {
      VectorizedArrayType rhs_i, diag_i;
      rhs_i.load(rhs + i);
      if constexpr(use_bf16)
        diag_i = load_bf16_into_float<VectorizedArrayType>(diagonal_bf16 + i);
      else
        diag_i.load(diagonal + i);
      (factor * diag_i * rhs_i).store(solution + i);
    }
    for(unsigned int i = end_regular; i < end; ++i)
    {
      if constexpr(use_bf16)
        solution[i] = factor * load_bf16_into_float<Number>(diagonal_bf16 + i) * rhs[i];
      else
        solution[i] = factor * diagonal[i] * rhs[i];
    }
  }

  // Compute x^{n+1} = x^n + f_1 (x^n - x^{n-1}) + f_2 P^{-1} (b - A x^n) on
  // the range [begin, end), where the vector data.new_solution holds
  // x^{n-1} on entry (not read in the first update, where f_1 is zero) and
  // x^{n+1} on exit, and matvec points to the entry 'begin' of A x^n. The
  // range starts at a multiple of the SIMD width and only the last range of
  // the vector can have a remainder. Returns the sum of the squares of the
  // residual entries if requested. With use_bf16, the inverse diagonal is
  // read from data.diagonal_bf16, otherwise from data.diagonal.
  //
  // For the optimized fourth-kind weights, 'accumulation_mode' selects the
  // treatment of the weighted updates with d = x^{n+1} - x^n:
  // 0: none;
  // 1: e = e_old + (beta - 1) d stored in data.accumulated;
  // 2: like 1, but x^{n+1} + e is stored in new_solution as the final result,
  // where e_old is read from data.accumulated if accumulation.read is set,
  // and otherwise computed as accumulation.scale_solution * x^n.
  template<bool first_update, bool compute_norm, bool use_bf16, int accumulation_mode>
  static Number
  update(const unsigned int      begin,
         const unsigned int      end,
         const Number *          matvec,
         const PointUpdateData & data)
  {
    using VectorizedArrayType      = dealii::VectorizedArray<Number>;
    constexpr unsigned int n_lanes = VectorizedArrayType::size();
    // local copies of the data, so that they are not re-loaded after the
    // stores into the vectors
    const Number          factor1        = data.factor1;
    const Number          factor2        = data.factor2;
    const Number          factor1_plus_1 = 1. + factor1;
    const Number *        rhs            = data.rhs;
    const Number *        diagonal       = data.diagonal;
    const std::uint16_t * diagonal_bf16  = data.diagonal_bf16;
    const Number *        solution       = data.solution;
    Number *              new_solution   = data.new_solution;
    Number *              accumulated    = data.accumulated;
    const bool            read_acc       = data.accumulation.read;
    const Number          scale_solution = data.accumulation.scale_solution;
    const Number          beta_minus_1   = data.accumulation.beta_minus_1;
    const unsigned int    end_regular    = begin + (end - begin) / n_lanes * n_lanes;
    VectorizedArrayType   sum            = 0;
    // store the new iterate, including the accumulated weighted updates if
    // requested
    const auto store = [&](const auto & sol_i, const auto & result_i, const unsigned int i) {
      using VectorizedType = std::remove_cv_t<std::remove_reference_t<decltype(sol_i)>>;
      if constexpr(accumulation_mode == 0)
      {
        if constexpr(std::is_same_v<VectorizedType, Number>)
          new_solution[i] = result_i;
        else
          result_i.store(new_solution + i);
      }
      else
      {
        VectorizedType acc_i;
        if constexpr(std::is_same_v<VectorizedType, Number>)
          acc_i = read_acc ? accumulated[i] : scale_solution * sol_i;
        else
        {
          if(read_acc)
            acc_i.load(accumulated + i);
          else
            acc_i = scale_solution * sol_i;
        }
        acc_i += beta_minus_1 * (result_i - sol_i);
        if constexpr(std::is_same_v<VectorizedType, Number>)
        {
          if constexpr(accumulation_mode == 1)
          {
            new_solution[i] = result_i;
            accumulated[i]  = acc_i;
          }
          else
            new_solution[i] = result_i + acc_i;
        }
        else
        {
          if constexpr(accumulation_mode == 1)
          {
            result_i.store(new_solution + i);
            acc_i.store(accumulated + i);
          }
          else
            (result_i + acc_i).store(new_solution + i);
        }
      }
    };
    for(unsigned int i = begin; i < end_regular; i += n_lanes)
    {
      VectorizedArrayType rhs_i, sol_i, tmp_i, diag_i;
      rhs_i.load(rhs + i);
      if constexpr(use_bf16)
        diag_i = load_bf16_into_float<VectorizedArrayType>(diagonal_bf16 + i);
      else
        diag_i.load(diagonal + i);
      sol_i.load(solution + i);
      tmp_i.load(matvec + i - begin);
      const VectorizedArrayType residual_i = rhs_i - tmp_i;
      if constexpr(compute_norm)
        sum += residual_i * residual_i;
      VectorizedArrayType result_i;
      if constexpr(first_update)
        result_i = factor1_plus_1 * sol_i + factor2 * diag_i * residual_i;
      else
      {
        VectorizedArrayType sol_old_i;
        sol_old_i.load(new_solution + i);
        result_i = factor1_plus_1 * sol_i - factor1 * sol_old_i + factor2 * diag_i * residual_i;
      }
      store(sol_i, result_i, i);
    }
    for(unsigned int i = end_regular; i < end; ++i)
    {
      const Number residual_i = rhs[i] - matvec[i - begin];
      if constexpr(compute_norm)
        sum[i - end_regular] += residual_i * residual_i;
      Number diag_i;
      if constexpr(use_bf16)
        diag_i = load_bf16_into_float<Number>(diagonal_bf16 + i);
      else
        diag_i = diagonal[i];

      Number result_i;
      if constexpr(first_update)
        result_i = factor1_plus_1 * solution[i] + factor2 * diag_i * residual_i;
      else
        result_i =
          factor1_plus_1 * solution[i] - factor1 * new_solution[i] + factor2 * diag_i * residual_i;
      store(solution[i], result_i, i);
    }
    if constexpr(compute_norm)
      return sum.sum();
    else
      return Number();
  }

  // Part of apply_block() on the range [begin, end) for operators that
  // apply the block inverse before passing the range on, see
  // BlockPointUpdate: x^{n+1} = (1 + f_1) x^n - f_1 x^{n-1} + u with
  // u = f_2 P^{-1} r^n in 'preconditioned' (from entry 'begin'), stored over
  // x^{n-1} in data.new_solution (not read in the first update)
  template<bool first_update>
  static void
  block_fused_update(const unsigned int      begin,
                     const unsigned int      end,
                     const Number *          preconditioned,
                     const BlockUpdateData & data)
  {
    using VectorizedArrayType             = dealii::VectorizedArray<Number>;
    constexpr unsigned int n_lanes        = VectorizedArrayType::size();
    const Number           factor1        = data.factor1;
    const Number           factor1_plus_1 = 1. + factor1;
    const Number *         solution       = data.solution;
    Number *               new_solution   = data.new_solution;
    const unsigned int     end_regular    = begin + (end - begin) / n_lanes * n_lanes;
    for(unsigned int i = begin; i < end_regular; i += n_lanes)
    {
      VectorizedArrayType x, u;
      x.load(solution + i);
      u.load(preconditioned + (i - begin));
      if constexpr(first_update)
        (factor1_plus_1 * x + u).store(new_solution + i);
      else
      {
        VectorizedArrayType x_old;
        x_old.load(new_solution + i);
        (factor1_plus_1 * x - factor1 * x_old + u).store(new_solution + i);
      }
    }
    for(unsigned int i = end_regular; i < end; ++i)
      new_solution[i] = first_update ? factor1_plus_1 * solution[i] + preconditioned[i - begin] :
                                       factor1_plus_1 * solution[i] - factor1 * new_solution[i] +
                                         preconditioned[i - begin];
  }

  // Part of apply_block() on the range [begin, end) with A x^n in matvec
  // (from entry 'begin'): r = b - A x^n, stored in data.residual for the
  // chunks flagged in data.residual_flags (if set), and w = (1 + f_1) x^n -
  // f_1 x^{n-1} stored over x^{n-1} in data.new_solution (not read in the
  // first update). With residual flags, the range starts at a multiple of
  // the SIMD width, so each vector lies within one chunk. Returns the sum of
  // the squares of r if requested.
  template<bool first_update, bool compute_norm>
  static Number
  block_point_update(const unsigned int      begin,
                     const unsigned int      end,
                     const Number *          matvec,
                     const BlockUpdateData & data)
  {
    using VectorizedArrayType         = dealii::VectorizedArray<Number>;
    constexpr unsigned int n_lanes    = VectorizedArrayType::size();
    constexpr unsigned int chunk_size = ScratchMatrixVectorProduct<Number>::chunk_size;
    static_assert(chunk_size % n_lanes == 0, "A vector must lie within a chunk");
    const Number                factor1        = data.factor1;
    const Number                factor1_plus_1 = 1. + factor1;
    const Number *              rhs            = data.rhs;
    const Number *              solution       = data.solution;
    Number *                    new_solution   = data.new_solution;
    Number *                    residual       = data.residual;
    const unsigned char * const residual_flags = data.residual_flags;
    const unsigned int          end_regular    = begin + (end - begin) / n_lanes * n_lanes;
    VectorizedArrayType         sum            = 0;
    for(unsigned int i = begin; i < end_regular; i += n_lanes)
    {
      VectorizedArrayType r, a, x;
      r.load(rhs + i);
      a.load(matvec + i - begin);
      r -= a;
      if(residual_flags != nullptr && residual_flags[i / chunk_size])
        r.store(residual + i);
      if constexpr(compute_norm)
        sum += r * r;
      x.load(solution + i);
      if constexpr(first_update)
        (factor1_plus_1 * x).store(new_solution + i);
      else
      {
        VectorizedArrayType x_old;
        x_old.load(new_solution + i);
        (factor1_plus_1 * x - factor1 * x_old).store(new_solution + i);
      }
    }
    Number result = 0;
    if constexpr(compute_norm)
      for(unsigned int v = 0; v < n_lanes; ++v)
        result += sum[v];
    for(unsigned int i = end_regular; i < end; ++i)
    {
      const Number r = rhs[i] - matvec[i - begin];
      if(residual_flags != nullptr && residual_flags[i / chunk_size])
        residual[i] = r;
      if constexpr(compute_norm)
        result += r * r;
      new_solution[i] = first_update ? factor1_plus_1 * solution[i] :
                                       factor1_plus_1 * solution[i] - factor1 * new_solution[i];
    }
    return result;
  }

  const OperatorType * matrix = nullptr;
  double               delta  = 1.;
  double               theta  = 1.;

  // holds x^{n-1} on entry to the matrix-vector product and the new
  // solution x^{n+1} on exit
  mutable VectorType solution_old;

  // accumulated weighted updates sum_i (beta_i - 1) d_{i-1} of the
  // optimized fourth-kind iteration, empty otherwise
  mutable VectorType accumulated_update;

  // residual and preconditioned residual in apply_global(); the residual
  // for the chunks flagged by the operator in apply_block(), empty if
  // there are none
  mutable VectorType global_residual;
  mutable VectorType global_update;

  // whether any of the flags of get_block_residual_chunks() of the
  // operator is set, i.e., the residual is stored in apply_block()
  bool store_block_residual = false;
};

} // namespace ExaDG
