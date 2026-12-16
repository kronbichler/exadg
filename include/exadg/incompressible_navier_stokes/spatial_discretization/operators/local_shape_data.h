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

#include <deal.II/base/exceptions.h>
#include <deal.II/matrix_free/tensor_product_kernels.h>

namespace Helper
{
/**
 * Local copy of n entries of 1D shape data (e.g. shape_values_eo of
 * UnivariateShapeData) for the sum-factorization kernels.
 *
 * The kernels store into arrays of VectorizedArray<Number>, whose accesses
 * may alias the Number entries of the shape data, and the restrict
 * qualifier of the matrix in apply_matrix_vector_product() only holds within
 * one inlined call. Hence, the compiler reloads and re-broadcasts the
 * coefficients after every stretch of stores, i.e., per sweep. A local array
 * whose address does not escape cannot be modified by these stores, so the
 * compiler loads and broadcasts each coefficient once for all sweeps of the
 * function holding the copy.
 */
template<int n, typename Number>
struct LocalShapeData
{
  template<typename Array>
  explicit LocalShapeData(const Array & src)
  {
    AssertIndexRange(n - 1, src.size());
    for(int i = 0; i < n; ++i)
      data[i] = src[i];
  }

  Number data[n];
};

/**
 * In-place change from a basis with n functions per direction to n points
 * per direction (e.g. from nodal values to values in quadrature points),
 * like dealii::internal::FEEvaluationImplBasisChange<evaluate_evenodd,
 * value, dim, n, n>::do_forward() with the same arithmetic, but with a
 * local copy of the even-odd shape data, see LocalShapeData. The x and y
 * sweeps run together plane by plane, which keeps a plane in cache for high
 * degrees.
 */
template<int dim, int n, typename Number2, typename Number, typename Array>
inline __attribute__((always_inline)) void
basis_change_forward(const Array & shape_values_eo, const Number * in, Number * out)
{
  using namespace dealii::internal;
  const LocalShapeData<n *((n + 1) / 2), Number2> shape(shape_values_eo);
  if constexpr(dim == 1)
  {
    EvaluatorTensorProduct<evaluate_evenodd, 1, n, n, Number, Number2> eval(shape.data,
                                                                            nullptr,
                                                                            nullptr);
    eval.template values<0, true, false>(in, out);
  }
  else
  {
    constexpr int                                                      n_plane = n * n;
    EvaluatorTensorProduct<evaluate_evenodd, 2, n, n, Number, Number2> eval_plane(shape.data,
                                                                                  nullptr,
                                                                                  nullptr);
    for(int z = 0; z < (dim == 3 ? n : 1); ++z)
    {
      eval_plane.template values<0, true, false>(in + z * n_plane, out + z * n_plane);
      eval_plane.template values<1, true, false>(out + z * n_plane, out + z * n_plane);
    }
    if constexpr(dim == 3)
    {
      EvaluatorTensorProduct<evaluate_evenodd, 3, n, n, Number, Number2> eval(shape.data,
                                                                              nullptr,
                                                                              nullptr);
      eval.template values<2, true, false>(out, out);
    }
  }
}

/**
 * The transpose of basis_change_forward(), like
 * FEEvaluationImplBasisChange<evaluate_evenodd, value, dim, n, n>::
 * do_backward() with add_into_result = false; the input gets overwritten.
 */
template<int dim, int n, typename Number2, typename Number, typename Array>
inline __attribute__((always_inline)) void
basis_change_backward(const Array & shape_values_eo, Number * in, Number * out)
{
  using namespace dealii::internal;
  const LocalShapeData<n *((n + 1) / 2), Number2> shape(shape_values_eo);
  if constexpr(dim == 1)
  {
    EvaluatorTensorProduct<evaluate_evenodd, 1, n, n, Number, Number2> eval(shape.data,
                                                                            nullptr,
                                                                            nullptr);
    eval.template values<0, false, false>(in, out);
  }
  else
  {
    if constexpr(dim == 3)
    {
      EvaluatorTensorProduct<evaluate_evenodd, 3, n, n, Number, Number2> eval(shape.data,
                                                                              nullptr,
                                                                              nullptr);
      eval.template values<2, false, false>(in, in);
    }
    constexpr int                                                      n_plane = n * n;
    EvaluatorTensorProduct<evaluate_evenodd, 2, n, n, Number, Number2> eval_plane(shape.data,
                                                                                  nullptr,
                                                                                  nullptr);
    for(int z = 0; z < (dim == 3 ? n : 1); ++z)
    {
      eval_plane.template values<1, false, false>(in + z * n_plane, in + z * n_plane);
      eval_plane.template values<0, false, false>(in + z * n_plane, out + z * n_plane);
    }
  }
}
} // namespace Helper
