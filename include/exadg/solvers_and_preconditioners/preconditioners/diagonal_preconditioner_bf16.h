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

#include <deal.II/base/exceptions.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <exadg/solvers_and_preconditioners/preconditioners/chebyshev_scratch.h>

#include <cstdint>

namespace ExaDG
{
/**
 * Point-Jacobi preconditioner whose (inverse) diagonal is stored in BF16
 * format, without a float copy, e.g. the array
 * PreconditionChebyshevScratch::AdditionalData::preconditioner_bf16. The
 * class does not own the entries, so the array must stay alive and must not
 * be resized while the preconditioner is used.
 *
 * Besides vmult(), the class provides apply_to_subrange(), which makes
 * dealii::SolverCG use its fast path with the vector updates merged into the
 * matrix-vector product, for operators that support it, see
 * RTOperator::RaviartThomasOperator::vmult() with 'before_loop' and
 * 'after_loop'. The class intentionally does not provide a scalar apply(),
 * because dealii::SolverCG prefers that variant and would then apply the
 * preconditioner entry by entry, whereas apply_to_subrange() works on
 * vectorized chunks.
 */
class DiagonalPreconditionerBF16
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<float>;

  // Set the pointer to the 'size' entries of the inverse diagonal in BF16
  // format, matching the locally owned entries of the vectors
  void
  reinit(const std::uint16_t * diagonal_bf16, const unsigned int size)
  {
    diagonal        = diagonal_bf16;
    n_locally_owned = size;
  }

  // dst[i] = d[i] * src[i] for the entries i in [begin, end), with src and
  // dst pointing to the entry 'begin', as called by dealii::SolverCG
  void
  apply_to_subrange(const unsigned int begin,
                    const unsigned int end,
                    const float *      src,
                    float *            dst) const
  {
    Assert(diagonal != nullptr, dealii::ExcNotInitialized());
    AssertIndexRange(end, n_locally_owned + 1);
    constexpr unsigned int n_lanes     = dealii::VectorizedArray<float>::size();
    const unsigned int     length      = end - begin;
    const unsigned int     end_regular = length / n_lanes * n_lanes;
    const std::uint16_t *  diag        = diagonal + begin;
    for(unsigned int i = 0; i < end_regular; i += n_lanes)
    {
      dealii::VectorizedArray<float> value;
      value.load(src + i);
      value *= load_bf16_into_float<dealii::VectorizedArray<float>>(diag + i);
      value.store(dst + i);
    }
    for(unsigned int i = end_regular; i < length; ++i)
      dst[i] = load_bf16_into_float<float>(diag + i) * src[i];
  }

  void
  vmult(VectorType & dst, const VectorType & src) const
  {
    AssertDimension(src.locally_owned_size(), n_locally_owned);
    AssertDimension(dst.locally_owned_size(), n_locally_owned);
    apply_to_subrange(0, n_locally_owned, src.begin(), dst.begin());
  }

private:
  const std::uint16_t * diagonal        = nullptr;
  unsigned int          n_locally_owned = 0;
};

} // namespace ExaDG
