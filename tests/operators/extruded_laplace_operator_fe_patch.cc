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

// Test the x-z patch layout of LaplaceOperatorFE (setup_patch_layout(), see
// fe_patch_integration_plan.md) against the operator in the layout of the
// MatrixFree object on the extruded test mesh (periodic in x and z, walls in
// y), with vectors converted between the two layouts: the matrix-vector
// product, the inverse diagonal, the block-Jacobi preconditioner (against the
// basic version of setup_block_inverse(), exact in parallel), the Chebyshev
// iteration with the block update embedded in the loop (against
// dealii::PreconditionChebyshev on the same layout), and the cell access by
// the cell batches of the MatrixFree object used by the transfers. Also test
// the DG operator in the order of the patch batches and the polynomial
// transfer to the next coarser degree, with the patch layout on both levels
// or (coarse degree 1) on the fine level only.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/precondition.h>

#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/laplace_operator_extruded.h>
#include <exadg/incompressible_navier_stokes/time_integration/poisson_solver.h>
#include <exadg/operators/constraints.h>
#include <exadg/solvers_and_preconditioners/preconditioners/chebyshev_scratch.h>

#include "extruded_operators_common.h"

using namespace ExtrudedTest;

template<typename Operator>
struct PatchBlockInverse
{
  template<typename VectorType>
  void
  vmult(VectorType & dst, const VectorType & src) const
  {
    op->apply_block_inverse_vectorized(dst, src);
  }
  const Operator * op;
};

template<int degree, typename Number>
void
test(const unsigned int n_refinements, const bool shared_memory = false)
{
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;
  using VA         = dealii::VectorizedArray<Number>;
  using Operator   = LaplaceOperator::LaplaceOperatorFE<dim, Number>;

  const MPI_Comm             comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  dealii::parallel::distributed::Triangulation<dim> tria(comm);
  PeriodicFaces                                     periodic_faces;
  create_grid(tria, periodic_faces, n_refinements);
  const std::shared_ptr<dealii::Mapping<dim>> mapping = create_mapping(tria, 3);

  dealii::FE_Q<dim>                 fe(degree);
  dealii::DoFHandler<dim>           dof_handler(tria);
  dealii::AffineConstraints<Number> constraints;
  const std::vector<unsigned int>   categories = Helper::compute_vectorization_category(tria);
  std::vector<dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>>
             periodic_dof_faces;
  const auto make_constraints = [&]() {
    constraints.reinit(dof_handler.locally_owned_dofs(),
                       dealii::DoFTools::extract_locally_relevant_dofs(dof_handler));
    for(const auto & face_pair : periodic_dof_faces)
      ExaDG::Periodicity::make_periodicity_constraints_recursively(
        face_pair.cell[0]->face(face_pair.face_idx[0]),
        face_pair.cell[1]->face(face_pair.face_idx[1]),
        constraints);
    constraints.close();
  };
  dof_handler.distribute_dofs(fe);
  dealii::GridTools::collect_periodic_faces(dof_handler, 10, 11, 0, periodic_dof_faces);
  dealii::GridTools::collect_periodic_faces(dof_handler, 14, 15, 2, periodic_dof_faces);
  make_constraints();
  {
    typename dealii::MatrixFree<dim, Number>::AdditionalData mf_data;
    mf_data.cell_vectorization_category = categories;
    dealii::DoFRenumbering::matrix_free_data_locality(dof_handler, constraints, mf_data);
  }
  make_constraints();

  pcout << "FE degree " << degree << ", " << number_name<Number>() << ", "
        << tria.n_global_active_cells() << " cells, " << dof_handler.n_dofs() << " DoFs"
        << std::endl;

  Operator reference, op;
  reference.reinit(*mapping, dof_handler, constraints, categories, dealii::QGauss<1>(degree + 1));
  // exchange of the patch layout within the shared-memory domain, split
  // into groups of two processes to combine shared memory and messages
  if(shared_memory)
  {
    op.set_shared_memory(true, 2);
    pcout << "  with shared-memory exchange" << std::endl;
  }
  op.reinit(*mapping, dof_handler, constraints, categories, dealii::QGauss<1>(degree + 1));
  std::string message;
  const bool  success = op.setup_patch_layout(constraints, message);
  pcout << "  patch layout set up: " << (success ? "yes" : "no, " + message) << std::endl;
  if(!success)
    return;
  // vectors of the MatrixFree layout with zero constrained entries, and
  // their counterparts in the patch layout
  const auto zero_constrained = [&](VectorType & v) {
    for(const unsigned int i : reference.get_matrix_free().get_constrained_dofs())
      v.local_element(i) = 0;
  };
  const auto to_patch = [&](const VectorType & v_mf) {
    VectorType v;
    op.initialize_dof_vector(v);
    v_mf.update_ghost_values();
    op.copy_patch_from_matrix_free(v, v_mf);
    v_mf.zero_out_ghost_values();
    return v;
  };
  const auto to_mf = [&](const VectorType & v) {
    VectorType v_mf;
    reference.initialize_dof_vector(v_mf);
    op.copy_patch_to_matrix_free(v_mf, v);
    return v_mf;
  };
  const auto compare = [&](const std::string & name, VectorType result, const VectorType & ref) {
    result -= ref;
    print_check(pcout, name, result.linfty_norm(), ref.linfty_norm(), 10. * tolerance<Number>());
  };

  VectorType x, b;
  reference.initialize_dof_vector(x);
  reference.initialize_dof_vector(b);
  fill_vector(x, 0);
  fill_vector(b, 1);
  zero_constrained(x);
  zero_constrained(b);
  const VectorType x_patch = to_patch(x), b_patch = to_patch(b);
  compare("conversion of the layouts", to_mf(x_patch), x);

  // product
  {
    VectorType y, y_patch;
    reference.initialize_dof_vector(y);
    op.initialize_dof_vector(y_patch);
    reference.vmult(y, x);
    zero_constrained(y);
    op.vmult(y_patch, x_patch);
    compare("vmult", to_mf(y_patch), y);
  }

  // inverse diagonal
  {
    VectorType d, d_patch;
    reference.compute_inverse_diagonal(d);
    op.compute_inverse_diagonal(d_patch);
    zero_constrained(d);
    compare("inverse diagonal", to_mf(d_patch), d);
  }

  // block inverse against the basic block-Jacobi preconditioner
  {
    AssertThrow(reference.setup_block_inverse(constraints), dealii::ExcInternalError());
    AssertThrow(op.setup_block_batches(), dealii::ExcInternalError());
    VectorType y, y_patch;
    reference.initialize_dof_vector(y);
    op.initialize_dof_vector(y_patch);
    reference.apply_block_inverse(y, b);
    op.apply_block_inverse_vectorized(y_patch, b_patch);
    compare("block inverse", to_mf(y_patch), y);
  }

  // Chebyshev iteration with the embedded block update against
  // dealii::PreconditionChebyshev with the block inverse, both on the patch
  // layout
  {
    using Scratch = ExaDG::PreconditionChebyshevScratch<Operator>;
    using DealII = dealii::PreconditionChebyshev<Operator, VectorType, PatchBlockInverse<Operator>>;
    VectorType initial = to_patch(x);
    for(const auto type :
        {Scratch::PolynomialType::first_kind, Scratch::PolynomialType::fourth_kind})
    {
      typename DealII::AdditionalData data_dealii;
      data_dealii.preconditioner      = std::make_shared<PatchBlockInverse<Operator>>();
      data_dealii.preconditioner->op  = &op;
      data_dealii.degree              = 3;
      data_dealii.smoothing_range     = 20.;
      data_dealii.max_eigenvalue      = 2.;
      data_dealii.eig_cg_n_iterations = 0;
      data_dealii.polynomial_type     = type == Scratch::PolynomialType::first_kind ?
                                          DealII::AdditionalData::PolynomialType::first_kind :
                                          DealII::AdditionalData::PolynomialType::fourth_kind;
      DealII chebyshev_dealii;
      chebyshev_dealii.initialize(op, data_dealii);

      typename Scratch::AdditionalData data;
      data.polynomial_type            = type;
      data.use_embedded_block_inverse = true;
      data.degree                     = data_dealii.degree;
      data.smoothing_range            = data_dealii.smoothing_range;
      data.max_eigenvalue             = data_dealii.max_eigenvalue;
      Scratch chebyshev;
      chebyshev.initialize(op, data);

      const std::string name = std::string("Chebyshev ") +
                               (type == Scratch::PolynomialType::first_kind ? "1st" : "4th") +
                               " kind, ";
      VectorType ref_result, result;
      op.initialize_dof_vector(ref_result);
      op.initialize_dof_vector(result);
      chebyshev_dealii.vmult(ref_result, b_patch);
      chebyshev.vmult(result, b_patch);
      compare(name + "vmult", result, ref_result);
      ref_result = initial;
      result     = initial;
      chebyshev_dealii.step(ref_result, b_patch);
      chebyshev.step(result, b_patch);
      compare(name + "step", result, ref_result);
    }
  }

  // cell access by the patch batches (all nodes, the summation into a
  // vector, the product of a cell, the own boxes) against the reference by
  // the cell batches of the MatrixFree object
  {
    constexpr unsigned int n_nodes = dealii::Utilities::pow(degree + 1, dim);
    const auto &           mf      = reference.get_matrix_free();
    std::map<std::pair<unsigned int, unsigned int>, std::pair<unsigned int, unsigned int>>
      mf_position;
    for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
      for(unsigned int v = 0; v < mf.n_active_entries_per_cell_batch(cell); ++v)
      {
        const auto it                           = mf.get_cell_iterator(cell, v);
        mf_position[{it->level(), it->index()}] = {cell, v};
      }
    std::array<double, 4> error = {}, value = {};
    VectorType            sum, sum_patch, owned_patch;
    reference.initialize_dof_vector(sum);
    op.initialize_dof_vector(sum_patch);
    op.initialize_dof_vector(owned_patch);
    x.update_ghost_values();
    x_patch.update_ghost_values();
    const auto compare_lane = [&](const unsigned int check,
                                  const VA *         a,
                                  const unsigned int la,
                                  const VA *         b,
                                  const unsigned int lb) {
      for(unsigned int i = 0; i < n_nodes; ++i)
      {
        error[check] = std::max<double>(error[check], std::abs(a[i][la] - b[i][lb]));
        value[check] = std::max<double>(value[check], std::abs(a[i][la]));
      }
    };
    for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
    {
      VA values[n_nodes];
      reference.template read_dof_values<degree>(cell, x, values);
      reference.template distribute_local_to_global<degree>(cell, values, sum);
    }
    for(unsigned int p = 0; p < op.n_cell_batches(); ++p)
    {
      VA values[n_nodes], values_patch[n_nodes], result[n_nodes], result_patch[n_nodes];
      op.template read_dof_values<degree>(p, x_patch, values_patch);
      op.template compute_cell_operation_nodal<degree>(p, x_patch, result_patch);
      for(unsigned int l = 0; l < op.n_active_lanes(p); ++l)
      {
        const auto it  = op.get_cell_iterator(p, l);
        const auto pos = mf_position.at({it->level(), it->index()});
        reference.template read_dof_values<degree>(pos.first, x, values);
        reference.template compute_cell_operation_nodal<degree>(pos.first, x, result);
        compare_lane(1, values, pos.second, values_patch, l);
        compare_lane(2, result, pos.second, result_patch, l);
      }
      op.template distribute_local_to_global<degree>(p, values_patch, sum_patch);
      op.template read_dof_values_owned<degree>(p, x_patch, values_patch);
      op.template distribute_local_to_global_owned<degree>(p, values_patch, owned_patch);
    }
    x.zero_out_ghost_values();
    x_patch.zero_out_ghost_values();
    const std::array<std::string, 3> names = {
      {"", "read_dof_values by patch batch", "compute_cell_operation_nodal by patch batch"}};
    for(unsigned int c = 1; c < 3; ++c)
      print_check(pcout,
                  names[c],
                  dealii::Utilities::MPI::max(error[c], comm),
                  dealii::Utilities::MPI::max(value[c], comm),
                  10. * tolerance<Number>());
    sum.compress(dealii::VectorOperation::add);
    zero_constrained(sum);
    op.compress_add(sum_patch);
    compare("distribute_local_to_global by patch batch", to_mf(sum_patch), sum);
    compare("owned read and distribute", owned_patch, x_patch);
  }

  // DG operator in the order of the FE patch batches against the order of
  // the DG cell batches: product, and the residual restriction and
  // prolongation with the patch layout against the reference FE operator
  {
    dealii::FE_DGQ<dim>     fe_dg(degree);
    dealii::DoFHandler<dim> dof_handler_dg(tria);
    dof_handler_dg.distribute_dofs(fe_dg);
    dealii::AffineConstraints<Number> empty;
    empty.close();
    using OperatorDG = LaplaceOperator::LaplaceOperatorDG<dim, Number>;
    OperatorDG dg, dg_fe_order;
    dg.reinit(*mapping, dof_handler_dg, empty, categories, dealii::QGauss<1>(degree + 1), true);
    dg_fe_order.reinit(*mapping,
                       dof_handler_dg,
                       empty,
                       categories,
                       dealii::QGauss<1>(degree + 1),
                       true,
                       MPI_COMM_SELF,
                       &op.get_patch_layout().get_cell_level_index());
    dg.set_penalty_parameters(1.);
    dg_fe_order.set_penalty_parameters(1.);
    VectorType u, rhs, y, y_fe;
    dg.initialize_dof_vector(u);
    dg.initialize_dof_vector(rhs);
    dg.initialize_dof_vector(y);
    dg.initialize_dof_vector(y_fe);
    fill_vector(u, 5);
    fill_vector(rhs, 6);
    dg.vmult(y, u);
    dg_fe_order.vmult(y_fe, u);
    compare("DG product in the FE order", y_fe, y);

    // transfers: the DG operator in the FE order with the patch layout
    // against the DG operator in its own order with the reference FE operator
    VectorType r, r_fe;
    reference.initialize_dof_vector(r);
    op.initialize_dof_vector(r_fe);
    dg.vmult_residual_and_restrict_to_fe(rhs, u, reference, r);
    zero_constrained(r);
    dg_fe_order.vmult_residual_and_restrict_to_fe(rhs, u, op, r_fe);
    compare("DG residual restriction in the FE order", to_mf(r_fe), r);

    y    = u;
    y_fe = u;
    dg.prolongate_and_add(y, x, reference);
    dg_fe_order.prolongate_and_add(y_fe, x_patch, op);
    compare("DG prolongation in the FE order", y_fe, y);
  }

  // polynomial transfer to the next coarser degree on the same mesh
  {
    constexpr unsigned int  degree_coarse = LaplaceOperator::get_coarser_fe_degree(degree);
    dealii::FE_Q<dim>       fe_coarse(degree_coarse);
    dealii::DoFHandler<dim> dof_coarse(tria);
    dealii::AffineConstraints<Number> constraints_coarse;
    std::vector<
      dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>>
               periodic_coarse;
    const auto make_constraints_coarse = [&]() {
      constraints_coarse.reinit(dof_coarse.locally_owned_dofs(),
                                dealii::DoFTools::extract_locally_relevant_dofs(dof_coarse));
      for(const auto & face_pair : periodic_coarse)
        ExaDG::Periodicity::make_periodicity_constraints_recursively(
          face_pair.cell[0]->face(face_pair.face_idx[0]),
          face_pair.cell[1]->face(face_pair.face_idx[1]),
          constraints_coarse);
      constraints_coarse.close();
    };
    dof_coarse.distribute_dofs(fe_coarse);
    dealii::GridTools::collect_periodic_faces(dof_coarse, 10, 11, 0, periodic_coarse);
    dealii::GridTools::collect_periodic_faces(dof_coarse, 14, 15, 2, periodic_coarse);
    make_constraints_coarse();
    {
      typename dealii::MatrixFree<dim, Number>::AdditionalData mf_data;
      mf_data.cell_vectorization_category = categories;
      dealii::DoFRenumbering::matrix_free_data_locality(dof_coarse, constraints_coarse, mf_data);
    }
    make_constraints_coarse();
    Operator reference_coarse, op_coarse;
    if(shared_memory)
      op_coarse.set_shared_memory(true, 2);
    reference_coarse.reinit(
      *mapping, dof_coarse, constraints_coarse, categories, dealii::QGauss<1>(degree_coarse + 1));
    op_coarse.reinit(
      *mapping, dof_coarse, constraints_coarse, categories, dealii::QGauss<1>(degree_coarse + 1));
    std::string message_coarse;
    const bool  coarse_patch = op_coarse.setup_patch_layout(constraints_coarse, message_coarse);
    pcout << "  coarse degree " << degree_coarse
          << ", patch layout on the coarse level: " << (coarse_patch ? "yes" : "no") << std::endl;
    const auto zero_constrained_coarse = [&](VectorType & v) {
      for(const unsigned int i : reference_coarse.get_matrix_free().get_constrained_dofs())
        v.local_element(i) = 0;
    };
    const auto to_layout_coarse = [&](const VectorType & v_mf) {
      VectorType v;
      op_coarse.initialize_dof_vector(v);
      if(coarse_patch)
      {
        v_mf.update_ghost_values();
        op_coarse.copy_patch_from_matrix_free(v, v_mf);
        v_mf.zero_out_ghost_values();
      }
      else
        v = v_mf;
      return v;
    };
    const auto to_mf_coarse = [&](const VectorType & v) {
      if(!coarse_patch)
        return v;
      VectorType v_mf;
      reference_coarse.initialize_dof_vector(v_mf);
      op_coarse.copy_patch_to_matrix_free(v_mf, v);
      return v_mf;
    };

    LaplaceOperator::MGTwoLevelTransferFromOperator<dim, Number> transfer_reference(
      reference, reference_coarse),
      transfer(op, op_coarse);

    VectorType v_coarse;
    reference_coarse.initialize_dof_vector(v_coarse);
    fill_vector(v_coarse, 7);
    zero_constrained_coarse(v_coarse);
    VectorType y, y_patch;
    reference.initialize_dof_vector(y);
    op.initialize_dof_vector(y_patch);
    transfer_reference.prolongate_and_add(y, v_coarse);
    zero_constrained(y);
    transfer.prolongate_and_add(y_patch, to_layout_coarse(v_coarse));
    compare("p-transfer prolongation", to_mf(y_patch), y);

    VectorType r, r_patch;
    reference_coarse.initialize_dof_vector(r);
    op_coarse.initialize_dof_vector(r_patch);
    transfer_reference.restrict_and_add(r, x);
    zero_constrained_coarse(r);
    transfer.restrict_and_add(r_patch, x_patch);
    compare("p-transfer restriction", to_mf_coarse(r_patch), r);

    r       = 0;
    r_patch = 0;
    transfer_reference.restrict_residual(r, b, x);
    zero_constrained_coarse(r);
    transfer.restrict_residual(r_patch, b_patch, x_patch);
    compare("p-transfer residual restriction", to_mf_coarse(r_patch), r);
  }
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  test<2, double>(2);
  test<2, float>(2);
  test<3, double>(2);
  test<3, float>(2);
  test<4, float>(2);
  test<3, double>(2, true);
  test<3, float>(2, true);
  test<4, float>(2, true);
}
