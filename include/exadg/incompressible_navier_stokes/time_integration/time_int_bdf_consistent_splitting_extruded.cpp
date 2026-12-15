/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_consistent_splitting_extruded.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/laplace_operator_extruded.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator_rt.h>
#include <exadg/incompressible_navier_stokes/time_integration/helper_functions.h>
#include <exadg/incompressible_navier_stokes/time_integration/poisson_solver.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_consistent_splitting_extruded.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/solvers_and_preconditioners/preconditioners/chebyshev_scratch.h>
#include <exadg/time_integration/restart.h>
#include <exadg/time_integration/time_step_calculation.h>
#include <exadg/time_integration/vector_handling.h>
#include <exadg/utilities/print_solver_results.h>

#include <algorithm>

namespace ExaDG
{
namespace IncNS
{
namespace
{
// Least-squares fit of the projection of the pressure solutions of previous
// time steps in 'pressure', with the products with the matrix in
// 'pressure_matvec', onto the right-hand side 'rhs', see
// compute_least_squares_fit(): computes the coefficients 'alpha' of the
// linear combination, applied in pressure_step(). The copy of
// the right-hand side to pressure_matvec.back(), which becomes the product
// of the new solution in the history, is fused into the sweep computing the
// inner products, block by block while still in cache. Returns the norm of
// the right-hand side and of the residual of the fit.
template<typename VectorType, typename VectorTypeFloat>
std::pair<double, double>
fit_pressure_history(std::vector<VectorTypeFloat> & pressure_matvec,
                     VectorType const &             rhs,
                     std::vector<double> &          alpha)
{
  using Number                 = typename VectorTypeFloat::value_type;
  unsigned int const n_vectors = pressure_matvec.size();
  AssertThrow(n_vectors >= 1 && n_vectors <= 5, dealii::ExcNotImplemented());
  unsigned int const n_owned = rhs.locally_owned_size();

  // inner products, block by block followed by the copy of the right-hand
  // side; the blocks start at multiples of the unroll length of the kernel,
  // so the summation is the same as in a single call
  std::array<Number const *, 5> matvec_ptrs = {};
  for(unsigned int j = 0; j < n_vectors; ++j)
    matvec_ptrs[j] = pressure_matvec[j].begin();
  dealii::ndarray<dealii::VectorizedArray<double>, 5, 6> local_sums     = {};
  std::array<double, 6> const                            unused_factors = {};
  constexpr unsigned int                                 block_size     = 2048;
  static_assert(block_size % (4 * dealii::VectorizedArray<double>::size()) == 0);
  double const * rhs_ptr    = rhs.begin();
  Number *       matvec_new = pressure_matvec.back().begin();
  for(unsigned int begin = 0; begin < n_owned; begin += block_size)
  {
    unsigned int const end = std::min(begin + block_size, n_owned);
    do_compute_inner_products_range<false>(
      begin, end, n_vectors, unused_factors, matvec_ptrs, rhs_ptr, local_sums);
    DEAL_II_OPENMP_SIMD_PRAGMA
    for(unsigned int i = begin; i < end; ++i)
      matvec_new[i] = rhs_ptr[i];
  }

  alpha.resize(n_vectors);
  return do_compute_least_squares_fit(rhs.get_mpi_communicator(), local_sums, alpha);
}

// Square of the l2 norm of the entries [begin, end) of a vector, as a sum of
// SIMD lanes
template<typename VectorType>
dealii::VectorizedArray<typename VectorType::value_type>
vector_norm_sqr_on_range(VectorType const & vec, unsigned int const begin, unsigned int const end)
{
  using Number                              = typename VectorType::value_type;
  constexpr unsigned int          n_lanes   = dealii::VectorizedArray<Number>::size();
  Number const *                  ptr       = vec.begin() + begin;
  unsigned int const              n_batches = (end - begin) / (2 * n_lanes);
  dealii::VectorizedArray<Number> sum_0 = 0, sum_1 = 0;
  for(unsigned int i = 0; i < n_batches; ++i)
  {
    dealii::VectorizedArray<Number> tmp;
    tmp.load(ptr + n_lanes * 2 * i);
    sum_0 += tmp * tmp;
    tmp.load(ptr + n_lanes * (2 * i + 1));
    sum_1 += tmp * tmp;
  }
  unsigned int remainder = end - begin - 2 * n_lanes * n_batches;
  if(remainder > 0)
  {
    ptr += 2 * n_lanes * n_batches;
    if(remainder >= n_lanes)
    {
      dealii::VectorizedArray<Number> tmp;
      tmp.load(ptr);
      sum_0 += tmp * tmp;
      ptr += n_lanes;
      remainder -= n_lanes;
    }
    for(unsigned int i = 0; i < remainder; ++i)
      sum_1[i] += ptr[i] * ptr[i];
  }
  return sum_0 + sum_1;
}

// Square of the l2 norm of the entries [begin, end) of a vector, as a sum of
// SIMD lanes, and simultaneous copy into another vector that amortizes the
// memory access.
template<typename VectorType, typename VectorType2>
dealii::VectorizedArray<typename VectorType::value_type>
vector_norm_sqr_and_copy_on_range(VectorType const & vec,
                                  VectorType2 &      other_vec,
                                  unsigned int const begin,
                                  unsigned int const end)
{
  using Number                              = typename VectorType::value_type;
  using Number2                             = typename VectorType2::value_type;
  constexpr unsigned int          n_lanes   = dealii::VectorizedArray<Number>::size();
  Number const *                  ptr       = vec.begin() + begin;
  Number2 *                       out_ptr   = other_vec.begin() + begin;
  unsigned int const              n_batches = (end - begin) / (2 * n_lanes);
  dealii::VectorizedArray<Number> sum_0 = 0, sum_1 = 0;
  for(unsigned int i = 0; i < n_batches; ++i)
  {
    dealii::VectorizedArray<Number> tmp;
    tmp.load(ptr + n_lanes * 2 * i);
    tmp.store(out_ptr + n_lanes * 2 * i);
    sum_0 += tmp * tmp;
    tmp.load(ptr + n_lanes * (2 * i + 1));
    tmp.store(out_ptr + n_lanes * (2 * i + 1));
    sum_1 += tmp * tmp;
  }
  unsigned int remainder = end - begin - 2 * n_lanes * n_batches;
  if(remainder > 0)
  {
    ptr += 2 * n_lanes * n_batches;
    out_ptr += 2 * n_lanes * n_batches;
    if(remainder >= n_lanes)
    {
      dealii::VectorizedArray<Number> tmp;
      tmp.load(ptr);
      tmp.store(out_ptr);
      sum_0 += tmp * tmp;
      ptr += n_lanes;
      out_ptr += n_lanes;
      remainder -= n_lanes;
    }
    for(unsigned int i = 0; i < remainder; ++i)
    {
      sum_1[i] += ptr[i] * ptr[i];
      out_ptr[i] = ptr[i];
    }
  }
  return sum_0 + sum_1;
}
} // namespace



template<int dim, typename Number>
TimeIntBDFConsistentSplittingExtruded<dim, Number>::TimeIntBDFConsistentSplittingExtruded(
  std::shared_ptr<Operator>                       operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                mpi_comm_in,
  bool const                                      is_test_in)
  : Base(operator_in, helpers_ale_in, postprocessor_in, param_in, mpi_comm_in, is_test_in),
    pde_operator(operator_in),
    velocity(this->order + 1),
    velocity_red(4),
    velocity_matvec(velocity_red.size() * 2),
    pressure(5),
    pressure_matvec(pressure.size()),
    convective_divergence_rhs(this->param.order_extrapolation_pressure_nbc),
    divergences(this->order),
    pressure_nbc_rhs(this->param.order_extrapolation_pressure_nbc),
    rhs_rt(this->param.convective_problem() and not this->param.ale_formulation ?
             this->vec_convective_term.back() :
             rhs_rt_storage),
    factors_time_step_mass{},
    momentum_sliding_max_eigenvalue(0),
    momentum_min_eigenvalue_factor(0),
    momentum_chebyshev_offset_mean{{0.35, 0.35}},
    momentum_chebyshev_offset_variance{{0.04, 0.04}},
    factor_cfl(-1.0),
    extra_pressure_nbc(this->param.order_extrapolation_pressure_nbc,
                       this->param.start_with_low_order),
    extra_pressure_rhs(this->param.order_extrapolation_pressure_rhs,
                       this->param.start_with_low_order),
    momentum_solver_in_extrapolation_mode(false),
    previous_time_steps(velocity_red.size()),
    extra_initial_guess(velocity_red.size(),
                        /* start_with_low_order */ true)
{
  op_rt = std::make_shared<RTOperator::RaviartThomasOperator<dim, Number>>();

  const SolverSettingsExtruded & settings = this->param.solver_settings_extruded;
  ig_diagnostic_interval                  = settings.initial_guess_diagnostic_interval;
  extrap_diag_interval                    = settings.extrapolation_diagnostic_interval;
  extrap_diag_window                      = std::max(1u, settings.extrapolation_diagnostic_window);
  extrap_diag_dump_interval               = settings.extrapolation_diagnostic_dump_interval;
  mg_cycle_diag_interval                  = settings.mg_cycle_diagnostic_interval;
  fused_momentum_rhs                      = settings.fused_momentum_rhs;
  momentum_rhs_norm_interval              = std::max(1u, settings.momentum_rhs_norm_interval);
  check_fused_momentum_rhs                = settings.check_fused_momentum_rhs;

  pressure_first_vcycle_bins = {0.25, 0.5, 0.75, 1., 1.25, 1.5, 2., 3., 5., 10.};
  pressure_first_vcycle_histogram.resize(pressure_first_vcycle_bins.size() + 1);

  pde_operator->momentum_operator = op_rt;
  pde_operator->velocity_vector   = &velocity[0];
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::update_time_integrator_constants()
{
  // call function of base class to update the standard time integrator constants
  Base::update_time_integrator_constants();

  // update time integrator constants for extrapolation scheme of pressure Neumann bc
  const std::vector<double> & time_steps = this->get_time_step_vector();
  extra_pressure_nbc.update(this->get_time_step_number(), this->adaptive_time_stepping, time_steps);

  extra_pressure_rhs.update(this->get_time_step_number(), this->adaptive_time_stepping, time_steps);

  // Record one more time step for the extrapolation formula for the initial
  // guess. Note that this shift assumes that this function is called exactly
  // once per time step. ALE serves as a proxy for multiphysics coupling FSI,
  // where this function is called multiple times.
  AssertThrow(not this->param.ale_formulation,
              dealii::ExcMessage("The time step history for the initial guess assumes one "
                                 "call per time step, which is not guaranteed."));
  for(unsigned int i = previous_time_steps.size() - 1; i >= time_steps.size(); --i)
    previous_time_steps[i] = previous_time_steps[i - 1];
  for(unsigned int i = 0; i < time_steps.size(); ++i)
    previous_time_steps[i] = time_steps[i];

  extra_initial_guess.update(this->param.start_with_low_order ?
                               this->get_time_step_number() :
                               this->get_time_step_number() + this->order - 1,
                             this->adaptive_time_stepping,
                             previous_time_steps);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::setup_derived()
{
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::prepare_velocity_for_postprocessing() const
{
  // postprocessing() runs after prepare_vectors_for_next_timestep(), so the
  // current solution is in velocity[0]. The constrained entries at the end of
  // velocity_np are not touched, they get updated by distributing the
  // constraints when the postprocessor requests it.
  op_rt->copy_this_to_mf_vector(velocity[0], velocity_np);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::write_vector_norms() const
{
  // write vector norms describing the state of the solver
  this->pcout << std::scientific << std::setprecision(8) << std::setw(20) << "\n";

  this->pcout << "VECTORS:\n";

  this->pcout << "velocity_np.l2_norm() = " << velocity_np.l2_norm() << "\n";
  for(unsigned int i = 0; i < velocity.size(); ++i)
  {
    this->pcout << "velocity[" << i << "].l2_norm() = " << velocity[i].l2_norm() << "\n";
  }
  for(unsigned int i = 0; i < velocity_red.size(); ++i)
  {
    this->pcout << "velocity_red[" << i << "].l2_norm() = " << velocity_red[i].l2_norm() << "\n";
  }
  for(unsigned int i = 0; i < velocity_matvec.size(); ++i)
  {
    this->pcout << "velocity_matvec[" << i << "].l2_norm() = " << velocity_matvec[i].l2_norm()
                << "\n";
  }

  for(unsigned int i = 0; i < pressure.size(); ++i)
  {
    this->pcout << "pressure[" << i << "].l2_norm() = " << pressure[i].l2_norm() << "\n";
  }
  for(unsigned int i = 0; i < pressure_matvec.size(); ++i)
  {
    this->pcout << "pressure_matvec[" << i << "].l2_norm() = " << pressure_matvec[i].l2_norm()
                << "\n";
  }
  for(unsigned int i = 0; i < convective_divergence_rhs.size(); ++i)
  {
    this->pcout << "convective_divergence_rhs[" << i
                << "].l2_norm() = " << convective_divergence_rhs[i].l2_norm() << "\n";
  }
  for(unsigned int i = 0; i < divergences.size(); ++i)
  {
    this->pcout << "divergences[" << i << "].l2_norm() = " << divergences[i].l2_norm() << "\n";
  }
  for(unsigned int i = 0; i < pressure_nbc_rhs.size(); ++i)
  {
    this->pcout << "pressure_nbc_rhs[" << i << "].l2_norm() = " << pressure_nbc_rhs[i].l2_norm()
                << "\n";
  }

  this->pcout << "\n";
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::allocate_vectors()
{
  dealii::Timer timer;
  Base::allocate_vectors();

  // The restart of this class serializes the velocity only and recomputes the
  // convective terms, see read_restart_vectors(), so the base class vectors
  // for the convective terms in restart files are not needed
  for(VectorType & vector : this->vec_convective_term_for_restart)
    vector.reinit(0);

  // velocity
  pde_operator->initialize_vector_velocity(velocity_np);

  // do test for matrix-free operator of optimized kind
  const std::vector<unsigned int> cell_vectorization_category =
    Helper::compute_vectorization_category(pde_operator->get_dof_handler_u().get_triangulation());

  // Communicator of the processes in the same shared-memory domain, used by
  // the RT operators to exchange face data via shared memory used during
  // setup, unless disabled by SolverSettingsExtruded::rt_shared_memory
  MPI_Comm comm_sm = MPI_COMM_SELF;
  if(this->param.solver_settings_extruded.rt_shared_memory)
  {
    const MPI_Comm comm = pde_operator->get_dof_handler_u().get_mpi_communicator();
    const int      ierr = MPI_Comm_split_type(comm,
                                         MPI_COMM_TYPE_SHARED,
                                         dealii::Utilities::MPI::this_mpi_process(comm),
                                         MPI_INFO_NULL,
                                         &comm_sm);
    AssertThrowMPI(ierr);
  }

  op_rt->reinit(*pde_operator->get_mapping(),
                pde_operator->get_dof_handler_u(),
                pde_operator->get_constraint_u(),
                cell_vectorization_category,
                dealii::QGauss<1>(pde_operator->get_dof_handler_u().get_fe().degree + 1),
                this->is_test,
                comm_sm);

  op_rt->set_penalty_parameters(pde_operator->get_viscous_kernel_data().IP_factor);
  op_rt->initialize_dof_vector(solution_rt);
  op_rt->initialize_dof_vector(rhs_rt);

  op_rt_float = std::make_shared<RTOperator::RaviartThomasOperator<dim, float>>();
  op_rt_float->reinit(*pde_operator->get_mapping(),
                      pde_operator->get_dof_handler_u(),
                      pde_operator->get_constraint_u(),
                      cell_vectorization_category,
                      dealii::QGauss<1>(pde_operator->get_dof_handler_u().get_fe().degree + 1),
                      this->is_test,
                      comm_sm);
  if(not this->is_test)
  {
    Helper::print_parallel_layout(pde_operator->get_dof_handler_u().get_mpi_communicator(),
                                  comm_sm != MPI_COMM_SELF ?
                                    "RT face data via shared memory within nodes" :
                                    "RT face data via MPI messages only");
    op_rt_float->print_exchange_statistics();
  }
  if(comm_sm != MPI_COMM_SELF)
  {
    const int ierr = MPI_Comm_free(&comm_sm);
    AssertThrowMPI(ierr);
  }

  op_rt_float->set_penalty_parameters(pde_operator->get_viscous_kernel_data().IP_factor);
  op_rt_float->set_parameters(1.0, 0.0);
  {
    // The diagonals are only kept in BF16 format, which halves the data read
    // in each time step to form the inverse diagonal of the momentum matrix,
    // see momentum_step(). Compared with the float values, the stored
    // inverse diagonal then differs by one BF16 unit in some entries, which
    // does not affect the convergence of the solvers measurably.
    VectorTypeFloat diagonal;
    op_rt_float->compute_diagonal(diagonal);
    for(unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
      AssertThrow(diagonal.local_element(i) > 1e-30, dealii::ExcInternalError());
    round_to_bf16(diagonal, diagonal_mass_bf16);
    op_rt_float->set_parameters(0.0, 1.0);
    op_rt_float->compute_diagonal(diagonal);
    round_to_bf16(diagonal, diagonal_laplace_bf16);
  }

  // Solver for the mass matrix of the velocity used by the projections at restart, as the
  // operator does not set up its dealii::MatrixFree operators, see
  // SpatialOperatorBase::set_velocity_mass_solver(). The vectors are in the layout of
  // initialize_vector_velocity(), so copy to the vectors of the Raviart-Thomas operator and back.
  pde_operator->set_velocity_mass_solver([this](VectorType & dst, VectorType const & rhs) {
    VectorType rhs_this, solution_this;
    op_rt->initialize_dof_vector(rhs_this);
    op_rt->initialize_dof_vector(solution_this);
    op_rt->copy_mf_to_this_vector(rhs, rhs_this);

    dealii::DiagonalMatrix<VectorType> preconditioner;
    preconditioner.get_vector().reinit(rhs_this, true);
    for(unsigned int i = 0; i < diagonal_mass_bf16.size(); ++i)
      preconditioner.get_vector().local_element(i) =
        1. / load_bf16_into_float<float>(diagonal_mass_bf16.data() + i);

    SolverData const &           solver_data = this->param.restart_data.solver_data;
    dealii::ReductionControl     control(solver_data.max_iter,
                                     solver_data.abs_tol,
                                     solver_data.rel_tol);
    dealii::SolverCG<VectorType> solver_cg(control);
    op_rt->set_parameters(1.0, 0.0);
    solver_cg.solve(*op_rt, solution_this, rhs_this, preconditioner);
    this->pcout << "CG iterations of mass solve with Raviart-Thomas operator: "
                << control.last_step() << std::endl;

    dst = 0.;
    op_rt->copy_this_to_mf_vector(solution_this, dst);
  });

  for(VectorType & vector : velocity)
    op_rt->initialize_dof_vector(vector);

  for(VectorType & vec : this->vec_convective_term)
    op_rt->initialize_dof_vector(vec);

  // vector not used
  this->convective_term_np.reinit(0);

  for(VectorType & vector : pressure_nbc_rhs)
    op_rt->initialize_vector_pressure_neumann_boundary(vector);

  for(auto & vector : velocity_red)
    op_rt_float->initialize_dof_vector(vector);
  for(auto & vector : velocity_matvec)
    op_rt_float->initialize_dof_vector(vector);

  // Estimate eigenvalue range of mass matrix with accurate solver and random
  // vector, which is used to derive an analytical lower bound on the
  // eigenvalue of the momentum matrix for the Chebyshev solver.
  if(this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev)
  {
    // the preconditioner is only needed here, so release it at the end of
    // this scope
    dealii::DiagonalMatrix<VectorType> preconditioner_mass;
    preconditioner_mass.get_vector().reinit(rhs_rt, true);
    const unsigned int local_size = diagonal_mass_bf16.size();
    DEAL_II_OPENMP_SIMD_PRAGMA
    for(unsigned int i = 0; i < local_size; ++i)
      preconditioner_mass.get_vector().local_element(i) =
        1. / load_bf16_into_float<float>(diagonal_mass_bf16.data() + i);

    op_rt->set_parameters(1.0, 0.0);
    for(double & a : rhs_rt)
      a = static_cast<double>(rand()) / RAND_MAX;
    dealii::SolverControl        control(1000, 1e-12 * rhs_rt.l2_norm());
    dealii::SolverCG<VectorType> solver_cg(control);
    double                       min_eig = 1, max_eig = 1;
    solver_cg.connect_eigenvalues_slot([&min_eig, &max_eig](const std::vector<double> & eigval) {
      if(!eigval.empty())
      {
        min_eig = eigval.front();
        max_eig = eigval.back();
      }
    });
    solver_cg.solve(*op_rt, solution_rt, rhs_rt, preconditioner_mass);
    momentum_eigenvalue_range_mass = std::make_pair(min_eig, max_eig);

    // rhs_rt might refer to a convective term vector, so clear it
    rhs_rt      = 0.;
    solution_rt = 0.;
  }

  laplace_op = std::make_shared<LaplaceOperator::LaplaceOperatorDG<dim, Number>>();
  laplace_op->reinit(*pde_operator->get_mapping(),
                     pde_operator->get_dof_handler_p(),
                     pde_operator->get_constraint_p(),
                     cell_vectorization_category,
                     dealii::QGauss<1>(pde_operator->get_dof_handler_p().get_fe().degree + 1),
                     this->is_test);
  laplace_op->set_penalty_parameters(this->param.IP_factor_pressure);

  op_rt->verify_other_cell_level_index(laplace_op->get_cell_level_index());
  op_rt->initialize_coupling_pressure(pde_operator->get_dof_handler_p().get_fe(),
                                      laplace_op->get_dof_indices());

  // Depending on whether we have additional grids provided, enter the path
  // with multigrid semi-coarsening or the standard path with a classical
  // polynomial/geometric coarsening.
  if(pde_operator->get_grid().coarse_triangulations.empty())
    poisson_preconditioner = std::make_shared<LaplaceOperator::PoissonPreconditionerMG<dim, float>>(
      *pde_operator->get_mapping(),
      pde_operator->get_dof_handler_p(),
      cell_vectorization_category,
      pde_operator->get_grid().mapping_function,
      this->param.IP_factor_pressure,
      this->is_test,
      this->param.multigrid_data_pressure_poisson.smoother_data.preconditioner ==
        PreconditionerSmoother::BlockJacobi,
      this->param.solver_settings_extruded);
  else
    poisson_preconditioner = std::make_shared<LaplaceOperator::PoissonPreconditionerMG<dim, float>>(
      *pde_operator->get_mapping(),
      pde_operator->get_dof_handler_p(),
      cell_vectorization_category,
      pde_operator->get_grid().coarse_triangulations,
      pde_operator->get_grid().coarse_mappings,
      pde_operator->get_grid().mapping_function,
      this->param.IP_factor_pressure,
      this->is_test,
      this->param.multigrid_data_pressure_poisson.smoother_data.preconditioner ==
        PreconditionerSmoother::BlockJacobi,
      this->param.solver_settings_extruded);

  // pressure vectors
  laplace_op->initialize_dof_vector(pressure_rhs);
  for(VectorType & vector : divergences)
    laplace_op->initialize_dof_vector(vector);
  for(VectorType & vector : convective_divergence_rhs)
    laplace_op->initialize_dof_vector(vector);
  for(unsigned int i = 0; i < pressure.size(); ++i)
    laplace_op->initialize_dof_vector(pressure[i]);
  for(unsigned int i = 0; i < pressure_matvec.size(); ++i)
    poisson_preconditioner->get_dg_matrix().initialize_dof_vector(pressure_matvec[i]);

  if(not this->is_test)
    this->pcout << "Setup time RT operator data structures: " << timer.wall_time() << " s"
                << std::endl;
}

template<int dim, typename Number>
unsigned int
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_size_velocity() const
{
  return this->order;
}

template<int dim, typename Number>
unsigned int
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_size_pressure() const
{
  return pressure.size();
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::initialize_current_solution()
{
  if(this->param.ale_formulation)
    this->helpers_ale->move_grid(this->get_time());

  pde_operator->prescribe_initial_conditions(velocity_np, pressure[0], this->get_time());
  op_rt->copy_mf_to_this_vector(velocity_np, velocity[0]);
  velocity_red[0].copy_locally_owned_data_from(velocity[0]);

  factor_cfl = op_rt->evaluate_convective_and_divergence_term(velocity[0],
                                                              this->vec_convective_term[0],
                                                              convective_divergence_rhs[0],
                                                              divergences[0]);
  op_rt->evaluate_pressure_neumann_from_velocity(
    velocity[0],
    false,
    this->pde_operator->get_viscous_kernel_data().viscosity,
    pressure_nbc_rhs[0]);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::initialize_former_multistep_dof_vectors()
{
  // note that the loop begins with i=1, since i=0 is handled by the standard
  // initial condition.
  for(unsigned int i = 1; i < this->order; ++i)
  {
    if(this->param.ale_formulation)
      this->helpers_ale->move_grid(this->get_previous_time(i));

    VectorType tmp_velocity, tmp_pressure;
    tmp_velocity.reinit(velocity_np);
    tmp_pressure.reinit(pressure[0]);
    pde_operator->prescribe_initial_conditions(tmp_velocity,
                                               tmp_pressure,
                                               this->get_previous_time(i));

    // Copy vectors of `VectorType` to RT vector type.
    op_rt->copy_mf_to_this_vector(tmp_velocity, velocity[i]);

    // `pressure` has a fixed size unrelated to the extrapolation/integration
    // order. Fill the entries that correspond to `velocity`.
    pressure[i].copy_locally_owned_data_from(tmp_pressure);

    // Construct pressure Neumann data vector, which has a number of entries depending on
    // extrapolation order of the pressure for the Neumann BC, `order_extrapolation_pressure_nbc`.
    if(i < pressure_nbc_rhs.size())
      op_rt->evaluate_pressure_neumann_from_velocity(
        velocity[i],
        false,
        this->pde_operator->get_viscous_kernel_data().viscosity,
        pressure_nbc_rhs[i]);
  }
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_velocity() const
{
  return velocity_np;
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_velocity_np() const
{
  return velocity_np;
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_pressure() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_pressure(const unsigned int i) const
{
  AssertThrow(i == 0, dealii::ExcNotImplemented());
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_pressure_np() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplittingExtruded<dim, Number>::VectorType const &
TimeIntBDFConsistentSplittingExtruded<dim, Number>::get_velocity(unsigned int i) const
{
  AssertThrow(i == 0, dealii::ExcNotImplemented());
  return velocity_np;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::set_velocity(VectorType const & velocity_in,
                                                                 unsigned int const i)
{
  // We need to copy since the vector sizes are different.
  op_rt->copy_mf_to_this_vector(velocity_in, velocity[i]);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::set_pressure(VectorType const & pressure_in,
                                                                 unsigned int const i)
{
  // Convert entries in `VectorType` to entry type of `VectorTypeFloat` if necessary.
  pressure[i].copy_locally_owned_data_from(pressure_in);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::do_timestep_solve()
{
  // perform the sub-steps of the consistent-splitting method
  pressure_step();

  momentum_step();

  // evaluate convective term once the final solution at time
  // t_{n+1} is known
  evaluate_convective_term();
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::evaluate_convective_term()
{
  dealii::Timer timer;

  if(this->param.convective_problem())
  {
    if(this->param.ale_formulation == false) // Eulerian case
    {
      factor_cfl = op_rt->evaluate_convective_and_divergence_term(solution_rt,
                                                                  this->vec_convective_term.back(),
                                                                  convective_divergence_rhs.back(),
                                                                  divergences.back());

      op_rt->evaluate_pressure_neumann_from_velocity(
        solution_rt,
        false,
        this->pde_operator->get_viscous_kernel_data().viscosity,
        pressure_nbc_rhs.back());
    }
  }
  else
  {
    // the velocity integral of the evaluation during initialization does
    // not belong to the new solution, even if its vector data is cycled back
    op_rt->invalidate_velocity_integral();
  }

  this->timer_tree->insert({"Timeloop", "Evaluate convection"}, timer.wall_time());
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::pressure_step()
{
  dealii::Timer timer;

  // The new solution is computed in the slot of the oldest solution of the
  // history, pressure.back(), which the initial guess overwrites entry by
  // entry after reading it; prepare_vectors_for_next_timestep() moves it to
  // the front. The previous solution p^n is in pressure[0].
  VectorType & pressure_np = pressure.back();

  // Compute right-hand-side vector
  rhs_pressure(pressure_rhs);

  const double t_rhs = timer.wall_time();
  stat_pressure_time_rhs.add_sample(t_rhs);

  // Projection to combine solutions from previous time steps to get a good
  // initial estimate for the linear solver, following the algorithm by
  // Loehner, 'Projective prediction of pressure increments', 2004,
  // https://doi.org/10.1002/cnm.743
  dealii::Timer             timer2;
  std::pair<double, double> extrapolate_accuracy(0., 0.);
  if(this->use_extrapolation)
  {
    // In first time step, need to get the right-hand side from the mat-vec,
    // as it is not in restart data, later just retrieve it from the old
    // right-hand side vectors.
    if(this->get_time_step_number() == 1)
    {
      VectorTypeFloat pressure_float;
      poisson_preconditioner->get_dg_matrix().initialize_dof_vector(pressure_float);
      pressure_float.copy_locally_owned_data_from(pressure[0]);
      poisson_preconditioner->get_dg_matrix().vmult(pressure_matvec[0], pressure_float);
    }
    // the right-hand side is stored in pressure_matvec.back() within the
    // fit; the linear combination is computed within the residual below
    extrapolate_accuracy = fit_pressure_history(pressure_matvec, pressure_rhs, pressure_alpha);
  }
  else
  {
    // initial guess p^n, copied into pressure.back() by the combination
    // below
    pressure_alpha.assign(1, 1.);
  }
  const double t_extrapol = timer2.wall_time();
  stat_pressure_time_projection.add_sample(t_extrapol);
  timer2.restart();

  // Solve linear system of equations: Try if we can converge in single
  // precision first, allowing at most 4 iterations (typical value for
  // expected error reduction). If we fail, use SolverCG in double precision
  // as the more robust choice.
  std::pair<unsigned int, double> n_iter{0, 1.};
  const double                    target_residual =
    extrapolate_accuracy.first * this->param.solver_data_pressure_poisson.rel_tol;
  {
    const auto & dg_matrix = poisson_preconditioner->get_dg_matrix();
    if(pressure_residual_cg.size() != pressure_rhs.size())
    {
      dg_matrix.initialize_dof_vector(pressure_residual_cg);
      dg_matrix.initialize_dof_vector(pressure_update_cg);
    }

    // Residual of the initial guess in double precision, converted to single
    // precision as the right-hand side of CG. The initial guess of the
    // projection is computed right before the cell loop reads the entries,
    // to benefit from data locality, as for the momentum step. The result
    // aliases the last vector of the combination, pressure.back(), which is
    // safe as every entry is read before it is written.
    laplace_op->vmult_scratch(
      pressure_np,
      [&](const unsigned int begin, const unsigned int end) {
        extrapolate_vectors_range<false>(begin, end, pressure_alpha, pressure, pressure_np);
      },
      [&](const unsigned int begin, const unsigned int end, const Number * matvec) {
        DEAL_II_OPENMP_SIMD_PRAGMA
        for(unsigned int i = begin; i < end; ++i)
        {
          pressure_residual_cg.local_element(i) = pressure_rhs.local_element(i) - matvec[i - begin];
          pressure_update_cg.local_element(i)   = 0.f;
        }
      });

    // CG in single precision with the multigrid V-cycle as preconditioner,
    // recording the (unpreconditioned) residual norm of every CG step, with
    // entry 0 the initial residual
    dealii::IterationNumberControl    control(4 /* n_max_iterations */, target_residual);
    dealii::SolverCG<VectorTypeFloat> solver_cg(control);
    pressure_residual_history.clear();
    solver_cg.connect([&](const unsigned int, const double check_value, const VectorTypeFloat &) {
      pressure_residual_history.push_back(check_value);
      return dealii::SolverControl::success;
    });
    solver_cg.solve(dg_matrix, pressure_update_cg, pressure_residual_cg, *poisson_preconditioner);
    DEAL_II_OPENMP_SIMD_PRAGMA
    for(unsigned int i = 0; i < pressure_update_cg.locally_owned_size(); ++i)
      pressure_np.local_element(i) += pressure_update_cg.local_element(i);
    n_iter = {control.last_step(), control.last_value()};
  }

  // How close does a single V-cycle get to the tolerance? Entry 0 of the
  // history is the initial residual, entry 1 the residual after the first
  // CG step with one V-cycle.
  if(pressure_residual_history.size() > 1 && target_residual > 0.)
  {
    const double ratio = pressure_residual_history[1] / target_residual;
    stat_pressure_first_vcycle_vs_target.add_sample(ratio);
    if(pressure_residual_history[1] > 0.)
      stat_pressure_first_vcycle_reduction.add_sample(pressure_residual_history[0] /
                                                      pressure_residual_history[1]);
    const unsigned int bin = std::upper_bound(pressure_first_vcycle_bins.begin(),
                                              pressure_first_vcycle_bins.end(),
                                              ratio) -
                             pressure_first_vcycle_bins.begin();
    ++pressure_first_vcycle_histogram[bin];
  }
  // The history of the projection stores the right-hand sides of the
  // previous steps in place of the products of the matrix with their
  // solutions, which differ by the final residuals of those solves. The fit
  // residual therefore misses the solver errors of the previous steps,
  // whereas the first entry of the CG history is the actual residual of the
  // initial guess. A ratio well above one means that the solver errors
  // dominate the initial residual.
  if(!pressure_residual_history.empty() && extrapolate_accuracy.second > 0.)
    stat_pressure_initial_vs_fit.add_sample(pressure_residual_history[0] /
                                            extrapolate_accuracy.second);
  if(mg_cycle_diag_interval > 0 && this->get_time_step_number() % mg_cycle_diag_interval == 0)
    mg_cycle_diagnostic(target_residual);
  if(n_iter.second > extrapolate_accuracy.first * this->param.solver_data_pressure_poisson.rel_tol)
  {
    dealii::SolverControl        control(this->param.solver_data_pressure_poisson.max_iter,
                                  extrapolate_accuracy.first *
                                    this->param.solver_data_pressure_poisson.rel_tol);
    dealii::SolverCG<VectorType> solver(control);
    solver.solve(*laplace_op, pressure_np, pressure_rhs, *poisson_preconditioner);
    n_iter.first += control.last_step();
    n_iter.second = control.last_value();
  }

  const double t_sol = timer2.wall_time();

  stat_pressure_iterations.add_sample(n_iter.first);
  stat_pressure_rhs_norm.add_sample(extrapolate_accuracy.first);
  stat_pressure_residual_start.add_sample(extrapolate_accuracy.second);
  stat_pressure_residual_stop.add_sample(n_iter.second);
  stat_pressure_time_solve.add_sample(t_sol);

  // special case: pressure level is undefined
  // Adjust the pressure level in order to allow a calculation of the pressure error.
  // This is necessary because otherwise the pressure solution moves away from the exact solution.
  pde_operator->adjust_pressure_level_if_undefined(pressure_np, this->get_next_time());

  // write output
  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl
                << std::setprecision(4) << "Pressure step prepare: " << t_rhs << "/" << t_extrapol
                << " s, solve " << t_sol << std::endl
                << "Solve pressure step (projection reduced residual from "
                << extrapolate_accuracy.first << " to " << extrapolate_accuracy.second
                << " solve to " << n_iter.second;
    if(pressure_residual_history.size() > 1 && target_residual > 0.)
      this->pcout << ", 1st V-cycle to " << pressure_residual_history[1] << " = "
                  << pressure_residual_history[1] / target_residual << " x target";
    this->pcout << "):";
    print_solver_info_linear(this->pcout, n_iter.first, timer.wall_time());
  }

  this->timer_tree->insert({"Timeloop", "Pressure step"}, timer.wall_time());
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::rhs_pressure(VectorType & rhs)
{
  /*
   *  I. convective extrapolation
   */
  std::vector<Number> factors(extra_pressure_rhs.get_order());
  for(unsigned int i = 0; i < extra_pressure_rhs.get_order(); ++i)
    factors[i] = extra_pressure_rhs.get_beta(i);

  /*
   *  II. calculate Leray projection
   */
  std::vector<Number> factors_leray;
  if(this->param.apply_leray_projection)
  {
    factors_leray.resize(divergences.size());
    for(unsigned int i = 0; i < divergences.size(); ++i)
      factors_leray[i] = -this->bdf.get_alpha(i) / this->get_time_step_size();
  }

  /*
   *  III. forcing term
   */
  laplace_op->evaluate_add_divergence_body_force(
    this->get_next_time(),
    *pde_operator->get_field_functions()->right_hand_side,
    [&](const unsigned int begin, const unsigned int end) {
      extrapolate_vectors_range<false>(begin, end, factors, convective_divergence_rhs, rhs);
      if(factors_leray.empty() == false)
        extrapolate_vectors_range<true>(begin, end, factors_leray, divergences, rhs);
    },
    rhs);

  /*
   *  IV. handle consistent boundary condition
   */
  /*
   *  IV.1 compute curl-curl term by extrapolating the prepared values from
   *  previous times, contributing on Dirichlet boundary only
   */
  if(op_rt->n_cells_at_dirichlet_boundary() > 0)
  {
    factors.resize(extra_pressure_nbc.get_order());
    for(unsigned int i = 0; i < extra_pressure_nbc.get_order(); ++i)
      factors[i] = extra_pressure_nbc.get_beta(i);

    extrapolate_vectors(factors, pressure_nbc_rhs, pressure_nbc_rhs.back());
    op_rt->add_pressure_neumann_boundary_to_vector(pressure_nbc_rhs.back(), rhs);
  }

  // If Leray projection is not applied then the contributions from the old time derivative do not
  // cancel, so they have to be added
  if(not this->param.apply_leray_projection)
  {
    // TODO
    AssertThrow(false,
                dealii::ExcMessage("Leray projection cancels some terms, "
                                   "these are missing here."));
  }

  // IV.2. pressure Dirichlet boundary conditions
  if(not pde_operator->is_pressure_level_undefined())
  {
    // TODO
    AssertThrow(false, dealii::ExcMessage("Dirichlet BCs on the pressure are not implemented."));
  }

  // special case: pressure level is undefined
  // Set mean value of rhs to zero in order to obtain a consistent linear system of equations.
  // This is really necessary for the dual-splitting scheme in contrast to the pressure-correction
  // scheme and coupled solution approach due to the Dirichlet BC prescribed for the intermediate
  // velocity field and the pressure Neumann BC in case of the dual-splitting scheme.
  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(rhs);
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::momentum_step()
{
  dealii::Timer timer;

  // new pressure p^{n+1} of pressure_step()
  VectorType const & pressure_np = pressure.back();

  // in case we need to iteratively solve a linear or nonlinear system of equations
  if(this->param.viscous_problem() or this->param.non_explicit_convective_problem())
  {
    /*
     * I. right-hand side
     */

    // Calculate the right-hand side of the linear system of equations. This
    // uses the interface to overlap vector operations before and after the
    // loop for the two extrapolations that are necessary for this step, in
    // order to increase the data locality.
    std::vector<Number> factors_velocity_rhs(this->order);
    std::vector<Number> factors_convective_term(this->order);
    std::vector<Number> factors_initial_guess(extra_initial_guess.get_order());
    for(unsigned int i = 0; i < this->order; ++i)
    {
      factors_velocity_rhs[i]    = this->bdf.get_alpha(i) / this->get_time_step_size();
      factors_convective_term[i] = -this->extra.get_beta(i);
    }
    for(unsigned int i = 0; i < factors_initial_guess.size(); ++i)
      factors_initial_guess[i] = extra_initial_guess.get_beta(i);

    std::shared_ptr<dealii::Function<dim>> right_hand_side;
    if(this->param.right_hand_side == true)
    {
      right_hand_side = pde_operator->get_field_functions()->right_hand_side;
      right_hand_side->set_time(this->get_next_time());
    }

    // When in extrapolation mode, we can compute the initial guess for
    // 'solution_rt' using the vectors that are also used to compute the time
    // derivative terms in the right-hand side term, so amortize the memory
    // access for that second purpose. The vector 'velocity.back()' holds the
    // extrapolated time derivative terms used for the rhs computation and
    // must not be used elsewhere in this solver.
    // In extrapolation mode, the right-hand side and the residual of the
    // initial guess can be computed in a single cell loop, see
    // RaviartThomasOperator::vmult_add_with_momentum_rhs(). The norm of the
    // right-hand side, which sets the solver tolerance, is then not
    // available, so we use the value of the last step with the separate
    // computation, done every 'momentum_rhs_norm_interval' steps.
    const bool use_fused_rhs = fused_momentum_rhs && momentum_solver_in_extrapolation_mode &&
                               momentum_rhs_norm_last > 0. &&
                               this->get_time_step_number() % momentum_rhs_norm_interval != 0;
    dealii::VectorizedArray<Number> fused_norm_sqr_residual = 0;
    if(use_fused_rhs)
    {
      // the extrapolation of the initial guess reads the oldest velocity in
      // velocity.back() before it is overwritten, so keep a copy for the
      // check
      // check; likewise for the oldest convective term, which rhs_rt might
      // overwrite
      VectorType velocity_oldest, convective_oldest;
      if(check_fused_momentum_rhs)
      {
        velocity_oldest   = velocity.back();
        convective_oldest = this->vec_convective_term.back();
      }
      op_rt->set_parameters(-this->get_scaling_factor_time_derivative_term(),
                            -this->pde_operator->get_viscous_kernel_data().viscosity);
      op_rt->vmult_add_with_momentum_rhs(
        rhs_rt,
        solution_rt,
        pressure_np,
        velocity.back(),
        1.0,
        // The extrapolations and time derivative terms run before the
        // first read of solution_rt by the face integrals, whereas
        // the linear combination of the convective terms with the
        // respective extrapolation scheme only writes the 'rhs'
        // vector, which can be done with the tighter of the sets,
        // which is the 'write' set.
        [&](const unsigned int begin, const unsigned int end) {
          extrapolate_two_vectors_range(begin,
                                        end,
                                        factors_velocity_rhs,
                                        factors_initial_guess,
                                        velocity,
                                        velocity.back(),
                                        solution_rt);
        },
        [&](const unsigned int begin, const unsigned int end) {
          extrapolate_vectors_range<false>(
            begin, end, factors_convective_term, this->vec_convective_term, rhs_rt);
        },
        [&](const unsigned int begin, const unsigned int end) {
          fused_norm_sqr_residual +=
            vector_norm_sqr_and_copy_on_range(rhs_rt, velocity_matvec.back(), begin, end);
        },
        right_hand_side);

      if(check_fused_momentum_rhs)
      {
        // recompute with the separate loops (the extrapolations give
        // identical results with the restored oldest velocity) and compare
        VectorType fused_result(rhs_rt);
        velocity.back()                  = velocity_oldest;
        this->vec_convective_term.back() = convective_oldest;
        op_rt->evaluate_momentum_rhs(
          pressure_np,
          velocity.back(),
          1.0,
          rhs_rt,
          [&](const unsigned int begin, const unsigned int end) {
            extrapolate_two_vectors_range(begin,
                                          end,
                                          factors_velocity_rhs,
                                          factors_initial_guess,
                                          velocity,
                                          velocity.back(),
                                          solution_rt);
            extrapolate_vectors_range<false>(
              begin, end, factors_convective_term, this->vec_convective_term, rhs_rt);
          },
          [&](const unsigned int, const unsigned int) {},
          right_hand_side);
        const double rhs_norm = rhs_rt.l2_norm();
        op_rt->vmult(
          rhs_rt,
          solution_rt,
          [](const unsigned int, const unsigned int) {},
          [](const unsigned int, const unsigned int) {});
        const double residual_norm = rhs_rt.l2_norm();
        rhs_rt -= fused_result;
        const double difference = rhs_rt.l2_norm();
        rhs_rt                  = fused_result;
        this->pcout << "Fused momentum rhs and residual: |residual| = " << std::setprecision(6)
                    << residual_norm << ", |fused - separate| = " << difference
                    << " (relative to |rhs| " << difference / rhs_norm << "), |rhs| = " << rhs_norm
                    << ", lagged |rhs| = " << momentum_rhs_norm_last << std::endl;
      }
    }
    else if(momentum_solver_in_extrapolation_mode)
      op_rt->evaluate_momentum_rhs(
        pressure_np,
        velocity.back(),
        1.0,
        rhs_rt,
        [&](const unsigned int begin, const unsigned int end) {
          extrapolate_two_vectors_range(begin,
                                        end,
                                        factors_velocity_rhs,
                                        factors_initial_guess,
                                        velocity,
                                        velocity.back(),
                                        solution_rt);
          extrapolate_vectors_range<false>(
            begin, end, factors_convective_term, this->vec_convective_term, rhs_rt);
        },
        [&](const unsigned int, const unsigned int) {},
        right_hand_side);
    else
      op_rt->evaluate_momentum_rhs(
        pressure_np,
        velocity.back(),
        1.0,
        rhs_rt,
        [&](const unsigned int begin, const unsigned int end) {
          extrapolate_vectors_range<false>(
            begin, end, factors_velocity_rhs, velocity, velocity.back());
          extrapolate_vectors_range<false>(
            begin, end, factors_convective_term, this->vec_convective_term, rhs_rt);
        },
        [&](const unsigned int, const unsigned int) {},
        right_hand_side);

    const double t_rhs = timer.wall_time();
    if(not use_fused_rhs)
      stat_momentum_time_rhs.add_sample(t_rhs);

    dealii::Timer timer2;

    /*
     * II. initial guess by least-squares projection (if in that mode)
     */

    std::pair<double, double> extrapolate_accuracy(0., 0.);
    unsigned int              n_iterations = 0;

    const Number factor_mass = this->get_scaling_factor_time_derivative_term();
    const Number factor_lapl = this->pde_operator->get_viscous_kernel_data().viscosity;

    // Compute least squares fit, again using Loehner's approach - use the
    // version that runs the inner product computations embedded into the
    // matrix-vector product for the mass matrix vmult() of the current vector
    // to overlap memory access with computations on vmult(). We need the
    // second vector because the size of the mass matrix term changes from
    // time step to time step, but we do not want to form 'n_vectors' many
    // matrix-vector product with the momentum operator, so just replace the
    // difference in the product, which is done inside the evaluation of
    // do_compute_inner_products_range with the 'factors_time_step_mass'
    // argument.
    bool                may_leave_projection_mode = false;
    std::vector<double> projection_vector;
    double              t_proj = 0;
    if(not momentum_solver_in_extrapolation_mode)
    {
      const unsigned int n_vectors = velocity_red.size();
      AssertDimension(velocity_matvec.size(), 2 * n_vectors);
      AssertThrow(n_vectors <= 5, dealii::ExcNotImplemented());
      std::array<const float *, 10> vec_ptrs = {};
      for(unsigned int j = 0; j < 2 * n_vectors; ++j)
        vec_ptrs[j] = velocity_matvec[j].begin();
      dealii::ndarray<dealii::VectorizedArray<double>, 5, 6> local_sums = {};
      factors_time_step_mass[0]                                         = factor_mass;

      // Need to get mass operator to slot '1', the operator from the previous
      // time step (obtained from right-hand side) is in 'velocity_matvec[0]'
      // and all other even indices.
      op_rt_float->set_parameters(1.0, 0);
      op_rt_float->vmult(
        velocity_matvec[1],
        velocity_red[0],
        [&](const unsigned int begin, const unsigned int end) {
          std::fill(velocity_matvec[1].begin() + begin, velocity_matvec[1].begin() + end, 0.f);
        },
        [&](const unsigned int begin, const unsigned int end) {
          do_compute_inner_products_range<true>(
            begin, end, n_vectors, factors_time_step_mass, vec_ptrs, rhs_rt.begin(), local_sums);
        });

      double residual_with_extrapolation = std::numeric_limits<double>::infinity();
      projection_vector.resize(n_vectors);
      extrapolate_accuracy = do_compute_least_squares_fit(solution_rt.get_mpi_communicator(),
                                                          local_sums,
                                                          projection_vector,
                                                          factors_initial_guess,
                                                          &residual_with_extrapolation);

      // Further down, we only allow to leave the least-squares option if the
      // residual is sufficiently small.
      if(residual_with_extrapolation < 1.5 * extrapolate_accuracy.second)
        may_leave_projection_mode = true;

      t_proj = timer2.wall_time();
      stat_momentum_time_projection.add_sample(t_proj);
      timer2.restart();
    }

    /*
     * III. compute high-precision residual, usually in FP64/double
     */

    // This loop computes the residual vector in double precision as a
    // right-hand side for the actual CG solution and copies the vector to
    // single precision for the subsequent solution with CG. Note: we compute
    // the solution guess from the least-squares projection first at this
    // stage, to benefit from data locality in accessing the solution_rt
    // vector, whereas in case of extrapolation we have already computed
    // "solution_rt" in the right-hand side loop. Also note that we also copy
    // the right-hand side into the last slot of velocity_matvec for usage in
    // the solver and (if in least-squares mode) in the next time step. This
    // vector in velocity_matvec will not be needed again, as it held values
    // from the last previous time step and will be rotated to the front as
    // the 'new time step' rhs/solution vectors.
    op_rt->set_parameters(-factor_mass, -factor_lapl);
    if(use_fused_rhs)
    {
      const double norm_sqr_residual =
        dealii::Utilities::MPI::sum(fused_norm_sqr_residual.sum(),
                                    solution_rt.get_mpi_communicator());
      extrapolate_accuracy = std::make_pair(momentum_rhs_norm_last, std::sqrt(norm_sqr_residual));
    }
    else if(momentum_solver_in_extrapolation_mode)
    {
      dealii::VectorizedArray<Number> norm_sqr_rhs = 0, norm_sqr_residual = 0;
      op_rt->vmult(
        rhs_rt,
        solution_rt,
        [&](const unsigned int begin, const unsigned int end) {
          norm_sqr_rhs += vector_norm_sqr_on_range(rhs_rt, begin, end);
        },
        [&](const unsigned int begin, const unsigned int end) {
          std::copy(rhs_rt.begin() + begin,
                    rhs_rt.begin() + end,
                    velocity_matvec.back().begin() + begin);
          norm_sqr_residual += vector_norm_sqr_on_range(rhs_rt, begin, end);
        });
      std::array<double, 2> sums = {{norm_sqr_rhs.sum(), norm_sqr_residual.sum()}};
      dealii::Utilities::MPI::sum(dealii::ArrayView<const Number>(sums.data(), 2),
                                  solution_rt.get_mpi_communicator(),
                                  dealii::ArrayView<Number>(sums.data(), 2));
      extrapolate_accuracy   = std::make_pair(std::sqrt(sums[0]), std::sqrt(sums[1]));
      momentum_rhs_norm_last = extrapolate_accuracy.first;
    }
    else
      op_rt->vmult(
        rhs_rt,
        solution_rt,
        [&](const unsigned int begin, const unsigned int end) {
          std::copy(rhs_rt.begin() + begin,
                    rhs_rt.begin() + end,
                    velocity_matvec[velocity_matvec.size() - 2].begin() + begin);
          extrapolate_vectors_range<false>(
            begin, end, projection_vector, velocity_red, solution_rt);
        },
        [&](const unsigned int begin, const unsigned int end) {
          std::copy(rhs_rt.begin() + begin,
                    rhs_rt.begin() + end,
                    velocity_matvec.back().begin() + begin);
        });

    /*
     * IV. Update point-Jacobi preconditioner entries with vectorized loop
     * (together with 'min' computation).
     */
    const unsigned int owned_size       = solution_rt.locally_owned_size();
    float              min_eig_estimate = 0;
    {
      constexpr unsigned int         n_lanes        = dealii::VectorizedArray<float>::size();
      const unsigned int             regular_size   = owned_size / n_lanes * n_lanes;
      dealii::VectorizedArray<float> min_eig_factor = std::numeric_limits<float>::max();
      const std::uint16_t *          diag_mass      = diagonal_mass_bf16.data(),
                          *diag_lapl                = diagonal_laplace_bf16.data();
      AssertDimension(diagonal_mass_bf16.size(), owned_size);
      // Both Chebyshev and CG read the inverse diagonal in BF16 format
      // only, which is stored in the Chebyshev solver if present
      dealii::AlignedVector<std::uint16_t> & diagonal_storage =
        momentum_solver_chebyshev != nullptr ? momentum_solver_chebyshev->data.preconditioner_bf16 :
                                               momentum_diagonal_bf16;
      diagonal_storage.resize_fast(owned_size);
      if(momentum_solver_chebyshev != nullptr && !momentum_diagonal_bf16.empty())
        momentum_diagonal_bf16.clear();
      std::uint16_t * diagonal_bf16 = diagonal_storage.data();
      preconditioner_viscous.reinit(diagonal_bf16, owned_size);
      for(unsigned int i = 0; i < regular_size; i += n_lanes)
      {
        const auto diag_mass_i =
          load_bf16_into_float<dealii::VectorizedArray<float>>(diag_mass + i);
        const auto diag_lapl_i =
          load_bf16_into_float<dealii::VectorizedArray<float>>(diag_lapl + i);
        const dealii::VectorizedArray<float> diag_entry =
          1.0f / (float(factor_mass) * diag_mass_i + float(factor_lapl) * diag_lapl_i);
        min_eig_factor = std::min(factor_mass * diag_mass_i * diag_entry, min_eig_factor);

        // Create BF16 version of the inverse diagonal
        store_float_as_bf16(diag_entry, diagonal_bf16 + i);
      }
      for(unsigned int i = regular_size; i < owned_size; ++i)
      {
        const float diag_mass_i = load_bf16_into_float<float>(diag_mass + i);
        const float diag_lapl_i = load_bf16_into_float<float>(diag_lapl + i);
        const float diag_i =
          1.0f / (float(factor_mass) * diag_mass_i + float(factor_lapl) * diag_lapl_i);
        min_eig_factor[i - regular_size] =
          std::min(float(factor_mass) * diag_mass_i * diag_i, min_eig_factor[i - regular_size]);
        store_float_as_bf16(diag_i, diagonal_bf16 + i);
      }
      min_eig_estimate = min_eig_factor[0];
      for(unsigned int v = 1; v < n_lanes; ++v)
        min_eig_estimate = std::min(min_eig_estimate, min_eig_factor[v]);

      if(this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev)
        min_eig_estimate =
          momentum_eigenvalue_range_mass.first *
          dealii::Utilities::MPI::min(min_eig_estimate, solution_rt.get_mpi_communicator());
    }
    const double t_residual = timer2.wall_time();
    if(use_fused_rhs)
      stat_momentum_time_rhs_residual_fused.add_sample(t_rhs + t_residual);
    else
      stat_momentum_time_dp_residual.add_sample(t_residual);

    // diagnostic of alternative initial guesses, based on the residual of
    // the extrapolation in rhs_rt, not part of the timings
    if(ig_diagnostic_interval > 0 && momentum_solver_in_extrapolation_mode &&
       this->get_time_step_number() % ig_diagnostic_interval == 0)
      initial_guess_diagnostic(factors_initial_guess, extrapolate_accuracy.first);
    timer2.restart();

    /*
     * V. Solve the linear system with either CG or Chebyshev
     */

    op_rt_float->set_parameters(factor_mass, factor_lapl);

    double reached_residual = std::numeric_limits<double>::quiet_NaN();

    const double absolute_residual_target =
      extrapolate_accuracy.first * this->param.solver_data_momentum.rel_tol;
    const double initial_residual = extrapolate_accuracy.second;
    AssertThrow(initial_residual > 0.0,
                dealii::ExcMessage("Got invalid residual norm " +
                                   std::to_string(initial_residual)));
    const double max_reduction_float = 1e-7;

    AssertThrow(this->param.solver_data_momentum.linear_solver == LinearSolver::CG ||
                  this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev,
                dealii::ExcMessage("For the viscous solver with the extruded specialization "
                                   "of the consistent splitting scheme, only the conjugate "
                                   "gradient (CG) and the Chebyshev solver are implemented."));

    // In the startup phase or at certain times, run the CG solver even if
    // Chebyshev was set as the solver. From time to time (i.e., every
    // 'chebyshev_refresh_interval' steps), we would like to get a new
    // eigenvalue estimate.
    const bool try_chebyshev_solver =
      this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev &&
      this->get_time_step_number() > 10 &&
      this->get_time_step_number() % chebyshev_refresh_interval != 0 &&
      momentum_solver_chebyshev != nullptr;

    // An unclamped target reduction above 2 (very good initial guess) would
    // make the iteration count negative.
    const double target_reduction    = absolute_residual_target / initial_residual;
    const double requested_reduction = std::clamp(target_reduction, max_reduction_float, 1.9999);

    // Parameters for the selection of the Chebyshev interval and iteration
    // count: The lower end of the interval is adapted such that a fraction of
    // 'chebyshev_target_failure_rate' of the Chebyshev solves fails or shows
    // signs of eigenvalues below the interval, as the CG fallback is cheap
    // compared to the saved iterations in the other solves. The offset of the
    // reduction model is tracked by an exponential average with weight
    // 'chebyshev_offset_weight', and we subtract 'chebyshev_offset_margin'
    // standard deviations as safety.
    constexpr double chebyshev_controller_gain = 0.05;
    constexpr double chebyshev_offset_weight   = 0.1;
    constexpr double chebyshev_offset_margin   = 0.5;
    constexpr double chebyshev_min_offset      = 0.;
    constexpr double chebyshev_max_offset      = 1.;

    const auto adapt_lower_end = [&](const bool interval_too_narrow) {
      // Adapt the lower end of the interval such that the rate of solves with
      // evidence for a too narrow interval (see after the Chebyshev solve
      // below) approaches the target rate: increase the factor
      // slightly after every good solve, decrease it more strongly otherwise.
      // A burst of failures (e.g. after a change of the time step size)
      // decreases the factor by a large amount within a few steps, from
      // where the slight increase would take hundreds of steps to recover.
      // Therefore, while the factor is below 0.8 times its slow average over
      // about 1024 solves (the mean over the solves so far at the start, so
      // the average follows the factor after a restart), the increase grows
      // after 32 consecutive good
      // solves by one more step every 4 solves, up to the size of a decrease
      // (10 times). Near the average, the plain increase applies, so the
      // factor settles at the target rate also when the failures come in
      // bursts, e.g. with phases of the flow: a faster increase in every
      // long streak would overshoot into the next burst and raise the rate
      // to about 19% (observed on 9216 processes). A decrease by a factor of
      // 4 recovers to 90% in about 110 instead of 270 steps. The upper limit
      // avoids that the factor grows beyond the cap of the interval above,
      // from where it would take many steps to come back.
      if(interval_too_narrow)
        momentum_chebyshev_good_streak = 0;
      else
        ++momentum_chebyshev_good_streak;
      if(momentum_factor_n_updates == 0)
        momentum_factor_log_average = std::log(momentum_min_eigenvalue_factor);
      constexpr unsigned int recovery_streak    = 32;
      constexpr double       recovery_threshold = 0.8;
      double                 recovery_speedup   = 1.;
      if(momentum_chebyshev_good_streak > recovery_streak &&
         std::log(momentum_min_eigenvalue_factor) <
           momentum_factor_log_average + std::log(recovery_threshold))
        recovery_speedup = std::min(1. + (momentum_chebyshev_good_streak - recovery_streak) / 4.,
                                    1. / chebyshev_target_failure_rate);
      momentum_min_eigenvalue_factor =
        std::clamp(momentum_min_eigenvalue_factor *
                     std::exp(chebyshev_controller_gain *
                              (interval_too_narrow ?
                                 chebyshev_target_failure_rate - 1. :
                                 recovery_speedup * chebyshev_target_failure_rate)),
                   1.,
                   std::max(1., 0.5 * momentum_sliding_max_eigenvalue / min_eig_estimate));
      momentum_factor_n_updates = std::min(momentum_factor_n_updates + 1, 1024u);
      momentum_factor_log_average +=
        (std::log(momentum_min_eigenvalue_factor) - momentum_factor_log_average) /
        momentum_factor_n_updates;
    };

    double              chebyshev_rate   = 0;
    double              lower_eigenvalue = 0;
    double              solve_time       = 0;
    MomentumSolveRecord record;
    record.step = this->get_time_step_number();

    // Chebyshev is not run if CG is predicted to be cheaper, see below
    bool run_chebyshev = try_chebyshev_solver;
    if(try_chebyshev_solver)
    {
      // The lower end of the interval is the analytical lower bound of the
      // eigenvalues times an adaptive factor, which is at least one (the
      // analytical bound is safe) and keeps the interval reasonably wide.
      const double upper_eigenvalue = momentum_sliding_max_eigenvalue;
      lower_eigenvalue = std::min(std::max(momentum_min_eigenvalue_factor, 1.) * min_eig_estimate,
                                  0.5 * upper_eigenvalue);
      momentum_solver_chebyshev->set_eigenvalue_range(lower_eigenvalue, upper_eigenvalue);
      record.kappa  = upper_eigenvalue / lower_eigenvalue;
      record.factor = lower_eigenvalue / min_eig_estimate;

      // The error formula for the Chebyshev iteration from the book by Varga,
      // Matrix Iterative Analysis, Chapter 5, page 156, formula (5.27), gives
      // a residual reduction of 2 sigma^m / (1 + sigma^{2m}) ~ 2 sigma^m
      // after m iterations with sigma = (sqrt(kappa) - 1) / (sqrt(kappa) + 1)
      // and kappa = upper / lower. As long as the interval contains the
      // spectrum, the achieved reduction follows
      //   log(2 / reduction) = m * rate + c,  rate = -log(sigma),
      // where the offset c is approximately constant (around log(sqrt(2))
      // for residuals spread over the spectrum), because the Chebyshev
      // polynomial equioscillates in the interval. In practice, c differs
      // between even and odd degrees, as the polynomials take different
      // values where the eigenvalues of the residual cluster, so we track c
      // separately for both parities from previous solves. We select the
      // smallest count such that the final residual after 'n_iterations'
      // iterations reaches the target.
      const double sqrt_kappa = std::sqrt(upper_eigenvalue / lower_eigenvalue);
      chebyshev_rate          = std::log((sqrt_kappa + 1.) / (sqrt_kappa - 1.));
      std::array<double, 2> offset;
      for(unsigned int p = 0; p < 2; ++p)
        offset[p] = momentum_chebyshev_offset_mean[p] -
                    chebyshev_offset_margin * std::sqrt(momentum_chebyshev_offset_variance[p]);
      const double required_log_reduction = std::log(2. / requested_reduction);
      const double max_iter = static_cast<double>(this->param.solver_data_momentum.max_iter);
      n_iterations          = static_cast<unsigned int>(std::clamp(
        std::ceil((required_log_reduction - std::max(offset[0], offset[1])) / chebyshev_rate),
        2.,
        max_iter));
      while(n_iterations < max_iter &&
            n_iterations * chebyshev_rate + offset[n_iterations % 2] < required_log_reduction)
        ++n_iterations;

      // Prediction of the CG iterations for the required reduction from the
      // rate of the previous CG solves. The rate of CG scales with
      // 1/sqrt(kappa) like the one of Chebyshev, so it is stored relative to
      // the analytical condition number upper / min_eig_estimate, which
      // follows changes of the time step size immediately. As opposed to
      // Chebyshev, CG adapts to the actual spectrum and is not affected by a
      // too low lower end of the interval. If the predicted cost of CG,
      // with the measured cost of a CG iteration relative to a Chebyshev
      // iteration and the setup of CG counted as one iteration, is lower
      // than the cost of Chebyshev, we solve with CG, which also refreshes
      // the eigenvalue estimates in the phases where they are off.
      const SolverSettingsExtruded & settings = this->param.solver_settings_extruded;
      if(momentum_cg_scaled_rate > 0 && min_eig_estimate > 0)
      {
        const double cg_rate =
          momentum_cg_scaled_rate / std::sqrt(upper_eigenvalue / min_eig_estimate);
        record.predicted_cg = static_cast<unsigned int>(
          std::clamp(std::ceil(std::log(1. / requested_reduction) / cg_rate), 1., max_iter));
      }
      const unsigned int selected_degree = n_iterations;
      if(settings.momentum_cg_switch && record.predicted_cg > 0 && momentum_cg_cost_ratio > 0 &&
         n_iterations > momentum_cg_cost_ratio * (record.predicted_cg + 1))
      {
        run_chebyshev   = false;
        record.switched = true;
        n_iterations    = 0;


        // Chebyshev is predicted to be much slower than CG, i.e., the
        // interval is much wider than the spectrum seen by CG, typically
        // because the lower end was decreased by a burst of failures before.
        // Count the solve as a good one in the adaptation of the lower end,
        // which otherwise only runs after Chebyshev solves and would stay at
        // the wide interval while CG is used. A larger increase than for a
        // good Chebyshev solve would let the factor drift upwards in a cycle
        // of switches and failures, so the target rate also governs here.
        adapt_lower_end(false);
      }
      // Otherwise, limit the degree to a multiple of the average selected
      // degree (but at least twice the predicted CG iterations), and let the
      // CG fallback below finish the solve if the target is missed.
      else if(settings.momentum_chebyshev_cap > 0 && momentum_chebyshev_average_degree > 0)
      {
        const unsigned int cap =
          std::max(static_cast<unsigned int>(std::ceil(settings.momentum_chebyshev_cap *
                                                       momentum_chebyshev_average_degree)),
                   std::max(2u, 2 * record.predicted_cg));
        if(n_iterations > cap)
        {
          n_iterations  = cap;
          record.capped = true;
        }
      }
      momentum_chebyshev_average_degree =
        momentum_chebyshev_average_degree > 0 ?
          0.99 * momentum_chebyshev_average_degree + 0.01 * selected_degree :
          selected_degree;
      record.required_reduction = 1. / target_reduction;

      if(run_chebyshev)
      {
        momentum_solver_chebyshev->set_degree(n_iterations);

        reached_residual =
          momentum_solver_chebyshev->vmult_with_last_residual_norm(velocity_red.back(),
                                                                   velocity_matvec.back());
        const double elapsed_time = timer2.wall_time();
        solve_time += elapsed_time;
        stat_momentum_time_solve_chebyshev.add_sample(elapsed_time);
        stat_momentum_iterations_cheby.add_sample(n_iterations);
        record.degree         = n_iterations;
        record.time_chebyshev = elapsed_time;
        momentum_cost_accumulator[0] += elapsed_time;
        momentum_cost_accumulator[1] += n_iterations;
        timer2.restart();
      }
    }
    if(!run_chebyshev)
      velocity_red.back() = 0.f;

    // As a fall-back in case the Chebyshev residual does not meet the
    // tolerance or in case Chebyshev was not selected, we use the CG
    // solver. As to the tolerance to determine whether Chebyshev was good
    // enough, we intentionally choose a rather big failure factor of 2.5
    // because the Chebyshev solver actually does one more iteration after the
    // one where the residual can be gathered cheaply.
    const double chebyshev_failure_factor = 2.5;
    const bool   need_cg_solver =
      !run_chebyshev || reached_residual > chebyshev_failure_factor * absolute_residual_target;

    // If Chebyshev did not reduce the residual at all, the upper end of the
    // interval is probably too small and the iteration diverges, so we
    // switch to CG in the next time step to get a new estimate.
    const bool chebyshev_diverged = run_chebyshev && !(reached_residual < initial_residual);

    if(run_chebyshev)
    {
      // Observed offset of the reduction model. The returned residual is the
      // one before the last iteration, i.e., after n_iterations - 1 steps.
      const double achieved_reduction = reached_residual / initial_residual;
      double       observed_offset    = std::numeric_limits<double>::quiet_NaN();
      if(achieved_reduction > 0 && achieved_reduction < 1.)
        observed_offset = std::log(2. / achieved_reduction) - (n_iterations - 1) * chebyshev_rate;

      // An offset below 'chebyshev_min_offset' cannot be explained by the
      // distribution of the residual over the interval (where the offset is
      // positive for an equioscillating polynomial), but indicates
      // eigenvalues below the interval, where the residual is damped more
      // slowly than the rate of the interval suggests. Such solves count as
      // evidence for a too high lower end of the interval like failures, and
      // they are not used for the offset, because otherwise the offset would
      // absorb a too narrow interval by more iterations. A fallback after a
      // degree limited by the cap is no such evidence.
      const bool interval_too_narrow =
        (need_cg_solver && !record.capped) || !(observed_offset >= chebyshev_min_offset);

      record.offset   = observed_offset;
      record.narrow   = interval_too_narrow;
      record.fallback = need_cg_solver;
      record.diverged = chebyshev_diverged;
      record.surplus =
        reached_residual > 0 ?
          std::log(absolute_residual_target / reached_residual) / chebyshev_rate + 1. :
          std::numeric_limits<double>::infinity();
      record.accepted = !need_cg_solver && record.surplus < 0;

      adapt_lower_end(interval_too_narrow);

      if(observed_offset >= chebyshev_min_offset)
      {
        const unsigned int p         = (n_iterations - 1) % 2;
        const double       deviation = observed_offset - momentum_chebyshev_offset_mean[p];
        momentum_chebyshev_offset_mean[p] =
          std::clamp(momentum_chebyshev_offset_mean[p] + chebyshev_offset_weight * deviation,
                     chebyshev_min_offset,
                     chebyshev_max_offset);
        momentum_chebyshev_offset_variance[p] =
          (1. - chebyshev_offset_weight) *
          (momentum_chebyshev_offset_variance[p] + chebyshev_offset_weight * deviation * deviation);
      }
    }

    if(need_cg_solver)
    {
      // The CG solves in place of Chebyshev (startup, refresh, after
      // divergence) provide the eigenvalue estimates, which need enough
      // iterations. With a good initial guess, the regular tolerance is
      // often met after a few iterations only, so these solves also reduce
      // the residual by at least 'chebyshev_refresh_min_reduction'. The
      // fallback after a failed Chebyshev solve and the solves in place of
      // Chebyshev because of the predicted cost use the regular tolerance.
      const bool cg_for_eigenvalues =
        this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev && !run_chebyshev;
      const double cg_tolerance =
        cg_for_eigenvalues && !record.switched ?
          std::min(absolute_residual_target, chebyshev_refresh_min_reduction * initial_residual) :
          absolute_residual_target;
      dealii::SolverControl control(this->param.solver_data_momentum.max_iter, cg_tolerance);

      double                            min_eig = 0.0, max_eig = 0.0;
      dealii::SolverCG<VectorTypeFloat> solver_cg(control, vector_memory_momentum);

      if(this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev)
        solver_cg.connect_eigenvalues_slot(
          [&min_eig, &max_eig](const std::vector<double> & eigval) {
            if(!eigval.empty())
            {
              min_eig = eigval.front();
              max_eig = eigval.back();
            }
          });

      solver_cg.solve(*op_rt_float,
                      velocity_red.back(),
                      velocity_matvec.back(),
                      preconditioner_viscous);
      if(run_chebyshev)
        stat_momentum_iterations_cg_help.add_sample(control.last_step());
      else
        stat_momentum_iterations_cg.add_sample(control.last_step());
      n_iterations += control.last_step();
      reached_residual = control.last_value();

      // Update the rate of CG for the prediction above from the solves
      // without Chebyshev before (whose residual is not spread over the
      // spectrum), relative to the analytical condition number with the
      // upper eigenvalue estimate used in the prediction.
      if(cg_for_eigenvalues && control.last_step() >= 3 && control.last_value() > 0. &&
         control.initial_value() > control.last_value() && min_eig_estimate > 0 &&
         momentum_sliding_max_eigenvalue > 0)
      {
        const double scaled_rate = std::log(control.initial_value() / control.last_value()) /
                                   control.last_step() *
                                   std::sqrt(momentum_sliding_max_eigenvalue / min_eig_estimate);
        momentum_cg_scaled_rate = momentum_cg_scaled_rate > 0 ?
                                    0.7 * momentum_cg_scaled_rate + 0.3 * scaled_rate :
                                    scaled_rate;
      }

      // Prepare the Chebyshev solver for the other cases in case this is not
      // the cleanup part; we only accept the upper eigenvalue bound for
      // Chebyshev if we did at least 7 iterations, otherwise the CG solution
      // might be too inaccurate and miss high eigenvalues (which leads to
      // convergence problems with Chebyshev).
      constexpr unsigned int min_eigenvalue_iterations = 7;
      if(control.last_step() >= min_eigenvalue_iterations && min_eig > 0.0 && max_eig >= min_eig)
      {
        // Update the estimate for the eigenvalues that we pass to the
        // Chebyshev solver. We use an exponential sliding average here,
        // meaning that the previous value of the quantities is taken into
        // account. If we found more extremal eigenvalues than what we have in
        // our sliding averages, we use them immediately, otherwise we move
        // slowly to those updated values.

        // Only update the upper eigenvalue estimate when we did not do the
        // PreconditionChebyshev case before, because Chebyshev will have
        // damped the high-eigenvalue modes already and thus make them less
        // visible to SolverCG. An experience from practice is that the
        // eigenvalue bound for the mass matrix is a lower bound to the
        // maximal eigenvalue. This setting avoids some failures in Chebyshev
        // when CG only does a small number of iterations.
        if(not run_chebyshev)
        {
          const double limited_max_eigenvalue =
            std::max(momentum_eigenvalue_range_mass.second, 1.1 * max_eig);
          if(momentum_sliding_max_eigenvalue <= 0 ||
             limited_max_eigenvalue > momentum_sliding_max_eigenvalue)
            momentum_sliding_max_eigenvalue = limited_max_eigenvalue;
          else
            momentum_sliding_max_eigenvalue =
              0.7 * momentum_sliding_max_eigenvalue + 0.3 * limited_max_eigenvalue;
        }

        // The lower end of the Chebyshev interval is set relative to the
        // analytical lower bound 'min_eig_estimate' of the eigenvalues,
        // which follows changes in the time step size immediately. Before the
        // first Chebyshev solve, we initialize the factor from the smallest
        // Ritz value of CG (with a safety factor, since Ritz values lie inside
        // the spectrum); afterwards, the factor is adapted to the observed
        // failure rate of Chebyshev.
        if(momentum_min_eigenvalue_factor <= 0 && min_eig_estimate > 0)
          momentum_min_eigenvalue_factor = std::max(0.9 * min_eig / min_eig_estimate, 1.);

        if(momentum_solver_chebyshev == nullptr && momentum_min_eigenvalue_factor > 0)
        {
          // Chebyshev uses the BF16 version of the diagonal only, which is
          // filled before each solve, so we do not set the preconditioner
          // here
          typename ChebyshevSolver::AdditionalData chebyshev_data;
          chebyshev_data.preconditioner_type = ChebyshevSolver::PreconditionerType::diagonal_bf16;

          // the actual interval and degree will be set before each solve
          chebyshev_data.max_eigenvalue  = momentum_sliding_max_eigenvalue;
          chebyshev_data.smoothing_range = 10.;
          chebyshev_data.degree          = 1;

          momentum_solver_chebyshev = std::make_shared<ChebyshevSolver>();
          momentum_solver_chebyshev->initialize(*op_rt_float, chebyshev_data);
        }
      }

      // If Chebyshev diverged, the upper end of the interval is probably too
      // small, so use the CG solver in the next time step to refresh it.
      // Other failures are handled by the adaptation of the interval and
      // the observed offset above, without increasing the iteration count.
      if(chebyshev_diverged)
        momentum_solver_chebyshev.reset();

      const double elapsed_time = timer2.wall_time();
      solve_time += elapsed_time;
      stat_momentum_time_solve_cg.add_sample(elapsed_time);
      record.cg_iterations = control.last_step();
      record.time_cg       = elapsed_time;
      if(this->get_time_step_number() > 10)
      {
        momentum_cost_accumulator[2] += elapsed_time;
        momentum_cost_accumulator[3] += control.last_step() + 1;
      }
      if(cg_for_eigenvalues && control.last_step() >= min_eigenvalue_iterations && min_eig > 0. &&
         min_eig_estimate > 0.)
        record.ritz_factor = min_eig / min_eig_estimate;
      timer2.restart();
    }
    if(this->param.solver_data_momentum.linear_solver == LinearSolver::Chebyshev)
    {
      record_momentum_solve(record);

      // Update the cost of a CG iteration relative to a Chebyshev iteration
      // in the refresh steps, which are the same on all processes, from the
      // maximum over the processes of the accumulated times, such that all
      // processes take the same decision in the switch above.
      if(this->get_time_step_number() > 10 &&
         this->get_time_step_number() % chebyshev_refresh_interval == 0)
      {
        std::array<double, 2> times = {
          {momentum_cost_accumulator[0], momentum_cost_accumulator[2]}};
        MPI_Allreduce(MPI_IN_PLACE,
                      times.data(),
                      times.size(),
                      MPI_DOUBLE,
                      MPI_MAX,
                      solution_rt.get_mpi_communicator());
        if(momentum_cost_accumulator[1] > 0 && momentum_cost_accumulator[3] > 0)
        {
          const double ratio =
            (times[1] / momentum_cost_accumulator[3]) / (times[0] / momentum_cost_accumulator[1]);
          momentum_cg_cost_ratio =
            momentum_cg_cost_ratio > 0 ? 0.5 * momentum_cg_cost_ratio + 0.5 * ratio : ratio;
          momentum_cost_accumulator = {};
        }
      }
    }

    /*
     * VI. Add computed solution update to the high-precision vector to
     *     finalize solution
     */

    // With extrapolation, we do not need the 'float' vectors stored in
    // 'velocity_red' that are going into the least-squares system.
    if(momentum_solver_in_extrapolation_mode)
    {
      DEAL_II_OPENMP_SIMD_PRAGMA
      for(unsigned int i = 0; i < owned_size; ++i)
        solution_rt.local_element(i) += velocity_red.back().local_element(i);
    }
    else
    {
      DEAL_II_OPENMP_SIMD_PRAGMA
      for(unsigned int i = 0; i < owned_size; ++i)
      {
        const Number u_i = solution_rt.local_element(i) + velocity_red.back().local_element(i);
        solution_rt.local_element(i)         = u_i;
        velocity_red.back().local_element(i) = u_i;
      }
    }

    if(ig_diagnostic_interval > 0)
      initial_guess_diagnostic_record_solution();

    /*
     * VII. Select the initial guess strategy for the next time step.
     */
    // Remember the strategy for output below.
    const bool used_extrapolation = momentum_solver_in_extrapolation_mode;

    // Update the strategy.
    if(not momentum_solver_in_extrapolation_mode && this->get_time_step_number() > 10 &&
       may_leave_projection_mode && velocity_red.size() == 4 && this->order == 3)
    {
      momentum_solver_in_extrapolation_mode = true;

      // The extrapolation mode is never left again, and it only uses the
      // single-precision solution and right-hand side vectors in the last
      // slots of velocity_red and velocity_matvec, so release the remaining
      // vectors of the least-squares projection. Rotating a single vector in
      // prepare_vectors_for_next_timestep() does nothing.
      velocity_red.front().swap(velocity_red.back());
      velocity_red.resize(1);
      velocity_matvec.front().swap(velocity_matvec.back());
      velocity_matvec.resize(1);
    }

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << std::setprecision(4) << "Viscous step prepare: " << t_rhs;
      if(not used_extrapolation)
        this->pcout << "/" << t_proj;
      this->pcout << "/" << t_residual << " s, solve " << solve_time + timer2.wall_time() << " s";
    }

    stat_momentum_rhs_norm.add_sample(extrapolate_accuracy.first);
    stat_momentum_residual_start.add_sample(initial_residual);
    stat_momentum_residual_stop.add_sample(reached_residual);

    // Share of the solver error of the previous steps in the residual of the
    // extrapolated initial guess: the solution of step n-1-j carries an error
    // with residual norm r_end(n-1-j), which enters the initial guess with
    // the extrapolation factor c_j. Assuming independent errors, they add up
    // to sqrt(sum_j c_j^2 r_end(n-1-j)^2). Compared with the residual of the
    // initial guess r_start^2 = r_smooth^2 + leak^2, a share above about 0.2
    // means that the solver tolerance degrades the initial guess, i.e., the
    // time history loses smoothness.
    double solver_error_share = std::numeric_limits<double>::quiet_NaN();
    if(used_extrapolation && momentum_residual_end_history.size() >= factors_initial_guess.size())
    {
      double leak_sqr = 0.;
      for(unsigned int j = 0; j < factors_initial_guess.size(); ++j)
        leak_sqr += dealii::Utilities::fixed_power<2>(factors_initial_guess[j] *
                                                      momentum_residual_end_history[j]);
      solver_error_share = std::sqrt(leak_sqr) / initial_residual;
      stat_momentum_solver_error_share.add_sample(solver_error_share);
    }
    momentum_residual_end_history.insert(momentum_residual_end_history.begin(), reached_residual);
    if(momentum_residual_end_history.size() > 8)
      momentum_residual_end_history.pop_back();

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl
                  << "Solve viscous step (" << (used_extrapolation ? "extrapolation" : "projection")
                  << " reduced residual from " << extrapolate_accuracy.first << " to "
                  << initial_residual << " solve "
                  << (record.switched ? "CG-sw" : (need_cg_solver ? "CG" : "Ch")) << " to "
                  << reached_residual;
      if(std::isfinite(solver_error_share))
        this->pcout << ", solver error share " << std::setprecision(3) << solver_error_share;
      this->pcout << "):";
      print_solver_info_linear(this->pcout, n_iterations, timer.wall_time());
    }
  }
  else // no viscous term and no (linearly) implicit convective term, i.e. there is nothing to do in
       // this step of the dual splitting scheme
  {
    // nothing to do
    AssertThrow(this->param.equation_type == EquationType::Euler and
                  this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit,
                dealii::ExcMessage("Logical error."));
  }

  this->timer_tree->insert({"Timeloop", "Viscous step"}, timer.wall_time());
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::prepare_vectors_for_next_timestep()
{
  if(extrap_diag_interval > 0 && this->get_time_step_number() % extrap_diag_interval == 0)
    extrapolation_diagnostic();

  swap_back_one_step(velocity);
  velocity[0].swap(solution_rt);

  swap_back_one_step(pressure);
  swap_back_one_step(pressure_matvec);

  swap_back_one_step(velocity_red);

  swap_back_one_step(this->vec_convective_term);
  swap_back_one_step(convective_divergence_rhs);
  swap_back_one_step(divergences);
  swap_back_one_step(pressure_nbc_rhs);

  // swap two steps because we need the right-hand side vector and the mass
  // matrix to construct the projection initial guess based on the velocity field
  swap_back_one_step(velocity_matvec);
  swap_back_one_step(velocity_matvec);

  for(unsigned int i = factors_time_step_mass.size() - 1; i > 0; --i)
    std::swap(factors_time_step_mass[i], factors_time_step_mass[i - 1]);
}



// Logarithmic histogram bins of the extrapolation diagnostic: bin 0 collects
// values below 10^extrap_diag_log_min, the last bin values above
// 10^extrap_diag_log_max
namespace
{
constexpr double       extrap_diag_log_min  = -8.;
constexpr double       extrap_diag_log_max  = 2.;
constexpr double       extrap_diag_log_step = 0.1;
constexpr unsigned int extrap_diag_n_bins =
  static_cast<unsigned int>((extrap_diag_log_max - extrap_diag_log_min) / extrap_diag_log_step +
                            0.5) +
  2;

unsigned int
extrap_diag_bin(double const value)
{
  if(!(value > 0.))
    return 0;
  double const log_value = std::log10(value);
  if(log_value < extrap_diag_log_min)
    return 0;
  if(log_value >= extrap_diag_log_max)
    return extrap_diag_n_bins - 1;
  return 1 + static_cast<unsigned int>((log_value - extrap_diag_log_min) / extrap_diag_log_step);
}

// value below which the given fraction of the samples in the histogram lie,
// interpolated at the upper bin boundary
double
extrap_diag_quantile(std::vector<unsigned long> const & histogram, double const fraction)
{
  unsigned long total = 0;
  for(auto const c : histogram)
    total += c;
  if(total == 0)
    return 0.;
  unsigned long const target = static_cast<unsigned long>(std::ceil(fraction * total));
  unsigned long       sum    = 0;
  for(unsigned int b = 0; b < histogram.size(); ++b)
  {
    sum += histogram[b];
    if(sum >= target)
      return std::pow(10., extrap_diag_log_min + b * extrap_diag_log_step);
  }
  return std::pow(10., extrap_diag_log_max);
}
} // namespace



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::extrapolation_diagnostic()
{
  dealii::Timer timer;

  // At this point, velocity[0..order-1] holds u^n, u^{n-1}, ..., solution_rt
  // holds u^{n+1}, pressure[0..order-1] holds p^n, ... and
  // pressure.back() holds p^{n+1}. The extrapolation uses the coefficients of
  // the explicit convective term of this step.
  unsigned int const order = this->extra.get_order();
  if(order == 0)
    return;
  AssertThrow(order < pressure.size(), dealii::ExcNotImplemented());
  VectorType const & pressure_np = pressure.back();

  auto const &       mf     = pde_operator->get_matrix_free();
  unsigned int const dof_u  = pde_operator->get_dof_index_velocity();
  unsigned int const dof_p  = pde_operator->get_dof_index_pressure();
  unsigned int const quad_u = pde_operator->get_quad_index_velocity_standard();
  // the minimal dealii::MatrixFree object of the extruded operators only
  // holds the velocity quadrature, which also integrates the pressure terms
  unsigned int const quad_p = quad_u;

  // vectors: 0: extrapolation error u (RT layout), 1: increment u (RT layout),
  // 2-4: mf layout of error, increment, solution of u, 5-7: error, increment
  // and solution of p in mf layout (the pressure vectors of the Laplace
  // operator have no ghost entries)
  if(extrap_diag_vectors.empty())
  {
    extrap_diag_vectors.resize(8);
    extrap_diag_vectors[0].reinit(solution_rt);
    extrap_diag_vectors[1].reinit(solution_rt);
    for(unsigned int i = 2; i < 5; ++i)
      mf.initialize_dof_vector(extrap_diag_vectors[i], dof_u);
    for(unsigned int i = 5; i < 8; ++i)
      mf.initialize_dof_vector(extrap_diag_vectors[i], dof_p);
    extrap_diag_histograms.assign(4, std::vector<unsigned long>(extrap_diag_n_bins));
    extrap_diag_first_step = this->get_time_step_number();
  }
  for(auto & v : extrap_diag_vectors)
    v.zero_out_ghost_values();

  {
    VectorType & err = extrap_diag_vectors[0];
    VectorType & inc = extrap_diag_vectors[1];
    for(unsigned int i = 0; i < solution_rt.locally_owned_size(); ++i)
    {
      double extrapolated = 0.;
      for(unsigned int j = 0; j < order; ++j)
        extrapolated += this->extra.get_beta(j) * velocity[j].local_element(i);
      err.local_element(i) = extrapolated - solution_rt.local_element(i);
      inc.local_element(i) = solution_rt.local_element(i) - velocity[0].local_element(i);
    }
    op_rt->copy_this_to_mf_vector(err, extrap_diag_vectors[2]);
    op_rt->copy_this_to_mf_vector(inc, extrap_diag_vectors[3]);
    op_rt->copy_this_to_mf_vector(solution_rt, extrap_diag_vectors[4]);
  }
  {
    VectorType & err = extrap_diag_vectors[5];
    VectorType & inc = extrap_diag_vectors[6];
    for(unsigned int i = 0; i < pressure_np.locally_owned_size(); ++i)
    {
      double extrapolated = 0.;
      for(unsigned int j = 0; j < order; ++j)
        extrapolated += this->extra.get_beta(j) * pressure[j].local_element(i);
      err.local_element(i) = extrapolated - pressure_np.local_element(i);
      inc.local_element(i) = pressure_np.local_element(i) - pressure[0].local_element(i);
    }
    extrap_diag_vectors[7].copy_locally_owned_data_from(pressure_np);
  }
  for(unsigned int i = 2; i < 8; ++i)
    extrap_diag_vectors[i].update_ghost_values();

  // per-cell integrals: 0: volume, 1: |e_u|^2, 2: |d_u|^2, 3: |u|^2,
  // 4: e_p, 5: e_p^2, 6: d_p, 7: d_p^2, 8: p, 9: p^2, 10-12: x*volume;
  // per-cell maxima over the quadrature points of the velocity u^{n+1} in
  // reference coordinates of the unit cell, J^{-1} u: 13: Euclidean norm (the
  // quantity of the CFL condition), 14: 1-norm, 15: max-norm; 16-18: integral
  // of the length of the cell along the reference directions, |J e_d|;
  // 19: maximum of |u| over the quadrature points
  constexpr unsigned int                     n_entries = 20;
  std::vector<std::array<double, n_entries>> cell_data;
  cell_data.reserve(mf.n_cell_batches() * dealii::VectorizedArray<Number>::size());
  {
    CellIntegrator<dim, dim, Number> fe_u(mf, dof_u, quad_u);
    CellIntegrator<dim, 1, Number>   fe_p(mf, dof_p, quad_p);
    using VA = dealii::VectorizedArray<Number>;
    for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
    {
      std::array<VA, n_entries> sums = {};
      fe_u.reinit(cell);
      for(unsigned int v = 2; v < 5; ++v)
      {
        fe_u.read_dof_values(extrap_diag_vectors[v]);
        fe_u.evaluate(dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < fe_u.n_q_points; ++q)
        {
          VA const JxW = fe_u.JxW(q);
          sums[v - 1] += fe_u.get_value(q).norm_square() * JxW;
          if(v == 4)
          {
            auto const u     = fe_u.get_value(q);
            auto const inv_t = fe_u.inverse_jacobian(q); // (i,j): d xhat_j / d x_i
            VA         n2 = 0., n1 = 0., ninf = 0.;
            for(unsigned int j = 0; j < dim; ++j)
            {
              VA r = inv_t[0][j] * u[0];
              for(unsigned int i = 1; i < dim; ++i)
                r += inv_t[i][j] * u[i];
              n2 += r * r;
              n1 += std::abs(r);
              ninf = std::max(ninf, std::abs(r));
            }
            sums[13]       = std::max(sums[13], std::sqrt(n2));
            sums[14]       = std::max(sums[14], n1);
            sums[15]       = std::max(sums[15], ninf);
            sums[19]       = std::max(sums[19], u.norm());
            auto const jac = dealii::invert(dealii::transpose(inv_t));
            for(unsigned int j = 0; j < dim; ++j)
            {
              VA h2 = jac[0][j] * jac[0][j];
              for(unsigned int i = 1; i < dim; ++i)
                h2 += jac[i][j] * jac[i][j];
              sums[16 + j] += std::sqrt(h2) * JxW;
            }
          }
          if(v == 2)
          {
            sums[0] += JxW;
            auto const x = fe_u.quadrature_point(q);
            for(unsigned int d = 0; d < dim; ++d)
              sums[10 + d] += x[d] * JxW;
          }
        }
      }
      fe_p.reinit(cell);
      std::array<VectorType const *, 3> p_vectors = {
        {&extrap_diag_vectors[5], &extrap_diag_vectors[6], &extrap_diag_vectors[7]}};
      for(unsigned int v = 0; v < 3; ++v)
      {
        fe_p.read_dof_values(*p_vectors[v]);
        fe_p.evaluate(dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < fe_p.n_q_points; ++q)
        {
          VA const JxW = fe_p.JxW(q);
          VA const val = fe_p.get_value(q);
          sums[4 + 2 * v] += val * JxW;
          sums[5 + 2 * v] += val * val * JxW;
        }
      }
      for(unsigned int lane = 0; lane < mf.n_active_entries_per_cell_batch(cell); ++lane)
      {
        std::array<double, n_entries> data;
        for(unsigned int e = 0; e < n_entries; ++e)
          data[e] = sums[e][lane];
        cell_data.push_back(data);
      }
    }
  }
  for(unsigned int i = 2; i < 8; ++i)
    extrap_diag_vectors[i].zero_out_ghost_values();

  MPI_Comm const                comm   = solution_rt.get_mpi_communicator();
  std::array<double, n_entries> global = {};
  for(auto const & data : cell_data)
    for(unsigned int e = 0; e < n_entries; ++e)
      global[e] += data[e];
  dealii::Utilities::MPI::sum(dealii::ArrayView<double const>(global.data(), n_entries),
                              comm,
                              dealii::ArrayView<double>(global.data(), n_entries));

  // the pressure level is arbitrary, so remove the mean values of the
  // extrapolation error, increment, and pressure
  double const volume  = global[0];
  double const mean_ep = global[4] / volume;
  double const mean_dp = global[6] / volume;
  double const mean_p  = global[8] / volume;
  double const u_rms   = std::sqrt(global[3] / volume);
  double const p_rms   = std::sqrt(std::max(global[9] / volume - mean_p * mean_p, 1e-300));
  auto const   centered =
    [](double const sum, double const sum_sqr, double const mean, double const vol) {
      return std::max(sum_sqr - 2. * mean * sum + mean * mean * vol, 0.);
    };

  // per-step histograms of the four quantities: ratio of extrapolation error
  // to increment for u and p, and extrapolation error relative to the RMS of
  // the field for u and p; together with the location of the largest error
  std::vector<std::vector<unsigned long>> step_hist(4,
                                                    std::vector<unsigned long>(extrap_diag_n_bins));
  std::array<double, 4>                   max_value = {};
  std::array<dealii::Point<dim>, 4>       max_location;
  unsigned int                            max_rel_u_cell = 0;
  for(unsigned int c = 0; c < cell_data.size(); ++c)
  {
    auto const &                data   = cell_data[c];
    double const                vol    = data[0];
    double const                ep2    = centered(data[4], data[5], mean_ep, vol);
    double const                dp2    = centered(data[6], data[7], mean_dp, vol);
    std::array<double, 4> const values = {{std::sqrt(data[1] / std::max(data[2], 1e-300)),
                                           std::sqrt(data[1] / vol) / u_rms,
                                           std::sqrt(ep2 / std::max(dp2, 1e-300)),
                                           std::sqrt(ep2 / vol) / p_rms}};
    for(unsigned int k = 0; k < 4; ++k)
    {
      ++step_hist[k][extrap_diag_bin(values[k])];
      if(values[k] > max_value[k])
      {
        max_value[k] = values[k];
        if(k == 1)
          max_rel_u_cell = c;
        for(unsigned int d = 0; d < dim; ++d)
          max_location[k][d] = data[10 + d] / vol;
      }
    }
  }
  for(unsigned int k = 0; k < 4; ++k)
  {
    for(unsigned int b = 0; b < extrap_diag_n_bins; ++b)
      extrap_diag_histograms[k][b] += step_hist[k][b];
    dealii::Utilities::MPI::sum(
      dealii::ArrayView<unsigned long const>(step_hist[k].data(), step_hist[k].size()),
      comm,
      dealii::ArrayView<unsigned long>(step_hist[k].data(), step_hist[k].size()));
    auto const min_max = dealii::Utilities::MPI::min_max_avg(max_value[k], comm);
    max_value[k]       = min_max.max;
    max_location[k] = dealii::Utilities::MPI::broadcast(comm, max_location[k], min_max.max_index);
  }

  // local Courant measures: data of the cell of the largest relative velocity
  // error and of the cells with the largest velocity in reference coordinates
  // in the Euclidean norm and the 1-norm
  auto const global_cell_data = [&](unsigned int const local_index, double const value) {
    std::array<double, n_entries> data = {};
    if(local_index < cell_data.size())
      data = cell_data[local_index];
    auto const min_max = dealii::Utilities::MPI::min_max_avg(value, comm);
    MPI_Bcast(data.data(), n_entries, MPI_DOUBLE, min_max.max_index, comm);
    return data;
  };
  std::array<unsigned int, 2> max_ref_cell = {};
  std::array<double, 2>       max_ref      = {};
  for(unsigned int c = 0; c < cell_data.size(); ++c)
    for(unsigned int k = 0; k < 2; ++k)
      if(cell_data[c][13 + k] > max_ref[k])
      {
        max_ref[k]      = cell_data[c][13 + k];
        max_ref_cell[k] = c;
      }
  {
    double rel_u_local = 0.;
    if(!cell_data.empty())
    {
      auto const & d = cell_data[max_rel_u_cell];
      rel_u_local    = std::sqrt(d[1] / d[0]) / u_rms;
    }
    std::array<std::array<double, n_entries>, 3> const courant_cells = {
      {global_cell_data(max_rel_u_cell, rel_u_local),
       global_cell_data(max_ref_cell[0], max_ref[0]),
       global_cell_data(max_ref_cell[1], max_ref[1])}};
    double const scale =
      this->get_time_step_size() *
      std::pow(this->param.degree_u, this->param.cfl_exponent_fe_degree_velocity);
    // one line per sample: dt, the CFL factor of the time step control, and
    // for the three cells (max rel_u, max |J^{-1}u|_2, max |J^{-1}u|_1):
    // location, local CFL numbers dt k^1.5 |J^{-1}u| in the Euclidean norm,
    // 1-norm, max-norm, mean cell lengths along the reference directions,
    // and max |u|
    std::ostringstream line;
    line << std::scientific << std::setprecision(4) << "COURANT " << this->get_time_step_number()
         << " " << this->get_time_step_size() << " " << factor_cfl;
    for(auto const & d : courant_cells)
    {
      for(unsigned int e = 0; e < dim; ++e)
        line << " " << d[10 + e] / std::max(d[0], 1e-300);
      for(unsigned int e = 13; e < 16; ++e)
        line << " " << scale * d[e];
      for(unsigned int e = 16; e < 16 + dim; ++e)
        line << " " << d[e] / std::max(d[0], 1e-300);
      line << " " << d[19];
    }
    this->pcout << line.str() << std::endl;

    if(extrap_diag_dump_interval > 0 &&
       this->get_time_step_number() % extrap_diag_dump_interval == 0)
    {
      // per-cell dump: center, volume, local CFL numbers in the three norms,
      // mean cell lengths, max |u|, and the four extrapolation quantities
      std::ofstream file("courant_" + std::to_string(this->get_time_step_number()) + "_" +
                         std::to_string(dealii::Utilities::MPI::this_mpi_process(comm)) + ".txt");
      file << std::scientific << std::setprecision(5);
      file << "# step " << this->get_time_step_number() << " dt " << this->get_time_step_size()
           << " cfl " << this->cfl << " u_rms " << u_rms << " p_rms " << p_rms << std::endl;
      file << "# x y z vol C2 C1 Cinf h0 h1 h2 umax ratio_u rel_u ratio_p rel_p" << std::endl;
      for(auto const & d : cell_data)
      {
        double const vol = d[0];
        double const ep2 = centered(d[4], d[5], mean_ep, vol);
        double const dp2 = centered(d[6], d[7], mean_dp, vol);
        for(unsigned int e = 0; e < dim; ++e)
          file << d[10 + e] / vol << " ";
        file << vol;
        for(unsigned int e = 13; e < 16; ++e)
          file << " " << scale * d[e];
        for(unsigned int e = 16; e < 16 + dim; ++e)
          file << " " << d[e] / vol;
        file << " " << d[19] << " " << std::sqrt(d[1] / std::max(d[2], 1e-300)) << " "
             << std::sqrt(d[1] / vol) / u_rms << " " << std::sqrt(ep2 / std::max(dp2, 1e-300))
             << " " << std::sqrt(ep2 / vol) / p_rms << "\n";
      }
    }
  }

  double const global_ru = std::sqrt(global[1] / global[2]);
  double const global_rp = std::sqrt(centered(global[4], global[5], mean_ep, volume) /
                                     centered(global[6], global[7], mean_dp, volume));
  double const global_eu = std::sqrt(global[1] / volume) / u_rms;
  double const global_ep =
    std::sqrt(centered(global[4], global[5], mean_ep, volume) / volume) / p_rms;

  // one line per sample: step, time, dt, global ratios, quantiles 0.99 and
  // 0.999 and maximum over cells of the four quantities, location of the
  // maximum of the error relative to the RMS for u and p
  std::ostringstream line;
  line << std::scientific << std::setprecision(4) << "EXTRAP " << this->get_time_step_number()
       << " " << this->get_next_time() << " " << this->get_time_step_size() << " " << global_ru
       << " " << global_eu << " " << global_rp << " " << global_ep;
  for(unsigned int k = 0; k < 4; ++k)
    line << " " << extrap_diag_quantile(step_hist[k], 0.99) << " "
         << extrap_diag_quantile(step_hist[k], 0.999) << " " << max_value[k];
  for(unsigned int k : {1u, 3u})
    for(unsigned int d = 0; d < dim; ++d)
      line << " " << max_location[k][d];
  line << " " << std::setprecision(3) << timer.wall_time();
  this->pcout << line.str() << std::endl;

  ++extrap_diag_n_samples;
  if(extrap_diag_n_samples % extrap_diag_window == 0)
  {
    char const * names[4] = {"ratio_u", "rel_u", "ratio_p", "rel_p"};
    for(unsigned int k = 0; k < 4; ++k)
    {
      dealii::Utilities::MPI::sum(
        dealii::ArrayView<unsigned long const>(extrap_diag_histograms[k].data(),
                                               extrap_diag_n_bins),
        comm,
        dealii::ArrayView<unsigned long>(extrap_diag_histograms[k].data(), extrap_diag_n_bins));
      std::ostringstream hist;
      hist << "EXTRAP_HIST " << names[k] << " " << extrap_diag_first_step << " "
           << this->get_time_step_number() << " " << extrap_diag_log_min << " "
           << extrap_diag_log_step;
      for(auto const c : extrap_diag_histograms[k])
        hist << " " << c;
      this->pcout << hist.str() << std::endl;
      std::fill(extrap_diag_histograms[k].begin(), extrap_diag_histograms[k].end(), 0ul);
    }
    extrap_diag_first_step = this->get_time_step_number() + 1;
  }
}


template<int dim, typename Number>
double
TimeIntBDFConsistentSplittingExtruded<dim, Number>::calculate_time_step_size()
{
  double time_step = 1.0;

  if(this->param.calculation_of_time_step_size == TimeStepCalculation::UserSpecified)
  {
    time_step = calculate_const_time_step(this->param.time_step_size, this->refine_steps_time);

    this->pcout << std::endl << "User specified time step size:" << std::endl << std::endl;
    print_parameter(this->pcout, "time step size", time_step);
  }
  else if(this->param.calculation_of_time_step_size == TimeStepCalculation::CFL)
  {
    double time_step_global = this->operator_base->calculate_time_step_cfl_global();
    time_step_global *= this->cfl;

    this->pcout << std::endl
                << "Calculation of time step size according to CFL condition:" << std::endl
                << std::endl;
    print_parameter(this->pcout, "CFL", this->cfl);
    print_parameter(this->pcout, "Time step size (global)", time_step_global);

    if(this->adaptive_time_stepping == true)
    {
      // if u(x,t=0)=0, this time step size will tend to infinity
      // Note that in the ALE case there is no possibility to know the grid velocity at this point
      // and to use it for the calculation of the time step size.
      AssertThrow(factor_cfl > 0, dealii::ExcNotInitialized());
      double time_step_adap = dealii::Utilities::truncate_to_n_digits(
        1.0 / (std::pow(this->param.degree_u, this->param.cfl_exponent_fe_degree_velocity) *
               factor_cfl),
        4);
      time_step_adap *= this->cfl;

      // use adaptive time step size only if it is smaller, otherwise use temporary time step size
      time_step = std::min(time_step_adap, time_step_global);

      // make sure that the maximum allowable time step size is not exceeded
      time_step = std::min(time_step, this->param.time_step_size_max);

      print_parameter(this->pcout, "Time step size (adaptive)", time_step);
    }
    else
    {
      time_step = adjust_time_step_to_hit_end_time(this->param.start_time,
                                                   this->param.end_time,
                                                   time_step_global);

      this->pcout << std::endl
                  << "Adjust time step size to hit end time:" << std::endl
                  << std::endl;
      print_parameter(this->pcout, "Time step size", time_step);
    }
  }
  else
  {
    AssertThrow(false,
                dealii::ExcMessage("Specified type of time step calculation is not implemented."));
  }

  return time_step;
}



template<int dim, typename Number>
double
TimeIntBDFConsistentSplittingExtruded<dim, Number>::recalculate_time_step_size() const
{
  AssertThrow(this->param.calculation_of_time_step_size == TimeStepCalculation::CFL,
              dealii::ExcMessage(
                "Adaptive time step is not implemented for this type of time step calculation."));

  double new_time_step_size;
  if(this->param.ale_formulation == true)
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }
  else
  {
    AssertThrow(factor_cfl > 0, dealii::ExcNotInitialized());
    new_time_step_size = dealii::Utilities::truncate_to_n_digits(
      1.0 /
        (std::pow(this->param.degree_u, this->param.cfl_exponent_fe_degree_velocity) * factor_cfl),
      4);
  }

  new_time_step_size *= this->cfl;

  // make sure that time step size does not exceed maximum allowable time step size
  new_time_step_size = std::min(new_time_step_size, this->param.time_step_size_max);

  bool use_limiter = true;
  if(use_limiter)
  {
    double last_time_step_size = this->get_time_step_size();
    double factor              = this->param.adaptive_time_stepping_limiting_factor;
    limit_time_step_change(new_time_step_size, last_time_step_size, factor);
  }

  return new_time_step_size;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::solve_steady_problem()
{
  AssertThrow(false, dealii::ExcMessage("Steady solver not implemented yet."));

  this->pcout << std::endl << "... done!" << std::endl;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }
  else
  {
    names = {"Pressure step", "Momentum step"};

    iterations_avg.resize(2);
    iterations_avg[0] = stat_pressure_iterations.get_mean();
    // sum up only the solvers that ran, as an empty statistic has a NaN mean
    double       sum_iterations = 0.;
    unsigned int n_solves       = 0;
    for(Utilities::StatisticalQuantity const * stat : {&stat_momentum_iterations_cg,
                                                       &stat_momentum_iterations_cheby,
                                                       &stat_momentum_iterations_cg_help})
      if(stat->get_n_samples() > 0)
      {
        sum_iterations += stat->get_mean() * stat->get_n_samples();
        n_solves += stat->get_n_samples();
      }
    iterations_avg[1] = sum_iterations / n_solves;
  }

  print_list_of_iterations(this->pcout, names, iterations_avg);

  this->pcout << std::endl
              << "Detailed statistics of consistent splitting solver" << std::endl
              << "  Category                     min          geometric mean  "
              << "arithmetic mean       max" << std::scientific << std::endl;
  stat_pressure_iterations.print_statistics(this->pcout, "Pressure iterations", 25);
  stat_pressure_rhs_norm.print_statistics(this->pcout, "P rhs norm", 25);
  stat_pressure_residual_start.print_statistics(this->pcout, "P residual start solve", 25);
  stat_pressure_residual_stop.print_statistics(this->pcout, "P residual end solve", 25);
  stat_pressure_time_rhs.print_statistics(this->pcout, "P time rhs [s]", 25, &this->mpi_comm);
  stat_pressure_time_projection.print_statistics(this->pcout,
                                                 "P time projection [s]",
                                                 25,
                                                 &this->mpi_comm);
  stat_pressure_time_solve.print_statistics(this->pcout, "P time solve [s]", 25, &this->mpi_comm);
  stat_pressure_first_vcycle_vs_target.print_statistics(this->pcout, "P res 1st Vc / target", 25);
  stat_pressure_first_vcycle_reduction.print_statistics(this->pcout, "P reduction 1st Vc", 25);
  stat_pressure_initial_vs_fit.print_statistics(this->pcout, "P initial / fit residual", 25);
  {
    unsigned long n_total = 0;
    for(const unsigned long count : pressure_first_vcycle_histogram)
      n_total += count;
    if(n_total > 0)
    {
      this->pcout << "  Histogram residual after 1st V-cycle / target (<= 1: done in 1 V-cycle):"
                  << std::endl;
      for(unsigned int b = 0; b < pressure_first_vcycle_histogram.size(); ++b)
      {
        std::ostringstream range;
        range << std::defaultfloat;
        if(b == 0)
          range << "     < " << pressure_first_vcycle_bins[0];
        else if(b == pressure_first_vcycle_bins.size())
          range << "    >= " << pressure_first_vcycle_bins.back();
        else
          range << pressure_first_vcycle_bins[b - 1] << " - " << pressure_first_vcycle_bins[b];
        this->pcout << "    " << std::setw(12) << std::left << range.str() << std::right
                    << std::setw(10) << pressure_first_vcycle_histogram[b] << "  " << std::fixed
                    << std::setprecision(1) << std::setw(5)
                    << 100. * pressure_first_vcycle_histogram[b] / n_total << " %"
                    << std::scientific << std::endl;
      }
    }
  }
  this->pcout << std::endl;
  stat_momentum_iterations_cg.print_statistics(this->pcout, "Momentum iterations CG", 25);
  stat_momentum_iterations_cheby.print_statistics(this->pcout, "Momentum iterations Cheby", 25);
  stat_momentum_iterations_cg_help.print_statistics(this->pcout, "Momentum iterations CG bk", 25);
  stat_momentum_rhs_norm.print_statistics(this->pcout, "U rhs norm", 25);
  stat_momentum_residual_start.print_statistics(this->pcout, "U residual start solve", 25);
  stat_momentum_residual_stop.print_statistics(this->pcout, "U residual end solve", 25);
  stat_momentum_solver_error_share.print_statistics(this->pcout, "U solver error share", 25);
  stat_momentum_time_rhs.print_statistics(this->pcout, "U time rhs [s]", 25, &this->mpi_comm);
  stat_momentum_time_projection.print_statistics(
    this->pcout,
    "U time project (" + std::to_string(stat_momentum_time_projection.get_n_samples()) + "x) [s]",
    25,
    &this->mpi_comm);
  stat_momentum_time_dp_residual.print_statistics(this->pcout,
                                                  "U time residual FP64 [s]",
                                                  25,
                                                  &this->mpi_comm);
  stat_momentum_time_rhs_residual_fused.print_statistics(
    this->pcout,
    "U fused rhs+res (" + std::to_string(stat_momentum_time_rhs_residual_fused.get_n_samples()) +
      "x)",
    25,
    &this->mpi_comm);
  stat_momentum_time_solve_cg.print_statistics(
    this->pcout,
    "U solve_cg (" + std::to_string(stat_momentum_time_solve_cg.get_n_samples()) + "x) [s]",
    25,
    &this->mpi_comm);
  stat_momentum_time_solve_chebyshev.print_statistics(
    this->pcout,
    "U solve_cheb (" + std::to_string(stat_momentum_time_solve_chebyshev.get_n_samples()) +
      "x) [s]",
    25,
    &this->mpi_comm);
  print_chebyshev_statistics();
  print_mg_cycle_diagnostic();
  if(!ig_diagnostic_ratio.empty())
  {
    const unsigned int n = ig_diagnostic_history.size();
    this->pcout << "  Residual of initial guess relative to extrapolation of order 4:" << std::endl;
    for(unsigned int k = 0; k < ig_diagnostic_ratio.size(); ++k)
      ig_diagnostic_ratio[k].print_statistics(this->pcout,
                                              k < n ?
                                                "  extrapolation order " + std::to_string(k + 1) :
                                                "  projection " + std::to_string(k - n + 4) +
                                                  " vectors",
                                              25);
  }
  this->pcout << std::endl;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::ChebyshevWindow::merge(
  const ChebyshevWindow & other)
{
  first_step = std::min(first_step, other.first_step);
  last_step  = std::max(last_step, other.last_step);
  n_solves += other.n_solves;
  n_accepted += other.n_accepted;
  n_fallback += other.n_fallback;
  n_diverged += other.n_diverged;
  n_narrow += other.n_narrow;
  sum_degree += other.sum_degree;
  sum_fallback_cg += other.sum_fallback_cg;
  sum_wasted += other.sum_wasted;
  sum_surplus += other.sum_surplus;
  sum_log_kappa += other.sum_log_kappa;
  sum_log_factor += other.sum_log_factor;
  time_chebyshev += other.time_chebyshev;
  time_fallback += other.time_fallback;
  n_refresh += other.n_refresh;
  sum_refresh_cg += other.sum_refresh_cg;
  time_refresh += other.time_refresh;
  n_ritz += other.n_ritz;
  sum_log_ritz += other.sum_log_ritz;
  n_switched += other.n_switched;
  n_capped += other.n_capped;
  sum_switched_cg += other.sum_switched_cg;
  sum_switched_predicted += other.sum_switched_predicted;
  time_switched += other.time_switched;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::record_momentum_solve(
  const MomentumSolveRecord & record)
{
  // start a new window after 'chebyshev_window_steps' time steps, and merge
  // pairs of windows to keep at most 16 of them
  constexpr unsigned int max_windows = 16;
  if(chebyshev_windows.empty() ||
     record.step >= chebyshev_windows.back().first_step + chebyshev_window_steps)
  {
    if(chebyshev_windows.size() == max_windows)
    {
      for(unsigned int i = 0; i < max_windows / 2; ++i)
      {
        chebyshev_windows[i] = chebyshev_windows[2 * i];
        chebyshev_windows[i].merge(chebyshev_windows[2 * i + 1]);
      }
      chebyshev_windows.resize(max_windows / 2);
      chebyshev_window_steps *= 2;
    }
    if(chebyshev_windows.empty() ||
       record.step >= chebyshev_windows.back().first_step + chebyshev_window_steps)
      chebyshev_windows.emplace_back();
  }

  ChebyshevWindow & window = chebyshev_windows.back();
  window.first_step        = std::min(window.first_step, record.step);
  window.last_step         = std::max(window.last_step, record.step);
  if(record.degree > 0)
  {
    // the estimate of the surplus is only meaningful for a converging
    // iteration; iterations that a perfect prediction would have saved
    const double surplus = std::min<double>(record.surplus, record.degree);
    ++window.n_solves;
    window.n_accepted += record.accepted;
    window.n_fallback += record.fallback;
    window.n_diverged += record.diverged;
    window.n_narrow += record.narrow;
    window.n_capped += record.capped;
    window.sum_degree += record.degree;
    window.sum_surplus += surplus;
    if(!record.fallback && surplus >= 1.)
      window.sum_wasted += static_cast<unsigned long>(surplus);
    window.sum_log_kappa += std::log(record.kappa);
    window.sum_log_factor += std::log(record.factor);
    window.time_chebyshev += record.time_chebyshev;
    if(record.fallback)
    {
      window.sum_fallback_cg += record.cg_iterations;
      window.time_fallback += record.time_cg;
    }

    if(chebyshev_degree_counts.size() <= record.degree)
      chebyshev_degree_counts.resize(record.degree + 1, {{0, 0}});
    ++chebyshev_degree_counts[record.degree][0];
    chebyshev_degree_counts[record.degree][1] += record.fallback;

    // bins: < -1, [-1, 0), [0, 1), [1, 2), [2, 3), [3, 5), >= 5
    const std::array<double, 6> limits = {{-1., 0., 1., 2., 3., 5.}};
    ++chebyshev_surplus_histogram[std::upper_bound(limits.begin(), limits.end(), surplus) -
                                  limits.begin()];

    if(std::isfinite(record.offset))
      stat_chebyshev_offset[(record.degree - 1) % 2].add_sample(record.offset);

    stat_chebyshev_reduction_after[chebyshev_previous_missed].add_sample(record.required_reduction);
    chebyshev_previous_missed = record.accepted;
  }
  else if(record.switched)
  {
    ++window.n_switched;
    window.sum_switched_cg += record.cg_iterations;
    window.sum_switched_predicted += record.predicted_cg;
    window.time_switched += record.time_cg;
    chebyshev_previous_missed = false;
  }
  else if(record.cg_iterations > 0)
  {
    ++window.n_refresh;
    window.sum_refresh_cg += record.cg_iterations;
    window.time_refresh += record.time_cg;
    if(record.ritz_factor > 0)
    {
      ++window.n_ritz;
      window.sum_log_ritz += std::log(record.ritz_factor);
    }
    chebyshev_previous_missed = false;
  }
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::mg_cycle_diagnostic(
  double const target_residual)
{
  // The variants of the cycle act as preconditioners on the initial
  // residual r0 of the pressure step, the right-hand side of the CG solver
  // in single precision. Each correction z is scaled by the step length of
  // CG, alpha = (r, z) / (z, A z), and the reduction ||r - alpha A z|| / ||r||
  // is recorded. First cycles: the V-cycle and W-cycle steps on single FE
  // levels on r0. Second cycles: on the residual r1 after the V-cycle, the
  // V-cycle and partial cycles starting on a coarser FE level, with the
  // DG level and the FE levels above the start level only restricting and
  // prolongating, optionally with post-smoothing on these levels. The
  // second step of CG would also make the correction conjugate to the
  // first one, which is not included here.
  using Preconditioner         = LaplaceOperator::PoissonPreconditionerMG<dim, float>;
  using Variant                = typename Preconditioner::CycleVariant;
  auto const &       mg        = *poisson_preconditioner;
  auto const &       dg_matrix = mg.get_dg_matrix();
  unsigned int const max_level = mg.get_max_level();
  unsigned int const min_level = mg.get_min_level();
  MPI_Comm const     comm      = this->mpi_comm;

  // variants: first cycles W-cycle steps on the 4 finest FE levels, second
  // cycles partial cycles from the 3 finest FE levels
  std::vector<std::pair<std::string, Variant>> first, second;
  first.emplace_back("V-cycle", Variant());
  {
    Variant variant;
    variant.start_level          = max_level;
    variant.post_smoothing_above = true;
    first.emplace_back("V-cycle without DG pre-smoothing", variant);
  }
  for(unsigned int level = max_level; level > min_level && level + 4 > max_level; --level)
  {
    Variant variant;
    variant.double_visit_level = level;
    first.emplace_back("W step on level " + std::to_string(level), variant);
  }
  second.emplace_back("V-cycle", Variant());
  for(unsigned int level = max_level; level >= min_level && level + 3 > max_level; --level)
    for(bool const post : {false, true})
    {
      Variant variant;
      variant.start_level          = level;
      variant.post_smoothing_above = post;
      second.emplace_back("from level " + std::to_string(level) +
                            (post ? ", post-smoothing above" : ", no smoothing above"),
                          variant);
      if(level == 0)
        break;
    }
  if(mg_cycle_first.empty())
  {
    for(auto const & [name, variant] : first)
      mg_cycle_first.push_back(MGCycleRecord{name});
    for(auto const & [name, variant] : second)
      mg_cycle_second.push_back(MGCycleRecord{name});
    mg_cycle_vectors.resize(5);
    for(VectorTypeFloat & vector : mg_cycle_vectors)
      dg_matrix.initialize_dof_vector(vector);
  }
  VectorTypeFloat const & r0 = pressure_residual_cg;
  VectorTypeFloat &       z  = mg_cycle_vectors[0];
  VectorTypeFloat &       az = mg_cycle_vectors[1];
  VectorTypeFloat &       r1 = mg_cycle_vectors[2];
  VectorTypeFloat &       r  = mg_cycle_vectors[3];

  // apply a variant to 'rhs', return the norm of the residual after the
  // scaled correction in 'result' and the time (maximum over the processes)
  auto const apply =
    [&](Variant const & variant, VectorTypeFloat const & rhs, VectorTypeFloat & result) {
      int ierr = MPI_Barrier(comm);
      AssertThrowMPI(ierr);
      dealii::Timer timer;
      mg.vmult_variant(z, rhs, variant);
      double const time = dealii::Utilities::MPI::max(timer.wall_time(), comm);
      dg_matrix.vmult(az, z);
      double const alpha = double(rhs * z) / double(z * az);
      // minimal residual step as in GMRES: |r|^2 - (r, Az)^2 / |Az|^2
      double const rhs_az = rhs * az;
      double const norm_mr =
        std::sqrt(std::max(0., double(rhs.norm_sqr()) - rhs_az * rhs_az / double(az.norm_sqr())));
      result = rhs;
      result.add(-alpha, az);
      return std::make_tuple(double(result.l2_norm()), time, norm_mr);
    };

  double const r0_norm = r0.l2_norm();
  if(r0_norm == 0.)
    return;

  // check against the V-cycle of the solver on the first sample
  if(mg_cycle_n_samples == 0)
  {
    mg.vmult(z, r0);
    VectorTypeFloat & reference = mg_cycle_vectors[4];
    reference                   = z;
    mg.vmult_variant(z, r0, Variant());
    z.add(-1., reference);
    mg_cycle_v_check = z.l2_norm() / reference.l2_norm();
  }

  std::ostringstream line;
  line << std::setprecision(3) << "MG cycles at step " << this->get_time_step_number()
       << ": |r0| / target " << r0_norm / target_residual << ", reduction of first cycles";
  double v_norm = 0.;
  for(unsigned int i = 0; i < first.size(); ++i)
  {
    auto const [norm, time, norm_mr] = apply(first[i].second, r0, i == 0 ? r1 : r);
    if(i == 0)
      v_norm = norm;
    MGCycleRecord & record = mg_cycle_first[i];
    record.sum_log_reduction += std::log(r0_norm / norm);
    record.sum_log_reduction_mr += std::log(r0_norm / norm_mr);
    ++record.n_samples;
    record.n_reached += std::min(norm, norm_mr) <= target_residual;
    record.time += time;
    line << " " << r0_norm / norm;
  }
  bool const v_missed = v_norm > target_residual;
  mg_cycle_n_v_missed += v_missed;
  line << "; second cycles";
  for(unsigned int i = 0; i < second.size(); ++i)
  {
    auto const [norm, time, norm_mr] = apply(second[i].second, r1, r);
    MGCycleRecord & record           = mg_cycle_second[i];
    record.sum_log_reduction += std::log(v_norm / norm);
    record.sum_log_reduction_mr += std::log(v_norm / norm_mr);
    ++record.n_samples;
    record.n_reached += v_missed && std::min(norm, norm_mr) <= target_residual;
    record.time += time;
    line << " " << v_norm / norm;
  }
  ++mg_cycle_n_samples;
  if(this->print_solver_info() and not(this->is_test))
    this->pcout << line.str() << std::endl;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::print_mg_cycle_diagnostic() const
{
  if(mg_cycle_n_samples == 0)
    return;
  // geometric mean of the reduction, share of the samples reaching the
  // target, and time relative to the V-cycle of the same group
  auto const print = [&](std::vector<MGCycleRecord> const & records, unsigned int const n_reach) {
    for(MGCycleRecord const & record : records)
      this->pcout << "    " << std::left << std::setw(42) << record.name << std::right << std::fixed
                  << std::setprecision(2) << std::setw(10)
                  << std::exp(record.sum_log_reduction / std::max(1u, record.n_samples))
                  << std::setw(10)
                  << std::exp(record.sum_log_reduction_mr / std::max(1u, record.n_samples))
                  << std::setprecision(1) << std::setw(13)
                  << (n_reach > 0 ? 100. * record.n_reached / n_reach : 0.) << "%"
                  << std::setprecision(3) << std::setw(10) << record.time / records[0].time
                  << std::defaultfloat << std::endl;
  };
  this->pcout << std::endl
              << "  Multigrid cycle variants of the pressure step in " << mg_cycle_n_samples
              << " samples (variant code vs. V-cycle of the solver: relative difference "
              << std::setprecision(2) << mg_cycle_v_check << "):" << std::endl
              << "    first cycle on the initial residual       CG step   MR step   reach target"
              << "   time / V" << std::endl;
  print(mg_cycle_first, mg_cycle_n_samples);
  this->pcout << "    second cycle after the V-cycle, which misses the target in "
              << mg_cycle_n_v_missed << " samples:" << std::endl
              << "                                              CG step   MR step   reach target"
              << "   time / V" << std::endl
              << "                                                                (of misses)"
              << std::endl;
  print(mg_cycle_second, mg_cycle_n_v_missed);
  this->pcout << "    (times of the partial cycles include a matrix-vector product on the DG"
              << " level for the restriction of the residual)" << std::endl;
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::print_chebyshev_statistics() const
{
  ChebyshevWindow total;
  for(const ChebyshevWindow & window : chebyshev_windows)
    total.merge(window);
  if(total.n_solves + total.n_switched == 0)
    return;

  const auto percent = [](const double part, const double whole) {
    return whole > 0 ? 100. * part / whole : 0.;
  };
  const auto ms_per_iteration = [](const double time, const double iterations) {
    return iterations > 0 ? 1e3 * time / iterations : 0.;
  };

  std::ostream & out = this->pcout.get_stream();
  if(!this->pcout.is_active())
    return;
  const std::ios::fmtflags flags(out.flags());
  const std::streamsize    precision = out.precision();
  out << std::fixed << std::setprecision(1);
  const double total_time =
    total.time_chebyshev + total.time_fallback + total.time_refresh + total.time_switched;

  out << "  Chebyshev solver of momentum step: " << total.n_solves << " solves, " << total.n_refresh
      << " CG-only solves (start, every " << chebyshev_refresh_interval
      << "th step, after divergence)" << std::endl;
  out << "    outcome: "
      << percent(total.n_solves - total.n_accepted - total.n_fallback, total.n_solves)
      << "% reach the target, " << percent(total.n_accepted, total.n_solves)
      << "% miss it without CG fallback, " << percent(total.n_fallback, total.n_solves)
      << "% CG fallback (" << total.n_diverged << " diverged), "
      << percent(total.n_narrow, total.n_solves) << "% evidence of a too narrow interval (target "
      << 100. * chebyshev_target_failure_rate << "%)" << std::endl;
  out << "    iterations: Chebyshev " << total.sum_degree << " (estimated surplus "
      << percent(total.sum_wasted, total.sum_degree) << "%), CG after fallback "
      << total.sum_fallback_cg << ", CG only " << total.sum_refresh_cg << std::endl;
  out << "    CG instead of Chebyshev by predicted cost: " << total.n_switched << " solves ("
      << percent(total.n_switched, total.n_solves + total.n_switched) << "%), iterations "
      << total.sum_switched_cg << " (predicted " << total.sum_switched_predicted
      << "); Chebyshev degree capped: " << total.n_capped << " solves ("
      << percent(total.n_capped, total.n_solves) << "%)" << std::endl;
  out << "    model at end: CG rate x sqrt(kappa) " << std::setprecision(3)
      << momentum_cg_scaled_rate << ", cost CG / Chebyshev iteration " << momentum_cg_cost_ratio
      << ", average degree " << momentum_chebyshev_average_degree << std::endl;
  out << "    time per iteration [ms]: Chebyshev " << std::setprecision(3)
      << ms_per_iteration(total.time_chebyshev, total.sum_degree) << ", CG after fallback "
      << ms_per_iteration(total.time_fallback, total.sum_fallback_cg) << ", CG only "
      << ms_per_iteration(total.time_refresh, total.sum_refresh_cg) << ", CG by predicted cost "
      << ms_per_iteration(total.time_switched, total.sum_switched_cg) << std::setprecision(1)
      << "; share of momentum solve time: fallbacks " << percent(total.time_fallback, total_time)
      << "%, CG only " << percent(total.time_refresh, total_time) << "%, CG by predicted cost "
      << percent(total.time_switched, total_time) << "%" << std::endl;
  out << std::setprecision(3);
  for(unsigned int p = 0; p < 2; ++p)
    if(stat_chebyshev_offset[p].get_n_samples() > 0)
      out << "    offset c, " << (p == 0 ? "odd " : "even") << " degree: observed mean "
          << stat_chebyshev_offset[p].get_mean() << " range [" << stat_chebyshev_offset[p].get_min()
          << ", " << stat_chebyshev_offset[p].get_max() << "], model at end "
          << momentum_chebyshev_offset_mean[p] << " +- "
          << std::sqrt(momentum_chebyshev_offset_variance[p]) << std::endl;

  if(stat_chebyshev_reduction_after[0].get_n_samples() > 0 &&
     stat_chebyshev_reduction_after[1].get_n_samples() > 0)
    out << "    required reduction r_start / target (geometric mean): after a step reaching "
        << "the target " << stat_chebyshev_reduction_after[0].get_geometric_mean()
        << ", after a missed one " << stat_chebyshev_reduction_after[1].get_geometric_mean() << " ("
        << stat_chebyshev_reduction_after[1].get_n_samples() << " solves)" << std::endl;
  out << std::setprecision(1);
  out << "    surplus iterations of final iterate (estimate, < 0: target missed):" << std::endl
      << "     ";
  const std::array<std::string, 7> bin_names = {
    {"< -1", "-1..0", "0..1", "1..2", "2..3", "3..5", ">= 5"}};
  for(unsigned int b = 0; b < bin_names.size(); ++b)
    out << std::setw(8) << bin_names[b];
  out << std::endl << "     ";
  for(unsigned int b = 0; b < bin_names.size(); ++b)
    out << std::setw(7) << percent(chebyshev_surplus_histogram[b], total.n_solves) << "%";
  out << std::endl;

  out << "    degree (solves, % CG fallback):";
  for(unsigned int d = 0; d < chebyshev_degree_counts.size(); ++d)
    if(chebyshev_degree_counts[d][0] > 0)
      out << " " << d << " (" << chebyshev_degree_counts[d][0] << ", "
          << percent(chebyshev_degree_counts[d][1], chebyshev_degree_counts[d][0]) << ")";
  out << std::endl;

  out << "    time steps      solves  degree  fallb%  narrow%  surplus  kappa  factor    Ritz  "
      << "CG-only  ms/it  CG-sw%  capped%" << std::endl;
  for(const ChebyshevWindow & w : chebyshev_windows)
  {
    std::ostringstream steps;
    steps << w.first_step << "-" << w.last_step;
    out << "    " << std::setw(13) << std::left << steps.str() << std::right << std::setw(8)
        << w.n_solves;
    if(w.n_solves > 0)
      out << std::setw(8) << double(w.sum_degree) / w.n_solves << std::setw(8)
          << percent(w.n_fallback, w.n_solves) << std::setw(9) << percent(w.n_narrow, w.n_solves)
          << std::setw(9) << w.sum_surplus / w.n_solves << std::setw(7)
          << std::exp(w.sum_log_kappa / w.n_solves) << std::setw(8) << std::setprecision(2)
          << std::exp(w.sum_log_factor / w.n_solves) << std::setprecision(1);
    else
      out << std::setw(57) << "";
    out << std::setw(8) << std::setprecision(2);
    if(w.n_ritz > 0)
      out << std::exp(w.sum_log_ritz / w.n_ritz);
    else
      out << "-";
    out << std::setprecision(1) << std::setw(9);
    if(w.n_refresh > 0)
      out << double(w.sum_refresh_cg) / w.n_refresh;
    else
      out << "-";
    out << std::setw(7) << std::setprecision(2) << ms_per_iteration(w.time_chebyshev, w.sum_degree)
        << std::setprecision(1) << std::setw(8) << percent(w.n_switched, w.n_solves + w.n_switched)
        << std::setw(9) << percent(w.n_capped, w.n_solves) << std::endl;
  }
  out.flags(flags);
  out.precision(precision);
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::initial_guess_diagnostic_record_solution()
{
  constexpr unsigned int n_history = 8;
  if(ig_diagnostic_history.empty())
  {
    ig_diagnostic_history.resize(n_history);
    ig_diagnostic_matvec.resize(n_history);
    for(unsigned int i = 0; i < n_history; ++i)
    {
      ig_diagnostic_history[i].reinit(velocity_red[0], true);
      ig_diagnostic_matvec[i].reinit(velocity_red[0], true);
    }
    ig_diagnostic_times.assign(n_history, 0.);
    ig_diagnostic_ratio.resize(n_history + n_history - 3);
  }
  for(unsigned int i = n_history - 1; i > 0; --i)
  {
    ig_diagnostic_history[i].swap(ig_diagnostic_history[i - 1]);
    ig_diagnostic_times[i] = ig_diagnostic_times[i - 1];
  }
  ig_diagnostic_history[0].copy_locally_owned_data_from(solution_rt);
  ig_diagnostic_times[0] = this->get_next_time();
  ig_diagnostic_n_filled = std::min<unsigned int>(ig_diagnostic_n_filled + 1, n_history);
}



// Compare the residual of the current initial guess, the extrapolation of
// order 4 from the last four solutions, to the residuals of extrapolations
// of other orders and of least-squares projections onto the span of the
// last 4 to n solutions. The residual of the current guess r = b - A x_4 in
// rhs_rt has been computed in double precision. As it is about 1e-7 of the
// right-hand side, the other candidates are evaluated via their difference
// to x_4, r - A (x - x_4), expanded in the basis of backward differences
// B_m of the solutions, for which single-precision products A B_m are
// accurate enough because the coefficients of the difference are small.
template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::initial_guess_diagnostic(
  std::vector<Number> const & factors_initial_guess,
  double const                rhs_norm)
{
  const unsigned int n = ig_diagnostic_history.size();
  if(ig_diagnostic_n_filled < n || factors_initial_guess.size() != 4)
    return;

  // backward differences B_m = sum_j (-1)^j binom(m, j) u^{n-j} and their
  // products with the operator of this time step
  std::vector<std::vector<double>> binomial(n, std::vector<double>(n, 0.));
  for(unsigned int m = 0; m < n; ++m)
  {
    binomial[m][0] = 1.;
    for(unsigned int j = 1; j <= m; ++j)
      binomial[m][j] = binomial[m - 1][j - 1] + (j < m ? binomial[m - 1][j] : 0.);
  }
  VectorTypeFloat difference;
  difference.reinit(ig_diagnostic_history[0], true);
  op_rt_float->set_parameters(this->get_scaling_factor_time_derivative_term(),
                              this->pde_operator->get_viscous_kernel_data().viscosity);
  const unsigned int owned_size = difference.locally_owned_size();
  for(unsigned int m = 0; m < n; ++m)
  {
    difference = 0.f;
    for(unsigned int j = 0; j <= m; ++j)
      difference.add((j % 2 ? -1. : 1.) * binomial[m][j], ig_diagnostic_history[j]);
    op_rt_float->vmult(ig_diagnostic_matvec[m], difference);
  }

  // Gram matrix G_ml = (A B_m, A B_l), g_m = (A B_m, r), and |r|^2
  std::vector<double> sums(n * n + n + 1, 0.);
  for(unsigned int i = 0; i < owned_size; ++i)
  {
    const double r_i = rhs_rt.local_element(i);
    for(unsigned int m = 0; m < n; ++m)
    {
      const double v_m = ig_diagnostic_matvec[m].local_element(i);
      for(unsigned int l = 0; l <= m; ++l)
        sums[m * n + l] += v_m * ig_diagnostic_matvec[l].local_element(i);
      sums[n * n + m] += v_m * r_i;
    }
    sums[n * n + n] += r_i * r_i;
  }
  dealii::Utilities::MPI::sum(dealii::ArrayView<const double>(sums.data(), sums.size()),
                              solution_rt.get_mpi_communicator(),
                              dealii::ArrayView<double>(sums.data(), sums.size()));
  const auto G = [&](const unsigned int m, const unsigned int l) {
    return m >= l ? sums[m * n + l] : sums[l * n + m];
  };
  const double * g      = sums.data() + n * n;
  const double   r_sqr  = sums[n * n + n];
  const double   r_norm = std::sqrt(r_sqr);

  // residual of x_4 + sum_m a_m B_m
  const auto residual = [&](const std::vector<double> & a) {
    double value = r_sqr;
    for(unsigned int m = 0; m < n; ++m)
    {
      value -= 2. * a[m] * g[m];
      for(unsigned int l = 0; l < n; ++l)
        value += a[m] * G(m, l) * a[l];
    }
    return std::sqrt(std::abs(value));
  };

  // extrapolation of order k by Lagrange interpolation in the times of the
  // solutions, as difference to the current guess in the basis B_m
  const double        t_new = this->get_next_time();
  std::vector<double> ratios;
  for(unsigned int k = 1; k <= n; ++k)
  {
    std::vector<double> c(n, 0.);
    for(unsigned int j = 0; j < k; ++j)
    {
      double beta = 1.;
      for(unsigned int l = 0; l < k; ++l)
        if(l != j)
          beta *=
            (t_new - ig_diagnostic_times[l]) / (ig_diagnostic_times[j] - ig_diagnostic_times[l]);
      c[j] = beta;
    }
    for(unsigned int j = 0; j < 4; ++j)
      c[j] -= factors_initial_guess[j];
    // u^{n-j} = sum_m (-1)^m binom(j, m) B_m
    std::vector<double> a(n, 0.);
    for(unsigned int j = 0; j < n; ++j)
      for(unsigned int m = 0; m <= j; ++m)
        a[m] += c[j] * (m % 2 ? -1. : 1.) * binomial[j][m];
    ratios.push_back(residual(a) / r_norm);
  }

  // projection onto the span of B_0, ..., B_{p-1}, p >= 4, which contains
  // the current guess: |r|^2 - g^T G^{-1} g by an LDL^T factorization
  {
    std::vector<std::vector<double>> L(n, std::vector<double>(n, 0.));
    std::vector<double>              D(n, 0.), y(n, 0.);
    double                           reduction = 0.;
    for(unsigned int i = 0; i < n; ++i)
    {
      for(unsigned int j = 0; j < i; ++j)
      {
        double value = G(i, j);
        for(unsigned int k = 0; k < j; ++k)
          value -= L[i][k] * D[k] * L[j][k];
        L[i][j] = value / D[j];
      }
      D[i] = G(i, i);
      for(unsigned int k = 0; k < i; ++k)
        D[i] -= L[i][k] * L[i][k] * D[k];
      y[i] = g[i];
      for(unsigned int k = 0; k < i; ++k)
        y[i] -= L[i][k] * y[k];
      if(D[i] > 1e-14 * G(i, i) && D[i] > 0)
        reduction += y[i] * y[i] / D[i];
      if(i >= 3)
        ratios.push_back(std::sqrt(std::max(0., r_sqr - reduction)) / r_norm);
    }
  }

  for(unsigned int k = 0; k < ratios.size(); ++k)
    ig_diagnostic_ratio[k].add_sample(ratios[k]);

  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl
                << "Initial guess diagnostic: |b| = " << rhs_norm << ", |r| = " << r_norm
                << " (extrapolation order 4); relative residual extrapolation order 1-" << n << ":";
    for(unsigned int k = 0; k < n; ++k)
      this->pcout << " " << ratios[k];
    this->pcout << "; projection 4-" << n << " vectors:";
    for(unsigned int k = n; k < ratios.size(); ++k)
      this->pcout << " " << ratios[k];
    this->pcout << std::endl;
  }
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::write_restart_vectors() const
{
  // Restart vectors need to be stored in a format compatible with the
  // DoFHandler, so the vectors written for
  // `RTOperator::RaviartThomasOperator` need to be converted
  // appropriately.
  std::vector<VectorType>         velocity_copied(this->get_size_velocity());
  std::vector<VectorType const *> vectors_velocity;
  std::vector<VectorType const *> vectors_pressure;

  this->pcout << "Writing restart velocity[0]->norm: " << std::setprecision(8)
              << velocity[0].l2_norm() << std::endl;

  for(unsigned int i = 0; i < this->get_size_velocity(); i++)
  {
    velocity_copied[i].reinit(velocity_np);
    op_rt->copy_this_to_mf_vector(velocity[i], velocity_copied[i]);
    pde_operator->get_constraint_u().distribute(velocity_copied[i]);
    vectors_velocity.push_back(&velocity_copied[i]);
  }
  vectors_pressure.push_back(&pressure[0]);

  this->operator_base->serialize_vectors(vectors_velocity, vectors_pressure);
}



template<int dim, typename Number>
void
TimeIntBDFConsistentSplittingExtruded<dim, Number>::read_restart_vectors()
{
  dealii::Timer timer;

  // Restart vectors need to be stored in a format compatible with the
  // DoFHandler, so the vectors written for
  // `RTOperator::RaviartThomasOperator` need to be converted
  // appropriately.
  std::vector<VectorType> vectors_velocity(this->get_size_velocity());
  for(unsigned int i = 0; i < this->get_size_velocity(); i++)
  {
    vectors_velocity[i].reinit(velocity_np);
  }
  std::vector<VectorType *> vectors_velocity_ptr;
  std::vector<VectorType *> vectors_pressure_ptr;
  for(unsigned int i = 0; i < this->get_size_velocity(); i++)
  {
    vectors_velocity_ptr.push_back(&vectors_velocity[i]);
  }
  vectors_pressure_ptr.push_back(&pressure[0]);

  this->operator_base->deserialize_vectors(vectors_velocity_ptr, vectors_pressure_ptr);

  for(int i = this->get_size_velocity() - 1; i >= 0; --i)
  {
    op_rt->copy_mf_to_this_vector(vectors_velocity[i], velocity[i]);
    factor_cfl = op_rt->evaluate_convective_and_divergence_term(
      velocity[i],
      this->vec_convective_term[i],
      convective_divergence_rhs[std::min<int>(i, convective_divergence_rhs.size() - 1)],
      divergences[i]);
    if(static_cast<std::size_t>(i) < velocity_red.size())
    {
      // Initialize the old solutions for better extrapolation. Note that we
      // store the right-hand side for later times, but just the viscous
      // contribution for the restart vectors. This works because we set the
      // initial weights in the relevant array to zero.
      velocity_red[i].copy_locally_owned_data_from(velocity[i]);
      op_rt_float->set_parameters(0, this->pde_operator->get_viscous_kernel_data().viscosity);
      op_rt_float->vmult(velocity_matvec[2 * i], velocity_red[i]);
      op_rt_float->set_parameters(1, 0);
      op_rt_float->vmult(velocity_matvec[2 * i + 1], velocity_red[i]);
      factors_time_step_mass[i + 1] = 0.;
    }

    if(static_cast<std::size_t>(i) < pressure_nbc_rhs.size())
      op_rt->evaluate_pressure_neumann_from_velocity(
        velocity[i],
        false,
        this->pde_operator->get_viscous_kernel_data().viscosity,
        pressure_nbc_rhs[i]);
  }
  velocity_np.copy_locally_owned_data_from(vectors_velocity[0]);

  this->pcout << "Reading restart velocity[0]->norm: " << std::setprecision(8)
              << velocity[0].l2_norm() << std::endl;
  this->pcout << "Time for restart: " << std::defaultfloat << std::setprecision(3)
              << timer.wall_time() << " s" << std::endl;
}

// instantiations

template class TimeIntBDFConsistentSplittingExtruded<3, double>;

} // namespace IncNS
} // namespace ExaDG
