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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_EXTRUDED_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_EXTRUDED_H_

// deal.II
#include <deal.II/lac/vector_memory.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf.h>
#include <exadg/solvers_and_preconditioners/preconditioners/diagonal_preconditioner_bf16.h>

#include <array>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace RTOperator
{
template<int dim, typename Number>
class RaviartThomasOperator;
} // namespace RTOperator

namespace LaplaceOperator
{
template<int dim, typename Number>
class LaplaceOperatorDG;
template<int dim, typename Number>
class LaplaceOperatorFE;
template<int dim, typename Number>
class PoissonPreconditionerMG;
} // namespace LaplaceOperator

namespace ExaDG
{
template<typename OperatorType>
class PreconditionChebyshevScratch;

namespace IncNS
{
// forward declarations
template<int dim, typename Number>
class OperatorConsistentSplitting;

// Vector memory with a pool of its own, in contrast to
// dealii::GrowingVectorMemory, whose pool is shared by all solvers with the
// same vector type. If solvers for vectors of different layout alternate,
// e.g. the coarse-grid solver of the pressure multigrid and the momentum
// solver, the shared pool reallocates the vectors in every solve, which is
// expensive for vectors in MPI-3 shared memory.
template<typename VectorType>
class SeparateVectorMemory : public dealii::VectorMemory<VectorType>
{
public:
  VectorType *
  alloc() override
  {
    for(auto & [used, vector] : pool)
      if(not used)
      {
        used = true;
        return vector.get();
      }
    pool.emplace_back(true, std::make_unique<VectorType>());
    return pool.back().second.get();
  }

  void
  free(const VectorType * const v) override
  {
    for(auto & [used, vector] : pool)
      if(vector.get() == v)
      {
        AssertThrow(used, dealii::ExcMessage("Vector freed twice"));
        used = false;
        return;
      }
    AssertThrow(false, dealii::ExcMessage("Vector not allocated by this object"));
  }

private:
  std::vector<std::pair<bool, std::unique_ptr<VectorType>>> pool;
};

template<int dim, typename Number>
class TimeIntBDFConsistentSplittingExtruded : public TimeIntBDF<dim, Number>
{
private:
  using BoostInputArchiveType  = TimeIntBase::BoostInputArchiveType;
  using BoostOutputArchiveType = TimeIntBase::BoostOutputArchiveType;

  typedef TimeIntBDF<dim, Number> Base;

  typedef typename Base::VectorType VectorType;
  using VectorTypeFloat = dealii::LinearAlgebra::distributed::Vector<float>;

  typedef OperatorConsistentSplittingExtruded<dim, Number> Operator;

public:
  TimeIntBDFConsistentSplittingExtruded(
    std::shared_ptr<Operator>                       operator_in,
    std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
    std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
    Parameters const &                              param_in,
    MPI_Comm const &                                mpi_comm_in,
    bool const                                      is_test_in);

  virtual ~TimeIntBDFConsistentSplittingExtruded()
  {
  }

  void
  print_iterations() const final;

  VectorType const &
  get_velocity() const final;

  VectorType const &
  get_velocity_np() const final;

  VectorType const &
  get_pressure() const final;

  VectorType const &
  get_pressure_np() const final;

  double
  calculate_time_step_size() override;

  double
  recalculate_time_step_size() const override;

  void
  write_restart_vectors() const override;

  void
  read_restart_vectors() override;

private:
  void
  allocate_vectors() final;

  void
  setup_derived() final;

  // copy the current solution 'velocity[0]' into 'velocity_np'
  void
  prepare_velocity_for_postprocessing() const final;

  void
  write_vector_norms() const;

  unsigned int
  get_size_velocity() const final;

  unsigned int
  get_size_pressure() const final;

  void
  do_timestep_solve() final;

  void
  prepare_vectors_for_next_timestep() final;

  void
  evaluate_convective_term();

  void
  update_time_integrator_constants() final;

  void
  initialize_current_solution() final;

  void
  initialize_former_multistep_dof_vectors() final;

  void
  initialize_velocity_dbc();

  void
  pressure_step();

  void
  rhs_pressure(VectorType & rhs);

  void
  momentum_step();

  void
  solve_steady_problem() final;

  double
  evaluate_residual();

  VectorType const &
  get_velocity(unsigned int i /* t_{n-i} */) const final;

  VectorType const &
  get_pressure(unsigned int i /* t_{n-i} */) const final;

  void
  set_velocity(VectorType const & velocity, unsigned int const i /* t_{n-i} */) final;

  void
  set_pressure(VectorType const & pressure, unsigned int const i /* t_{n-i} */) final;

  std::shared_ptr<Operator> pde_operator;

  std::vector<VectorType> velocity; // `op_rt` vector

  // MatrixFree vector of the velocity for postprocessing, only up to date
  // after setup and in time steps where the postprocessor reads the velocity,
  // see prepare_velocity_for_postprocessing(); the time integration itself
  // works on 'velocity'
  mutable VectorType velocity_np; // mf vector

  std::vector<VectorTypeFloat> velocity_red;    // `op_rt_float` vector
  std::vector<VectorTypeFloat> velocity_matvec; // `op_rt_float` vector

  VectorType pressure_rhs; // `laplace_op` vector, do not serialize

  // history of the pressure solutions in double precision: rounding the
  // full pressure to single precision changes its residual by about the
  // solver tolerance, which the coefficients of the projection amplify into
  // a floor of the initial residual. pressure[0] holds the current solution
  // p^n, pressure[i] holds p^{n-i}; pressure_step() computes p^{n+1} in
  // pressure.back(), which prepare_vectors_for_next_timestep() moves to the
  // front.
  std::vector<VectorType>      pressure;        // `laplace_op` vector
  std::vector<VectorTypeFloat> pressure_matvec; // `dg_matrix` vector

  // coefficients of the projection of the pressure history and the vectors
  // of CG in single precision in the pressure step
  std::vector<double>     pressure_alpha;
  VectorTypeFloat         pressure_residual_cg;
  VectorTypeFloat         pressure_update_cg;
  std::vector<VectorType> convective_divergence_rhs; // `laplace_op` vector
  std::vector<VectorType> divergences;               // `laplace_op` vector
  std::vector<VectorType> pressure_nbc_rhs;          // vector only living on boundary

  std::shared_ptr<RTOperator::RaviartThomasOperator<dim, Number>>       op_rt;
  std::shared_ptr<RTOperator::RaviartThomasOperator<dim, float>>        op_rt_float;
  std::shared_ptr<LaplaceOperator::LaplaceOperatorDG<dim, Number>>      laplace_op;
  std::shared_ptr<LaplaceOperator::PoissonPreconditionerMG<dim, float>> poisson_preconditioner;
  // diagonals of the mass and Laplace parts of the momentum matrix, stored
  // in BF16 format: they only enter the point-Jacobi preconditioners, which
  // the rounding to at most 2^-8 relative perturbs by a negligible amount
  dealii::AlignedVector<std::uint16_t> diagonal_mass_bf16;
  dealii::AlignedVector<std::uint16_t> diagonal_laplace_bf16;
  // temporary vectors of the conjugate gradient solver for the momentum step
  SeparateVectorMemory<VectorTypeFloat> vector_memory_momentum;
  // Point-Jacobi preconditioner of the momentum step for CG, pointing to the
  // inverse diagonal in BF16 format, stored in the Chebyshev solver if
  // present and in 'momentum_diagonal_bf16' otherwise
  DiagonalPreconditionerBF16           preconditioner_viscous;
  dealii::AlignedVector<std::uint16_t> momentum_diagonal_bf16;
  VectorType                           solution_rt;

  // Right-hand side and residual of the momentum step in double precision.
  // Its content is only needed from the right-hand side computation until
  // it is copied to the single-precision solver vector, the same time window
  // in which the oldest convective term this->vec_convective_term.back() is
  // dead: that one is read for the last time when the right-hand side
  // initializes rhs_rt (entry by entry in place) and overwritten with the
  // new convective term by evaluate_convective_term(). So rhs_rt refers to
  // that vector, unless the convective term is not evaluated, in which case
  // it uses the separate 'rhs_rt_storage'. Note that the vectors in
  // vec_convective_term are rotated by swapping their content, so the
  // reference stays valid.
  VectorType            rhs_rt_storage;
  VectorType &          rhs_rt;
  std::array<double, 6> factors_time_step_mass;

  using ChebyshevSolver =
    PreconditionChebyshevScratch<RTOperator::RaviartThomasOperator<dim, float>>;
  std::shared_ptr<ChebyshevSolver> momentum_solver_chebyshev;
  double                           momentum_sliding_max_eigenvalue;
  // factor between the analytical lower eigenvalue bound and the lower end
  // of the Chebyshev interval, adapted to a target failure rate
  double momentum_min_eigenvalue_factor;
  // number of Chebyshev solves since the last one with evidence for a too
  // narrow interval (solves replaced by CG because of the predicted cost
  // count as solves without evidence), which speeds up the recovery of the
  // factor after a burst of such evidence
  unsigned int momentum_chebyshev_good_streak = 0;
  // slow average of the logarithm of 'momentum_min_eigenvalue_factor' (the
  // mean over the first 1024 updates, then an exponential average with
  // weight 1/1024), the reference level for the faster recovery of the
  // factor after a collapse, and the number of updates
  double       momentum_factor_log_average = 0;
  unsigned int momentum_factor_n_updates   = 0;
  // exponential average and variance of the offset c in the Chebyshev
  // reduction model log(2/reduction) = degree * rate + c, separately for even
  // and odd polynomial degrees (index degree % 2)
  std::array<double, 2>     momentum_chebyshev_offset_mean;
  std::array<double, 2>     momentum_chebyshev_offset_variance;
  std::pair<double, double> momentum_eigenvalue_range_mass;

  // Model of CG for the switch from Chebyshev to CG in the momentum step:
  // exponential average of the observed CG rate log(r_start / r_end) /
  // iterations, multiplied by sqrt(upper eigenvalue / analytical lower
  // bound), so the prediction follows changes of the time step size (zero
  // before the first CG solve)
  double momentum_cg_scaled_rate = 0;
  // cost of a CG iteration (per iteration + 1, to include the setup) over
  // the cost of a Chebyshev iteration, from the times accumulated between
  // the refresh steps (zero before the first estimate), and the
  // accumulated times and iterations of Chebyshev and CG on this process
  double                momentum_cg_cost_ratio    = 0;
  std::array<double, 4> momentum_cost_accumulator = {};
  // exponential average of the selected Chebyshev degree, for the cap of the
  // degree
  double momentum_chebyshev_average_degree = 0;

  // Fraction of Chebyshev solves of the momentum step that the adaptation
  // of the lower end of the interval aims at for solves that fail or show
  // signs of eigenvalues below the interval, see momentum_step()
  static constexpr double chebyshev_target_failure_rate = 0.1;

  // Interval in time steps of the CG solves in place of Chebyshev for new
  // eigenvalue estimates, and the minimal reduction of the residual of
  // these solves (as well as of those at the start and after divergence),
  // to have enough iterations for an estimate
  static constexpr unsigned int chebyshev_refresh_interval      = 128;
  static constexpr double       chebyshev_refresh_min_reduction = 1e-3;

  // Diagnostics of the momentum solver with Chebyshev, accumulated during
  // the run (independent of its length) and printed in print_iterations().
  // One record per time step, see record_momentum_solve().
  struct MomentumSolveRecord
  {
    unsigned int step;
    // Chebyshev solve (degree > 0) and its outcome
    unsigned int degree = 0;
    // estimated number of iterations the final Chebyshev iterate is ahead of
    // the target, log(target / residual) / rate + 1 with the residual before
    // the last iteration (negative: target missed)
    double surplus        = 0;
    double kappa          = 0;
    double factor         = 0;
    double offset         = std::numeric_limits<double>::quiet_NaN();
    bool   accepted       = false; // target missed, but no CG fallback
    bool   fallback       = false; // CG after Chebyshev
    bool   diverged       = false;
    bool   narrow         = false; // evidence for eigenvalues below the interval
    double time_chebyshev = 0;
    // residual of the initial guess over the target residual
    double required_reduction = 0;
    // CG solve after Chebyshev (fallback) or instead of Chebyshev (refresh)
    unsigned int cg_iterations = 0;
    double       time_cg       = 0;
    // smallest Ritz value of a CG solve in place of Chebyshev over the
    // analytical lower bound of the eigenvalues, to compare with 'factor' of
    // the Chebyshev solves (zero if CG did too few iterations)
    double ritz_factor = 0;
    // CG instead of Chebyshev because of the predicted cost, Chebyshev
    // degree limited by the cap, and the predicted CG iterations (0: no
    // prediction)
    bool         switched     = false;
    bool         capped       = false;
    unsigned int predicted_cg = 0;
  };
  void
  record_momentum_solve(const MomentumSolveRecord & record);
  void
  print_chebyshev_statistics() const;

  // sums over a range of time steps, merged pairwise when the number of
  // windows would exceed a fixed limit, so the output stays short
  struct ChebyshevWindow
  {
    unsigned int  first_step = dealii::numbers::invalid_unsigned_int, last_step = 0;
    unsigned int  n_solves = 0, n_accepted = 0, n_fallback = 0, n_diverged = 0, n_narrow = 0;
    unsigned long sum_degree = 0, sum_fallback_cg = 0, sum_wasted = 0;
    double        sum_surplus = 0, sum_log_kappa = 0, sum_log_factor = 0;
    double        time_chebyshev = 0, time_fallback = 0;
    unsigned int  n_refresh      = 0;
    unsigned long sum_refresh_cg = 0;
    double        time_refresh   = 0;
    unsigned int  n_ritz         = 0;
    double        sum_log_ritz   = 0;
    unsigned int  n_switched = 0, n_capped = 0;
    unsigned long sum_switched_cg = 0, sum_switched_predicted = 0;
    double        time_switched = 0;

    void
    merge(const ChebyshevWindow & other);
  };
  std::vector<ChebyshevWindow> chebyshev_windows;
  unsigned int                 chebyshev_window_steps = 128;
  // number of solves and fallbacks by degree, and histogram of the surplus
  std::vector<std::array<unsigned long, 2>>     chebyshev_degree_counts;
  std::array<unsigned long, 7>                  chebyshev_surplus_histogram = {};
  std::array<Utilities::StatisticalQuantity, 2> stat_chebyshev_offset;
  // required reduction of the Chebyshev solves after a step that reached the
  // target (index 0) and after one that missed it without CG (index 1), to
  // see how a miss feeds into the initial guess of the next step
  std::array<Utilities::StatisticalQuantity, 2> stat_chebyshev_reduction_after;
  bool                                          chebyshev_previous_missed = false;

  double factor_cfl;

  // iteration counts and solver info
  Utilities::StatisticalQuantity stat_pressure_iterations;
  Utilities::StatisticalQuantity stat_pressure_rhs_norm;
  Utilities::StatisticalQuantity stat_pressure_residual_start;
  Utilities::StatisticalQuantity stat_pressure_residual_stop;
  Utilities::StatisticalQuantity stat_pressure_time_rhs;
  Utilities::StatisticalQuantity stat_pressure_time_projection;
  Utilities::StatisticalQuantity stat_pressure_time_solve;
  // residual after the first V-cycle relative to the target residual, and
  // the residual reduction of the first V-cycle, plus a histogram of the
  // former (bin limits in pressure_first_vcycle_bins, last bin open)
  Utilities::StatisticalQuantity stat_pressure_first_vcycle_vs_target;
  Utilities::StatisticalQuantity stat_pressure_first_vcycle_reduction;
  // actual residual of the initial guess over the residual of the fit of
  // the projection, which does not see the errors of the previous solves
  Utilities::StatisticalQuantity stat_pressure_initial_vs_fit;
  std::vector<double>            pressure_first_vcycle_bins;
  std::vector<unsigned long>     pressure_first_vcycle_histogram;
  std::vector<double>            pressure_residual_history;

  Utilities::StatisticalQuantity stat_momentum_iterations_cg;
  Utilities::StatisticalQuantity stat_momentum_iterations_cheby;
  Utilities::StatisticalQuantity stat_momentum_iterations_cg_help;
  Utilities::StatisticalQuantity stat_momentum_rhs_norm;
  Utilities::StatisticalQuantity stat_momentum_residual_start;
  Utilities::StatisticalQuantity stat_momentum_residual_stop;
  // sqrt(sum_j c_j^2 r_end(n-1-j)^2) / r_start(n) with the extrapolation
  // factors c_j of the initial guess, see momentum_step()
  Utilities::StatisticalQuantity stat_momentum_solver_error_share;
  std::vector<double>            momentum_residual_end_history;

  // Compute the right-hand side and the residual of the initial guess in
  // extrapolation mode with one cell loop (SolverSettingsExtruded::
  // fused_momentum_rhs). Every 'momentum_rhs_norm_interval' steps, the
  // separate computation updates the norm of the right-hand side
  // 'momentum_rhs_norm_last' used for the solver tolerance. With
  // 'check_fused_momentum_rhs', each fused step is compared against the
  // separate computation.
  bool                           fused_momentum_rhs         = true;
  unsigned int                   momentum_rhs_norm_interval = 16;
  double                         momentum_rhs_norm_last     = 0.;
  bool                           check_fused_momentum_rhs   = false;
  Utilities::StatisticalQuantity stat_momentum_time_rhs;
  Utilities::StatisticalQuantity stat_momentum_time_projection;
  Utilities::StatisticalQuantity stat_momentum_time_dp_residual;
  Utilities::StatisticalQuantity stat_momentum_time_rhs_residual_fused;
  Utilities::StatisticalQuantity stat_momentum_time_solve_chebyshev;
  Utilities::StatisticalQuantity stat_momentum_time_solve_cg;

  // time integrator constants: extrapolation scheme
  ExtrapolationConstants extra_pressure_nbc;
  ExtrapolationConstants extra_pressure_rhs;

  // initial guess for the momentum solver: flag, time step sizes, and constants.
  bool                   momentum_solver_in_extrapolation_mode;
  std::vector<double>    previous_time_steps;
  ExtrapolationConstants extra_initial_guess;

  // Diagnostic of alternative initial guesses for the momentum solver, see
  // initial_guess_diagnostic(): run every 'ig_diagnostic_interval' time
  // steps (0 = disabled, SolverSettingsExtruded::
  // initial_guess_diagnostic_interval), with the last solutions in single
  // precision (newest first) and their times
  void
  initial_guess_diagnostic(std::vector<Number> const & factors_initial_guess,
                           double const                rhs_norm);
  void
  initial_guess_diagnostic_record_solution();

  unsigned int                 ig_diagnostic_interval = 0;
  unsigned int                 ig_diagnostic_n_filled = 0;
  std::vector<VectorTypeFloat> ig_diagnostic_history;
  std::vector<double>          ig_diagnostic_times;
  std::vector<VectorTypeFloat> ig_diagnostic_matvec;
  // per candidate (extrapolation orders 1 to n, projection with 4 to n
  // vectors): ratio of the achieved residual to the one of the current
  // initial guess
  std::vector<Utilities::StatisticalQuantity> ig_diagnostic_ratio;

  // Diagnostic of the accuracy of the extrapolation of velocity and pressure
  // with the BDF extrapolation coefficients: per-cell L2 norms of the
  // difference between the extrapolated and the computed solution, relative
  // to the increment of the step and to the RMS of the field, collected in
  // logarithmic histograms. Called before the history vectors are rotated.
  void
  extrapolation_diagnostic();

  unsigned int                            extrap_diag_interval      = 0;
  unsigned int                            extrap_diag_window        = 100;
  unsigned int                            extrap_diag_dump_interval = 0;
  unsigned int                            extrap_diag_n_samples     = 0;
  unsigned int                            extrap_diag_first_step    = 0;
  std::vector<std::vector<unsigned long>> extrap_diag_histograms;
  std::vector<VectorType>                 extrap_diag_vectors;

  // Comparison of variants of the multigrid cycle of the pressure step on
  // the initial residual of the step, see mg_cycle_diagnostic(): run every
  // 'mg_cycle_diag_interval' time steps (0 = disabled, SolverSettingsExtruded
  // ::mg_cycle_diagnostic_interval), printed by print_mg_cycle_diagnostic()
  void
  mg_cycle_diagnostic(double const target_residual);
  void
  print_mg_cycle_diagnostic() const;

  struct MGCycleRecord
  {
    std::string name;
    // reduction with the step length of CG and with the minimal residual
    // step of GMRES
    double       sum_log_reduction    = 0.;
    double       sum_log_reduction_mr = 0.;
    unsigned int n_samples            = 0;
    // samples reaching the target; for the second cycles only counted for
    // the samples where the first V-cycle misses the target
    unsigned int n_reached = 0;
    double       time      = 0.;
  };
  unsigned int                 mg_cycle_diag_interval = 0;
  unsigned int                 mg_cycle_n_samples     = 0;
  unsigned int                 mg_cycle_n_v_missed    = 0;
  double                       mg_cycle_v_check       = 0.;
  std::vector<MGCycleRecord>   mg_cycle_first;
  std::vector<MGCycleRecord>   mg_cycle_second;
  std::vector<VectorTypeFloat> mg_cycle_vectors;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_DUAL_SPLITTING_H_ \
        */
