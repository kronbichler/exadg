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
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_TEST_CASES_PERIODIC_HILL_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_TEST_CASES_PERIODIC_HILL_H_

// ExaDG
#include <exadg/grid/nested_repartitioning.h>
#include <exadg/utilities/create_directories.h>

// periodic hill application
#include "include/flow_rate_controller.h"
#include "include/manifold.h"
#include "include/postprocessor.h"

namespace ExaDG
{
namespace IncNS
{
/*
 * function to distort the undeformed box grid in
 * [0, length] x [0, height_hill+height_channel_at_hill_top] x [-width, width]
 * by a smooth trigonometric function |f(x)| < 1 that is zero on the boundaries in the
 * respective direction and is scaled with some scaling factor and has `n_periods` periods.
 * Lambda has no effect if `consider_box_distort == false`.
 */
template<int dim>
dealii::Point<dim>
box_distort(dealii::Point<dim> const & point_in,
            bool const                 consider_box_distort,
            double const               length_channel,
            double const               height_hill,
            double const               height_channel_at_hill_top)
{
  dealii::Point<dim> point_out = point_in;

  if(consider_box_distort)
  {
    double const n_periods_length = 2.0;
    double const n_periods_height = 1.0;
    double const scale_length = 0.02 * std::sin(dealii::numbers::PI * point_in[0] / length_channel);
    double const scale_hight  = 0.08 * std::sin(dealii::numbers::PI * (point_in[1] - height_hill) /
                                               height_channel_at_hill_top);

    point_out[0] +=
      length_channel * scale_length *
      std::sin(dealii::numbers::PI * n_periods_length * point_in[1] / height_channel_at_hill_top);
    point_out[1] += height_channel_at_hill_top * scale_hight *
                    std::sin(dealii::numbers::PI * n_periods_height * point_in[0] / length_channel);
  }

  return point_out;
};

/*
 * Initial condition for the velocity for the standard periodic hill benchmark. Quadratic flow
 * profile in upper part of the channel with added Gaussian noise.
 */
template<int dim>
class InitialConditionVelocity : public dealii::Function<dim>
{
public:
  InitialConditionVelocity(double const bulk_velocity,
                           double const height_hill,
                           double const height_channel_at_hill_top)
    : dealii::Function<dim>(dim, 0.0),
      bulk_velocity(bulk_velocity),
      height_hill(height_hill),
      height_channel_at_hill_top(height_channel_at_hill_top)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    // x-velocity
    double result = 0.0;
    if(component == 0)
    {
      // initial conditions
      if(p[1] > height_hill and p[1] < (height_hill + height_channel_at_hill_top))
        result = bulk_velocity * (p[1] - height_hill) *
                 ((height_hill + height_channel_at_hill_top) - p[1]) /
                 std::pow(height_channel_at_hill_top / 2.0, 2.0);

      // add some random perturbations
      result *= (1.0 + 0.1 * (((double)rand() / RAND_MAX - 0.5) / 0.5));
    }

    return result;
  }

private:
  double const bulk_velocity, height_hill, height_channel_at_hill_top;
};

/*
 * The driving force on the right hand side is controlled by the flow rate exiting the domain to
 * achieve the desired target flow rate in the periodic hill benchmark.
 */
template<int dim>
class RightHandSide : public SerializableFunction<dim>
{
public:
  RightHandSide(FlowRateController const & flow_rate_controller)
    : SerializableFunction<dim>(dim), flow_rate_controller(flow_rate_controller)
  {
  }

  double
  value(dealii::Point<dim> const & /*p*/, unsigned int const component = 0) const final
  {
    double result = 0.0;

    // The flow is driven by constant body force in x-direction
    if(component == 0)
    {
      result = flow_rate_controller.get_body_force();
    }

    return result;
  }

  void
  write_restart_data(boost::archive::text_oarchive & archive) const override
  {
    const auto parameters =
      flow_rate_controller.get_parameters_for_serialization(true /* print_parameters */);
    archive & parameters;
  }

  // The information is always read on rank zero and then broadcast to all
  // ranks by the additional function `broadcast_function_parameters()`
  void
  read_restart_data(boost::archive::text_iarchive & archive) override
  {
    // get right data type for parameters by getting (at this point invalid)
    // data from the controller...
    auto parameters =
      flow_rate_controller.get_parameters_for_serialization(false /* print_parameters */);

    // ... and now set the actual parameter as read from the file
    archive & parameters;
    const_cast<FlowRateController &>(flow_rate_controller)
      .set_parameters_from_serialization(parameters, true /* print_parameters */);
  }

  void
  broadcast_function_parameters(const MPI_Comm comm, const unsigned int rank = 0) override
  {
    auto parameters = flow_rate_controller.get_parameters_for_serialization();
    parameters      = dealii::Utilities::MPI::broadcast(comm, parameters, rank);
    const_cast<FlowRateController &>(flow_rate_controller)
      .set_parameters_from_serialization(parameters, false /* print_parameters */);
  }

private:
  FlowRateController const & flow_rate_controller;
};

/*
 * Manufactured solution for incompressible flow of a Newtonian fluid in a channel of height H,
 * width W, and length L, where the convective term may be disabled.
 * u  ... velocity vector
 * p  ... kinematic pressure
 * nu ... kinematic viscosity
 * f  ... body force vector
 *
 * d/dt(u) + (grad(u)) * u + grad(p) - nu * div(grad(u)) = f
 *
 * In 3D, we derive a solution by selecting the stream function
 *
 * psi = cos(a*x) * cos^2(b*y) * cos(c*t),
 *
 * u1 = d/dy psi = - 2 * b * cos(a*x) * cos(b*y) * sin(b*y) * cos(c*t),
 *
 * u2 = -d/dx psi = a * sin(a*x) * cos^2(b*y) * cos(c*t),
 *
 * u3 = 0,
 *
 * p  = cos(a*x) * cos(c*t),
 *
 * where
 *
 * a = 2*pi/L, b = pi/H, c = 2*pi/T, and T is the period of the solution in time.
 *
 * which is periodic in [0, length], i.e., the channel's longitudinal axis, constant in z, and
 * fulfills no-slip conditions at y = +-H/2. This means we have to modify the incoming y coordinate.
 *
 * The force vector follows from the momentum balance equation.
 */
template<int dim>
class ManufacturedSolutionVelocity : public dealii::Function<dim>
{
public:
  ManufacturedSolutionVelocity(double const & height,
                               double const & length,
                               double const & y_shift,
                               double const & time_period)
    : dealii::Function<dim>(dim /* n_components */, 0.0),
      height(height),
      length(length),
      y_shift(y_shift),
      time_period(time_period)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const a = 2.0 * dealii::numbers::PI / length;
    double const b = dealii::numbers::PI / height;
    double const c = 2.0 * dealii::numbers::PI / time_period;

    double const t = this->get_time();
    double const x = p[0];
    // shift incoming y coordinate since channel is not symmetric around 0.
    double const y      = p[1] - y_shift;
    double const sin_ax = std::sin(a * x);
    double const sin_by = std::sin(b * y);
    double const cos_ax = std::cos(a * x);
    double const cos_by = std::cos(b * y);
    double const cos_ct = std::cos(c * t);

    if(component == 0)
      return -2.0 * b * cos_ax * cos_by * sin_by * cos_ct;
    else if(component == 1)
      return a * sin_ax * dealii::Utilities::fixed_power<2>(cos_by) * cos_ct;
    else
      return 0.0;
  }

private:
  double const height;
  double const length;
  double const y_shift;
  double const time_period;
};


template<int dim>
class ManufacturedSolutionPressure : public dealii::Function<dim>
{
public:
  ManufacturedSolutionPressure(double const & length, double const & time_period)
    : dealii::Function<dim>(1, 0.0), length(length), time_period(time_period)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    double const a = 2.0 * dealii::numbers::PI / length;
    double const c = 2.0 * dealii::numbers::PI / time_period;

    double const t      = this->get_time();
    double const x      = p[0];
    double const cos_ax = std::cos(a * x);
    double const cos_ct = std::cos(c * t);

    return cos_ax * cos_ct;
  }

private:
  double const length;
  double const time_period;
};


template<int dim>
class ManufacturedRightHandSide : public dealii::Function<dim>
{
public:
  ManufacturedRightHandSide(bool const     include_convective_term,
                            double const & height,
                            double const & length,
                            double const & y_shift,
                            double const & time_period,
                            double const & kinematic_viscosity)
    : dealii::Function<dim>(dim, 0.0),
      include_convective_term(include_convective_term),
      height(height),
      length(length),
      y_shift(y_shift),
      time_period(time_period),
      kinematic_viscosity(kinematic_viscosity)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    /*
     * The solution laid out above is inserted into the momentum balance
     * equation to derive the vector f on the right-hand side.
     *
     * f = d/dt(u) + (grad(u)) * u + grad(p) - nu * div(grad(u))
     *
     * Note that the solution is constant in z, such that the respective entries in the gradients
     * are empty and we can adapt a case corresponding to a 2D solution.
     */

    if constexpr(dim == 3)
      if(component == 2)
        return 0.0;

    double const a = 2.0 * dealii::numbers::PI / length;
    double const b = dealii::numbers::PI / height;
    double const c = 2.0 * dealii::numbers::PI / time_period;

    double const t = this->get_time();
    double const x = p[0];
    // shift incoming y coordinate since channel is not symmetric around 0.
    double const y      = p[1] - y_shift;
    double const sin_ax = std::sin(a * x);
    double const sin_by = std::sin(b * y);
    double const cos_ax = std::cos(a * x);
    double const cos_by = std::cos(b * y);
    double const sin_ct = std::sin(c * t);
    double const cos_ct = std::cos(c * t);

    double const u1 = -2.0 * b * cos_ax * cos_by * sin_by * cos_ct;

    double const du1_dt = 2.0 * b * cos_ax * cos_by * sin_by * sin_ct * c;
    double const du1_dx = 2.0 * b * a * sin_ax * cos_by * sin_by * cos_ct;
    double const du1_dy = 2.0 * b * b * cos_ax * cos_ct * (sin_by * sin_by - cos_by * cos_by);

    double const du1_dxx = 2.0 * b * a * a * cos_ax * cos_by * sin_by * cos_ct;
    double const du1_dyy = 8.0 * b * b * b * cos_ax * cos_ct * cos_by * sin_by;

    double const u2 = a * sin_ax * dealii::Utilities::fixed_power<2>(cos_by) * cos_ct;

    double const du2_dt = -a * sin_ax * dealii::Utilities::fixed_power<2>(cos_by) * sin_ct * c;
    double const du2_dx = a * a * cos_ax * dealii::Utilities::fixed_power<2>(cos_by) * cos_ct;
    double const du2_dy = -2.0 * a * b * sin_ax * cos_by * sin_by * cos_ct;

    double const du2_dxx = -a * a * a * sin_ax * dealii::Utilities::fixed_power<2>(cos_by) * cos_ct;
    double const du2_dyy = 2.0 * a * b * b * sin_ax * cos_ct * (sin_by * sin_by - cos_by * cos_by);

    // p = cos_ax * cos_ct;
    double const dp_dx = -a * sin_ax * cos_ct;
    double const dp_dy = 0.0;

    dealii::Tensor<2, dim> grad_u;
    grad_u[0][0] = du1_dx;
    grad_u[0][1] = du1_dy;
    grad_u[1][0] = du2_dx;
    grad_u[1][1] = du2_dy;

    dealii::Tensor<1, dim> div_grad_u;
    div_grad_u[0] = du1_dxx + du1_dyy;
    div_grad_u[1] = du2_dxx + du2_dyy;

    // add time derivative terms
    dealii::Tensor<1, dim> rhs;
    rhs[0] += du1_dt;
    rhs[1] += du2_dt;

    // convective term
    if(include_convective_term)
    {
      dealii::Tensor<1, dim> u;
      u[0] = u1;
      u[1] = u2;
      rhs += grad_u * u;
    }

    // pressure gradient
    rhs[0] += dp_dx;
    rhs[1] += dp_dy;

    // viscous term
    rhs -= kinematic_viscosity * div_grad_u;

    return rhs[component];
  }

private:
  bool const   include_convective_term;
  double const height;
  double const length;
  double const y_shift;
  double const time_period;
  double const kinematic_viscosity;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("ConvergenceStudy",
                        convergence_study,
                        "Use a manufactured solution to compute errors, on the box grid or on "
                        "the flattened hill mesh (FlattenHill = true).",
                        dealii::Patterns::Bool());
      prm.add_parameter("TemporalConvergenceStudy",
                        temporal_convergence_study,
                        "Convergence study in time (requires ConvergenceStudy = true): "
                        "constant time step TimeStepSize, refined by RefineTime, and a "
                        "manufactured solution with a period equal to EndTime. Otherwise, a "
                        "spatial study with a solution almost constant in time.",
                        dealii::Patterns::Bool());
      prm.add_parameter("TimeStepSize",
                        time_step_size_multiples,
                        "Time step size of the temporal convergence study in multiples of "
                        "the flow-through time, before refinement by RefineTime.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("FlattenHill",
                        flatten_hill,
                        "Remove the hill from the wall but keep the element distribution of "
                        "the hill mesh (GridDeformationType, GridStretchFactor, "
                        "CoarseMeshRefinements), i.e., a channel with the curved cells of the "
                        "production mesh and walls at y = H and y = H + 2.036 H, where the "
                        "manufactured solution fulfills the no-slip condition.",
                        dealii::Patterns::Bool());
      prm.add_parameter("ConsiderBoxDistort",
                        consider_box_distort,
                        "Set whether to distort the box domain before mapping to the hill.",
                        dealii::Patterns::Bool());
      prm.add_parameter("ConsiderMapping",
                        consider_mapping,
                        "Set whether to map the box domain to form the periodic hill.",
                        dealii::Patterns::Bool());
      prm.add_parameter("WriteRestart",
                        write_restart,
                        "Set whether to write restart files be written",
                        dealii::Patterns::Bool());
      prm.add_parameter("ReadRestart",
                        read_restart,
                        "Set whether to restart the restarted simulation from restart data",
                        dealii::Patterns::Bool());
      prm.add_parameter("RestartDirectory",
                        restart_directory,
                        "Directory with restart data to start the simulation from.");
      prm.add_parameter("RestartIntervalTime",
                        restart_interval_time,
                        "Time between writes of restart data in multiples of flow-through time.",
                        dealii::Patterns::Double());
      prm.add_parameter("RestartIntervalWallTime",
                        restart_interval_wall_time,
                        "Time between writes of restart in terms of the elapsed "
                        "wall clock time of the time stepping in the simulation.",
                        dealii::Patterns::Double());
      prm.add_parameter("TriangulationType", triangulation_type, "Type of triangulation");
      prm.add_parameter("TemporalDiscretization",
                        temporal_discretization,
                        "Temporal discretization");
      prm.add_parameter("SpatialDiscretization", spatial_discretization, "Spatial discretization");
      prm.add_parameter("MomentumLinearSolver",
                        momentum_solver_type,
                        "Iterative solver chosen for the momentum (viscous) solver");
      prm.add_parameter("PressurePoissonRelTol",
                        rel_tol_pressure_poisson,
                        "Relative tolerance of the pressure Poisson solver. A value of 0 "
                        "selects the default (5e-6, or 1e-9 for convergence studies).",
                        dealii::Patterns::Double(0.0, 1.0));
      prm.add_parameter("MomentumRelTol",
                        rel_tol_momentum,
                        "Relative tolerance of the momentum (viscous) solver. A value of 0 "
                        "selects the default (5e-10, or 1e-9 for convergence studies).",
                        dealii::Patterns::Double(0.0, 1.0));
      prm.add_parameter("PressureSmootherPreconditioner",
                        pressure_smoother_preconditioner,
                        "Preconditioner within the Chebyshev smoother on the DG level of the "
                        "pressure multigrid: PointJacobi or BlockJacobi (fast diagonalization "
                        "on a Cartesian surrogate of each cell), only for the extruded schemes");
      prm.add_parameter("IPFactorViscous",
                        ip_factor_viscous,
                        "Factor of the interior penalty parameter of the viscous term.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("Inviscid",
                        inviscid,
                        "Consider inviscid flow, i.e., zero viscosity.",
                        dealii::Patterns::Bool());
      prm.add_parameter("ReynoldsNumber",
                        Re,
                        "Reynolds number (ignored if Inviscid = true)",
                        dealii::Patterns::Double());
      prm.add_parameter("EndTime",
                        end_time_multiples,
                        "End time in multiples of flow-through time.",
                        dealii::Patterns::Double(0.0, 1000.0));
      prm.add_parameter("WallTimeLimit",
                        wall_time_limit,
                        "Set a limit to the total run time of the time loop in the solver. "
                        "Setting this limit can terminate a simulation also when the given "
                        "end time was not yet reached.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("CFL",
                        cfl,
                        "Courant number of the adaptive time step selection.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("MaxTimeSteps",
                        max_time_steps,
                        "Maximum number of time steps of this run (counted from the "
                        "start or the restart).",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("GridDeformationType",
                        grid_deformation_type,
                        "Enum to describe the available types of the hill manifold, "
                        "including a basic tanh profile with GridStretchFactor as well "
                        "as redistributions of elements to place more weight in areas "
                        "with high dissipation rate.");
      prm.add_parameter("GridStretchFactor",
                        grid_stretch_factor,
                        "Factor describing grid stretching in vertical direction.",
                        dealii::Patterns::Double());
      prm.add_parameter("CalculateStatistics",
                        calculate_statistics,
                        "Decides whether statistics are calculated.",
                        dealii::Patterns::Bool());
      prm.add_parameter("SampleStartTime",
                        sample_start_time_multiples,
                        "Start time of sampling in multiples of flow-through time.",
                        dealii::Patterns::Integer(0.0, 1000.0));
      prm.add_parameter("SampleEveryTimeSteps",
                        sample_every_timesteps,
                        "Sample every ... time steps.",
                        dealii::Patterns::Integer(1, 1000));
      prm.add_parameter("PointsPerLine",
                        points_per_line,
                        "Points per line in vertical direction.",
                        dealii::Patterns::Integer(1, 10000));
      prm.add_parameter("SubdirectoryStatisticsData",
                        subdirectory_statistics,
                        "Subdirectory for storing statistical data analysis.");
      prm.add_parameter("CoarseMeshRefinements",
                        coarse_mesh_refinements,
                        "Number of elements in coarse mesh in x,y,z-direction.");
      prm.add_parameter("SemiCoarseningCoarsenCoreSteps",
                        semi_coarsening_coarsen_core_steps,
                        "Number of multigrid levels with semi-coarsening in y direction "
                        "close to the walls on which the cells in the core of the channel "
                        "are additionally coarsened in all directions, giving meshes with "
                        "hanging nodes. At most 2, the number of semi-coarsened levels. "
                        "Needs at least 4 global refinements, otherwise the cells in the "
                        "core are kept.",
                        dealii::Patterns::Integer(0));
    }
    prm.leave_subsection();
  }

private:
  void
  parse_parameters() final
  {
    ApplicationBase<dim, Number>::parse_parameters();

    // The coarse triangulation lives directly in `OutputDirectory`, one level above the
    // "periodic_hill_span_<N>" subfolders, so capture it before `output_parameters.directory`
    // is possibly rewritten to a span subfolder below.
    coarse_triangulation_directory = this->output_parameters.directory;

    // viscosity needs to be recomputed since the parameters inviscid, Re are
    // read from the input file
    viscosity = inviscid ? 0.0 : bulk_velocity * height_hill / Re;

    AssertThrow(convergence_study or not temporal_convergence_study,
                dealii::ExcMessage("TemporalConvergenceStudy requires ConvergenceStudy = true."));
    AssertThrow(convergence_study or not flatten_hill,
                dealii::ExcMessage("FlattenHill is meant for ConvergenceStudy = true."));

    // depend on values defined in input file
    end_time          = end_time_multiples * flow_through_time;

    // Spatial study: the manufactured solution changes little over the short simulated
    // interval, such that the error is dominated by the spatial discretization. Temporal study:
    // one period over the simulated interval.
    time_period = temporal_convergence_study ? end_time : 2.0 * dealii::numbers::PI;
    sample_start_time = double(sample_start_time_multiples) * flow_through_time;
    restart_interval_time = restart_interval_time * flow_through_time;

    // sample end time is equal to end time, which is read from the input file
    sample_end_time = end_time;

    // We recompute the width, since we make it dependent on the number of elements in z direction,
    // or rather, the ratio between elements in x and z direction. A certain minimum width of the
    // domain has to be guaranteed as the flow is in general three-dimensional, which is observed
    // for higher Reynolds numbers.
    double const width_factor = static_cast<double>(coarse_mesh_refinements[2]) /
                                static_cast<double>(coarse_mesh_refinements[0]);
    width_channel = length_channel * (0.5 + 0.5 * (width_factor - 0.5));
    AssertThrow(width_factor > 0.5 - 1e-12,
                dealii::ExcMessage("The width of the channel needs to be at least 4.5 times "
                                   "the height of the hill, i.e., W >= 4.5 * H = 0.5 * L. "
                                   "The selected refinement parameters: [" +
                                   std::to_string(coarse_mesh_refinements[0]) + ", " +
                                   std::to_string(coarse_mesh_refinements[1]) + ", " +
                                   std::to_string(coarse_mesh_refinements[2]) +
                                   "] lead to W = " + std::to_string(width_factor) + " L."));

    // recompute target flow rate as it depends on the width
    target_flow_rate = bulk_velocity * width_channel * height_channel_at_hill_top;

    // finally refresh the flow rate controller
    flow_rate_controller.reset(
      new FlowRateController(bulk_velocity,
                             target_flow_rate,
                             height_hill,
                             start_time,
                             true /* assert_non_matching_parameters_at_restart */));
  }

  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type = ProblemType::Unsteady;
    if(inviscid)
      this->param.equation_type = EquationType::Euler;
    else
      this->param.equation_type = EquationType::NavierStokes;
    this->param.formulation_viscous_term    = FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term = FormulationConvectiveTerm::ConvectiveFormulation;
    this->param.right_hand_side             = true;


    // PHYSICAL QUANTITIES
    this->param.wall_time_limit = wall_time_limit;
    this->param.start_time      = start_time;
    this->param.end_time        = end_time;
    this->param.viscosity       = viscosity;


    // TEMPORAL DISCRETIZATION
    this->param.solver_type                  = SolverType::Unsteady;
    this->param.temporal_discretization      = temporal_discretization;
    this->param.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
    this->param.calculation_of_time_step_size =
      temporal_convergence_study ? TimeStepCalculation::UserSpecified : TimeStepCalculation::CFL;
    this->param.adaptive_time_stepping          = temporal_convergence_study ? false : true;
    this->param.max_velocity                    = bulk_velocity;
    this->param.cfl                             = cfl;
    this->param.max_number_of_time_steps        = max_time_steps;
    this->param.cfl_exponent_fe_degree_velocity = 1.5;
    this->param.time_step_size                  = time_step_size_multiples * flow_through_time;
    this->param.order_time_integrator           = 3;
    this->param.start_with_low_order            = read_restart ? false : true;

    // output of solver information
    this->param.solver_info_data.interval_time =
      temporal_convergence_study ? (end_time - start_time) / 10.0 : flow_through_time / 10.0;

    // SPATIAL DISCRETIZATION
    this->param.spatial_discretization      = spatial_discretization;
    this->param.grid.triangulation_type     = triangulation_type;
    this->param.mapping_degree              = this->param.degree_u;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    this->param.degree_p                    = DegreePressure::MixedOrder;

    // convective term
    this->param.upwind_factor                = 1.0;
    this->param.type_dirichlet_bc_convective = TypeDirichletBCs::Direct;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;
    this->param.IP_factor_viscous      = ip_factor_viscous;

    // pressure level: ApplyZeroMeanValue subtracts the arithmetic mean of the degrees of freedom,
    // which differs from the integral mean on the graded hill mesh, such that the pressure error
    // would level off at a constant offset independent of the resolution. Compare like with like
    // by matching the same discrete mean of the interpolated analytical pressure.
    if(convergence_study)
      this->param.adjust_pressure_level = AdjustPressureLevel::ApplyAnalyticalMeanValue;

    // velocity pressure coupling terms
    this->param.gradp_formulation = FormulationPressureGradientTerm::Weak;
    this->param.divu_formulation  = FormulationVelocityDivergenceTerm::Weak;

    // div-div and continuity penalty
    this->param.use_divergence_penalty        = spatial_discretization == SpatialDiscretization::L2;
    this->param.divergence_penalty_factor     = 1.0e1;
    this->param.use_continuity_penalty        = spatial_discretization == SpatialDiscretization::L2;
    this->param.continuity_penalty_factor     = this->param.divergence_penalty_factor;
    this->param.continuity_penalty_components = ContinuityPenaltyComponents::Normal;
    this->param.apply_penalty_terms_in_postprocessing_step = true;
    this->param.continuity_penalty_use_boundary_data       = true;

    // TURBULENCE
    this->param.turbulence_model_data.is_active        = false;
    this->param.turbulence_model_data.turbulence_model = TurbulenceEddyViscosityModel::Sigma;
    // Smagorinsky: 0.165
    // Vreman: 0.28
    // WALE: 0.50
    // Sigma: 1.35
    this->param.turbulence_model_data.constant = 1.35;

    // RESTART
    this->param.restarted_simulation              = read_restart;
    this->param.restart_data.write_restart        = write_restart;
    this->param.restart_data.write_vectors_to_vtu = false; // this->output_parameters.write;
    this->param.restart_data.interval_time        = restart_interval_time;
    this->param.restart_data.directory_coarse_triangulation = coarse_triangulation_directory;
    this->param.restart_data.directory_read                 = restart_directory;
    this->param.restart_data.directory_write                = this->output_parameters.directory;
    this->param.restart_data.filename            = this->output_parameters.filename + "_restart";
    this->param.restart_data.interval_wall_time  = restart_interval_wall_time;
    this->param.restart_data.interval_time_steps = 1e8;

    // Same `mapping_degree` and spatial resolution are the most stable options for restart,
    // polynomial degree can be varied.
    bool constexpr de_serialize_in_deformed_geometry      = false;
    this->param.restart_data.consider_mapping_write       = de_serialize_in_deformed_geometry;
    this->param.restart_data.consider_mapping_read_source = de_serialize_in_deformed_geometry;
    this->param.restart_data.consider_mapping_read_target = de_serialize_in_deformed_geometry;
    this->param.restart_data.consider_restart_time_in_mesh_movement_function = false;

    this->param.restart_data.solver_data.abs_tol        = 1e-20;
    this->param.restart_data.solver_data.rel_tol        = 1e-12;
    this->param.restart_data.solver_data.max_iter       = 1e3;
    this->param.restart_data.rpe_rtree_level            = 3;
    this->param.restart_data.rpe_tolerance_unit_cell    = 1e-6;
    this->param.restart_data.rpe_enforce_unique_mapping = false;

    // PROJECTION METHODS

    // Linear solver tolerances are stricter for convergence study runs to achieve lower errors.
    double const abs_tol_lin            = convergence_study ? 1.0e-18 : 1.0e-12;
    double const rel_tol_lin_ppe        = convergence_study ? 1.0e-09 : 5.0e-06;
    double const rel_tol_lin_projection = convergence_study ? 1.0e-09 : 1.0e-06;
    double const rel_tol_lin_momentum   = convergence_study ? 1.0e-09 : 5.0e-10;
    double const rel_tol_lin_mass       = convergence_study ? 1.0e-09 : 1.0e-04;

    // pressure Poisson equation
    this->param.solver_data_pressure_poisson =
      SolverData(1000,
                 abs_tol_lin,
                 rel_tol_pressure_poisson > 0.0 ? rel_tol_pressure_poisson : rel_tol_lin_ppe,
                 LinearSolver::CG,
                 100);
    this->param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    this->param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    this->param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      pressure_smoother_preconditioner;
    this->param.multigrid_data_pressure_poisson.coarse_problem.solver =
      MultigridCoarseGridSolver::Chebyshev;
    this->param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;

    // projection step
    this->param.solver_data_projection =
      SolverData(1000, abs_tol_lin, rel_tol_lin_projection, LinearSolver::CG);
    this->param.preconditioner_projection        = PreconditionerProjection::InverseMassMatrix;
    this->param.update_preconditioner_projection = true;


    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    this->param.order_extrapolation_pressure_nbc =
      this->param.order_time_integrator <= 2 ? this->param.order_time_integrator : 2;

    this->param.solver_data_momentum =
      SolverData(1000,
                 abs_tol_lin,
                 rel_tol_momentum > 0.0 ? rel_tol_momentum : rel_tol_lin_momentum,
                 momentum_solver_type);
    this->param.preconditioner_momentum = spatial_discretization == SpatialDiscretization::L2 ?
                                            MomentumPreconditioner::InverseMassMatrix :
                                            MomentumPreconditioner::PointJacobi;

    this->param.inverse_mass_operator.implementation_type = InverseMassType::GlobalKrylovSolver;
    this->param.inverse_mass_operator.preconditioner      = PreconditionerMass::PointJacobi;
    this->param.inverse_mass_operator.solver_data =
      SolverData(1000, abs_tol_lin, rel_tol_lin_mass, LinearSolver::CG);

    // CONSISTENT SPLITTING SCHEME
    this->param.order_extrapolation_pressure_rhs = 2;
    this->param.apply_leray_projection           = true;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    dealii::Point<dim> p_1;
    p_1[0] = 0.;
    p_1[1] = height_hill;
    if(dim == 3)
      p_1[2] = -width_channel / 2.0;

    dealii::Point<dim> p_2;
    p_2[0] = length_channel;
    p_2[1] = height_hill + height_channel_at_hill_top;
    if(dim == 3)
      p_2[2] = width_channel / 2.0;
    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & periodic_face_pairs,
                                                 unsigned int const          global_refinements,
                                                 std::vector<unsigned int> const &
                                                   vector_local_refinements) {
      (void)periodic_face_pairs;
      (void)vector_local_refinements;

      // use 2 cells in x-direction on coarsest grid and 1 cell in y- and z-directions
      std::vector<unsigned int> refinements{
        {coarse_mesh_refinements[0], coarse_mesh_refinements[1], coarse_mesh_refinements[2]}};
      if(dim == 2)
        refinements.resize(2);
      dealii::GridGenerator::subdivided_hyper_rectangle(tria, refinements, p_1, p_2);

      AssertThrow(
        this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
        dealii::ExcMessage(
          "Periodic faces might not be applied correctly for TriangulationType::FullyDistributed. "
          "Try to use another triangulation type, or try to fix these limitations in ExaDG or deal.II."));

      // periodicity in x-direction (add 10 to avoid conflicts with dirichlet boundary, which is
      // 0) make use of the fact that the mesh has only two elements

      // left element
      for(const auto & cell : tria.cell_iterators())
      {
        if(cell->at_boundary(0))
          cell->face(0)->set_all_boundary_ids(0 + 10);
        if(cell->at_boundary(1))
          cell->face(1)->set_all_boundary_ids(1 + 10);

        // periodicity in z-direction
        if(dim == 3)
        {
          // left element
          if(cell->at_boundary(4))
            cell->face(4)->set_all_boundary_ids(2 + 10);
          if(cell->at_boundary(5))
            cell->face(5)->set_all_boundary_ids(3 + 10);
        }
      }

      dealii::GridTools::collect_periodic_faces(tria, 0 + 10, 1 + 10, 0, periodic_face_pairs);
      if(dim == 3)
      {
        dealii::GridTools::collect_periodic_faces(tria, 2 + 10, 3 + 10, 2, periodic_face_pairs);
      }

      tria.add_periodicity(periodic_face_pairs);

      // Save the *coarse* triangulation for later deserialization.
      if(write_restart and this->param.grid.triangulation_type == TriangulationType::Serial)
      {
        save_coarse_triangulation<dim>(this->param.restart_data, tria);
      }

      tria.refine_global(global_refinements);
    };

    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplittingExtruded ||
       this->param.temporal_discretization ==
         TemporalDiscretization::BDFConsistentSplittingExtruded)
      GridUtilities::create_triangulation<dim>(grid,
                                               this->mpi_comm,
                                               this->param.grid,
                                               lambda_create_triangulation,
                                               {} /* no local refinements */);
    else
      GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                              this->mpi_comm,
                                                              this->param.grid,
                                                              this->param.involves_h_multigrid(),
                                                              lambda_create_triangulation,
                                                              {} /* no local refinements */);

    // dummy FE for compatibility with interface of dealii::FEValues
    dealii::FE_Nothing<dim>         dummy_fe;
    dealii::MappingQ1<dim>          mapping_undeformed;
    dealii::FEValues<dim>           fe_values(mapping_undeformed,
                                    dummy_fe,
                                    dealii::QGaussLobatto<dim>(this->param.mapping_degree + 1),
                                    dealii::update_quadrature_points);
    const std::vector<unsigned int> hierarchic_to_lexicographic_numbering =
      dealii::FETools::hierarchic_to_lexicographic_numbering<dim>(this->param.mapping_degree);
    const std::shared_ptr<dealii::ChartManifold<dim>> manifold = get_manifold();

    // The two panels of PeriodicHillManifoldOptimizedMesh are only C^0
    // continuous at x = length_channel / 2, which must hence be an element face
    AssertThrow(not consider_mapping or
                  grid_deformation_type != GridDeformationType::GradedMeshOptimizationShift or
                  (coarse_mesh_refinements[0] % 2 == 0 and not consider_box_distort),
                dealii::ExcMessage("GradedMeshOptimizationShift requires an even number of "
                                   "coarse cells in x-direction and no box distortion."));

    const auto mapping_function_fine =
      [&](typename dealii::Triangulation<dim>::cell_iterator const & cell)
      -> std::vector<dealii::Point<dim>> {
      fe_values.reinit(cell);

      std::vector<dealii::Point<dim>> points_moved(fe_values.n_quadrature_points);
      for(unsigned int i = 0; i < fe_values.n_quadrature_points; ++i)
      {
        // need to adjust for hierarchic numbering of dealii::MappingQCache
        dealii::Point<dim> const point_in_box =
          box_distort(fe_values.quadrature_point(hierarchic_to_lexicographic_numbering[i]),
                      consider_box_distort,
                      length_channel,
                      height_hill,
                      height_channel_at_hill_top);
        if(consider_mapping)
          points_moved[i] = manifold->push_forward(point_in_box);
        else
          points_moved[i] = point_in_box;
      }

      return points_moved;
    };

    // Since we use a distorted mesh, using an anisotropic coarsening (called
    // semi-coarsening in the multigrid literature) will allow us to get a
    // better aspect-ratio cells eventually for multigrid. We hard-code a
    // variant for a particular set of refinements in y-direction: In case the
    // user gives us a mesh with 3 coarse grid cells and we additionally have
    // at least 3 global refinements (giving a multiple of 24 cells in
    // y-direction), we can use the following coarsening steps: 24 -> 18 -> 16
    // cells. The number of coarse cells in x and z direction will not be
    // changed.
    const unsigned int global_refinements = grid.triangulation->n_global_levels() - 1;
    if(coarse_mesh_refinements[1] == 3 && global_refinements >= 3)
    {
      // Coarsening the core of the channel on top of the semi-coarsening
      // gives meshes with hanging nodes, which needs at least 4 global
      // refinements to place the interface between the two regions at
      // element faces on all levels. The core can be coarsened on each of
      // the two semi-coarsened levels created below, which gives the number
      // of times the core is coarsened compared to the fine mesh on the
      // coarser of the two levels.
      const unsigned int n_semi_coarsened_levels = 2;
      AssertThrow(semi_coarsening_coarsen_core_steps <= n_semi_coarsened_levels,
                  dealii::ExcMessage("SemiCoarseningCoarsenCoreSteps = " +
                                     std::to_string(semi_coarsening_coarsen_core_steps) +
                                     " exceeds the number of semi-coarsened levels, " +
                                     std::to_string(n_semi_coarsened_levels)));
      const unsigned int coarsen_core_steps =
        global_refinements >= 4 ? semi_coarsening_coarsen_core_steps : 0;

      // Refine the cells in the region within the given fraction of the
      // channel height from the walls, where the semi-coarsening is
      // applied. The criterion only depends on the y coordinate, such that
      // the refinement is the same on both sides of the periodic boundaries.
      const auto refine_wall_region = [&](dealii::Triangulation<dim> & tria,
                                          const double                 fraction) {
        const double y_low  = p_1[1] + fraction * (p_2[1] - p_1[1]);
        const double y_high = p_2[1] - fraction * (p_2[1] - p_1[1]);
        for(const auto & cell : tria.active_cell_iterators())
          if(cell->is_locally_owned() && (cell->center()[1] < y_low || cell->center()[1] > y_high))
            cell->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      };

      auto tria2 =
        std::make_shared<dealii::parallel::distributed::Triangulation<dim>>(MPI_COMM_WORLD);

      // We will represent the next coarser mesh starting from a base mesh of
      // 9 elements in vertical direction, which will be refined once more to
      // get to 18 cells for the coarsening. Since the 9 mesh elements will be
      // matched with a 12-cell base mesh, and we assumed the fine-level mesh
      // to have started from 3 vertical cells, we need to multiply the x and
      // z refinements by 4 to get the same number of cells.
      std::vector<unsigned int> refinements2{4 * coarse_mesh_refinements[0],
                                             9,
                                             4 * coarse_mesh_refinements[2]};
      dealii::GridGenerator::subdivided_hyper_rectangle(*tria2, refinements2, p_1, p_2);
      for(const auto & cell : tria2->cell_iterators())
      {
        if(cell->at_boundary(0))
          cell->face(0)->set_all_boundary_ids(0 + 10);
        if(cell->at_boundary(1))
          cell->face(1)->set_all_boundary_ids(1 + 10);

        // periodicity in z-direction
        if(dim == 3)
        {
          // left element
          if(cell->at_boundary(4))
            cell->face(4)->set_all_boundary_ids(2 + 10);
          if(cell->at_boundary(5))
            cell->face(5)->set_all_boundary_ids(3 + 10);
        }
      }

      std::vector<
        dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>>
        periodic_face_pairs;
      dealii::GridTools::collect_periodic_faces(*tria2, 0 + 10, 1 + 10, 0, periodic_face_pairs);
      if(dim == 3)
        dealii::GridTools::collect_periodic_faces(*tria2, 2 + 10, 3 + 10, 2, periodic_face_pairs);

      tria2->add_periodicity(periodic_face_pairs);

      // Move vertices to match the anisotropically coarsened cells with the
      // ones on the refined side to actually create a geometric nesting of
      // cells. This is a crucial step, since the 'tria2' object we created
      // here will have a different positioning of most vertices compared to
      // the fine level one. Since the anisotropy will be injected by a
      // mapping rather than represented in the triangulation, the vertex
      // positions in y-direction will here be moved in steps of 2 of the fine
      // mesh, using 3 layers both at the y-bottom and y-top region of 3
      // coarse cells (6 fine cells). On the other hand, the position of the
      // central part will be matched with the fine size.

      // We use a manifold class for this intermediate process because in a
      // massively parallel computation different scenarios may appear in
      // artificial cells, which change during refinement and the associated
      // partitioning.
      {
        const double                       size_y   = (p_2[1] - p_1[1]) / 24;
        const double                       size_y_2 = (p_2[1] - p_1[1]) / 18;
        std::vector<std::array<double, 2>> pieces(4);
        pieces[0] = {{p_1[1], p_1[1]}};
        pieces[1] = {{p_1[1] + 3 * size_y_2, p_1[1] + 6 * size_y}};
        pieces[2] = {{p_1[1] + 15 * size_y_2, p_1[1] + 18 * size_y}};
        pieces[3] = {{p_1[1] + 18 * size_y_2, p_1[1] + 24 * size_y}};
        PiecewiseLinearManifold<dim> manifold_2(pieces);

        for(const dealii::Point<dim> & p : tria2->get_vertices())
          const_cast<dealii::Point<dim> &>(p)[1] = manifold_2.push_forward(p)[1];
        tria2->set_all_manifold_ids(1);
        tria2->set_manifold(1, manifold_2);
      }

      // Apply the remaining refinements and then append this triangulation to
      // the coarse triangulations stored with the grid, which will be used
      // for the multigrid setup. In case the core of the channel should be
      // coarsened, we apply one global refinement less, which coarsens the
      // core by a factor of 2 in all directions compared to the fine mesh,
      // and then refine the cells in the region close to the walls once
      // more, where this gives the cells coarsened only in y direction as
      // described above. The interface between the two regions is at the
      // position 3/18 and 15/18 of the base mesh in y direction, which is a
      // vertex for at least one refinement of the base mesh.
      if(coarsen_core_steps > 0)
      {
        tria2->refine_global(global_refinements - 3);
        refine_wall_region(*tria2, 0.25);
      }
      else
        tria2->refine_global(global_refinements - 2);
      auto mapping2 = std::make_shared<dealii::MappingQCache<dim>>(this->param.mapping_degree);
      mapping2->initialize(*tria2, mapping_function_fine);
      grid.coarse_triangulations.push_back(tria2);
      grid.coarse_mappings.push_back(mapping2);

      // Now to the next round of cells: This time, we target 2 coarse mesh
      // cells with the same refinement applied as for the finest-level grid
      // (i.e., 16 in refined configuration), which will be matched with the
      // 18 cells on the next finer grid level. This means that we only
      // coarsen the 2 cell layers closest to the boundary into 1 layer of
      // cells.
      auto tria3 =
        std::make_shared<dealii::parallel::distributed::Triangulation<dim>>(MPI_COMM_WORLD);
      std::vector<unsigned int> refinements3{coarse_mesh_refinements[0],
                                             2,
                                             coarse_mesh_refinements[2]};
      dealii::GridGenerator::subdivided_hyper_rectangle(*tria3, refinements3, p_1, p_2);
      for(const auto & cell : tria3->cell_iterators())
      {
        if(cell->at_boundary(0))
          cell->face(0)->set_all_boundary_ids(0 + 10);
        if(cell->at_boundary(1))
          cell->face(1)->set_all_boundary_ids(1 + 10);

        // periodicity in z-direction
        if(dim == 3)
        {
          // left element
          if(cell->at_boundary(4))
            cell->face(4)->set_all_boundary_ids(2 + 10);
          if(cell->at_boundary(5))
            cell->face(5)->set_all_boundary_ids(3 + 10);
        }
      }

      periodic_face_pairs.clear();
      dealii::GridTools::collect_periodic_faces(*tria3, 0 + 10, 1 + 10, 0, periodic_face_pairs);
      if(dim == 3)
        dealii::GridTools::collect_periodic_faces(*tria3, 2 + 10, 3 + 10, 2, periodic_face_pairs);

      tria3->add_periodicity(periodic_face_pairs);

      // Move vertices to fit with the next finer mesh: We want to aggregate 2
      // layers of mesh elements closest to the boundary from the previous
      // round into one cell layer.
      {
        const double                       size_y   = (p_2[1] - p_1[1]) / 24;
        const double                       size_y_3 = (p_2[1] - p_1[1]) / 16;
        std::vector<std::array<double, 2>> pieces(6);
        pieces[0] = {{p_1[1], p_1[1]}};
        pieces[1] = {{p_1[1] + size_y_3, p_1[1] + 4 * size_y}};
        pieces[2] = {{p_1[1] + 2 * size_y_3, p_1[1] + 6 * size_y}};
        pieces[3] = {{p_1[1] + 14 * size_y_3, p_1[1] + 18 * size_y}};
        pieces[4] = {{p_1[1] + 15 * size_y_3, p_1[1] + 20 * size_y}};
        pieces[5] = {{p_1[1] + 16 * size_y_3, p_1[1] + 24 * size_y}};
        PiecewiseLinearManifold<dim> manifold_3(pieces);

        for(const dealii::Point<dim> & p : tria3->get_vertices())
          const_cast<dealii::Point<dim> &>(p)[1] = manifold_3.push_forward(p)[1];
        tria3->set_all_manifold_ids(1);
        tria3->set_manifold(1, manifold_3);
      }

      // In case the core should be coarsened, we apply one global
      // refinement less per coarsening step and then refine the cells close
      // to the walls once more per step. Only the layer of cells closest to
      // the wall, below 4/24 of the channel height, is coarsened in y
      // direction compared to the next finer level, so the last refinement
      // is restricted to that layer, whereas the next layer up to 6/24 of
      // the channel height is coarsened in all directions like the core.
      // With one step, the core then exactly matches the one of the next
      // finer level. With two steps, the core and the second layer are
      // coarsened by a factor of 2 in all directions compared to the next
      // finer level, with the second layer refined once from the cells of
      // the core. The positions 2/16 and 14/16 of the base mesh in y
      // direction are vertices for at least 2 refinements of the base mesh,
      // and the positions 1/16 and 15/16 for 3 refinements.
      if(coarsen_core_steps > 0)
      {
        tria3->refine_global(global_refinements - coarsen_core_steps);
        for(unsigned int step = 1; step < coarsen_core_steps; ++step)
          refine_wall_region(*tria3, 0.25);
        refine_wall_region(*tria3, 4. / 24.);
      }
      else
        tria3->refine_global(global_refinements);
      auto mapping3 = std::make_shared<dealii::MappingQCache<dim>>(this->param.mapping_degree);
      mapping3->initialize(*tria3, mapping_function_fine);
      grid.coarse_triangulations.push_back(tria3);
      grid.coarse_mappings.push_back(mapping3);

      // statistics of partitions of the coarse levels aligned with the next
      // finer level, without changing the partitions
      if(this->param.solver_settings_extruded.coarse_partition_dry_run)
      {
        // the degree of the pressure FE levels, transferred in float
        unsigned int const degree_p = this->param.get_degree_p(this->param.degree_u);
        GridUtilities::NestedRepartitioning::print_dry_run<dim>(
          *grid.triangulation,
          {tria2.get(), tria3.get()},
          this->param.solver_settings_extruded.transfer_ranks_per_node,
          dealii::Utilities::fixed_power<dim>(degree_p + 1) * sizeof(float));
      }

      // Repartition the two coarse triangulations such that each cell is
      // owned by the (planned) owner of its first child on the next finer
      // level, optionally balanced within the node, which keeps the data of
      // the anisotropic transfers on the process or node. p4est cannot
      // represent these partitions, so the triangulations are recreated as
      // parallel::fullydistributed::Triangulation. The coarser one keeps its
      // source for the coarsening sequence of the multigrid hierarchy.
      std::string const & partitioning = this->param.solver_settings_extruded.coarse_partitioning;
      if(partitioning != "P4est")
      {
        namespace NR = GridUtilities::NestedRepartitioning;
        NR::NodeLayout const             nodes(this->mpi_comm,
                                   this->param.solver_settings_extruded.transfer_ranks_per_node);
        std::vector<NR::Partition> const partitions =
          NR::compute_partitions<dim>(*grid.triangulation,
                                      {tria2.get(), tria3.get()},
                                      nodes,
                                      partitioning == "InjectionNodeBalance");

        const auto add_periodicity = [](dealii::Triangulation<dim> & tria) {
          std::vector<
            dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>>
            pairs;
          dealii::GridTools::collect_periodic_faces(tria, 0 + 10, 1 + 10, 0, pairs);
          if(dim == 3)
            dealii::GridTools::collect_periodic_faces(tria, 2 + 10, 3 + 10, 2, pairs);
          tria.add_periodicity(pairs);
        };
        unsigned int const index3 = grid.coarse_triangulations.size() - 1;
        for(unsigned int i = 0; i < 2; ++i)
        {
          std::shared_ptr<dealii::Triangulation<dim> const> const source =
            i == 0 ? std::shared_ptr<dealii::Triangulation<dim> const>(tria2) :
                     std::shared_ptr<dealii::Triangulation<dim> const>(tria3);
          auto const tria = NR::create_triangulation<dim>(source,
                                                          partitions[i],
                                                          add_periodicity,
                                                          i == 1 /* keep source */);
          auto       mapping_new =
            std::make_shared<dealii::MappingQCache<dim>>(this->param.mapping_degree);
          mapping_new->initialize(*tria, mapping_function_fine);
          grid.coarse_triangulations[index3 - 1 + i] = tria;
          grid.coarse_mappings[index3 - 1 + i]       = mapping_new;
        }
        if(dealii::Utilities::MPI::this_mpi_process(this->mpi_comm) == 0)
          std::cout << std::endl
                    << "Coarse triangulations of the anisotropic transfers repartitioned: "
                    << partitioning << std::endl;
      }
    }

    // mappings
    AssertThrow(get_element_type(*grid.triangulation) == ElementType::Hypercube,
                dealii::ExcMessage("Only implemented for hypercube elements."));

    const auto mapping_q_cache =
      std::make_shared<dealii::MappingQCache<dim>>(this->param.mapping_degree);
    mapping_q_cache->initialize(*grid.triangulation, mapping_function_fine);

    // capture manifold by value, as the function is stored in the grid
    grid.mapping_function =
      [&, manifold](typename dealii::Triangulation<dim>::cell_iterator const & cell)
      -> std::vector<dealii::Point<dim>> {
      std::vector<dealii::Point<dim>> points_moved(cell->n_vertices());
      for(unsigned int i = 0; i < cell->n_vertices(); ++i)
      {
        // need to adjust for hierarchic numbering of
        // dealii::MappingQCache
        dealii::Point<dim> const point_in_box = box_distort(cell->vertex(i),
                                                            consider_box_distort,
                                                            length_channel,
                                                            height_hill,
                                                            height_channel_at_hill_top);

        if(consider_mapping)
          points_moved[i] = manifold->push_forward(point_in_box);
        else
          points_moved[i] = point_in_box;
      }

      return points_moved;
    };
    const auto mapping_coarse = std::make_shared<dealii::MappingQCache<dim>>(1);
    mapping_coarse->initialize(*grid.triangulation, grid.mapping_function);

    mapping = mapping_q_cache;
    multigrid_mappings =
      std::make_shared<MultigridMappings<dim, Number>>(mapping_q_cache, mapping_coarse);
  }

  void
  set_boundary_descriptor() final
  {
    // set boundary conditions
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // fill boundary descriptor velocity
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));

    // fill boundary descriptor pressure
    this->boundary_descriptor->pressure->neumann_bc.insert(0);
  }

  void
  set_field_functions() final
  {
    if(convergence_study)
    {
      // The manufactured solution vanishes at y = H and y = H + 2.036 H only, i.e., on the box
      // grid or on the mapped hill mesh with the hill removed. The no-slip condition of the
      // production runs (homogeneous Dirichlet, the only option of the extruded H(div) solver)
      // then holds exactly.
      AssertThrow(not consider_mapping or flatten_hill,
                  dealii::ExcMessage("Manufactured solution is defined on the box grid or the "
                                     "flattened hill mesh (FlattenHill = true), cannot consider "
                                     "the mapping to the periodic hill."));

      this->field_functions->initial_solution_velocity.reset(new ManufacturedSolutionVelocity<dim>(
        height_channel_at_hill_top, length_channel, y_shift, time_period));
      this->field_functions->initial_solution_pressure.reset(
        new ManufacturedSolutionPressure<dim>(length_channel, time_period));

      this->field_functions->analytical_solution_pressure.reset(
        new ManufacturedSolutionPressure<dim>(length_channel, time_period));
      this->field_functions->analytical_solution_velocity.reset(
        new ManufacturedSolutionVelocity<dim>(
          height_channel_at_hill_top, length_channel, y_shift, time_period));

      bool const include_convective_term = this->param.equation_type == EquationType::NavierStokes;
      this->field_functions->right_hand_side.reset(
        new ManufacturedRightHandSide<dim>(include_convective_term,
                                           height_channel_at_hill_top,
                                           length_channel,
                                           y_shift,
                                           time_period,
                                           viscosity));
    }
    else
    {
      this->field_functions->initial_solution_velocity.reset(
        new InitialConditionVelocity<dim>(bulk_velocity, height_hill, height_channel_at_hill_top));
      this->field_functions->initial_solution_pressure.reset(
        new dealii::Functions::ZeroFunction<dim>(1));
      this->field_functions->analytical_solution_pressure.reset(
        new dealii::Functions::ZeroFunction<dim>(1));
      this->field_functions->right_hand_side.reset(new RightHandSide<dim>(*flow_rate_controller));
    }
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active  = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time = start_time;
    pp_data.output_data.time_control_data.trigger_interval =
      convergence_study ? (end_time - start_time) / 10.0 : flow_through_time / 5.0;
    pp_data.output_data.directory                 = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename                  = this->output_parameters.filename;
    pp_data.output_data.write_velocity_magnitude  = false;
    pp_data.output_data.write_divergence          = true;
    pp_data.output_data.write_vorticity           = true;
    pp_data.output_data.write_vorticity_magnitude = false;
    pp_data.output_data.write_q_criterion         = true;
    pp_data.output_data.degree                    = this->param.degree_u;
    pp_data.output_data.write_higher_order        = true;
    pp_data.output_data.write_aspect_ratio        = false;
    pp_data.output_data.write_processor_id        = true;

    // calculation of velocity error
    pp_data.error_data_u.time_control_data.is_active  = convergence_study;
    pp_data.error_data_u.time_control_data.start_time = start_time;
    pp_data.error_data_u.time_control_data.trigger_interval =
      convergence_study ? (end_time - start_time) / 10.0 : flow_through_time / 5.0;
    pp_data.error_data_u.analytical_solution.reset(new ManufacturedSolutionVelocity<dim>(
      height_channel_at_hill_top, length_channel, y_shift, time_period));
    pp_data.error_data_u.name                      = "velocity";
    pp_data.error_data_u.compute_convergence_table = convergence_study;
    pp_data.error_data_u.write_errors_to_file      = convergence_study;
    pp_data.error_data_u.calculate_relative_errors = false;
    pp_data.error_data_u.directory                 = this->output_parameters.directory;

    pp_data.error_data_p.time_control_data = pp_data.error_data_u.time_control_data;
    pp_data.error_data_p.time_control_data.trigger_interval =
      convergence_study ? (end_time - start_time) / 10.0 : flow_through_time / 5.0;
    pp_data.error_data_p.analytical_solution.reset(
      new ManufacturedSolutionPressure<dim>(length_channel, time_period));
    pp_data.error_data_p.name                      = "pressure";
    pp_data.error_data_p.compute_convergence_table = convergence_study;
    pp_data.error_data_p.write_errors_to_file      = convergence_study;
    pp_data.error_data_p.calculate_relative_errors = false;
    pp_data.error_data_p.directory                 = this->output_parameters.directory;

    MyPostProcessorData<dim> my_pp_data;
    my_pp_data.pp_data = pp_data;
    my_pp_data.flow_rate_with_matrix_free =
      this->param.temporal_discretization != TemporalDiscretization::BDFConsistentSplittingExtruded;

    // line plot data: calculate statistics along lines

    // Automatic "span" folder handling to chain the line data without
    // manually editing the input file between runs: each run's output is
    // written into a numbered subfolder SUBDIRECTORY_PREFIX + "_span_<N>" of
    // `OutputDirectory`. We scan `OutputDirectory` for existing "span_<N>"
    // folders and write into "periodic_hill_span_<N+1>".
    std::string const span_prefix = "_span_";

    std::optional<unsigned int> const last_span =
      find_last_indexed_subdirectory(this->output_parameters.directory,
                                     subdirectory_statistics + span_prefix,
                                     this->mpi_comm);

    if(last_span.has_value())
      my_pp_data.line_plot_data.directory = this->output_parameters.directory +
                                            subdirectory_statistics + span_prefix +
                                            std::to_string(*last_span + 1) + "/";
    else
      my_pp_data.line_plot_data.directory =
        this->output_parameters.directory + subdirectory_statistics + span_prefix + "0/";

    // mean velocity
    std::shared_ptr<Quantity> quantity_velocity;
    quantity_velocity.reset(new Quantity());
    quantity_velocity->type = QuantityType::Velocity;

    std::shared_ptr<Quantity> quantity_pressure;
    quantity_pressure.reset(new Quantity());
    quantity_pressure->type = QuantityType::Pressure;

    // Reynolds stresses
    std::shared_ptr<Quantity> quantity_reynolds;
    quantity_reynolds.reset(new Quantity());
    quantity_reynolds->type = QuantityType::ReynoldsStresses;

    // dissipation rate epsilon
    auto quantity_dissipation       = std::make_shared<QuantityDissipation<dim>>();
    quantity_dissipation->type      = QuantityType::Dissipation;
    quantity_dissipation->viscosity = viscosity;

    auto quantity_skin_friction_bulk       = std::make_shared<QuantitySkinFriction<dim>>();
    quantity_skin_friction_bulk->type      = QuantityType::SkinFriction;
    quantity_skin_friction_bulk->viscosity = viscosity;
    // dummy directions (never used away from walls)
    quantity_skin_friction_bulk->tangent_vector[0] = 1.0;
    quantity_skin_friction_bulk->normal_vector[1]  = 0.0;

    // lines
    std::shared_ptr<LineHomogeneousAveraging<dim>> vel_0, vel_005, vel_05, vel_1, vel_2, vel_3,
      vel_4, vel_5, vel_6, vel_7, vel_8, vel_85, vel_9, vel_10;
    vel_0.reset(new LineHomogeneousAveraging<dim>());
    vel_005.reset(new LineHomogeneousAveraging<dim>());
    vel_05.reset(new LineHomogeneousAveraging<dim>());
    vel_1.reset(new LineHomogeneousAveraging<dim>());
    vel_2.reset(new LineHomogeneousAveraging<dim>());
    vel_3.reset(new LineHomogeneousAveraging<dim>());
    vel_4.reset(new LineHomogeneousAveraging<dim>());
    vel_5.reset(new LineHomogeneousAveraging<dim>());
    vel_6.reset(new LineHomogeneousAveraging<dim>());
    vel_7.reset(new LineHomogeneousAveraging<dim>());
    vel_8.reset(new LineHomogeneousAveraging<dim>());
    vel_85.reset(new LineHomogeneousAveraging<dim>());
    vel_9.reset(new LineHomogeneousAveraging<dim>());
    vel_10.reset(new LineHomogeneousAveraging<dim>());

    vel_0->average_homogeneous_direction   = true;
    vel_005->average_homogeneous_direction = true;
    vel_05->average_homogeneous_direction  = true;
    vel_1->average_homogeneous_direction   = true;
    vel_2->average_homogeneous_direction   = true;
    vel_3->average_homogeneous_direction   = true;
    vel_4->average_homogeneous_direction   = true;
    vel_5->average_homogeneous_direction   = true;
    vel_6->average_homogeneous_direction   = true;
    vel_7->average_homogeneous_direction   = true;
    vel_8->average_homogeneous_direction   = true;
    vel_85->average_homogeneous_direction  = true;
    vel_9->average_homogeneous_direction   = true;
    vel_10->average_homogeneous_direction  = true;

    vel_0->averaging_direction   = 2;
    vel_005->averaging_direction = 2;
    vel_05->averaging_direction  = 2;
    vel_1->averaging_direction   = 2;
    vel_2->averaging_direction   = 2;
    vel_3->averaging_direction   = 2;
    vel_4->averaging_direction   = 2;
    vel_5->averaging_direction   = 2;
    vel_6->averaging_direction   = 2;
    vel_7->averaging_direction   = 2;
    vel_8->averaging_direction   = 2;
    vel_85->averaging_direction  = 2;
    vel_9->averaging_direction   = 2;
    vel_10->averaging_direction  = 2;

    // begin and end points of all lines
    {
      double constexpr eps     = 1.e-12;
      double const H           = height_hill;
      double const L           = length_channel;
      double const top         = height_hill + height_channel_at_hill_top - eps;
      double const flat_bottom = height_hill + eps;
      vel_0->begin             = dealii::Point<dim>(0.0 * H, H + f(0.0 * H, H, L) + eps, 0);
      vel_0->end               = dealii::Point<dim>(0.0 * H, top, 0);
      vel_005->begin           = dealii::Point<dim>(0.05 * H, H + f(0.05 * H, H, L) + eps, 0);
      vel_005->end             = dealii::Point<dim>(0.05 * H, top, 0);
      vel_05->begin            = dealii::Point<dim>(0.5 * H, H + f(0.5 * H, H, L) + eps, 0);
      vel_05->end              = dealii::Point<dim>(0.5 * H, top, 0);
      vel_1->begin             = dealii::Point<dim>(1 * H, H + f(1 * H, H, L) + eps, 0);
      vel_1->end               = dealii::Point<dim>(1 * H, top, 0);
      vel_2->begin             = dealii::Point<dim>(2 * H, H + f(2 * H, H, L) + eps, 0);
      vel_2->end               = dealii::Point<dim>(2 * H, top, 0);
      vel_3->begin             = dealii::Point<dim>(3 * H, H + f(3 * H, H, L) + eps, 0);
      vel_3->end               = dealii::Point<dim>(3 * H, top, 0);
      vel_4->begin             = dealii::Point<dim>(4 * H, H + f(4 * H, H, L) + eps, 0);
      vel_4->end               = dealii::Point<dim>(4 * H, top, 0);
      vel_5->begin             = dealii::Point<dim>(5 * H, H + f(5 * H, H, L) + eps, 0);
      vel_5->end               = dealii::Point<dim>(5 * H, top, 0);
      vel_6->begin             = dealii::Point<dim>(6 * H, H + f(6 * H, H, L) + eps, 0);
      vel_6->end               = dealii::Point<dim>(6 * H, top, 0);
      vel_7->begin             = dealii::Point<dim>(7 * H, H + f(7 * H, H, L) + eps, 0);
      vel_7->end               = dealii::Point<dim>(7 * H, top, 0);
      vel_8->begin             = dealii::Point<dim>(8 * H, H + f(8 * H, H, L) + eps, 0);
      vel_8->end               = dealii::Point<dim>(8 * H, top, 0);
      vel_85->begin            = dealii::Point<dim>(8.5 * H, H + f(8.5 * H, H, L) + eps, 0);
      vel_85->end              = dealii::Point<dim>(8.5 * H, top, 0);

      vel_9->begin = dealii::Point<dim>(0 * H, top, 0);
      vel_9->end   = dealii::Point<dim>(9 * H, top, 0);

      vel_10->begin    = dealii::Point<dim>(0 * H, flat_bottom, 0);
      vel_10->end      = dealii::Point<dim>(9 * H, flat_bottom, 0);
      vel_10->manifold = get_manifold();
    }

    // set the number of points along the lines
    vel_0->n_points   = points_per_line;
    vel_005->n_points = points_per_line;
    vel_05->n_points  = points_per_line;
    vel_1->n_points   = points_per_line;
    vel_2->n_points   = points_per_line;
    vel_3->n_points   = points_per_line;
    vel_4->n_points   = points_per_line;
    vel_5->n_points   = points_per_line;
    vel_6->n_points   = points_per_line;
    vel_7->n_points   = points_per_line;
    vel_8->n_points   = points_per_line;
    vel_85->n_points  = points_per_line;
    vel_9->n_points   = points_per_line;
    vel_10->n_points  = points_per_line;

    // set the quantities that we want to compute along the lines
    vel_0->quantities.push_back(quantity_velocity);
    vel_0->quantities.push_back(quantity_reynolds);
    vel_0->quantities.push_back(quantity_dissipation);
    vel_0->quantities.push_back(quantity_skin_friction_bulk);
    vel_005->quantities.push_back(quantity_velocity);
    vel_005->quantities.push_back(quantity_reynolds);
    vel_005->quantities.push_back(quantity_dissipation);
    vel_005->quantities.push_back(quantity_skin_friction_bulk);
    vel_05->quantities.push_back(quantity_velocity);
    vel_05->quantities.push_back(quantity_reynolds);
    vel_05->quantities.push_back(quantity_dissipation);
    vel_05->quantities.push_back(quantity_skin_friction_bulk);
    vel_1->quantities.push_back(quantity_velocity);
    vel_1->quantities.push_back(quantity_reynolds);
    vel_1->quantities.push_back(quantity_dissipation);
    vel_1->quantities.push_back(quantity_skin_friction_bulk);
    vel_2->quantities.push_back(quantity_velocity);
    vel_2->quantities.push_back(quantity_reynolds);
    vel_2->quantities.push_back(quantity_dissipation);
    vel_2->quantities.push_back(quantity_skin_friction_bulk);
    vel_3->quantities.push_back(quantity_velocity);
    vel_3->quantities.push_back(quantity_reynolds);
    vel_3->quantities.push_back(quantity_dissipation);
    vel_3->quantities.push_back(quantity_skin_friction_bulk);
    vel_4->quantities.push_back(quantity_velocity);
    vel_4->quantities.push_back(quantity_reynolds);
    vel_4->quantities.push_back(quantity_dissipation);
    vel_4->quantities.push_back(quantity_skin_friction_bulk);
    vel_5->quantities.push_back(quantity_velocity);
    vel_5->quantities.push_back(quantity_reynolds);
    vel_5->quantities.push_back(quantity_dissipation);
    vel_5->quantities.push_back(quantity_skin_friction_bulk);
    vel_6->quantities.push_back(quantity_velocity);
    vel_6->quantities.push_back(quantity_reynolds);
    vel_6->quantities.push_back(quantity_dissipation);
    vel_6->quantities.push_back(quantity_skin_friction_bulk);
    vel_7->quantities.push_back(quantity_velocity);
    vel_7->quantities.push_back(quantity_reynolds);
    vel_7->quantities.push_back(quantity_dissipation);
    vel_7->quantities.push_back(quantity_skin_friction_bulk);
    vel_8->quantities.push_back(quantity_velocity);
    vel_8->quantities.push_back(quantity_reynolds);
    vel_8->quantities.push_back(quantity_dissipation);
    vel_8->quantities.push_back(quantity_skin_friction_bulk);
    vel_85->quantities.push_back(quantity_velocity);
    vel_85->quantities.push_back(quantity_reynolds);
    vel_85->quantities.push_back(quantity_dissipation);
    vel_85->quantities.push_back(quantity_skin_friction_bulk);

    vel_9->quantities.push_back(quantity_velocity);
    vel_9->quantities.push_back(quantity_reynolds);
    vel_9->quantities.push_back(quantity_pressure);
    auto quantity_skin_friction_top               = std::make_shared<QuantitySkinFriction<dim>>();
    quantity_skin_friction_top->tangent_vector[0] = -1;
    quantity_skin_friction_top->normal_vector[1]  = 1;
    quantity_skin_friction_top->viscosity         = viscosity;
    vel_9->quantities.push_back(quantity_skin_friction_top);

    vel_10->quantities.push_back(quantity_velocity);
    vel_10->quantities.push_back(quantity_reynolds);
    vel_10->quantities.push_back(quantity_pressure);
    auto quantity_skin_friction_bottom = std::make_shared<QuantitySkinFriction<dim>>();
    quantity_skin_friction_bottom->tangent_vector[0] = 1;
    quantity_skin_friction_bottom->normal_vector[1]  = -1;
    quantity_skin_friction_bottom->viscosity         = viscosity;
    vel_10->quantities.push_back(quantity_skin_friction_bottom);

    // set line names
    vel_0->name   = this->output_parameters.filename + "_x_0";
    vel_005->name = this->output_parameters.filename + "_x_005";
    vel_05->name  = this->output_parameters.filename + "_x_05";
    vel_1->name   = this->output_parameters.filename + "_x_1";
    vel_2->name   = this->output_parameters.filename + "_x_2";
    vel_3->name   = this->output_parameters.filename + "_x_3";
    vel_4->name   = this->output_parameters.filename + "_x_4";
    vel_5->name   = this->output_parameters.filename + "_x_5";
    vel_6->name   = this->output_parameters.filename + "_x_6";
    vel_7->name   = this->output_parameters.filename + "_x_7";
    vel_8->name   = this->output_parameters.filename + "_x_8";
    vel_85->name  = this->output_parameters.filename + "_x_85";
    vel_9->name   = this->output_parameters.filename + "_top";
    vel_10->name  = this->output_parameters.filename + "_bottom";

    // insert lines
    my_pp_data.line_plot_data.lines.push_back(vel_0);
    my_pp_data.line_plot_data.lines.push_back(vel_005);
    my_pp_data.line_plot_data.lines.push_back(vel_05);
    my_pp_data.line_plot_data.lines.push_back(vel_1);
    my_pp_data.line_plot_data.lines.push_back(vel_2);
    my_pp_data.line_plot_data.lines.push_back(vel_3);
    my_pp_data.line_plot_data.lines.push_back(vel_4);
    my_pp_data.line_plot_data.lines.push_back(vel_5);
    my_pp_data.line_plot_data.lines.push_back(vel_6);
    my_pp_data.line_plot_data.lines.push_back(vel_7);
    my_pp_data.line_plot_data.lines.push_back(vel_8);
    my_pp_data.line_plot_data.lines.push_back(vel_85);
    my_pp_data.line_plot_data.lines.push_back(vel_9);
    my_pp_data.line_plot_data.lines.push_back(vel_10);

    my_pp_data.line_plot_data.time_control_data_statistics.time_control_data.is_active =
      calculate_statistics;
    my_pp_data.line_plot_data.time_control_data_statistics.time_control_data.start_time =
      sample_start_time;
    my_pp_data.line_plot_data.time_control_data_statistics.time_control_data.end_time = end_time;
    my_pp_data.line_plot_data.time_control_data_statistics.time_control_data
      .trigger_every_time_steps = sample_every_timesteps;
    my_pp_data.line_plot_data.time_control_data_statistics
      .write_preliminary_results_every_nth_time_step = sample_every_timesteps * 100;

    // Reset the accumulated time-integral (mean) quantities every time line
    // output is written, so that each set of line-plot files reflects only the
    // time window since the previous write (rather than the running mean since
    // sample_start_time).
    my_pp_data.line_plot_data.reset_integral_on_write = true;

    // Grid-size-dependent quantities do not need to be recomputed/time-averaged
    // every sample when the mesh is static.
    my_pp_data.line_plot_data.ale_formulation = this->param.ale_formulation;

    // statistics on the xy plane, averaged in z-direction, with the same
    // sampling as the line statistics, accumulated over the whole run and
    // written at its end as a single high-order VTU file into the directory
    // of the VTU output, named like the directory of the line statistics
    my_pp_data.plane_data.time_control_data_statistics =
      my_pp_data.line_plot_data.time_control_data_statistics;
    my_pp_data.plane_data.directory = pp_data.output_data.directory;
    {
      std::string statistics_name = my_pp_data.line_plot_data.directory;
      statistics_name.pop_back();
      my_pp_data.plane_data.filename = statistics_name.substr(statistics_name.rfind('/') + 1);
    }
    my_pp_data.plane_data.viscosity = viscosity;

    // calculation of flow rate (use volume-based computation)
    my_pp_data.mean_velocity_data.calculate = true;
    my_pp_data.mean_velocity_data.directory =
      this->output_parameters.directory + subdirectory_statistics;
    my_pp_data.mean_velocity_data.filename = this->output_parameters.filename + "_flow_rate";
    dealii::Tensor<1, dim, double> direction;
    direction[0]                                = 1.0;
    my_pp_data.mean_velocity_data.direction     = direction;
    my_pp_data.mean_velocity_data.write_to_file = true;

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new MyPostProcessor<dim, Number>(
      my_pp_data, this->mpi_comm, length_channel, *flow_rate_controller));

    return pp;
  }

  std::shared_ptr<dealii::ChartManifold<dim>>
  get_manifold() const
  {
    if(grid_deformation_type == GridDeformationType::GradedMeshUniform)
      return std::make_shared<PeriodicHillManifoldTanh<dim>>(height_hill,
                                                             length_channel,
                                                             height_channel_at_hill_top,
                                                             grid_stretch_factor,
                                                             /* manual_trafo */ false,
                                                             flatten_hill ? 0.0 : 1.0);
    else if(grid_deformation_type == GridDeformationType::GradedMeshManualShift)
      return std::make_shared<PeriodicHillManifoldTanh<dim>>(height_hill,
                                                             length_channel,
                                                             height_channel_at_hill_top,
                                                             grid_stretch_factor,
                                                             /* manual_trafo */ true,
                                                             flatten_hill ? 0.0 : 1.0);
    else if(grid_deformation_type == GridDeformationType::GradedMeshOptimizationShift)
      return std::make_shared<PeriodicHillManifoldOptimizedMesh<dim>>(height_hill,
                                                                      length_channel,
                                                                      height_channel_at_hill_top,
                                                                      grid_stretch_factor,
                                                                      flatten_hill ? 0.0 : 1.0);
    else
      AssertThrow(false, dealii::ExcMessage("Unknown mesh deformation type for manifold."));

    return nullptr;
  }

  // Reynolds number, viscosity, bulk velocity

  bool   inviscid = false;
  double Re       = 5600.0; // 700, 1400, 5600, 10595, 19000

  // The undeformed box occupies the region
  // [0, length] x [height_hill, height_hill+height_channel_at_hill_top] x [-width, width],
  // while after applying the mapping, the lower bottom of the box (lying at y = height_hill) is
  // mapped in negative y direction to form the classical periodic hill domain, with the
  // minimum position in y direction being y=0.
  static double constexpr height_hill    = 0.028;
  double width_channel                   = 4.5 * height_hill;
  static double constexpr length_channel = 9.0 * height_hill;
  // Note that the 2.03*6* is not a typo, but matches
  // Breuer et al., 2009, Computers & Fluids, https://doi.org/10.1016/j.compfluid.2008.05.002
  static double constexpr height_channel_at_hill_top = 2.036 * height_hill;
  std::array<unsigned int, 3> coarse_mesh_refinements{{2, 1, 1}};

  // The manufactured solution is defined in a channel domain centered around the origin with
  // respect to the y coordinate. This compensates for the offset of the constructed domain.
  static double constexpr y_shift = height_hill + 0.5 * height_channel_at_hill_top;

  // Activates manufactured solution case on undeformed box grid to compute errors.
  bool convergence_study = false; // read from input file

  // Temporal instead of spatial convergence study, read from input file. The period of the
  // manufactured solution is set in parse_parameters(): one period over the simulated interval
  // for temporal studies, 2 pi (i.e., almost constant over the short interval) otherwise.
  bool   temporal_convergence_study = false;
  double time_period                = 2.0 * dealii::numbers::PI;
  double time_step_size_multiples   = 1.0e-4 / (length_channel / 5.6218);

  // Remove the hill but keep the element distribution of the hill mesh, read from input file.
  bool flatten_hill = false;

  static double constexpr bulk_velocity = 5.6218;
  double target_flow_rate = bulk_velocity * width_channel * height_channel_at_hill_top;
  static double constexpr flow_through_time = length_channel / bulk_velocity;

  // RE_H = u_b * height_hill / nu
  double viscosity = bulk_velocity * height_hill / Re;

  // flow rate controller
  std::shared_ptr<FlowRateController> flow_rate_controller;

  // start and end time
  double const start_time         = 0.0;
  double       end_time_multiples = 10.0;
  double       end_time           = end_time_multiples * flow_through_time;

  double wall_time_limit = std::numeric_limits<double>::max();

  double       cfl            = 0.35;
  unsigned int max_time_steps = std::numeric_limits<int>::max();

  // grid
  bool consider_box_distort = false; // distort the box grid before mapping
  bool consider_mapping     = true;  // map the box to give the classic periodic hill geometry
  GridDeformationType grid_deformation_type = GridDeformationType::GradedMeshUniform;
  double              grid_stretch_factor   = 1.6;

  // number of semi-coarsened multigrid levels on which the core of the
  // channel is coarsened
  unsigned int semi_coarsening_coarsen_core_steps = 1;

  // discretization
  TemporalDiscretization temporal_discretization = TemporalDiscretization::Undefined;
  TriangulationType      triangulation_type      = TriangulationType::Distributed;
  SpatialDiscretization  spatial_discretization  = SpatialDiscretization::L2;
  LinearSolver           momentum_solver_type    = LinearSolver::CG;

  PreconditionerSmoother pressure_smoother_preconditioner = PreconditionerSmoother::BlockJacobi;

  // factor of the interior penalty parameter of the viscous term
  double ip_factor_viscous = 1.0;

  // relative solver tolerances, 0 selects the default
  double rel_tol_pressure_poisson = 0.0;
  double rel_tol_momentum         = 0.0;

  // postprocessing

  // restart
  bool        write_restart              = false;
  bool        read_restart               = false;
  double      restart_interval_time      = 8.0 * flow_through_time;
  double      restart_interval_wall_time = std::numeric_limits<double>::max();
  std::string restart_directory          = "./output/";

  // Coarse triangulation directory above the span folders.
  std::string coarse_triangulation_directory;

  // sampling
  bool         calculate_statistics        = true;
  unsigned int sample_start_time_multiples = 0.0;
  double       sample_start_time      = double(sample_start_time_multiples) * flow_through_time;
  double       sample_end_time        = end_time;
  unsigned int sample_every_timesteps = 1;
  unsigned int points_per_line        = 40;
  std::string  subdirectory_statistics;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_TEST_CASES_PERIODIC_HILL_H_ */
