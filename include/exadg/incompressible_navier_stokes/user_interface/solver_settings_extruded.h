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

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/parameter_handler.h>

#include <iomanip>
#include <sstream>
#include <string>

namespace ExaDG
{
namespace IncNS
{
/**
 * Settings of the solvers of the time integrators on extruded meshes
 * (BDFConsistentSplittingExtruded, and partly BDFDualSplittingExtruded):
 * algorithmic variants, parameters of the smoothers of the pressure
 * multigrid, and options for the communication, diagnostics and checks.
 * They are read from the subsection "SolverSettingsExtruded" of the input
 * file. The defaults are the recommended settings.
 */
struct SolverSettingsExtruded
{
  // --- momentum step ---

  // compute the right-hand side and the residual of the momentum step in one
  // loop
  bool fused_momentum_rhs = true;

  // Lagrange basis in the Gauss points for the pressure (only with
  // BDFConsistentSplittingExtruded), which is collocated with the
  // quadrature of the DG Laplace operator of the pressure Poisson solver,
  // instead of FE_DGQ with Gauss-Lobatto points
  bool pressure_gauss_basis = false;

  // compare the fused right-hand side and residual with the separate
  // computation in each time step (for debugging)
  bool check_fused_momentum_rhs = false;

  // interval of time steps between computations of the norm of the
  // right-hand side of the momentum step for the statistics
  unsigned int momentum_rhs_norm_interval = 16;

  // With the Chebyshev solver for the momentum step: solve with CG instead
  // of Chebyshev when the predicted cost of CG (iterations from the rate of
  // previous CG solves, times the measured cost ratio of a CG and a
  // Chebyshev iteration) is lower than the predicted Chebyshev cost
  bool momentum_cg_switch = true;

  // With the Chebyshev solver for the momentum step: limit the Chebyshev
  // degree to this factor times the average selected degree (at least twice
  // the predicted CG iterations), followed by the CG fallback if the target
  // is missed; 0 disables the limit
  double momentum_chebyshev_cap = 1.5;

  // interval of time steps between diagnostics of the initial guess of the
  // momentum step, 0 to disable
  unsigned int initial_guess_diagnostic_interval = 0;

  // interval of time steps between diagnostics of the accuracy of the
  // extrapolation of velocity and pressure (per-cell histograms of the
  // difference between the extrapolated and the computed solution), 0 to
  // disable
  unsigned int extrapolation_diagnostic_interval = 0;

  // number of diagnostic samples accumulated into one histogram before it is
  // printed
  unsigned int extrapolation_diagnostic_window = 100;

  // interval of time steps between comparisons of variants of the multigrid
  // cycle of the pressure step on the initial residual (W-cycle steps on
  // single levels, partial second cycles), 0 to disable
  unsigned int mg_cycle_diagnostic_interval = 0;

  // level of the pressure multigrid (counted as in the printed timings,
  // the DG level last) with an MPI_Barrier right before its post-smoothing,
  // to separate the imbalance arriving from the coarser levels and the
  // prolongation from the cost of the smoothing; the time in the barrier is
  // recorded separately. -1 to disable
  int mg_barrier_level = -1;

  // interval of pressure multigrid cycles between samples of the arrival
  // times of the phases on all levels (after a barrier at the start of the
  // sampled cycle), printed with the multigrid timings as mean, lateness
  // and spread over the processes, 0 to disable
  unsigned int mg_skew_interval = 0;

  // time steps between per-cell dumps of the extrapolation diagnostic
  // together with the local Courant measures (files courant_<step>_<rank>.txt
  // in the working directory), 0 to disable; only effective at steps where
  // the extrapolation diagnostic runs
  unsigned int extrapolation_diagnostic_dump_interval = 0;

  // exchange the face data of the Raviart-Thomas operator via shared memory
  // within a node
  bool rt_shared_memory = true;

  // --- Chebyshev smoothers of the pressure multigrid ---

  // kind of the Chebyshev polynomials on the DG level and the FE levels:
  // "first", "fourth" or "opt_fourth"
  std::string chebyshev_kind_dg = "first";
  std::string chebyshev_kind_fe = "first";

  // degree on the DG level; 0 selects the default (4 with point Jacobi, 2
  // with block Jacobi up to pressure degree 5 and 3 above)
  unsigned int chebyshev_degree_dg = 0;

  // degree on the FE levels with degree > 1 and point Jacobi
  unsigned int chebyshev_degree_fe = 5;

  // degree on the FE levels of degree 1
  unsigned int chebyshev_degree_linear = 3;

  // degree on the FE levels with block Jacobi
  unsigned int chebyshev_degree_fe_block = 3;

  // smoothing range on the DG level; 0 selects the default (20 with point
  // Jacobi, 6 with block Jacobi)
  double smoothing_range_dg = 0.;

  // smoothing range on the FE levels
  double smoothing_range_fe = 20.;

  // safety factor on the estimate of the largest eigenvalue
  double eigenvalue_factor = 1.05;

  // correction steps of the block-Jacobi inverse on the DG level with the
  // actual cell block
  unsigned int dg_block_iterations = 0;

  // preconditioner of the Chebyshev smoother on the FE levels of degree > 1
  // without hanging nodes: "PointJacobi", "BlockJacobiBasic" (single cells,
  // applied on whole vectors), "PatchBlockJacobiBasic" (patches of 2^dim
  // cells, applied on whole vectors), "BlockJacobi" (single cells,
  // vectorized and embedded in the cell loop)
  std::string fe_smoother_preconditioner = "PointJacobi";

  // with "BlockJacobi" on the FE levels: compute the residual of the blocks
  // of the cell loop from the result of the operator in the scratch array
  // instead of the stored residual
  bool fe_block_from_scratch = false;

  // block Jacobi also on the FE levels with hanging nodes, and the
  // contribution of the finer neighbors to the shared nodes of the faces
  // with hanging nodes in the surrogate, see hanging_block_jacobi_plan.md
  bool fe_block_hanging_levels     = false;
  bool fe_block_hanging_correction = false;

  // x-z patch layout of the finest FE level (operator, block-Jacobi
  // smoother and transfers), used if the mesh and its partition support it,
  // with the DG residual restriction and the prolongation (not fused into
  // the DG smoother) in the order of the FE patch batches, see
  // fe_patch_integration_plan.md
  bool fe_patch_layout = false;

  // vectors of the FE levels without the constrained DoFs (periodicity and
  // hanging nodes), on the levels not next to a transfer of deal.II, see
  // fe_constraint_elimination_plan.md
  bool fe_eliminate_constraints = true;

  // --- communication of the FE levels ---

  // fraction of the interior cell batches run before the cell batches
  // touching ghost entries, to overlap the ghost exchange and the compress
  // with computation; negative for the original order without overlap
  double fe_overlap_split = 0.5;

  // interval of cell batches between calls to MPI_Iprobe to let messages
  // progress during the interior cell batches, 0 to disable
  unsigned int fe_mpi_progress_interval = 16;

  // number the DoFs of the FE levels in the order of the cell loop instead
  // of dealii::DoFRenumbering::matrix_free_data_locality()
  bool fe_loop_order_numbering = false;

  // exchange of the FE levels within the node through shared memory instead
  // of MPI messages; the vectors of the FE levels are then allocated in
  // shared memory. The node can be split into groups of
  // 'transfer_ranks_per_node' processes, as for the transfers.
  bool fe_shared_memory = false;

  // --- transfers of the pressure multigrid ---

  // compute the residual within the restriction on the FE levels
  bool fused_residual_restriction = true;

  // compare the fused residual and restriction with the separate
  // computation at setup (for debugging)
  bool check_fused_residual_restriction = false;

  // prolongate to the DG level within the first product of the DG smoother
  bool fused_dg_prolongation = true;

  // compare the fused DG prolongation with the separate computation at
  // setup (for debugging)
  bool check_fused_dg_prolongation = false;

  // fused DG prolongation per cell batch and lane instead of batches of
  // arbitrary cells ordered by the consumers
  bool dg_prolongation_lane_wise = false;

  // look-ahead in cell batches when filling the batches of the fused DG
  // prolongation
  unsigned int dg_prolongation_lookahead = 2;

  // repetitions of a benchmark of the DG prolongation kernels at setup, 0 to
  // disable
  unsigned int benchmark_dg_prolongation = 0;

  // exchange the data of the anisotropic transfers via shared memory within
  // a node
  bool transfer_shared_memory = true;

  // barrier before each anisotropic transfer, to separate the waiting for
  // late processes in the timings (for profiling)
  bool transfer_profile_barrier = false;

  // emulate nodes of this many processes for the shared memory of the
  // transfers (for testing on a single machine), 0 for the actual nodes
  unsigned int transfer_ranks_per_node = 0;

  // print statistics of coarse-level partitions aligned with the next finer
  // level (injection of the ownership, balanced within the node) at setup,
  // without changing the partitions (applications with nested coarse
  // triangulations only)
  bool coarse_partition_dry_run = false;

  // partition of the nested coarse triangulations of the anisotropic
  // transfers (applications with nested coarse triangulations only):
  // - P4est: the space-filling curve of each triangulation
  // - Injection: each cell owned by the owner of its first child on the next
  //   finer level, such that the transfers move no data between processes
  // - InjectionNodeBalance: Injection, balanced between the processes of
  //   each node, such that the transfers move no data between nodes
  std::string coarse_partitioning = "P4est";

  // run the levels of the pressure multigrid from the polynomial levels on
  // the coarsest triangulation of the anisotropic transfers downwards on
  // fewer ranks, every stride-th rank (stride grows within each node first,
  // keeping all nodes active), such that each active rank has at least this
  // many unknowns; 0 = all ranks on all levels
  double coarse_min_dofs_per_rank = 0;
  // maximum growth factor of the stride from one level to the next coarser
  // one, i.e., the number of ranks whose data a leader receives
  unsigned int coarse_max_fan_in = 8;
  // which ranks remain on the coarse levels, see
  // GridUtilities::NestedRepartitioning::plan_rank_reduction(): Spread (every
  // stride-th rank, all nodes as long as possible), Compact (the lowest
  // ranks), NodeFirst (fewer ranks per node down to coarse_min_ranks_per_node,
  // then removing the high nodes)
  std::string coarse_rank_policy = "Spread";
  // NodeFirst: ranks per node before nodes are removed, 0 = ranks per node
  // divided by coarse_max_fan_in
  unsigned int coarse_min_ranks_per_node = 0;
  // transfers between levels with different partitions below the anisotropic
  // transfers: DealII (deal.II MGTwoLevelTransfer), NestedP (the
  // shared-memory nested transfer for the polynomial steps; the geometric
  // steps of the coarse levels always use deal.II, as the nested transfer
  // locates the coarse cells with a linear mapping, which does not match the
  // children of cells refined along a curved manifold)
  std::string coarse_transfer = "NestedP";

  void
  add_parameters(dealii::ParameterHandler & prm,
                 const std::string &        subsection_name = "SolverSettingsExtruded")
  {
    prm.enter_subsection(subsection_name);
    {
      prm.add_parameter("PressureGaussBasis",
                        pressure_gauss_basis,
                        "Lagrange basis in the Gauss points for the pressure");

      prm.add_parameter("FusedMomentumRhs",
                        fused_momentum_rhs,
                        "Compute right-hand side and residual of the momentum step in one loop");
      prm.add_parameter("CheckFusedMomentumRhs",
                        check_fused_momentum_rhs,
                        "Compare the fused momentum right-hand side with the separate one");
      prm.add_parameter("MomentumRhsNormInterval",
                        momentum_rhs_norm_interval,
                        "Time steps between norms of the momentum right-hand side",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("MomentumCGSwitch",
                        momentum_cg_switch,
                        "Use CG instead of Chebyshev for the momentum step when cheaper");
      prm.add_parameter("MomentumChebyshevCap",
                        momentum_chebyshev_cap,
                        "Limit of the Chebyshev degree relative to the average, 0 = off",
                        dealii::Patterns::Double(0.));
      prm.add_parameter("InitialGuessDiagnosticInterval",
                        initial_guess_diagnostic_interval,
                        "Time steps between diagnostics of the momentum initial guess, 0 = off");
      prm.add_parameter("ExtrapolationDiagnosticInterval",
                        extrapolation_diagnostic_interval,
                        "Time steps between diagnostics of the extrapolation accuracy of "
                        "velocity and pressure, 0 = off");
      prm.add_parameter("MGCycleDiagnosticInterval",
                        mg_cycle_diagnostic_interval,
                        "Time steps between comparisons of multigrid cycle variants of the "
                        "pressure step, 0 = off");
      prm.add_parameter("MGBarrierLevel",
                        mg_barrier_level,
                        "Pressure multigrid level with an MPI_Barrier before its "
                        "post-smoothing (timed separately), -1 = off");
      prm.add_parameter("MGSkewInterval",
                        mg_skew_interval,
                        "Pressure multigrid cycles between samples of the arrival times of "
                        "the phases on all levels, 0 = off");
      prm.add_parameter("ExtrapolationDiagnosticWindow",
                        extrapolation_diagnostic_window,
                        "Diagnostic samples per printed histogram of the extrapolation accuracy",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("ExtrapolationDiagnosticDumpInterval",
                        extrapolation_diagnostic_dump_interval,
                        "Time steps between per-cell dumps of the extrapolation diagnostic and "
                        "local Courant measures, 0 = off");
      prm.add_parameter("RTSharedMemory",
                        rt_shared_memory,
                        "Exchange RT face data via shared memory within a node");

      prm.add_parameter("ChebyshevKindDG",
                        chebyshev_kind_dg,
                        "Chebyshev polynomial kind on the DG level",
                        dealii::Patterns::Selection("first|fourth|opt_fourth"));
      prm.add_parameter("ChebyshevKindFE",
                        chebyshev_kind_fe,
                        "Chebyshev polynomial kind on the FE levels",
                        dealii::Patterns::Selection("first|fourth|opt_fourth"));
      prm.add_parameter("ChebyshevDegreeDG",
                        chebyshev_degree_dg,
                        "Chebyshev degree on the DG level, 0 = default for the preconditioner");
      prm.add_parameter("ChebyshevDegreeFE",
                        chebyshev_degree_fe,
                        "Chebyshev degree on FE levels with degree > 1 and point Jacobi",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("ChebyshevDegreeLinear",
                        chebyshev_degree_linear,
                        "Chebyshev degree on FE levels of degree 1",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("ChebyshevDegreeFEBlock",
                        chebyshev_degree_fe_block,
                        "Chebyshev degree on FE levels with block Jacobi",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("SmoothingRangeDG",
                        smoothing_range_dg,
                        "Smoothing range on the DG level, 0 = default for the preconditioner",
                        dealii::Patterns::Double(0.));
      prm.add_parameter("SmoothingRangeFE",
                        smoothing_range_fe,
                        "Smoothing range on the FE levels",
                        dealii::Patterns::Double(1.));
      prm.add_parameter("EigenvalueFactor",
                        eigenvalue_factor,
                        "Safety factor on the largest eigenvalue estimate",
                        dealii::Patterns::Double(0.));
      prm.add_parameter("DGBlockIterations",
                        dg_block_iterations,
                        "Correction steps of the DG block-Jacobi inverse with the actual block");
      prm.add_parameter(
        "FESmootherPreconditioner",
        fe_smoother_preconditioner,
        "Preconditioner of the smoother on FE levels of degree > 1 without hanging nodes",
        dealii::Patterns::Selection(
          "PointJacobi|BlockJacobiBasic|PatchBlockJacobiBasic|BlockJacobi"));
      prm.add_parameter("FEBlockFromScratch",
                        fe_block_from_scratch,
                        "FE block Jacobi: residual of the blocks from the scratch array");
      prm.add_parameter("FEBlockHangingLevels",
                        fe_block_hanging_levels,
                        "FE block Jacobi also on levels with hanging nodes");
      prm.add_parameter("FEBlockHangingCorrection",
                        fe_block_hanging_correction,
                        "FE block Jacobi on hanging levels: finer neighbors in the surrogate");
      prm.add_parameter("FEEliminateConstraints",
                        fe_eliminate_constraints,
                        "Vectors of the FE levels without the constrained DoFs");
      prm.add_parameter("FEPatchLayout",
                        fe_patch_layout,
                        "x-z patch layout of the finest FE level, if the mesh supports it");

      prm.add_parameter(
        "FEOverlapSplit",
        fe_overlap_split,
        "Fraction of interior cells before the boundary cells, negative = no overlap",
        dealii::Patterns::Double());
      prm.add_parameter("FEMPIProgressInterval",
                        fe_mpi_progress_interval,
                        "Cell batches between MPI_Iprobe calls in the FE products, 0 = off");
      prm.add_parameter("FELoopOrderNumbering",
                        fe_loop_order_numbering,
                        "Number the DoFs of the FE levels in the order of the cell loop");

      prm.add_parameter("FESharedMemory",
                        fe_shared_memory,
                        "Exchange of the FE levels within the node through shared memory");

      prm.add_parameter("FusedResidualRestriction",
                        fused_residual_restriction,
                        "Compute the residual within the restriction on the FE levels");
      prm.add_parameter("CheckFusedResidualRestriction",
                        check_fused_residual_restriction,
                        "Compare the fused residual and restriction with the separate one");
      prm.add_parameter("FusedDGProlongation",
                        fused_dg_prolongation,
                        "Prolongate to the DG level within the first DG smoother product");
      prm.add_parameter("CheckFusedDGProlongation",
                        check_fused_dg_prolongation,
                        "Compare the fused DG prolongation with the separate one");
      prm.add_parameter("DGProlongationLaneWise",
                        dg_prolongation_lane_wise,
                        "Fused DG prolongation per cell batch and lane");
      prm.add_parameter("DGProlongationLookahead",
                        dg_prolongation_lookahead,
                        "Look-ahead in cell batches for the fused DG prolongation batches");
      prm.add_parameter("BenchmarkDGProlongation",
                        benchmark_dg_prolongation,
                        "Repetitions of a benchmark of the DG prolongation kernels, 0 = off");
      prm.add_parameter("TransferSharedMemory",
                        transfer_shared_memory,
                        "Exchange the data of the anisotropic transfers via shared memory");
      prm.add_parameter("TransferProfileBarrier",
                        transfer_profile_barrier,
                        "Barrier before each anisotropic transfer (profiling)");
      prm.add_parameter("TransferRanksPerNode",
                        transfer_ranks_per_node,
                        "Emulated processes per node for the transfers and the shared-memory "
                        "exchange of the FE levels, 0 = actual nodes");
      prm.add_parameter("CoarsePartitionDryRun",
                        coarse_partition_dry_run,
                        "Print statistics of coarse partitions aligned with the finer level");
      prm.add_parameter("CoarsePartitioning",
                        coarse_partitioning,
                        "Partition of the nested coarse triangulations: space-filling curve, "
                        "owner of the first child, or the latter balanced within the node",
                        dealii::Patterns::Selection("P4est|Injection|InjectionNodeBalance"));
      prm.add_parameter("CoarseMinDoFsPerRank",
                        coarse_min_dofs_per_rank,
                        "Minimum unknowns per active rank on the coarse multigrid levels, "
                        "0 = all ranks",
                        dealii::Patterns::Double(0));
      prm.add_parameter("CoarseMaxFanIn",
                        coarse_max_fan_in,
                        "Maximum number of ranks merged into one from a level to the next "
                        "coarser one",
                        dealii::Patterns::Integer(2));
      prm.add_parameter("CoarseRankPolicy",
                        coarse_rank_policy,
                        "Which ranks remain on the coarse levels",
                        dealii::Patterns::Selection("Spread|Compact|NodeFirst"));
      prm.add_parameter("CoarseMinRanksPerNode",
                        coarse_min_ranks_per_node,
                        "NodeFirst: ranks per node before nodes are removed, 0 = ranks per node "
                        "divided by CoarseMaxFanIn",
                        dealii::Patterns::Integer(0));
      prm.add_parameter("CoarseTransfer",
                        coarse_transfer,
                        "Transfer between levels with different partitions below the "
                        "anisotropic transfers",
                        dealii::Patterns::Selection("DealII|NestedP"));
    }
    prm.leave_subsection();
  }

  void
  print(dealii::ConditionalOStream const & pcout) const
  {
    const auto str = [](const auto & value) {
      std::ostringstream stream;
      stream << std::boolalpha << value;
      return stream.str();
    };
    const auto line = [&](const std::string & name, const std::string & value) {
      pcout << "  " << std::left << std::setw(43) << name << value << std::endl;
    };
    pcout << std::endl << "Solver settings for extruded meshes:" << std::endl;
    line("Pressure Gauss basis:", str(pressure_gauss_basis));
    line("Fused momentum rhs:", str(fused_momentum_rhs));
    line("Check fused momentum rhs:", str(check_fused_momentum_rhs));
    line("Momentum rhs norm interval:", str(momentum_rhs_norm_interval));
    line("Momentum CG switch / Chebyshev cap:",
         str(momentum_cg_switch) + " / " + str(momentum_chebyshev_cap));
    line("Initial guess diagnostic interval:", str(initial_guess_diagnostic_interval));
    line("MG cycle diagnostic interval:", str(mg_cycle_diagnostic_interval));
    line("MG barrier level (post-smoothing):", str(mg_barrier_level));
    line("MG skew sample interval:", str(mg_skew_interval));
    line("Extrapolation diagnostic interval/window:",
         str(extrapolation_diagnostic_interval) + " / " + str(extrapolation_diagnostic_window) +
           " / dump " + str(extrapolation_diagnostic_dump_interval));
    line("RT shared memory:", str(rt_shared_memory));
    line("Chebyshev kind DG / FE:", chebyshev_kind_dg + " / " + chebyshev_kind_fe);
    line("Chebyshev degree DG (0 = default):", str(chebyshev_degree_dg));
    line("Chebyshev degree FE / linear / FE block:",
         str(chebyshev_degree_fe) + " / " + str(chebyshev_degree_linear) + " / " +
           str(chebyshev_degree_fe_block));
    line("Smoothing range DG (0 = default) / FE:",
         str(smoothing_range_dg) + " / " + str(smoothing_range_fe));
    line("Eigenvalue factor:", str(eigenvalue_factor));
    line("DG block iterations:", str(dg_block_iterations));
    line("FE smoother preconditioner:", fe_smoother_preconditioner);
    line("FE block from scratch:", str(fe_block_from_scratch));
    line("FE block hanging levels / correction:",
         str(fe_block_hanging_levels) + " / " + str(fe_block_hanging_correction));
    line("FE patch layout:", str(fe_patch_layout));
    line("FE eliminate constraints:", str(fe_eliminate_constraints));
    line("FE overlap split:", str(fe_overlap_split));
    line("FE MPI progress interval:", str(fe_mpi_progress_interval));
    line("FE loop order numbering:", str(fe_loop_order_numbering));
    line("FE shared memory:", str(fe_shared_memory));
    line("Fused residual restriction / check:",
         str(fused_residual_restriction) + " / " + str(check_fused_residual_restriction));
    line("Fused DG prolongation / check:",
         str(fused_dg_prolongation) + " / " + str(check_fused_dg_prolongation));
    line("DG prolongation lane-wise / look-ahead:",
         str(dg_prolongation_lane_wise) + " / " + str(dg_prolongation_lookahead));
    line("Benchmark DG prolongation:", str(benchmark_dg_prolongation));
    line("Transfer shared memory / barrier / ranks:",
         str(transfer_shared_memory) + " / " + str(transfer_profile_barrier) + " / " +
           str(transfer_ranks_per_node));
    line("Coarse partition dry run:", str(coarse_partition_dry_run));
    line("Coarse partitioning:", coarse_partitioning);
    line("Coarse min DoFs per rank / max fan-in:",
         str(coarse_min_dofs_per_rank) + " / " + str(coarse_max_fan_in));
    line("Coarse rank policy / min ranks per node:",
         coarse_rank_policy + " / " + str(coarse_min_ranks_per_node));
    line("Coarse transfer:", coarse_transfer);
  }
};

} // namespace IncNS
} // namespace ExaDG
