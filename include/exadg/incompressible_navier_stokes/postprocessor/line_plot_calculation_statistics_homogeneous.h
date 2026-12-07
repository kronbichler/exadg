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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_LINE_PLOT_CALCULATION_STATISTICS_HOMOGENEOUS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_LINE_PLOT_CALCULATION_STATISTICS_HOMOGENEOUS_H_

// C/C++
#include <fstream>

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_point_evaluation.h>
#include <deal.II/non_matching/mapping_info.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/line_plot_data.h>
#include <exadg/postprocessor/time_control.h>

namespace RTOperator
{
template<int, typename>
class RaviartThomasOperator;
}

namespace ExaDG
{
namespace IncNS
{
/*
 * This function calculates statistics along lines over time
 * and one spatial, homogeneous direction (averaging_direction = {0,1,2}), e.g.,
 * in the x-direction with a line in the y-z plane.
 *
 * NOTE: This functionality can only be used for hypercube meshes and for
 * geometries/meshes for which the cells are aligned with the coordinate axis.
 */

template<int dim, typename Number>
class LinePlotCalculatorStatisticsHomogeneous
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef typename std::vector<
    std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator, dealii::Point<dim>>>
    TYPE;

  LinePlotCalculatorStatisticsHomogeneous(dealii::DoFHandler<dim> const & dof_handler_velocity_in,
                                          dealii::DoFHandler<dim> const & dof_handler_pressure_in,
                                          dealii::Mapping<dim> const &    mapping_in,
                                          MPI_Comm const &                mpi_comm_in);

  /**
   * Set up the evaluation. If the velocity is discretized with Raviart-Thomas
   * elements and the constraints of the velocity are given (needed to
   * identify the degrees of freedom on periodic faces), the dissipation is
   * additionally evaluated with the lifted gradient, see the description of
   * setup_lifting().
   */
  void
  setup(LinePlotDataStatistics<dim> const &       data_in,
        dealii::AffineConstraints<Number> const * velocity_constraints = nullptr);

  void
  setup(LinePlotDataStatistics<dim> const &                    data_in,
        RTOperator::RaviartThomasOperator<dim, Number> const & rt_operator,
        dealii::AffineConstraints<Number> const *              velocity_constraints = nullptr);

  void
  evaluate(VectorType const & velocity,
           VectorType const & pressure,
           double const       time,
           double const       dt);

  void
  write_output(double const time);

  TimeControlStatistics time_control_statistics;

private:
  /**
   * This function computes, for every line in the given line plot statistics,
   * whether the given cell intersects with the line and if it does, stores
   * the reference coordinates of the line points on that cell in the
   * cells_and_ref_points data member of this class. The function returns a
   * 'true' value in case any of the points on the lines intersects with the
   * cell and needs the velocity, in order to be able to construct the related
   * solution representation.
   */
  bool
  intersect_lines_with_cell(const typename dealii::DoFHandler<dim>::active_cell_iterator & cell);

  void
  assert_all_line_points_are_found() const;

  /**
   * Tabulate the 1d shape functions to evaluate the Raviart-Thomas velocity
   * in the Gauss points of a cell with read_rt_cell_values().
   */
  void
  fill_rt_shape_values();

  /**
   * Set up the data for the evaluation of the dissipation with the lifted
   * gradient G(u) = grad_h u + R(u) on the cells of the lines requesting
   * QuantityType::Dissipation. The broken gradient grad_h u of the
   * discontinuous (in the tangential components) Raviart-Thomas velocity
   * misses the contributions of the face jumps that the interior penalty
   * discretization of the viscous term contains. The lifting R(u) moves
   * these contributions into the cells. With the central flux u* = {{u}} on
   * interior faces and u* = g = 0 on Dirichlet boundaries, the lifting on
   * cell K is defined as the tensor-valued polynomial of degree k+1 in each
   * coordinate, i.e., the degree of the Raviart-Thomas velocity in its
   * normal direction, with
   *
   *   (R(u), tau)_K = sum_{F in faces(K)} < (u* - u) (x) n, tau >_F
   *
   * for all such tensor polynomials tau. With the Lagrange basis in the
   * Gauss points and the (on affine cells exact) Gauss quadrature, the mass
   * matrix is diagonal, so the lifting at a Gauss point only collects the
   * face contributions of the points on the same line in direction of the
   * face normal. G(u) is the gradient of the primal flux formulation of the
   * interior penalty method, i.e., the gradient that is consistent with the
   * flux u* on faces. Since we do not know whether the full flux is
   * imposed elsewhere (e.g. with non-homogeneous Dirichlet data), all
   * non-periodic boundaries are treated as homogeneous Dirichlet (no-slip)
   * walls.
   */
  void
  setup_lifting(dealii::AffineConstraints<Number> const & constraints);

  /**
   * Check the lifting R(u) computed by compute_lifting_on_cell() against an
   * independent evaluation of the Raviart-Thomas velocity with
   * dealii::FEValues (with more quadrature points) and dealii::FEFaceValues
   * (in the same Gauss points on the faces as the lifting, so that (2) is
   * satisfied up to roundoff also on curved cells, whereas (1) contains the
   * error of the face quadrature on curved cells) for the two identities
   *
   *   (1) int_K (grad_h u + R(u)) dx = int_{dK} u* (x) n ds,
   *   (2) (R(u), l_q)_K = int_{dK} (u* - u) (x) n l_q ds for all Lagrange
   *       polynomials l_q in the Gauss points.
   *
   * The results are accumulated into `result`: [0] maximal relative error
   * of (1) over cells, [1] maximal error of (2), [2] maximum of the right
   * hand side of (2) for scaling, [3] squared L2 norm of R(u), [4] squared
   * L2 norm of grad_h u.
   */
  void
  check_lifting_on_cell(unsigned int const                                  line_index,
                        unsigned int const                                  cell_index_in_line,
                        std::vector<dealii::Tensor<2, dim, Number>> const & lifting,
                        dealii::FEValues<dim> &                             fe_values,
                        dealii::FEFaceValues<dim> &                         fe_face_values,
                        dealii::FEFaceValues<dim> &                         fe_face_values_neighbor,
                        std::array<double, 5> &                             result) const;

  /**
   * Compute the lifting R(u) of the cell with index cell_index_in_line on
   * line line_index in the Gauss points of the cell.
   */
  void
  compute_lifting_on_cell(unsigned int const                            line_index,
                          unsigned int const                            cell_index_in_line,
                          std::vector<dealii::Tensor<2, dim, Number>> & lifting,
                          std::vector<dealii::Tensor<1, dim, Number>> & tmp_neighbor,
                          std::vector<Number> &                         tmp_array,
                          double &                                      max_normal_jump);

  void
  print_headline(std::ofstream & f, unsigned int const number_of_samples) const;

  void
  do_evaluate(VectorType const & velocity,
              VectorType const & pressure,
              double const       time,
              double const       dt);

  void
  average_pressure_for_given_point(VectorType const & pressure,
                                   TYPE const &       vector_cells_and_ref_points,
                                   double &           length_local,
                                   double &           pressure_local);

  void
  do_write_output(double const time) const;

  /**
   * Resets the state of the internal data used for the time-integral (mean)
   * computation, i.e., the sample/time bookkeeping and the accumulated
   * time-integral quantities for all lines. Called from `write_output()` if
   * `data.reset_integral_on_write == true`.
   */
  void
  reset_time_integral_data();

  mutable bool clear_files;

  dealii::DoFHandler<dim> const & dof_handler_velocity;
  dealii::DoFHandler<dim> const & dof_handler_pressure;
  dealii::Mapping<dim> const &    mapping;
  MPI_Comm                        mpi_comm;

  LinePlotDataStatistics<dim> data;

  // Global points
  std::vector<std::vector<dealii::Point<dim>>> global_points;

  // For all lines: list of all relevant cells and list of points in ref
  // coordinates on that cell
  std::vector<std::vector<std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator,
                                    std::vector<std::pair<unsigned int, dealii::Point<dim>>>>>>
    cells_and_ref_points;

  // For all lines: for pressure reference point: list of all relevant cells and
  // points in ref coordinates
  std::vector<std::vector<
    std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator, dealii::Point<dim>>>>
    cells_and_ref_points_ref_pressure;

  // number of samples for averaging in time
  unsigned int number_of_samples;

  // accumulated physical time for time-weighted averaging
  double accumulated_time;

  // time instant of the last call to `do_evaluate()`
  double time_last;

  // homogeneous direction for averaging in space
  unsigned int averaging_direction;

  // We hold for each quantity global vectors for all lines and all points along
  // the lines
  // i) the accumulating time integral of values along the line,
  // ii) instanteneous values of the last processed field, and
  // iii) the instantaneous (not time-integrated) spatial variance of the last
  //      processed field along the homogeneous direction. Since sample points
  //      are not evenly spaced, we use the weighted variance
  //      Var = (1/W) * sum_i w_i (mean - value_i)^2,
  //      W = sum_i w_i,
  //      with w_i the same quadrature/Jacobian weight used for the mean. Since
  //      sum_i w_i*value_i = mean*W by definition of the mean, this yields
  //      Var = <x^2>_z - mean^2, i.e., the weighted second moment minus mean^2.

  // Velocity quantities. Note that the spatial variance of the velocity is not stored
  // separately, since it is identical to the diagonal entries of the Reynolds stresses
  // (`reynolds_last_global[d][d] - velocity_last_global[d] * velocity_last_global[d]`).
  std::vector<std::vector<dealii::Tensor<1, dim, double>>> velocity_time_integral_global;
  std::vector<std::vector<dealii::Tensor<1, dim, double>>> velocity_last_global;

  // Skin Friction quantities
  std::vector<std::vector<double>> wall_shear_time_integral_global;
  std::vector<std::vector<double>> wall_shear_last_global;
  std::vector<std::vector<double>> wall_shear_variance_last_global;

  // Reynolds Stress quantities
  std::vector<std::vector<dealii::SymmetricTensor<2, dim, double>>> reynolds_time_integral_global;
  std::vector<std::vector<dealii::SymmetricTensor<2, dim, double>>> reynolds_last_global;

  // Dissipation quantities
  std::vector<std::vector<double>> dissipation_time_integral_global; // = epsilon
  std::vector<std::vector<double>> dissipation_last_global;          // = epsilon
  std::vector<std::vector<double>> dissipation_variance_last_global; // = epsilon

  // Dissipation computed with the lifted gradient (see setup_lifting())
  std::vector<std::vector<double>> dissipation_lifted_time_integral_global;
  std::vector<std::vector<double>> dissipation_lifted_last_global;

  // Grid size quantities (he)
  std::vector<std::vector<double>> grid_size_time_integral_global; //= he

  // Pressure quantities
  std::vector<std::vector<double>> pressure_time_integral_global;
  std::vector<std::vector<double>> pressure_last_global;
  std::vector<std::vector<double>> pressure_variance_last_global;
  // For all lines
  std::vector<double> reference_pressure_time_integral_global;
  std::vector<double> reference_pressure_last_global;

  // write final output
  bool write_final_output;

  // Jacobians needed for the evaluation of the RT polynomial space on the
  // support points of an FE_DGQ for later evaluation with FE_PointEvaluation.
  dealii::Table<2, dealii::Tensor<2, dim>> jacobians_at_nodal_points;

  // Inverse Jacobians needed for the evaluation of the FE_DGQ representation
  // of the velocity field
  std::vector<dealii::Tensor<2, dim>> inverse_jacobians_on_lines;

  // dof indices on cell for Raviart-Thomas elements
  std::vector<std::array<unsigned int, 2 * dim + 1>> dof_indices_on_cell;

  // tabulated 1D shape data used for evaluation with RT element
  dealii::AlignedVector<dealii::VectorizedArray<Number>> shape_values_eo_n;
  dealii::AlignedVector<dealii::VectorizedArray<Number>> shape_values_eo_t;
  dealii::AlignedVector<Number>                          shape_values_eo_dgq;

  RTOperator::RaviartThomasOperator<dim, Number> const * rt_operator;
  std::vector<std::array<unsigned int, dealii::VectorizedArray<Number>::size()>>
                                                   list_of_cells_to_evaluate;
  dealii::Table<2, dealii::Tensor<1, dim, Number>> evaluated_dg_values_on_cells;
  std::vector<unsigned int>                        active_cell_index_to_evaluate_index;

  // polynomials for FE_DGQ representing Lagrange polynomials in node points
  // of FE_DGQ, which is the basis for the computation along the lines
  std::vector<dealii::Polynomials::Polynomial<double>> polynomials_nodal;

  // evaluator for the pressure
  std::shared_ptr<dealii::FEPointEvaluation<1, dim, dim, Number>>     evaluator_p;
  std::shared_ptr<dealii::NonMatching::MappingInfo<dim, dim, Number>> nonmatching_mapping_info;
  std::vector<unsigned int>                                           pressure_dof_indices_on_cell;

  // Data for the lifted gradient, see setup_lifting(). The geometry data
  // for the faces of a cell is shared between the cells with the same data,
  // i.e., the cells of a column in the averaging direction for extruded
  // meshes.
  struct LiftingGeometry
  {
    // determinant of the Jacobian in the Gauss points of the cell
    std::vector<Number> det_jacobian;

    // For each face and point on face (in lexicographic order of the two
    // tangential coordinates in increasing order), index f * n_face_points +
    // t: Piola transformation J / det(J) of the cell and the neighbor at
    // the matching point, and the area-weighted outer normal vector det(J)
    // J^{-T} n_hat.
    std::vector<dealii::Tensor<2, dim, Number>> piola_cell;
    std::vector<dealii::Tensor<2, dim, Number>> piola_neighbor;
    std::vector<dealii::Tensor<1, dim, Number>> area_normal;

    // index of the matching point on the face of the neighbor
    std::vector<unsigned int> neighbor_point;
  };

  struct LiftingCellData
  {
    // index into lifting_geometry
    unsigned int geometry_index;

    // DoF indices (local indices into velocity_lifting) of the cell
    std::array<unsigned int, 2 * dim + 1> dof_indices;

    // face number of the face of the neighbor that matches the given face,
    // or invalid_unsigned_int at a Dirichlet boundary
    std::array<unsigned int, 2 * dim> neighbor_face;

    // index of the neighbor in the cells of the line, or
    // invalid_unsigned_int if not part of the line
    std::array<unsigned int, 2 * dim> neighbor_in_line;

    // DoF indices of the neighbor, used if not part of the line
    std::array<std::array<unsigned int, 2 * dim + 1>, 2 * dim> neighbor_dof_indices;
  };

  bool                                      lifting_is_set_up;
  dealii::AffineConstraints<Number> const * lifting_constraints;
  std::vector<LiftingGeometry>              lifting_geometry;
  std::vector<std::vector<LiftingCellData>> lifting_cell_data;

  // local indices of the constrained (Dirichlet) DoFs among the locally
  // owned ones, which are set to zero
  std::vector<unsigned int> lifting_constrained_owned_dofs;

  // velocity vector with ghost entries for all cells adjacent to the cells
  // of the lines, in the numbering of dof_handler_velocity
  VectorType velocity_lifting;

  // velocity in reference coordinates in the Gauss points of all cells of
  // the current line
  std::vector<std::vector<dealii::Tensor<1, dim, Number>>> reference_velocity_on_line;

  // values of the 1d Lagrange polynomials in the Gauss points at the points
  // 0 and 1, and the same divided by the Gauss weights
  std::array<std::vector<Number>, 2> lifting_face_values;
  std::array<std::vector<Number>, 2> lifting_face_values_by_weight;

  // maximum normal jump of the velocity, to check the face data on the
  // first sample
  bool checked_normal_jumps;

  // timer results
  double time_all;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_LINE_PLOT_CALCULATION_STATISTICS_HOMOGENEOUS_H_ \
        */
