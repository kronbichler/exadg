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
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_PLANE_STATISTICS_CALCULATOR_EXTRUDED_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_PLANE_STATISTICS_CALCULATOR_EXTRUDED_H_

// C/C++
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/postprocessor/time_control_statistics.h>
#include <exadg/utilities/print_functions.h>

namespace RTOperator
{
template<int, typename>
class RaviartThomasOperator;
}

namespace ExaDG
{
namespace IncNS
{
struct PlaneStatisticsData
{
  void
  print(dealii::ConditionalOStream & pcout) const
  {
    if(time_control_data_statistics.time_control_data.is_active)
    {
      pcout << std::endl << "  Plane statistics (averaged in z-direction):" << std::endl;
      time_control_data_statistics.print(pcout, true /*unsteady*/);
      print_parameter(pcout, "Directory", directory);
      print_parameter(pcout, "Filename", filename);
      print_parameter(pcout, "Kinematic viscosity", viscosity);
    }
  }

  TimeControlDataStatistics time_control_data_statistics;

  // The output is written to the files directory + filename + ".vtu" and
  // directory + filename + ".txt"
  std::string directory = "output/";
  std::string filename  = "plane_statistics";

  // kinematic viscosity for the dissipation
  double viscosity = 0.;
};

/**
 * Statistics of the velocity, averaged in time and in the z-direction, on the
 * xy projection of an extruded mesh, i.e., a mesh created by extrusion of a 2D
 * mesh in z-direction with isotropic refinement (possibly adaptive in xy,
 * uniform in z) and a mapping that does not depend on z. The cells with the
 * same xy projection form a column, and the averaged quantities on a column are
 * represented by a polynomial of degree k+1 (the degree of the Raviart-Thomas
 * velocity in normal direction) in the (k+2)^2 Gauss points of the projection.
 * Since the xy coordinates of a point only depend on the reference coordinates
 * in xy of the cell, the average in z-direction is computed by the Gauss
 * quadrature in z-direction on each cell of the column, which is exact for the
 * velocity and its products.
 *
 * Besides the mean velocity and the Reynolds stresses, the output contains the
 * turbulent kinetic energy k, the invariants (xi, eta) of the anisotropy
 * tensor b_ij = R_ij / (2k) - delta_ij / 3 for the Lumley triangle (6 eta^2 =
 * b_ij b_ij, 6 xi^3 = b_ij b_jk b_ki), the correlation coefficient of u' and
 * v', the triple correlations <u_i'u_j'u_k'>, the mean velocity gradient
 * <grad u> with the mean vorticity in z-direction, the production of k,
 * P = -R_ij <du_i/dx_j>, the dissipation of k, epsilon = 2 nu (<S:S> -
 * <S>:<S>) with the symmetric gradient S, the Kolmogorov length eta_K =
 * (nu^3/epsilon)^(1/4) and the resolution h / ((k+1) eta_K) with the cell size
 * h = det(J)^(1/3) of the mapping and the polynomial degree k. The velocity
 * gradient is computed by differentiating the interpolant of the velocity in
 * the Gauss points of each cell, like in the line statistics.
 *
 * Each column is handled by a 'home' process determined by a hash of the
 * column, which receives the partial sums of all processes holding cells of
 * the column when output is written, and writes the column as a high-order
 * (Lagrange) cell into a single VTU file written by all processes with MPI
 * I/O. The time integrals are accumulated over the whole run and written once
 * by write_output(), typically at the end of the run. The output contains the time and z-averaged
 * velocity <u>, the rms values of the velocity fluctuations
 * sqrt(<u_i u_i> - <u_i>^2), and the Reynolds stresses <u_i'u_j'> =
 * <u_i u_j> - <u_i><u_j>. The Reynolds stresses are computed in the Gauss
 * points and then interpolated to the output points, because the
 * interpolation error of <u_i u_j> would dominate the small difference to
 * <u_i><u_j>. A text file with the same name contains the number of samples
 * and the time span T_k, such that the files of several runs k can be
 * combined point by point, with weights w_k = T_k / sum_l T_l:
 *   <u_i> = sum_k w_k <u_i>_k,
 *   R_ij  = sum_k w_k (R_ij,k + (<u_i>_k - <u_i>)(<u_j>_k - <u_j>)).
 */
template<int dim, typename Number>
class PlaneStatisticsCalculatorExtruded
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  PlaneStatisticsCalculatorExtruded(dealii::DoFHandler<dim> const & dof_handler_velocity,
                                    dealii::Mapping<dim> const &    mapping,
                                    MPI_Comm const &                mpi_comm);

  void
  setup(PlaneStatisticsData const &                            data,
        RTOperator::RaviartThomasOperator<dim, Number> const & rt_operator);

  void
  evaluate(VectorType const & velocity, double const time, double const time_step_size);

  void
  write_output(double const time);

  TimeControlStatistics time_control_statistics;

private:
  // Key of a column: index of the coarse cell in the xy plane and the level
  // in the upper bits of the first entry, and the path of child indices in
  // the xy plane (2 bits per level) in the second entry.
  typedef std::array<std::uint64_t, 2> ColumnKey;

  unsigned int
  get_home_rank(ColumnKey const & key) const;

  dealii::DoFHandler<dim> const & dof_handler_velocity;
  dealii::Mapping<dim> const &    mapping;
  MPI_Comm const                  mpi_comm;

  PlaneStatisticsData data;

  RTOperator::RaviartThomasOperator<dim, Number> const * rt_operator;

  // number of Gauss points per direction
  unsigned int n_points_1d;

  // Gauss weights in z-direction
  std::vector<double> weights_z;

  // derivatives of the Lagrange polynomials in the Gauss points, evaluated in
  // the Gauss points, index [point * n_points_1d + polynomial]
  std::vector<Number> derivative_matrix;

  // values of the Lagrange polynomials in the Gauss points at the
  // equidistant output points, index [output_point][gauss_point]
  std::vector<std::vector<double>> interpolation_to_output;

  // For each cell batch and lane of the Raviart-Thomas operator: index of the
  // local column (or invalid_unsigned_int), and the extent of the cell in
  // z-direction
  std::vector<std::vector<std::pair<unsigned int, double>>> cell_to_column;

  // Inverse of the Jacobian of the mapping in the xy plane in the Gauss
  // points of the local columns, 4 entries per point
  std::vector<double> local_inverse_jacobians;

  // Locally accumulated time integrals of the columns this process has cells
  // of: for each column, n_points_1d^2 points with 3 velocity components and
  // 6 second moments, 10 third moments, 9 velocity gradient entries and the
  // square of the symmetric gradient
  std::vector<double> local_sums;

  // Local columns sorted by their home process, in the order of the data
  // sent to it
  std::map<unsigned int, std::vector<unsigned int>> local_columns_by_home;

  // Data of the columns of which this process is home: the indices of the
  // home columns of the data received from each process, the length of the
  // columns in z-direction, and the physical xy coordinates of the output
  // points together with the cell size there
  std::map<unsigned int, std::vector<unsigned int>> home_columns_by_source;
  std::vector<double>                               home_column_length;
  std::vector<std::vector<dealii::Point<2>>>        home_output_points;
  std::vector<std::vector<double>>                  home_output_cell_size;

  unsigned int number_of_samples;
  double       accumulated_time;
  double       time_last;
  double       time_all;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_POSTPROCESSOR_PLANE_STATISTICS_CALCULATOR_EXTRUDED_H_ \
        */
