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

// C/C++
#include <cmath>
#include <fstream>
#include <iomanip>

// deal.II
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/timer.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/plane_statistics_calculator_extruded.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator_rt.h>
#include <exadg/utilities/create_directories.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
// Interface to write a given list of patches with the output functions of
// deal.II
class PatchWriter : public dealii::DataOutInterface<2, 3>
{
public:
  std::vector<dealii::DataOutBase::Patch<2, 3>> patches;
  std::vector<std::string>                      names;
  std::vector<std::tuple<unsigned int,
                         unsigned int,
                         std::string,
                         dealii::DataComponentInterpretation::DataComponentInterpretation>>
    ranges;

protected:
  std::vector<dealii::DataOutBase::Patch<2, 3>> const &
  get_patches() const override
  {
    return patches;
  }

  std::vector<std::string>
  get_dataset_names() const override
  {
    return names;
  }

  std::vector<std::tuple<unsigned int,
                         unsigned int,
                         std::string,
                         dealii::DataComponentInterpretation::DataComponentInterpretation>>
  get_nonscalar_data_ranges() const override
  {
    return ranges;
  }
};

// Values stored per point: 3 velocity components, 6 second moments, 10 third
// moments, 9 entries of the velocity gradient, and S:S with the symmetric
// gradient S. The averages in the Gauss points use the same layout, with the
// second and third moments replaced by the central moments and the last
// entry replaced by the dissipation of the fluctuations.
constexpr unsigned int n_values_per_point = 29;
constexpr unsigned int offset_second      = 3;
constexpr unsigned int offset_third       = 9;
constexpr unsigned int offset_gradient    = 19;
constexpr unsigned int offset_strain      = 28;

// indices (i,j) of the second moments in the order uu, vv, ww, uv, uw, vw
constexpr unsigned int second_moment_index[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};

// index of the second moment (i,j) in the list above
constexpr unsigned int second_moment_position[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};

// indices (i,j,k) of the third moments
constexpr unsigned int third_moment_index[10][3] = {{0, 0, 0},
                                                    {1, 1, 1},
                                                    {2, 2, 2},
                                                    {0, 0, 1},
                                                    {0, 0, 2},
                                                    {0, 1, 1},
                                                    {1, 1, 2},
                                                    {0, 2, 2},
                                                    {1, 2, 2},
                                                    {0, 1, 2}};
constexpr char const * third_moment_names[10] =
  {"T_uuu", "T_vvv", "T_www", "T_uuv", "T_uuw", "T_uvv", "T_vvw", "T_uww", "T_vww", "T_uvw"};
} // namespace



template<int dim, typename Number>
PlaneStatisticsCalculatorExtruded<dim, Number>::PlaneStatisticsCalculatorExtruded(
  dealii::DoFHandler<dim> const & dof_handler_velocity,
  dealii::Mapping<dim> const &    mapping,
  MPI_Comm const &                mpi_comm)
  : dof_handler_velocity(dof_handler_velocity),
    mapping(mapping),
    mpi_comm(mpi_comm),
    rt_operator(nullptr),
    n_points_1d(0),
    number_of_samples(0),
    accumulated_time(0.),
    time_last(0.),
    time_all(0.)
{
}



template<int dim, typename Number>
unsigned int
PlaneStatisticsCalculatorExtruded<dim, Number>::get_home_rank(ColumnKey const & key) const
{
  // splitmix64 hash of the key for a deterministic distribution of the
  // columns among the processes
  std::uint64_t z = key[0] * 0x9e3779b97f4a7c15ULL ^ key[1];
  z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z               = z ^ (z >> 31);
  return z % dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
}



template<int dim, typename Number>
void
PlaneStatisticsCalculatorExtruded<dim, Number>::setup(
  PlaneStatisticsData const &                            data_in,
  RTOperator::RaviartThomasOperator<dim, Number> const & rt_operator_in)
{
  data        = data_in;
  rt_operator = &rt_operator_in;
  time_control_statistics.setup(data.time_control_data_statistics);

  if(not data.time_control_data_statistics.time_control_data.is_active)
    return;

  AssertThrow(dim == 3, dealii::ExcMessage("Plane statistics are only implemented for dim = 3"));

  dealii::Timer timer;

  dealii::Triangulation<dim> const & tria = dof_handler_velocity.get_triangulation();

  n_points_1d                      = dof_handler_velocity.get_fe().degree + 1;
  unsigned int const      n        = n_points_1d;
  unsigned int const      n_points = n * n;
  dealii::QGauss<1> const gauss_1d(n);
  weights_z.resize(n);
  for(unsigned int i = 0; i < n; ++i)
    weights_z[i] = gauss_1d.weight(i);

  // interpolation from the Gauss points to n equidistant output points per
  // direction, which are the nodes of the Lagrange cells in VTU
  {
    std::vector<dealii::Polynomials::Polynomial<double>> const lagrange =
      dealii::Polynomials::generate_complete_Lagrange_basis(gauss_1d.get_points());
    interpolation_to_output.assign(n, std::vector<double>(n));
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int j = 0; j < n; ++j)
        interpolation_to_output[i][j] = lagrange[j].value(double(i) / (n - 1));
    derivative_matrix.resize(n * n);
    std::vector<double> values(2);
    for(unsigned int q = 0; q < n; ++q)
      for(unsigned int j = 0; j < n; ++j)
      {
        lagrange[j].value(gauss_1d.point(q)[0], values);
        derivative_matrix[q * n + j] = values[1];
      }
  }

  // index of the coarse cells in the xy plane, identified by their center
  std::vector<unsigned int> coarse_cell_to_plane_index(tria.n_cells(0));
  {
    double h_min = std::numeric_limits<double>::max();
    for(auto const & cell : tria.cell_iterators_on_level(0))
      h_min = std::min(h_min, cell->minimum_vertex_distance());
    std::map<std::array<long long, 2>, unsigned int> plane_index;
    for(auto const & cell : tria.cell_iterators_on_level(0))
    {
      dealii::Point<dim> const       center = cell->center();
      std::array<long long, 2> const key    = {
        {std::llround(center[0] / (1e-3 * h_min)), std::llround(center[1] / (1e-3 * h_min))}};
      auto const it =
        plane_index.insert({key, static_cast<unsigned int>(plane_index.size())}).first;
      coarse_cell_to_plane_index[cell->index()] = it->second;
    }
  }

  auto const get_column_key = [&](typename dealii::Triangulation<dim>::cell_iterator const & cell) {
    // walk up to the coarse cell, collecting the child indices in the xy
    // plane, given by the lowest two bits of the child index of hexahedra
    AssertThrow(cell->level() < 32, dealii::ExcNotImplemented());
    std::uint64_t path  = 0;
    auto          c     = cell;
    unsigned int  shift = 0;
    while(c->level() > 0)
    {
      auto const parent = c->parent();
      path |= std::uint64_t(parent->child_iterator_to_index(c) & 3) << shift;
      shift += 2;
      c = parent;
    }
    ColumnKey const key = {
      {(std::uint64_t(coarse_cell_to_plane_index[c->index()]) << 8) | std::uint64_t(cell->level()),
       path}};
    return key;
  };

  // Points to evaluate the geometry: Gauss points and equidistant output
  // points in the xy plane, at the bottom of the cell
  std::vector<dealii::Point<dim>> unit_points;
  for(unsigned int j = 0; j < n; ++j)
    for(unsigned int i = 0; i < n; ++i)
      unit_points.emplace_back(gauss_1d.point(i)[0], gauss_1d.point(j)[0], 0.);
  for(unsigned int j = 0; j < n; ++j)
    for(unsigned int i = 0; i < n; ++i)
      unit_points.emplace_back(double(i) / (n - 1), double(j) / (n - 1), 0.);
  dealii::FE_DGQ<dim> const fe_dummy(0);
  dealii::FEValues<dim>     fe_values(mapping,
                                  fe_dummy,
                                  dealii::Quadrature<dim>(unit_points),
                                  dealii::update_quadrature_points | dealii::update_jacobians |
                                    dealii::update_inverse_jacobians);

  // collect the local columns
  constexpr unsigned int            n_lanes = dealii::VectorizedArray<Number>::size();
  std::map<ColumnKey, unsigned int> local_column_index;
  std::vector<ColumnKey>            local_keys;
  std::vector<double>               local_length;
  std::vector<std::vector<double>>  local_geometry;
  local_inverse_jacobians.clear();
  auto const & cell_level_index = rt_operator->get_cell_level_index();
  cell_to_column.resize(cell_level_index.size());
  for(unsigned int ic = 0; ic < cell_level_index.size(); ++ic)
  {
    cell_to_column[ic].assign(n_lanes, {dealii::numbers::invalid_unsigned_int, 0.});
    for(unsigned int v = 0; v < n_lanes; ++v)
      if(cell_level_index[ic][v][0] != dealii::numbers::invalid_unsigned_int)
      {
        typename dealii::Triangulation<dim>::cell_iterator const cell(&tria,
                                                                      cell_level_index[ic][v][0],
                                                                      cell_level_index[ic][v][1]);
        AssertThrow(cell->is_locally_owned(), dealii::ExcInternalError());
        fe_values.reinit(cell);
        double h_z = 0;
        if constexpr(dim == 3)
        {
          dealii::Tensor<2, dim> const jac = fe_values.jacobian(0);
          AssertThrow(std::abs(jac[0][2]) + std::abs(jac[1][2]) + std::abs(jac[2][0]) +
                          std::abs(jac[2][1]) <=
                        1e-10 * std::abs(jac[2][2]),
                      dealii::ExcMessage("Plane statistics need cells extruded in z-direction"));
          h_z = std::abs(jac[2][2]);
        }

        ColumnKey const key = get_column_key(cell);
        auto const      it =
          local_column_index.insert({key, static_cast<unsigned int>(local_keys.size())});
        if(it.second)
        {
          local_keys.push_back(key);
          local_length.push_back(0.);
          // geometry of the column: xy coordinates of Gauss and output
          // points, and the cell size h = det(J)^(1/3) in the output points
          std::vector<double> geometry(5 * n_points);
          for(unsigned int q = 0; q < 2 * n_points; ++q)
            for(unsigned int d = 0; d < 2; ++d)
              geometry[2 * q + d] = fe_values.quadrature_point(q)[d];
          for(unsigned int q = 0; q < n_points; ++q)
            geometry[4 * n_points + q] =
              std::cbrt(std::abs(fe_values.jacobian(n_points + q).determinant()));
          local_geometry.push_back(std::move(geometry));
          for(unsigned int q = 0; q < n_points; ++q)
            for(unsigned int d = 0; d < 2; ++d)
              for(unsigned int e = 0; e < 2; ++e)
                local_inverse_jacobians.push_back(fe_values.inverse_jacobian(q)[d][e]);
        }
        unsigned int const column = it.first->second;
        local_length[column] += h_z;
        cell_to_column[ic][v] = {column, h_z};
      }
  }
  local_sums.assign(local_keys.size() * n_points * n_values_per_point, 0.);

  // send the keys, the partial length and the geometry to the home processes
  local_columns_by_home.clear();
  for(unsigned int c = 0; c < local_keys.size(); ++c)
    local_columns_by_home[get_home_rank(local_keys[c])].push_back(c);
  std::map<unsigned int, std::pair<std::vector<std::uint64_t>, std::vector<double>>> send_data;
  for(auto const & [rank, columns] : local_columns_by_home)
  {
    auto & [keys, values] = send_data[rank];
    for(unsigned int const c : columns)
    {
      keys.push_back(local_keys[c][0]);
      keys.push_back(local_keys[c][1]);
      values.push_back(local_length[c]);
      values.insert(values.end(), local_geometry[c].begin(), local_geometry[c].end());
    }
  }
  auto const received = dealii::Utilities::MPI::some_to_some(mpi_comm, send_data);

  // set up the home columns, and check that the cells of a column on all
  // processes have the same geometry
  std::map<ColumnKey, unsigned int> home_column_index;
  std::vector<std::vector<double>>  home_gauss_points;
  home_columns_by_source.clear();
  home_column_length.clear();
  home_output_points.clear();
  home_output_cell_size.clear();
  double max_geometry_difference = 0;
  for(auto const & [rank, keys_and_values] : received)
  {
    auto const & [keys, values]  = keys_and_values;
    unsigned int const n_columns = keys.size() / 2;
    AssertThrow(values.size() == n_columns * (1 + 5 * n_points), dealii::ExcInternalError());
    std::vector<unsigned int> & home_indices = home_columns_by_source[rank];
    for(unsigned int c = 0; c < n_columns; ++c)
    {
      ColumnKey const key    = {{keys[2 * c], keys[2 * c + 1]}};
      double const *  data_c = values.data() + c * (1 + 5 * n_points);
      auto const      it =
        home_column_index.insert({key, static_cast<unsigned int>(home_column_length.size())});
      if(it.second)
      {
        home_column_length.push_back(0.);
        home_gauss_points.emplace_back(data_c + 1, data_c + 1 + 2 * n_points);
        std::vector<dealii::Point<2>> points(n_points);
        for(unsigned int q = 0; q < n_points; ++q)
          points[q] = dealii::Point<2>(data_c[1 + 2 * n_points + 2 * q],
                                       data_c[1 + 2 * n_points + 2 * q + 1]);
        home_output_points.push_back(std::move(points));
        home_output_cell_size.emplace_back(data_c + 1 + 4 * n_points, data_c + 1 + 5 * n_points);
      }
      unsigned int const h = it.first->second;
      home_indices.push_back(h);
      home_column_length[h] += data_c[0];
      for(unsigned int i = 0; i < 2 * n_points; ++i)
        max_geometry_difference =
          std::max(max_geometry_difference, std::abs(home_gauss_points[h][i] - data_c[1 + i]));
    }
  }
  max_geometry_difference = dealii::Utilities::MPI::max(max_geometry_difference, mpi_comm);
  AssertThrow(max_geometry_difference < 1e-10 * dealii::GridTools::diameter(tria),
              dealii::ExcMessage("The cells of a column do not have the same xy geometry, "
                                 "difference " +
                                 std::to_string(max_geometry_difference)));

  create_directories(data.directory, mpi_comm);

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << "Plane statistics: " << dealii::Utilities::MPI::sum(home_column_length.size(), mpi_comm)
        << " columns with " << n_points << " points each, setup in " << timer.wall_time() << " s"
        << std::endl;
}



template<int dim, typename Number>
void
PlaneStatisticsCalculatorExtruded<dim, Number>::evaluate(VectorType const & velocity,
                                                         double const       time,
                                                         double const       time_step_size)
{
  dealii::Timer timer;

  ++number_of_samples;
  accumulated_time += time_step_size;
  time_last = time;

  constexpr unsigned int n_lanes  = dealii::VectorizedArray<Number>::size();
  unsigned int const     n        = n_points_1d;
  unsigned int const     n_points = n * n;

  using VectorizedArrayType = dealii::VectorizedArray<Number>;
  dealii::AlignedVector<dealii::Tensor<1, dim, VectorizedArrayType>> values;
  dealii::AlignedVector<VectorizedArrayType>          inverse_jacobians(4 * n_points);
  std::array<VectorizedArrayType, n_values_per_point> point_values;

  velocity.update_ghost_values();
  for(unsigned int ic = 0; ic < cell_to_column.size(); ++ic)
  {
    // empty lanes evaluate the first cell of the batch
    std::array<unsigned int, n_lanes> cell_indices;
    std::array<unsigned int, n_lanes> columns;
    VectorizedArrayType               h_z;
    AssertThrow(cell_to_column[ic][0].first != dealii::numbers::invalid_unsigned_int,
                dealii::ExcInternalError());
    for(unsigned int v = 0; v < n_lanes; ++v)
    {
      unsigned int const lane =
        cell_to_column[ic][v].first == dealii::numbers::invalid_unsigned_int ? 0 : v;
      cell_indices[v] = ic * n_lanes + lane;
      columns[v]      = cell_to_column[ic][lane].first;
      h_z[v]          = cell_to_column[ic][lane].second;
      for(unsigned int i = 0; i < 4 * n_points; ++i)
        inverse_jacobians[i][v] = local_inverse_jacobians[columns[v] * 4 * n_points + i];
    }
    VectorizedArrayType const inverse_h_z = Number(1.) / h_z;

    rt_operator->evaluate_field(velocity, cell_indices, values);
    AssertDimension(values.size(), n_points * n);

    if constexpr(dim == 3)
      for(unsigned int qz = 0, q = 0; qz < n; ++qz)
      {
        VectorizedArrayType const weight = Number(time_step_size * weights_z[qz]) * h_z;
        for(unsigned int qy = 0; qy < n; ++qy)
          for(unsigned int qx = 0; qx < n; ++qx, ++q)
          {
            // derivatives with respect to the reference coordinates
            dealii::Tensor<1, dim, VectorizedArrayType> du_dx, du_dy, du_dz;
            for(unsigned int i = 0; i < n; ++i)
            {
              Number const dx = derivative_matrix[qx * n + i];
              Number const dy = derivative_matrix[qy * n + i];
              Number const dz = derivative_matrix[qz * n + i];
              for(unsigned int c = 0; c < dim; ++c)
              {
                du_dx[c] += dx * values[(qz * n + qy) * n + i][c];
                du_dy[c] += dy * values[(qz * n + i) * n + qx][c];
                du_dz[c] += dz * values[(i * n + qy) * n + qx][c];
              }
            }

            // velocity gradient grad[c][d] = du_c/dx_d in physical coordinates
            unsigned int const          q2      = qy * n + qx;
            VectorizedArrayType const * inv_jac = inverse_jacobians.data() + 4 * q2;
            VectorizedArrayType         grad[3][3];
            for(unsigned int c = 0; c < 3; ++c)
            {
              for(unsigned int d = 0; d < 2; ++d)
                grad[c][d] = du_dx[c] * inv_jac[d] + du_dy[c] * inv_jac[2 + d];
              grad[c][2] = du_dz[c] * inverse_h_z;
            }

            dealii::Tensor<1, dim, VectorizedArrayType> const & u = values[q];
            for(unsigned int d = 0; d < 3; ++d)
              point_values[d] = u[d];
            for(unsigned int m = 0; m < 6; ++m)
              point_values[offset_second + m] =
                u[second_moment_index[m][0]] * u[second_moment_index[m][1]];
            for(unsigned int m = 0; m < 10; ++m)
              point_values[offset_third + m] = u[third_moment_index[m][0]] *
                                               u[third_moment_index[m][1]] *
                                               u[third_moment_index[m][2]];
            VectorizedArrayType strain_squared = VectorizedArrayType();
            for(unsigned int c = 0; c < 3; ++c)
              for(unsigned int d = 0; d < 3; ++d)
              {
                point_values[offset_gradient + 3 * c + d] = grad[c][d];
                VectorizedArrayType const s               = Number(0.5) * (grad[c][d] + grad[d][c]);
                strain_squared += s * s;
              }
            point_values[offset_strain] = strain_squared;

            for(unsigned int v = 0; v < n_lanes; ++v)
              if(cell_to_column[ic][v].first != dealii::numbers::invalid_unsigned_int)
              {
                double * point_sums =
                  local_sums.data() + (columns[v] * n_points + q2) * n_values_per_point;
                for(unsigned int k = 0; k < n_values_per_point; ++k)
                  point_sums[k] += weight[v] * point_values[k][v];
              }
          }
      }
  }
  velocity.zero_out_ghost_values();

  time_all += timer.wall_time();
}



template<int dim, typename Number>
void
PlaneStatisticsCalculatorExtruded<dim, Number>::write_output(double const time)
{
  if(not data.time_control_data_statistics.time_control_data.is_active)
    return;

  // without samples, the averages would be NaN
  if(number_of_samples == 0)
  {
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      std::cout << "Plane statistics: no samples, no output written" << std::endl;
    return;
  }

  dealii::Timer timer;

  unsigned int const n           = n_points_1d;
  unsigned int const n_points    = n * n;
  unsigned int const column_size = n_points * n_values_per_point;

  // send the partial sums to the home processes
  std::map<unsigned int, std::vector<double>> send_data;
  for(auto const & [rank, columns] : local_columns_by_home)
  {
    std::vector<double> & values = send_data[rank];
    values.reserve(columns.size() * column_size);
    for(unsigned int const c : columns)
      values.insert(values.end(),
                    local_sums.begin() + c * column_size,
                    local_sums.begin() + (c + 1) * column_size);
  }
  auto const received = dealii::Utilities::MPI::some_to_some(mpi_comm, send_data);

  std::vector<double> home_sums(home_column_length.size() * column_size, 0.);
  for(auto const & [rank, values] : received)
  {
    std::vector<unsigned int> const & home_indices = home_columns_by_source.at(rank);
    AssertDimension(values.size(), home_indices.size() * column_size);
    for(unsigned int c = 0; c < home_indices.size(); ++c)
      for(unsigned int i = 0; i < column_size; ++i)
        home_sums[home_indices[c] * column_size + i] += values[c * column_size + i];
  }

  // set up the patches with the averaged quantities in the output points
  PatchWriter writer;
  auto const  add_field = [&](std::string const & name, unsigned int const n_components) {
    if(n_components > 1)
      writer.ranges.emplace_back(
        writer.names.size(),
        writer.names.size() + n_components - 1,
        name,
        n_components == 3 ? dealii::DataComponentInterpretation::component_is_part_of_vector :
                             dealii::DataComponentInterpretation::component_is_part_of_tensor);
    for(unsigned int c = 0; c < n_components; ++c)
      writer.names.push_back(name);
  };
  add_field("velocity_mean", 3);
  add_field("velocity_rms", 3);
  for(std::string const name : {"R_uu", "R_vv", "R_ww", "R_uv", "R_uw", "R_vw"})
    add_field(name, 1);
  add_field("tke", 1);
  add_field("lumley_xi", 1);
  add_field("lumley_eta", 1);
  add_field("correlation_uv", 1);
  for(char const * name : third_moment_names)
    add_field(name, 1);
  add_field("velocity_gradient_mean", 9);
  add_field("vorticity_z_mean", 1);
  add_field("production", 1);
  add_field("dissipation", 1);
  add_field("kolmogorov_length", 1);
  add_field("resolution_h_over_eta", 1);
  unsigned int const n_fields = writer.names.size();

  double const viscosity = data.viscosity;
  // number of points per direction k+1 of the polynomial degree k for the
  // resolution h / ((k+1) eta_K)
  double const points_per_cell = n;

  // all fields except the resolution, which is computed in the output points
  unsigned int const                     n_gauss_fields = n_fields - 1;
  std::vector<double>                    gauss_fields(n_points * n_gauss_fields);
  std::array<double, n_values_per_point> a;
  for(unsigned int h = 0; h < home_column_length.size(); ++h)
  {
    double const factor =
      accumulated_time > 0. ? 1. / (accumulated_time * home_column_length[h]) : 0.;

    // All fields are computed in the Gauss points, where the averages are
    // exact, and then interpolated to the output points: The central moments
    // and the dissipation of the fluctuations are small differences of large
    // raw moments, which the interpolation error would dominate, and the
    // derived quantities like the invariants of the anisotropy tensor need
    // realizable Reynolds stresses, which only hold in the Gauss points.
    for(unsigned int q = 0; q < n_points; ++q)
    {
      double const * sums = home_sums.data() + h * column_size + q * n_values_per_point;
      for(unsigned int k = 0; k < n_values_per_point; ++k)
        a[k] = factor * sums[k];
      double const * u = a.data();
      // raw second moments, needed for the third central moments
      std::array<double, 6> second;
      for(unsigned int m = 0; m < 6; ++m)
        second[m] = a[offset_second + m];
      auto const M2 = [&](unsigned int i, unsigned int j) {
        return second[second_moment_position[i][j]];
      };
      for(unsigned int m = 0; m < 10; ++m)
      {
        unsigned int const i = third_moment_index[m][0], j = third_moment_index[m][1],
                           k = third_moment_index[m][2];
        a[offset_third + m] -=
          u[i] * M2(j, k) + u[j] * M2(i, k) + u[k] * M2(i, j) - 2. * u[i] * u[j] * u[k];
      }
      for(unsigned int m = 0; m < 6; ++m)
        a[offset_second + m] -= u[second_moment_index[m][0]] * u[second_moment_index[m][1]];
      double mean_strain_squared = 0;
      for(unsigned int c = 0; c < 3; ++c)
        for(unsigned int d = 0; d < 3; ++d)
        {
          double const s = 0.5 * (a[offset_gradient + 3 * c + d] + a[offset_gradient + 3 * d + c]);
          mean_strain_squared += s * s;
        }
      a[offset_strain] = 2. * viscosity * (a[offset_strain] - mean_strain_squared);

      // derived fields
      double *     fields = gauss_fields.data() + q * n_gauss_fields;
      unsigned int field  = 0;
      auto const   add    = [&](double const value) { fields[field++] = value; };

      for(unsigned int d = 0; d < 3; ++d)
        add(a[d]);
      for(unsigned int d = 0; d < 3; ++d)
        add(std::sqrt(std::max(0., a[offset_second + d])));
      for(unsigned int m = 0; m < 6; ++m)
        add(a[offset_second + m]);

      double const tke = 0.5 * (a[offset_second] + a[offset_second + 1] + a[offset_second + 2]);
      add(tke);

      // invariants of the anisotropy tensor
      double xi = 0, eta = 0;
      if(tke > 0.)
      {
        dealii::SymmetricTensor<2, 3> b;
        for(unsigned int m = 0; m < 6; ++m)
          b[second_moment_index[m][0]][second_moment_index[m][1]] =
            a[offset_second + m] / (2. * tke);
        for(unsigned int d = 0; d < 3; ++d)
          b[d][d] -= 1. / 3.;
        double const b2 = b * b;
        double       b3 = 0;
        for(unsigned int i = 0; i < 3; ++i)
          for(unsigned int j = 0; j < 3; ++j)
            for(unsigned int k = 0; k < 3; ++k)
              b3 += b[i][j] * b[j][k] * b[k][i];
        eta = std::sqrt(b2 / 6.);
        xi  = std::cbrt(b3 / 6.);
      }
      add(xi);
      add(eta);

      double const rms_uv = std::sqrt(std::max(0., a[offset_second] * a[offset_second + 1]));
      add(rms_uv > 0. ? a[offset_second + 3] / rms_uv : 0.);

      for(unsigned int m = 0; m < 10; ++m)
        add(a[offset_third + m]);

      double const * grad = a.data() + offset_gradient;
      for(unsigned int k = 0; k < 9; ++k)
        add(grad[k]);
      add(grad[3 * 1 + 0] - grad[3 * 0 + 1]);

      double production = 0;
      for(unsigned int c = 0; c < 3; ++c)
        for(unsigned int d = 0; d < 3; ++d)
          production -= a[offset_second + second_moment_position[c][d]] * grad[3 * c + d];
      add(production);

      double const dissipation = a[offset_strain];
      add(dissipation);
      double const kolmogorov_length =
        dissipation > 0. ? std::pow(viscosity * viscosity * viscosity / dissipation, 0.25) : 0.;
      add(kolmogorov_length);
      AssertDimension(field, n_gauss_fields);
    }

    dealii::DataOutBase::Patch<2, 3> patch;
    patch.reference_cell       = dealii::ReferenceCells::Quadrilateral;
    patch.n_subdivisions       = n - 1;
    patch.points_are_available = true;
    for(unsigned int v = 0; v < 4; ++v)
    {
      dealii::Point<2> const & p = home_output_points[h][(v / 2) * (n - 1) * n + (v % 2) * (n - 1)];
      patch.vertices[v]          = dealii::Point<3>(p[0], p[1], 0.);
    }
    patch.data.reinit(n_fields + 3, n_points);

    // interpolate from the Gauss points to the output points
    for(unsigned int j = 0; j < n; ++j)
      for(unsigned int i = 0; i < n; ++i)
      {
        unsigned int const q = j * n + i;
        for(unsigned int jj = 0; jj < n; ++jj)
          for(unsigned int ii = 0; ii < n; ++ii)
          {
            double const   weight = interpolation_to_output[i][ii] * interpolation_to_output[j][jj];
            double const * fields = gauss_fields.data() + (jj * n + ii) * n_gauss_fields;
            for(unsigned int k = 0; k < n_gauss_fields; ++k)
              patch.data(k, q) += weight * fields[k];
          }

        double const kolmogorov_length = patch.data(n_gauss_fields - 1, q);
        patch.data(n_fields - 1, q) =
          kolmogorov_length > 0. ?
            home_output_cell_size[h][q] / (points_per_cell * kolmogorov_length) :
            0.;
        patch.data(n_fields, q)     = home_output_points[h][q][0];
        patch.data(n_fields + 1, q) = home_output_points[h][q][1];
        patch.data(n_fields + 2, q) = 0.;
      }
    patch.patch_index = writer.patches.size();
    writer.patches.push_back(std::move(patch));
  }

  dealii::DataOutBase::VtkFlags flags;
  flags.time                     = time;
  flags.write_higher_order_cells = true;
  writer.set_flags(flags);
  // all processes write their columns into a single file with MPI I/O
  std::string const vtu_name = data.filename + ".vtu";
  writer.write_vtu_in_parallel(data.directory + vtu_name, mpi_comm);

  // text file with information about the samples, for combining the files of
  // several runs
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    std::ofstream f(data.directory + data.filename + ".txt");
    f << std::setprecision(16) << "file: " << vtu_name << std::endl
      << "number of samples: " << number_of_samples << std::endl
      << "time span: " << accumulated_time << std::endl
      << "last evaluation at t = " << time_last << std::endl
      << "Fields: velocity_mean <u_i>, Reynolds stresses R_ij = <u_i'u_j'>,"
      << " velocity_rms sqrt(R_ii), tke k = R_ii/2, invariants xi, eta of"
      << " b_ij = R_ij/(2k) - delta_ij/3, correlation_uv R_uv/sqrt(R_uu R_vv),"
      << " triple correlations T_ijk = <u_i'u_j'u_k'>, velocity_gradient_mean"
      << " G_ij = <du_i/dx_j>, vorticity_z_mean, production -R_ij G_ij,"
      << " dissipation 2 nu (<S:S> - <S>:<S>) with nu = " << data.viscosity
      << ", kolmogorov_length (nu^3/dissipation)^(1/4),"
      << " resolution_h_over_eta det(J)^(1/3) / ((k+1) kolmogorov_length)"
      << " with k = " << dof_handler_velocity.get_fe().degree << std::endl
      << "Combine runs k with weights w_k = T_k / sum T: <u_i> = sum_k w_k <u_i>_k,"
      << " G_ij = sum_k w_k G_ij,k,"
      << " R_ij = sum_k w_k (R_ij,k + (<u_i>_k - <u_i>)(<u_j>_k - <u_j>)),"
      << " T_ijk = sum_k w_k (T_ijk,k + d_i R_jk,k + d_j R_ik,k + d_k R_ij,k + d_i d_j d_k)"
      << " with d_i = <u_i>_k - <u_i>,"
      << " dissipation = sum_k w_k (dissipation_k + 2 nu S_k:S_k) - 2 nu S:S"
      << " with S = sym(G)" << std::endl;
  }
  time_all += timer.wall_time();
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::cout << "Plane statistics: wrote " << data.directory + vtu_name << " with "
              << number_of_samples << " samples over a time span of " << accumulated_time
              << ", accumulated compute time " << time_all << " s" << std::endl;
}

template class PlaneStatisticsCalculatorExtruded<2, float>;
template class PlaneStatisticsCalculatorExtruded<3, float>;

template class PlaneStatisticsCalculatorExtruded<2, double>;
template class PlaneStatisticsCalculatorExtruded<3, double>;

} // namespace IncNS
} // namespace ExaDG
