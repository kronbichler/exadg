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

// C/C++
#include <algorithm>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/qprojector.h>
#include <deal.II/base/timer.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/fe_point_evaluation.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/incompressible_navier_stokes/postprocessor/line_plot_calculation_statistics_homogeneous.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator_rt.h>
#include <exadg/utilities/create_directories.h>
#include <exadg/utilities/filename_utilities.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
// Helper function to determine wether or not a line needs to evaluate the velocity.
inline bool
quantity_needs_velocity(QuantityType const type)
{
  return type == QuantityType::Velocity or type == QuantityType::SkinFriction or
         type == QuantityType::ReynoldsStresses or type == QuantityType::Dissipation;
}

// Reject invalid line configurations during `setup()`.
template<int dim>
void
assert_valid_quantity_dependencies(Line<dim> const & line, unsigned int const line_index)
{
  bool has_velocity          = false;
  bool has_reynolds_stresses = false;
  for(std::shared_ptr<Quantity> const & quantity : line.quantities)
  {
    if(quantity->type == QuantityType::Velocity)
      has_velocity = true;
    if(quantity->type == QuantityType::ReynoldsStresses)
      has_reynolds_stresses = true;
  }

  AssertThrow(not has_reynolds_stresses or has_velocity,
              dealii::ExcMessage("Line " + std::to_string(line_index) + " (\"" + line.name +
                                 "\") requests QuantityType::ReynoldsStresses without "
                                 "QuantityType::Velocity. The Reynolds stresses are computed as "
                                 "<u_i u_j> - <u_i> <u_j>, but the mean velocity <u_i> is only "
                                 "accumulated if QuantityType::Velocity is requested on the same "
                                 "line; otherwise the output would silently be the raw second "
                                 "moment <u_i u_j>. Add QuantityType::Velocity to this line."));
}
} // namespace

template<int dim, typename Number>
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::LinePlotCalculatorStatisticsHomogeneous(
  dealii::DoFHandler<dim> const & dof_handler_velocity_in,
  dealii::DoFHandler<dim> const & dof_handler_pressure_in,
  dealii::Mapping<dim> const &    mapping_in,
  MPI_Comm const &                mpi_comm_in)
  : clear_files(true),
    dof_handler_velocity(dof_handler_velocity_in),
    dof_handler_pressure(dof_handler_pressure_in),
    mapping(mapping_in),
    mpi_comm(mpi_comm_in),
    number_of_samples(0),
    accumulated_time(0.0),
    time_last(0.0),
    averaging_direction(2),
    write_final_output(false),
    rt_operator(nullptr),
    lifting_is_set_up(false),
    lifting_constraints(nullptr),
    checked_normal_jumps(false)
{
  AssertThrow(get_element_type(dof_handler_velocity.get_triangulation()) == ElementType::Hypercube,
              dealii::ExcMessage("Only implemented for hypercube elements."));
}



template<int dim, typename Number>
bool
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::intersect_lines_with_cell(
  const typename dealii::DoFHandler<dim>::active_cell_iterator & cell)
{
  // use a tolerance to check whether a point is inside the unit cell; we
  // also use this as bias to make sure exactly one cell finds points
  // located at the cell boundary
  double const tolerance = 1.e-6;

  // Get bounding box from mapping, and slightly increase its size to account
  // for strongly deformed cells by increasing the relative size by a factor
  // 1.2. The factor is heuristic; a worst-case estimate would be to take the
  // Lebesgue constant of the LGL points, but that does not exclude the cases
  // that are only possible when the mapping inside the cell is not
  // invertible. For valid mappings and with reasonable mesh quality, taking a
  // 20% larger box compared to the union of all support points of a
  // polynomial is very generous because leaving this enlarged box requires
  // extreme polynomial deformation to have a point outside the bounding box
  // of all support points. Inside the algorithm, we assert the case that we
  // actually found all points on all lines exactly once and throw an
  // assertion of that assumption fails, to cover up the invalid case.
  dealii::BoundingBox<dim> const mapping_bounding_box = mapping.get_bounding_box(cell);
  dealii::BoundingBox<dim> const bounding_box = mapping_bounding_box.create_extended_relative(0.2);

  bool evaluates_velocity_on_any_line = false;

  unsigned int line_iterator = 0;
  for(const std::shared_ptr<Line<dim>> & line : data.lines)
  {
    AssertThrow(line->quantities.size() > 0,
                dealii::ExcMessage("No quantities specified for line."));

    bool velocity_has_to_be_evaluated = false;
    bool pressure_has_to_be_evaluated = false;
    for(const std::shared_ptr<Quantity> & quantity : line->quantities)
    {
      if(quantity_needs_velocity(quantity->type))
      {
        velocity_has_to_be_evaluated = true;
      }

      if(quantity->type == QuantityType::Pressure)
        pressure_has_to_be_evaluated = true;
    }

    if(velocity_has_to_be_evaluated == true || pressure_has_to_be_evaluated == true)
    {
      bool found_a_point_on_this_cell = false;
      // cells and reference points for all points along a line
      for(unsigned int p = 0; p < line->n_points; ++p)
      {
        // First, we move the line to the position of the current cell (vertex 0) in
        // averaging direction and check whether this new point is inside the current cell
        dealii::Point<dim> translated_point   = global_points[line_iterator][p];
        translated_point[averaging_direction] = cell->vertex(0)[averaging_direction];

        // If the new point lies in the bounding box of the current
        // cell, we have to take the current cell into account
        if(bounding_box.point_inside(translated_point))
          try
          {
            dealii::Point<dim> const p_unit =
              mapping.transform_real_to_unit_cell(cell, translated_point);

            // Use a relaxed tolerance if we are at the boundary in
            // a certain direction
            bool point_within_cell = true;
            for(unsigned int d = 0; d < dim; ++d)
              if(d != averaging_direction)
              {
                if(p_unit[d] <= -tolerance && !cell->at_boundary(2 * d))
                  point_within_cell = false;
                // bias to always consider point on one cell,
                // should be stable also with multiple MPI ranks
                if(p_unit[d] >= 1. - tolerance && !cell->at_boundary(2 * d + 1))
                  point_within_cell = false;
              }

            if(point_within_cell)
            {
              if(velocity_has_to_be_evaluated == true)
                evaluates_velocity_on_any_line = true;
              if(not found_a_point_on_this_cell)
              {
                cells_and_ref_points[line_iterator].emplace_back(
                  cell, std::vector<std::pair<unsigned int, dealii::Point<dim>>>());
                found_a_point_on_this_cell = true;
              }
              cells_and_ref_points[line_iterator].back().second.emplace_back(
                p, dealii::GeometryInfo<dim>::project_to_unit_cell(p_unit));
            }
          }
          catch(typename dealii::Mapping<dim>::ExcTransformationFailed &)
          {
          }
      }
    }
    ++line_iterator;
  }

  return evaluates_velocity_on_any_line;
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::fill_rt_shape_values()
{
  dealii::QGauss<1> gauss_1d(dof_handler_velocity.get_fe().degree + 1);
  dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> shape_info(
    gauss_1d, dof_handler_velocity.get_fe());
  if(shape_info.element_type == dealii::internal::MatrixFreeFunctions::tensor_raviart_thomas)
  {
    const unsigned int n_n    = shape_info.data[0].fe_degree + 1;
    const unsigned int n_t    = shape_info.data[1].fe_degree + 1;
    const unsigned int n_cols = (n_n + 1) / 2;
    const unsigned int n_rows = 2;
    shape_values_eo_n.resize(n_cols * n_rows);
    for(unsigned int i = 0; i < n_cols; ++i)
      for(unsigned int j = 0; j < (n_n + 1) / 2; ++j)
      {
        if(i == n_cols - 1 && n_n % 2 == 1)
          shape_values_eo_n[2 * i][j] = 0.5 * shape_info.data[0].shape_values[i * n_n + j];
        else
          shape_values_eo_n[2 * i][j] =
            0.5 * (shape_info.data[0].shape_values[i * n_n + j] +
                   shape_info.data[0].shape_values[i * n_n + n_n - 1 - j]);
        shape_values_eo_n[2 * i + 1][j] =
          0.5 * (shape_info.data[0].shape_values[i * n_n + j] -
                 shape_info.data[0].shape_values[i * n_n + n_n - 1 - j]);
      }
    shape_values_eo_t.resize(n_cols * n_rows);
    for(unsigned int i = 0; i < (n_t + 1) / 2; ++i)
      for(unsigned int j = 0; j < (n_n + 1) / 2; ++j)
      {
        if(i == n_cols - 1 && n_t % 2 == 1)
          shape_values_eo_t[2 * i][j] = 0.5 * shape_info.data[1].shape_values[i * n_n + j];
        else
          shape_values_eo_t[2 * i][j] =
            0.5 * (shape_info.data[1].shape_values[i * n_n + j] +
                   shape_info.data[1].shape_values[i * n_n + n_n - 1 - j]);
        shape_values_eo_t[2 * i + 1][j] =
          0.5 * (shape_info.data[1].shape_values[i * n_n + j] -
                 shape_info.data[1].shape_values[i * n_n + n_n - 1 - j]);
      }
  }
  else
  {
    shape_values_eo_dgq = shape_info.data[0].shape_values_eo;
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::setup(
  LinePlotDataStatistics<dim> const &       data_in,
  dealii::AffineConstraints<Number> const * velocity_constraints)
{
  time_all = 0;
  data     = data_in;

  AssertThrow(Utilities::is_valid_timestep(
                data_in.time_control_data_statistics.write_preliminary_results_every_nth_time_step),
              dealii::ExcMessage("write_preliminary_results_every_nth_time_step has to be set."));
  time_control_statistics.setup(data_in.time_control_data_statistics);

  if(data.time_control_data_statistics.time_control_data.is_active)
  {
    AssertThrow(dim == 3, dealii::ExcMessage("Not implemented."));

    AssertThrow(data.lines.size() > 0, dealii::ExcMessage("Empty data"));

    global_points.resize(data.lines.size());
    cells_and_ref_points.resize(data.lines.size());
    cells_and_ref_points_ref_pressure.resize(data.lines.size());

    velocity_time_integral_global.resize(data.lines.size());
    velocity_last_global.resize(data.lines.size());

    wall_shear_time_integral_global.resize(data.lines.size());
    wall_shear_last_global.resize(data.lines.size());
    wall_shear_variance_last_global.resize(data.lines.size());

    reynolds_time_integral_global.resize(data.lines.size());
    reynolds_last_global.resize(data.lines.size());

    pressure_time_integral_global.resize(data.lines.size());
    pressure_last_global.resize(data.lines.size());
    pressure_variance_last_global.resize(data.lines.size());

    reference_pressure_time_integral_global.resize(data.lines.size());
    reference_pressure_last_global.resize(data.lines.size());

    dissipation_time_integral_global.resize(data.lines.size());
    dissipation_last_global.resize(data.lines.size());
    dissipation_variance_last_global.resize(data.lines.size());
    dissipation_lifted_time_integral_global.resize(data.lines.size());
    dissipation_lifted_last_global.resize(data.lines.size());

    grid_size_time_integral_global.resize(data.lines.size());

    // make sure that line type is correct
    std::shared_ptr<LineHomogeneousAveraging<dim>> line_hom =
      std::dynamic_pointer_cast<LineHomogeneousAveraging<dim>>(data.lines[0]);
    AssertThrow(line_hom.get() != 0,
                dealii::ExcMessage("Invalid line type, expected LineHomogeneousAveraging<dim>"));
    averaging_direction = line_hom->averaging_direction;

    AssertThrow(averaging_direction == 0 or averaging_direction == 1 or averaging_direction == 2,
                dealii::ExcMessage("Take the average either in x, y or z-direction"));

    unsigned int line_iterator = 0;
    for(const std::shared_ptr<Line<dim>> & line : data.lines)
    {
      // make sure that line type is correct
      std::shared_ptr<LineHomogeneousAveraging<dim>> line_hom =
        std::dynamic_pointer_cast<LineHomogeneousAveraging<dim>>(line);

      AssertThrow(line_hom.get() != 0,
                  dealii::ExcMessage("Invalid line type, expected LineHomogeneousAveraging<dim>"));

      AssertThrow(averaging_direction == line_hom->averaging_direction,
                  dealii::ExcMessage("All lines must use the same averaging direction."));

      assert_valid_quantity_dependencies(*line, line_iterator);

      // Resize global variables for # of points on line
      if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      {
        velocity_time_integral_global[line_iterator].resize(line->n_points);
        velocity_last_global[line_iterator].resize(line->n_points);

        pressure_time_integral_global[line_iterator].resize(line->n_points);
        pressure_last_global[line_iterator].resize(line->n_points);
        pressure_variance_last_global[line_iterator].resize(line->n_points);

        wall_shear_time_integral_global[line_iterator].resize(line->n_points);
        wall_shear_last_global[line_iterator].resize(line->n_points);
        wall_shear_variance_last_global[line_iterator].resize(line->n_points);

        reynolds_time_integral_global[line_iterator].resize(line->n_points);
        reynolds_last_global[line_iterator].resize(line->n_points);

        dissipation_time_integral_global[line_iterator].resize(line->n_points);
        dissipation_last_global[line_iterator].resize(line->n_points);
        dissipation_variance_last_global[line_iterator].resize(line->n_points);
        dissipation_lifted_time_integral_global[line_iterator].resize(line->n_points);
        dissipation_lifted_last_global[line_iterator].resize(line->n_points);

        grid_size_time_integral_global[line_iterator].resize(line->n_points);
      }

      // initialize global_points: use equidistant points along line
      global_points[line_iterator].reserve(line->n_points);
      for(unsigned int i = 0; i < line->n_points; ++i)
      {
        dealii::Point<dim> point =
          line->begin + double(i) / double(line->n_points - 1) * (line->end - line->begin);
        if(line->manifold.get() != nullptr)
          point = line->manifold->push_forward(point);
        global_points[line_iterator].push_back(point);
      }
      ++line_iterator;
    }

    // Save all cells and corresponding points on unit cell
    // that are relevant for a given point along the line.

    pressure_dof_indices_on_cell.resize(dof_handler_velocity.get_triangulation().n_active_cells(),
                                        dealii::numbers::invalid_unsigned_int);
    std::vector<dealii::types::global_dof_index> pressure_dof_indices(
      dof_handler_pressure.get_fe().dofs_per_cell);

    // Main loop to identify the line points
    for(auto const & cell : dof_handler_velocity.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        intersect_lines_with_cell(cell);

        typename dealii::DoFHandler<dim>::active_cell_iterator cell_p =
          cell->as_dof_handler_iterator(dof_handler_pressure);
        cell_p->get_dof_indices(pressure_dof_indices);
        pressure_dof_indices_on_cell[cell_p->active_cell_index()] =
          dof_handler_pressure.locally_owned_dofs().index_within_set(pressure_dof_indices[0]);
      }
    }

    double const tolerance = 1.e-8;

    // Save all cells and corresponding points on unit cell that are relevant for a given point
    // along the line.
    for(auto const & cell : dof_handler_pressure.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        unsigned int line_iterator = 0;
        for(const std::shared_ptr<Line<dim>> & line : data.lines)
        {
          AssertThrow(line->quantities.size() > 0,
                      dealii::ExcMessage("No quantities specified for line."));

          // cells and reference points for reference pressure (only one point for each line)
          for(const std::shared_ptr<Quantity> & quantity : line->quantities)
          {
            AssertThrow(line->quantities.size() > 0,
                        dealii::ExcMessage("No quantities specified for line."));

            // evaluate quantities that involve pressure
            if(quantity->type == QuantityType::PressureCoefficient)
            {
              std::shared_ptr<QuantityPressureCoefficient<dim>> quantity_ref_pressure =
                std::dynamic_pointer_cast<QuantityPressureCoefficient<dim>>(quantity);

              // First, we move the line to the position of the current cell (vertex 0) in
              // averaging direction and check whether this new point is inside the current cell
              dealii::Point<dim> translated_point   = quantity_ref_pressure->reference_point;
              translated_point[averaging_direction] = cell->vertex(0)[averaging_direction];

              // If the new point lies in the current cell, we have to take the current cell into
              // account
              dealii::BoundingBox<dim> const mapping_bounding_box = mapping.get_bounding_box(cell);
              dealii::BoundingBox<dim> const bounding_box =
                mapping_bounding_box.create_extended_relative(0.2);
              if(bounding_box.point_inside(translated_point))
                try
                {
                  dealii::Point<dim> const p_unit =
                    mapping.transform_real_to_unit_cell(cell, translated_point);
                  if(dealii::GeometryInfo<dim>::is_inside_unit_cell(p_unit, tolerance))
                  {
                    cells_and_ref_points_ref_pressure[line_iterator].push_back(
                      std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator,
                                dealii::Point<dim>>(cell, p_unit));
                  }
                }
                catch(typename dealii::Mapping<dim>::ExcTransformationFailed &)
                {
                }
            }
          }
          ++line_iterator;
        }
      }
    }

    const unsigned          degree_dgq = dof_handler_velocity.get_fe().degree;
    dealii::QGauss<1>       gauss_1d(degree_dgq + 1);
    dealii::Quadrature<dim> quadrature_cell(gauss_1d);
    dealii::FE_DGQ<dim>     fe_dummy(0);
    dealii::FEValues<dim>   fe_values(mapping, fe_dummy, quadrature_cell, dealii::update_jacobians);
    unsigned int            n_cells = 0, n_points = 0;
    for(const auto & line_points : cells_and_ref_points)
      for(const auto & [_, pts] : line_points)
      {
        ++n_cells;
        n_points += pts.size();
      }
    jacobians_at_nodal_points.reinit(n_cells, quadrature_cell.size());
    inverse_jacobians_on_lines.clear();
    inverse_jacobians_on_lines.reserve(n_points);
    dealii::FEPointEvaluation<1, dim> fe_point_eval(mapping, fe_dummy, dealii::update_jacobians);
    unsigned int                      cell_index = 0;
    std::vector<dealii::Point<dim>>   points;
    for(const auto & line_points : cells_and_ref_points)
      for(const auto & [cell, pts] : line_points)
      {
        fe_values.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell));
        for(unsigned int i = 0; i < quadrature_cell.size(); ++i)
          jacobians_at_nodal_points(cell_index, i) = fe_values.jacobian(i);
        ++cell_index;

        points.clear();
        for(const auto & a : pts)
          points.push_back(a.second);
        fe_point_eval.reinit(cell, points);
        for(unsigned int i = 0; i < pts.size(); ++i)
          inverse_jacobians_on_lines.push_back(fe_point_eval.jacobian(i).covariant_form());
      }

    assert_all_line_points_are_found();

    dof_indices_on_cell.clear();
    fill_rt_shape_values();

    polynomials_nodal =
      dealii::Polynomials::generate_complete_Lagrange_basis(gauss_1d.get_points());

    // Initialize non-matching mapping info
    nonmatching_mapping_info = std::make_shared<dealii::NonMatching::MappingInfo<dim, dim, Number>>(
      mapping, dealii::update_values | dealii::update_jacobians | dealii::update_gradients);
    std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator> cells;
    std::vector<std::vector<dealii::Point<dim>>>                        unit_points;
    for(unsigned int line_index = 0; line_index < cells_and_ref_points.size(); ++line_index)
    {
      for(const std::shared_ptr<Quantity> & quantity : data.lines[line_index]->quantities)
        if(quantity->type == QuantityType::Pressure)
        {
          for(const auto & cell_and_pts : cells_and_ref_points[line_index])
          {
            cells.push_back(cell_and_pts.first);
            unit_points.emplace_back();
            unit_points.back().resize(cell_and_pts.second.size() * gauss_1d.size());
            for(unsigned int p = 0, idx = 0; p < cell_and_pts.second.size(); ++p)
              for(unsigned int q = 0; q < gauss_1d.size(); ++q, ++idx)
                for(unsigned int d = 0; d < dim; ++d)
                  unit_points.back()[idx][d] = (d == averaging_direction) ?
                                                 gauss_1d.point(q)[0] :
                                                 cell_and_pts.second[p].second[d];
          }
        }
    }
    nonmatching_mapping_info->reinit_cells(cells, unit_points);
    evaluator_p = std::make_shared<dealii::FEPointEvaluation<1, dim, dim, Number>>(
      *nonmatching_mapping_info, dof_handler_pressure.get_fe());


    if(velocity_constraints != nullptr)
      setup_lifting(*velocity_constraints);

    create_directories(data.directory, mpi_comm);
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::setup(
  LinePlotDataStatistics<dim> const &                    data_in,
  RTOperator::RaviartThomasOperator<dim, Number> const & rt_operator,
  dealii::AffineConstraints<Number> const *              velocity_constraints)
{
  time_all          = 0;
  data              = data_in;
  this->rt_operator = &rt_operator;

  AssertThrow(Utilities::is_valid_timestep(
                data_in.time_control_data_statistics.write_preliminary_results_every_nth_time_step),
              dealii::ExcMessage("write_preliminary_results_every_nth_time_step has to be set."));
  time_control_statistics.setup(data_in.time_control_data_statistics);

  if(data.time_control_data_statistics.time_control_data.is_active)
  {
    AssertThrow(dim == 3, dealii::ExcMessage("Not implemented."));

    AssertThrow(data.lines.size() > 0, dealii::ExcMessage("Empty data"));

    global_points.resize(data.lines.size());
    cells_and_ref_points.resize(data.lines.size());
    cells_and_ref_points_ref_pressure.resize(data.lines.size());

    velocity_time_integral_global.resize(data.lines.size());
    velocity_last_global.resize(data.lines.size());

    wall_shear_time_integral_global.resize(data.lines.size());
    wall_shear_last_global.resize(data.lines.size());
    wall_shear_variance_last_global.resize(data.lines.size());

    reynolds_time_integral_global.resize(data.lines.size());
    reynolds_last_global.resize(data.lines.size());

    pressure_time_integral_global.resize(data.lines.size());
    pressure_last_global.resize(data.lines.size());
    pressure_variance_last_global.resize(data.lines.size());

    reference_pressure_time_integral_global.resize(data.lines.size());
    reference_pressure_last_global.resize(data.lines.size());

    dissipation_time_integral_global.resize(data.lines.size());
    dissipation_last_global.resize(data.lines.size());
    dissipation_variance_last_global.resize(data.lines.size());
    dissipation_lifted_time_integral_global.resize(data.lines.size());
    dissipation_lifted_last_global.resize(data.lines.size());

    grid_size_time_integral_global.resize(data.lines.size());

    // make sure that line type is correct
    std::shared_ptr<LineHomogeneousAveraging<dim>> line_hom =
      std::dynamic_pointer_cast<LineHomogeneousAveraging<dim>>(data.lines[0]);
    AssertThrow(line_hom.get() != 0,
                dealii::ExcMessage("Invalid line type, expected LineHomogeneousAveraging<dim>"));
    averaging_direction = line_hom->averaging_direction;

    AssertThrow(averaging_direction == 0 or averaging_direction == 1 or averaging_direction == 2,
                dealii::ExcMessage("Take the average either in x, y or z-direction"));

    unsigned int line_iterator = 0;
    for(const std::shared_ptr<Line<dim>> & line : data.lines)
    {
      // make sure that line type is correct
      std::shared_ptr<LineHomogeneousAveraging<dim>> line_hom =
        std::dynamic_pointer_cast<LineHomogeneousAveraging<dim>>(line);

      AssertThrow(line_hom.get() != 0,
                  dealii::ExcMessage("Invalid line type, expected LineHomogeneousAveraging<dim>"));

      AssertThrow(averaging_direction == line_hom->averaging_direction,
                  dealii::ExcMessage("All lines must use the same averaging direction."));

      assert_valid_quantity_dependencies(*line, line_iterator);

      // Resize global variables for # of points on line
      if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      {
        velocity_time_integral_global[line_iterator].resize(line->n_points);
        velocity_last_global[line_iterator].resize(line->n_points);

        pressure_time_integral_global[line_iterator].resize(line->n_points);
        pressure_last_global[line_iterator].resize(line->n_points);
        pressure_variance_last_global[line_iterator].resize(line->n_points);

        wall_shear_time_integral_global[line_iterator].resize(line->n_points);
        wall_shear_last_global[line_iterator].resize(line->n_points);
        wall_shear_variance_last_global[line_iterator].resize(line->n_points);

        reynolds_time_integral_global[line_iterator].resize(line->n_points);
        reynolds_last_global[line_iterator].resize(line->n_points);

        dissipation_time_integral_global[line_iterator].resize(line->n_points);
        dissipation_last_global[line_iterator].resize(line->n_points);
        dissipation_variance_last_global[line_iterator].resize(line->n_points);
        dissipation_lifted_time_integral_global[line_iterator].resize(line->n_points);
        dissipation_lifted_last_global[line_iterator].resize(line->n_points);

        grid_size_time_integral_global[line_iterator].resize(line->n_points);
      }

      // initialize global_points: use equidistant points along line
      global_points[line_iterator].reserve(line->n_points);
      for(unsigned int i = 0; i < line->n_points; ++i)
      {
        dealii::Point<dim> point =
          line->begin + double(i) / double(line->n_points - 1) * (line->end - line->begin);
        if(line->manifold.get() != nullptr)
          point = line->manifold->push_forward(point);
        global_points[line_iterator].push_back(point);
      }
      ++line_iterator;
    }

    // Save all cells and corresponding points on unit cell
    // that are relevant for a given point along the line.

    const dealii::Triangulation<dim> & tria = dof_handler_velocity.get_triangulation();
    std::vector<unsigned int>          tmp_list_of_cells_to_evaluate;
    active_cell_index_to_evaluate_index.clear();
    active_cell_index_to_evaluate_index.resize(tria.n_active_cells(),
                                               dealii::numbers::invalid_unsigned_int);
    pressure_dof_indices_on_cell.resize(tria.n_active_cells(),
                                        dealii::numbers::invalid_unsigned_int);
    std::vector<dealii::types::global_dof_index> pressure_dof_indices(
      dof_handler_pressure.get_fe().dofs_per_cell);
    // For velocity and pressure quantities:
    for(unsigned int ic = 0; ic < rt_operator.get_cell_level_index().size(); ++ic)
      for(unsigned int il = 0; il < dealii::VectorizedArray<Number>::size(); ++il)
        if(rt_operator.get_cell_level_index()[ic][il][0] != dealii::numbers::invalid_unsigned_int)
        {
          typename dealii::DoFHandler<dim>::active_cell_iterator cell(
            &tria,
            rt_operator.get_cell_level_index()[ic][il][0],
            rt_operator.get_cell_level_index()[ic][il][1],
            &dof_handler_velocity);
          AssertThrow(cell->is_locally_owned(), dealii::ExcInternalError());

          bool const evaluates_velocity = intersect_lines_with_cell(cell);

          if(evaluates_velocity)
          {
            active_cell_index_to_evaluate_index[cell->active_cell_index()] =
              tmp_list_of_cells_to_evaluate.size();
            tmp_list_of_cells_to_evaluate.push_back(ic * dealii::VectorizedArray<Number>::size() +
                                                    il);
          }

          typename dealii::DoFHandler<dim>::active_cell_iterator cell_p =
            cell->as_dof_handler_iterator(dof_handler_pressure);
          cell_p->get_dof_indices(pressure_dof_indices);
          pressure_dof_indices_on_cell[cell_p->active_cell_index()] =
            dof_handler_pressure.locally_owned_dofs().index_within_set(pressure_dof_indices[0]);
        }

    list_of_cells_to_evaluate.resize(
      (tmp_list_of_cells_to_evaluate.size() + dealii::VectorizedArray<Number>::size() - 1) /
      dealii::VectorizedArray<Number>::size());
    for(unsigned int c = 0, i = 0; i < list_of_cells_to_evaluate.size(); ++i)
      for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v, ++c)
        list_of_cells_to_evaluate[i][v] = tmp_list_of_cells_to_evaluate[std::min<unsigned int>(
          c, tmp_list_of_cells_to_evaluate.size() - 1)];
    evaluated_dg_values_on_cells.reinit(
      list_of_cells_to_evaluate.size() * dealii::VectorizedArray<Number>::size(),
      dealii::Utilities::pow(dof_handler_velocity.get_fe().degree + 1, dim));

    double const tolerance = 1.e-8;

    // Save all cells and corresponding points on unit cell that are relevant for a given point
    // along the line.
    for(auto const & cell : dof_handler_pressure.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        unsigned int line_iterator = 0;
        for(const std::shared_ptr<Line<dim>> & line : data.lines)
        {
          AssertThrow(line->quantities.size() > 0,
                      dealii::ExcMessage("No quantities specified for line."));

          // cells and reference points for reference pressure (only one point for each line)
          for(const std::shared_ptr<Quantity> & quantity : line->quantities)
          {
            // evaluate quantities that involve pressure
            if(quantity->type == QuantityType::PressureCoefficient)
            {
              std::shared_ptr<QuantityPressureCoefficient<dim>> quantity_ref_pressure =
                std::dynamic_pointer_cast<QuantityPressureCoefficient<dim>>(quantity);

              // First, we move the line to the position of the current cell (vertex 0) in
              // averaging direction and check whether this new point is inside the current cell
              dealii::Point<dim> translated_point   = quantity_ref_pressure->reference_point;
              translated_point[averaging_direction] = cell->vertex(0)[averaging_direction];

              // If the new point lies in the current cell, we have to take the current cell into
              // account
              dealii::BoundingBox<dim> const mapping_bounding_box = mapping.get_bounding_box(cell);
              dealii::BoundingBox<dim> const bounding_box =
                mapping_bounding_box.create_extended_relative(0.2);
              if(bounding_box.point_inside(translated_point))
                try
                {
                  dealii::Point<dim> const p_unit =
                    mapping.transform_real_to_unit_cell(cell, translated_point);
                  if(dealii::GeometryInfo<dim>::is_inside_unit_cell(p_unit, tolerance))
                  {
                    cells_and_ref_points_ref_pressure[line_iterator].push_back(
                      std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator,
                                dealii::Point<dim>>(cell, p_unit));
                  }
                }
                catch(typename dealii::Mapping<dim>::ExcTransformationFailed &)
                {
                }
            }
          }
          ++line_iterator;
        }
      }
    }

    const unsigned      degree_dgq = dof_handler_velocity.get_fe().degree;
    dealii::QGauss<1>   gauss_1d(degree_dgq + 1);
    dealii::FE_DGQ<dim> fe_dummy(0);
    unsigned int        n_points = 0;
    for(const auto & line_points : cells_and_ref_points)
      for(const auto & [_, pts] : line_points)
      {
        n_points += pts.size();
      }
    inverse_jacobians_on_lines.clear();
    inverse_jacobians_on_lines.reserve(n_points);
    dealii::FEPointEvaluation<1, dim> fe_point_eval(mapping, fe_dummy, dealii::update_jacobians);
    std::vector<dealii::Point<dim>>   points;
    for(const auto & line_points : cells_and_ref_points)
      for(const auto & [cell, pts] : line_points)
      {
        points.clear();
        for(const auto & a : pts)
          points.push_back(a.second);
        fe_point_eval.reinit(cell, points);
        for(unsigned int i = 0; i < pts.size(); ++i)
          inverse_jacobians_on_lines.push_back(fe_point_eval.jacobian(i).covariant_form());
      }

    assert_all_line_points_are_found();

    polynomials_nodal =
      dealii::Polynomials::generate_complete_Lagrange_basis(gauss_1d.get_points());

    // Initialize non-matching mapping info
    nonmatching_mapping_info = std::make_shared<dealii::NonMatching::MappingInfo<dim, dim, Number>>(
      mapping, dealii::update_values | dealii::update_jacobians | dealii::update_gradients);
    std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator> cells;
    std::vector<std::vector<dealii::Point<dim>>>                        unit_points;
    for(unsigned int line_index = 0; line_index < cells_and_ref_points.size(); ++line_index)
    {
      for(const std::shared_ptr<Quantity> & quantity : data.lines[line_index]->quantities)
        if(quantity->type == QuantityType::Pressure)
        {
          for(const auto & cell_and_pts : cells_and_ref_points[line_index])
          {
            cells.push_back(cell_and_pts.first);
            unit_points.emplace_back();
            unit_points.back().resize(cell_and_pts.second.size() * gauss_1d.size());
            for(unsigned int p = 0, idx = 0; p < cell_and_pts.second.size(); ++p)
              for(unsigned int q = 0; q < gauss_1d.size(); ++q, ++idx)
                for(unsigned int d = 0; d < dim; ++d)
                  unit_points.back()[idx][d] = (d == averaging_direction) ?
                                                 gauss_1d.point(q)[0] :
                                                 cell_and_pts.second[p].second[d];
          }
        }
    }
    nonmatching_mapping_info->reinit_cells(cells, unit_points);
    evaluator_p = std::make_shared<dealii::FEPointEvaluation<1, dim, dim, Number>>(
      *nonmatching_mapping_info, dof_handler_pressure.get_fe());

    if(velocity_constraints != nullptr)
      setup_lifting(*velocity_constraints);

    create_directories(data.directory, mpi_comm);
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::evaluate(
  VectorType const & velocity,
  VectorType const & pressure,
  double const       time,
  double const       time_step_size_for_sampling)
{
  do_evaluate(velocity, pressure, time, time_step_size_for_sampling);
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::write_output(double const time)
{
  // Nothing to write without samples, e.g. in the first time step of a run
  // (where no time step has been sampled yet) or when the output was already
  // written in the same time step; the averages would be NaN.
  if(number_of_samples == 0)
    return;

  do_write_output(time);

  if(data.reset_integral_on_write)
    reset_time_integral_data();
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::print_headline(
  std::ofstream &    f,
  unsigned int const number_of_samples) const
{
  f << "number of samples: N = " << number_of_samples << " representing a time span of "
    << accumulated_time << ", last evaluation at t = " << time_last << std::endl;
}



void
mpi_sum_at_root(double * data_ptr, const unsigned int size, const MPI_Comm mpi_comm)
{
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    int ierr = MPI_Reduce(MPI_IN_PLACE, data_ptr, size, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
    AssertThrowMPI(ierr);
  }
  else
  {
    int ierr = MPI_Reduce(data_ptr, data_ptr, size, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
    AssertThrowMPI(ierr);
  }
}



template<int templ_stride_in, int templ_stride_out, typename Number>
void
apply_matrix_vector_vect_eo(const dealii::VectorizedArray<Number> * matrix,
                            const Number *                          in,
                            Number *                                out,
                            const int                               n_rows,
                            const int                               n_cols,
                            const int                               run_stride_in  = 0,
                            const int                               run_stride_out = 0)
{
  const unsigned int n_lanes    = dealii::VectorizedArray<Number>::size();
  const int          stride_in  = templ_stride_in > 0 ? templ_stride_in : run_stride_in;
  const int          stride_out = templ_stride_out > 0 ? templ_stride_out : run_stride_out;

  const int      n_actual_rows = (n_rows + 1) / 2;
  const int      n_chunks      = (n_actual_rows + n_lanes - 1) / n_lanes;
  const Number * in_back       = in + stride_in * (n_cols - 1);
  const int      n_actual_cols = (n_cols + 1) / 2;
  if(n_chunks == 1)
  {
    Number                          x_p   = (*in + *in_back);
    Number                          x_m   = (*in - *in_back);
    dealii::VectorizedArray<Number> sum_p = matrix[0] * x_p;
    dealii::VectorizedArray<Number> sum_m = matrix[1] * x_m;
    for(int i = 1; i < n_actual_cols; ++i)
    {
      in += stride_in;
      in_back -= stride_in;
      x_p = (*in + *in_back);
      x_m = (*in - *in_back);
      sum_p += matrix[2 * i] * x_p;
      sum_m += matrix[2 * i + 1] * x_m;
    }
    const dealii::VectorizedArray<Number> result_p = sum_p + sum_m;
    const dealii::VectorizedArray<Number> result_m = sum_p - sum_m;
    for(int i = 0; i < n_actual_rows; ++i, out += stride_out)
      *out = result_p[i];
    for(int i = n_rows / 2 - 1; i >= 0; --i, out += stride_out)
      *out = result_m[i];
  }
  else
    AssertThrow(false,
                dealii::ExcNotImplemented("Implement some loop unrolling n=" +
                                          std::to_string(n_rows)));
}



template<int dim, typename Number>
void
read_rt_cell_values(const unsigned int                                             degree_normal,
                    const Number *                                                 src_vector,
                    const dealii::AlignedVector<dealii::VectorizedArray<Number>> & matrix_n,
                    const dealii::AlignedVector<dealii::VectorizedArray<Number>> & matrix_t,
                    const dealii::ndarray<unsigned int, 2 * dim + 1> &             dof_indices,
                    std::vector<Number> &                                          tmp_array,
                    std::vector<dealii::Tensor<1, dim, Number>> &                  out)
{
  const unsigned int n_t                = degree_normal;
  const unsigned int n_n                = n_t + 1;
  const unsigned int dofs_per_face      = dealii::Utilities::pow(n_t, dim - 1);
  const unsigned int dofs_per_plane     = n_t * (n_t - 1);
  const unsigned int cell_dofs_per_comp = dofs_per_plane * (dim > 2 ? n_t : 1);

  tmp_array.resize(cell_dofs_per_comp + 2 * dofs_per_face + dealii::Utilities::pow(n_n, dim));
  Number * tmp2 = tmp_array.data() + cell_dofs_per_comp + 2 * dofs_per_face;

  for(unsigned int f = 0; f < 2; ++f)
  {
    const unsigned int idx = dof_indices[f];
    if(idx != dealii::numbers::invalid_unsigned_int)
      for(unsigned int i = 0; i < dofs_per_face; ++i)
        tmp_array[f * n_t + i * n_n] = src_vector[idx + i];
  }
  {
    unsigned int idx = dof_indices[2 * dim];
    for(unsigned int i = 0; i < dofs_per_face; ++i)
      for(unsigned int i_x = 1; i_x < n_t; ++i_x, ++idx)
        tmp_array[i_x + i * n_n] = src_vector[idx];
  }
  // perform interpolation in x direction, leave gaps in output to fit y interpolation
  for(unsigned int i_z = 0, i = 0; i_z < (dim > 2 ? n_t : 1); ++i_z)
  {
    for(unsigned int i_y = 0; i_y < n_t; ++i_y, ++i)
      apply_matrix_vector_vect_eo<1, 1>(
        matrix_n.data(), tmp_array.data() + i * n_n, tmp2 + (i_z * n_n + i_y) * n_n, n_n, n_n);

    // perform interpolation in y direction
    for(unsigned int i_x = 0; i_x < n_n; ++i_x)
      apply_matrix_vector_vect_eo<0, 0>(matrix_t.data(),
                                        tmp2 + i_z * n_n * n_n + i_x,
                                        tmp2 + i_z * n_n * n_n + i_x,
                                        n_n,
                                        n_t,
                                        n_n,
                                        n_n);
  }
  if(dim == 3)
    for(unsigned int i = 0; i < n_n * n_n; ++i)
      apply_matrix_vector_vect_eo<0, 0>(
        matrix_t.data(), tmp2 + i, &out[i][0], n_n, n_t, n_n * n_n, n_n * n_n * dim);

  // y component
  for(unsigned int f = 0; f < 2; ++f)
  {
    const unsigned int idx = dof_indices[2 + f];
    for(unsigned int i_z = 0, i = 0; i_z < (dim > 2 ? n_t : 1); ++i_z)
      for(unsigned int i_x = 0; i_x < n_t; ++i_x, ++i)
        tmp_array[f * n_t * n_t + i_z * n_t * n_n + i_x] = src_vector[idx + i];
  }
  {
    unsigned int idx = dof_indices[2 * dim] + cell_dofs_per_comp;
    for(unsigned int i_z = 0; i_z < (dim > 2 ? n_t : 1); ++i_z)
      for(unsigned int i_y = 1; i_y < n_t; ++i_y)
        for(unsigned int i_x = 0; i_x < n_t; ++i_x, ++idx)
          tmp_array[i_z * n_t * n_n + i_y * n_t + i_x] = src_vector[idx];
  }

  for(unsigned int i_z = 0, i = 0; i_z < (dim > 2 ? n_t : 1); ++i_z)
  {
    // perform interpolation in y direction
    for(unsigned int i_x = 0; i_x < n_t; ++i_x)
      apply_matrix_vector_vect_eo<0, 0>(matrix_n.data(),
                                        tmp_array.data() + i_z * n_t * n_n + i_x,
                                        tmp2 + i_z * n_n * n_n + i_x,
                                        n_n,
                                        n_n,
                                        n_t,
                                        n_n);

    // perform interpolation in x direction
    for(unsigned int i_y = 0; i_y < n_n; ++i_y, ++i)
    {
      apply_matrix_vector_vect_eo<1, 1>(matrix_t.data(), tmp2 + i * n_n, tmp2 + i * n_n, n_n, n_t);
    }
  }
  if(dim == 3)
    for(unsigned int i = 0; i < n_n * n_n; ++i)
      apply_matrix_vector_vect_eo<0, 0>(
        matrix_t.data(), tmp2 + i, &out[i][1], n_n, n_t, n_n * n_n, n_n * n_n * dim);

  // z component
  if constexpr(dim == 3)
  {
    for(unsigned int f = 0; f < 2; ++f)
    {
      const unsigned int idx = dof_indices[4 + f];
      for(unsigned int i = 0; i < dofs_per_face; ++i)
        tmp_array[f * n_t * dofs_per_face + i] = src_vector[idx + i];
    }
    {
      unsigned int idx = dof_indices[2 * dim] + 2 * cell_dofs_per_comp;
      for(unsigned int i_z = 1; i_z < n_t; ++i_z)
        for(unsigned int i_y = 0; i_y < n_t; ++i_y)
          for(unsigned int i_x = 0; i_x < n_t; ++i_x, ++idx)
            tmp_array[i_z * n_t * n_t + i_y * n_t + i_x] = src_vector[idx];
    }
    for(unsigned int i = 0; i < n_t * n_t; ++i)
      apply_matrix_vector_vect_eo<0, 0>(
        matrix_n.data(), tmp_array.data() + i, tmp2 + i, n_n, n_n, n_t * n_t, n_n * n_n);
    for(unsigned int i_z = 0; i_z < n_n; ++i_z)
    {
      for(unsigned int i_x = 0; i_x < n_t; ++i_x)
        apply_matrix_vector_vect_eo<0, 0>(matrix_t.data(),
                                          tmp2 + i_z * n_n * n_n + i_x,
                                          tmp2 + i_z * n_n * n_n + i_x,
                                          n_n,
                                          n_t,
                                          n_t,
                                          n_t);
      for(unsigned int i_y = 0; i_y < n_n; ++i_y)
        apply_matrix_vector_vect_eo<1, dim>(matrix_t.data(),
                                            tmp2 + i_z * n_n * n_n + i_y * n_t,
                                            &out[i_z * n_n * n_n + i_y * n_n][2],
                                            n_n,
                                            n_t);
    }
  }
}

template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::setup_lifting(
  dealii::AffineConstraints<Number> const & constraints)
{
  dealii::FiniteElement<dim> const & fe = dof_handler_velocity.get_fe();
  if(dynamic_cast<dealii::FE_RaviartThomasNodal<dim> const *>(&fe) == nullptr)
    return;

  AssertThrow(averaging_direction == dim - 1, dealii::ExcNotImplemented());

  if(shape_values_eo_n.empty())
    fill_rt_shape_values();

  unsigned int const n               = fe.degree + 1;
  unsigned int const n_face_points   = dealii::Utilities::pow(n, dim - 1);
  unsigned int const n_cell_points   = dealii::Utilities::pow(n, dim);
  unsigned int const dofs_per_face   = fe.n_dofs_per_face();
  unsigned int const start_cell_dofs = 2 * dim * dofs_per_face;
  unsigned int const n_cell_dofs     = fe.n_dofs_per_cell() - start_cell_dofs;

  dealii::QGauss<1> const gauss_1d(n);
  {
    std::vector<dealii::Polynomials::Polynomial<double>> const lagrange =
      dealii::Polynomials::generate_complete_Lagrange_basis(gauss_1d.get_points());
    for(unsigned int s = 0; s < 2; ++s)
    {
      lifting_face_values[s].resize(n);
      lifting_face_values_by_weight[s].resize(n);
      for(unsigned int i = 0; i < n; ++i)
      {
        lifting_face_values[s][i]           = lagrange[i].value(double(s));
        lifting_face_values_by_weight[s][i] = lagrange[i].value(double(s)) / gauss_1d.weight(i);
      }
    }
  }

  // Points on the faces in the lexicographic order of the tangential
  // coordinates, and evaluators for the geometry
  dealii::FE_DGQ<dim> const            fe_dummy(0);
  std::vector<dealii::Quadrature<dim>> face_quadratures;
  for(unsigned int f = 0; f < 2 * dim; ++f)
  {
    unsigned int const              d = f / 2;
    std::vector<dealii::Point<dim>> points(n_face_points);
    for(unsigned int t = 0; t < n_face_points; ++t)
    {
      unsigned int idx[2] = {t % n, t / n};
      for(unsigned int e = 0, c = 0; e < dim; ++e)
        if(e == d)
          points[t][e] = double(f % 2);
        else
          points[t][e] = gauss_1d.point(idx[c++])[0];
    }
    face_quadratures.emplace_back(points, std::vector<double>(n_face_points, 1.0));
  }
  dealii::FEValues<dim>                               fe_values_cell(mapping,
                                       fe_dummy,
                                       dealii::Quadrature<dim>(gauss_1d),
                                       dealii::update_jacobians);
  std::vector<std::shared_ptr<dealii::FEValues<dim>>> fe_values_face;
  for(unsigned int f = 0; f < 2 * dim; ++f)
    fe_values_face.push_back(
      std::make_shared<dealii::FEValues<dim>>(mapping,
                                              fe_dummy,
                                              face_quadratures[f],
                                              dealii::update_jacobians |
                                                dealii::update_quadrature_points));

  std::vector<std::vector<unsigned int>> const face_permutation =
    ::Helper::get_rt_face_permutation(fe);

  // Resolve the constraints of the periodic faces to the DoF numbers shared
  // with the other side, the remaining constraints need to be homogeneous
  // Dirichlet constraints, which give zero values
  auto const resolve = [&](dealii::types::global_dof_index const a) {
    auto const line = constraints.get_constraint_entries(a);
    if(line != nullptr && line->size() == 1 && (*line)[0].second == Number(1.0))
      return (*line)[0].first;
    AssertThrow(line == nullptr || line->empty(),
                dealii::ExcMessage("Unsupported constraint for lifting"));
    AssertThrow(not constraints.is_inhomogeneously_constrained(a),
                dealii::ExcMessage("Lifting only implemented for homogeneous Dirichlet data"));
    return a;
  };

  dealii::IndexSet const & owned_dofs = dof_handler_velocity.locally_owned_dofs();
  dealii::IndexSet         ghost_dofs(owned_dofs.size());

  // Starting DoF index of the 2*dim faces and the cell interior in global
  // numbering
  std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  auto const                                   get_entity_indices =
    [&](typename dealii::DoFHandler<dim>::cell_iterator const & cell) {
      cell->get_dof_indices(dof_indices);
      for(dealii::types::global_dof_index & a : dof_indices)
        a = resolve(a);
      std::array<dealii::types::global_dof_index, 2 * dim + 1> entities;
      for(unsigned int f = 0; f < 2 * dim; ++f)
      {
        entities[f] = dof_indices[f * dofs_per_face] - face_permutation[f][0];
        for(unsigned int i = 0; i < dofs_per_face; ++i)
          AssertThrow(dof_indices[f * dofs_per_face + i] == entities[f] + face_permutation[f][i],
                      dealii::ExcMessage("The DoFs of each face need to be contiguous"));
      }
      entities[2 * dim] = dof_indices[start_cell_dofs];
      for(unsigned int i = 0; i < n_cell_dofs; ++i)
        AssertThrow(dof_indices[start_cell_dofs + i] == entities[2 * dim] + i,
                    dealii::ExcInternalError());
      for(dealii::types::global_dof_index const a : dof_indices)
        if(not owned_dofs.is_element(a))
          ghost_dofs.add_index(a);
      return entities;
    };

  auto const geometry_is_equal = [](LiftingGeometry const & a, LiftingGeometry const & b) {
    auto const close = [](double const x, double const y, double const scale) {
      return std::abs(x - y) <= 1e-10 * scale;
    };
    double scale = 0;
    for(Number const v : a.det_jacobian)
      scale = std::max<double>(scale, std::abs(v));
    for(unsigned int q = 0; q < a.det_jacobian.size(); ++q)
      if(not close(a.det_jacobian[q], b.det_jacobian[q], scale))
        return false;
    for(unsigned int i = 0; i < a.area_normal.size(); ++i)
    {
      if(a.neighbor_point[i] != b.neighbor_point[i])
        return false;
      double const scale_n = a.area_normal[i].norm() + 1e-300;
      if((a.area_normal[i] - b.area_normal[i]).norm() > 1e-10 * scale_n)
        return false;
      double const scale_p = a.piola_cell[i].norm() + a.piola_neighbor[i].norm();
      if((a.piola_cell[i] - b.piola_cell[i]).norm() > 1e-10 * scale_p ||
         (a.piola_neighbor[i] - b.piola_neighbor[i]).norm() > 1e-10 * scale_p)
        return false;
    }
    return true;
  };

  // geometry data of the cells in the same column (same coordinates except
  // in the averaging direction)
  std::map<std::array<long long, dim - 1>, std::vector<unsigned int>> geometry_of_column;

  lifting_geometry.clear();
  lifting_cell_data.clear();
  lifting_cell_data.resize(data.lines.size());

  std::vector<std::vector<std::array<dealii::types::global_dof_index, 2 * dim + 1>>>
    global_entities_own(data.lines.size());
  std::vector<
    std::vector<std::array<std::array<dealii::types::global_dof_index, 2 * dim + 1>, 2 * dim>>>
    global_entities_neighbor(data.lines.size());

  for(unsigned int line_index = 0; line_index < data.lines.size(); ++line_index)
  {
    bool has_dissipation = false;
    for(std::shared_ptr<Quantity> const & quantity : data.lines[line_index]->quantities)
      if(quantity->type == QuantityType::Dissipation)
        has_dissipation = true;
    if(not has_dissipation)
      continue;

    auto const &                         cells = cells_and_ref_points[line_index];
    std::map<unsigned int, unsigned int> active_index_to_line_index;
    for(unsigned int j = 0; j < cells.size(); ++j)
      active_index_to_line_index[cells[j].first->active_cell_index()] = j;

    lifting_cell_data[line_index].resize(cells.size());
    global_entities_own[line_index].resize(cells.size());
    global_entities_neighbor[line_index].resize(cells.size());

    for(unsigned int j = 0; j < cells.size(); ++j)
    {
      typename dealii::DoFHandler<dim>::active_cell_iterator const & cell = cells[j].first;
      LiftingCellData & cell_data        = lifting_cell_data[line_index][j];
      global_entities_own[line_index][j] = get_entity_indices(cell);

      LiftingGeometry geometry;
      geometry.det_jacobian.resize(n_cell_points);
      geometry.piola_cell.resize(2 * dim * n_face_points);
      geometry.piola_neighbor.resize(2 * dim * n_face_points);
      geometry.area_normal.resize(2 * dim * n_face_points);
      geometry.neighbor_point.resize(2 * dim * n_face_points,
                                     dealii::numbers::invalid_unsigned_int);

      fe_values_cell.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell));
      for(unsigned int q = 0; q < n_cell_points; ++q)
      {
        dealii::Tensor<2, dim> const jac = fe_values_cell.jacobian(q);
        geometry.det_jacobian[q]         = determinant(jac);
      }

      for(unsigned int f = 0; f < 2 * dim; ++f)
      {
        dealii::FEValues<dim> & fe_face = *fe_values_face[f];
        fe_face.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell));
        std::vector<dealii::Point<dim>> const points_cell = fe_face.get_quadrature_points();
        dealii::Tensor<1, dim>                normal_ref;
        normal_ref[f / 2] = (f % 2) ? 1.0 : -1.0;
        for(unsigned int t = 0; t < n_face_points; ++t)
        {
          dealii::Tensor<2, dim> const jac            = fe_face.jacobian(t);
          double const                 det            = determinant(jac);
          geometry.piola_cell[f * n_face_points + t]  = jac / det;
          geometry.area_normal[f * n_face_points + t] = det * (transpose(invert(jac)) * normal_ref);
        }

        bool const has_neighbor       = cell->has_periodic_neighbor(f) || not cell->at_boundary(f);
        cell_data.neighbor_face[f]    = dealii::numbers::invalid_unsigned_int;
        cell_data.neighbor_in_line[f] = dealii::numbers::invalid_unsigned_int;
        if(not has_neighbor)
          continue;

        bool const is_periodic = cell->has_periodic_neighbor(f);
        typename dealii::DoFHandler<dim>::cell_iterator const neighbor =
          is_periodic ? cell->periodic_neighbor(f) : cell->neighbor(f);
        AssertThrow(neighbor->is_active() && neighbor->level() == cell->level() &&
                      not neighbor->is_artificial(),
                    dealii::ExcNotImplemented("Lifting not implemented for hanging nodes"));
        unsigned int const face_neighbor =
          is_periodic ? cell->periodic_neighbor_face_no(f) : cell->neighbor_face_no(f);
        cell_data.neighbor_face[f] = face_neighbor;

        auto const it = active_index_to_line_index.find(neighbor->active_cell_index());
        if(it != active_index_to_line_index.end())
          cell_data.neighbor_in_line[f] = it->second;
        else
          global_entities_neighbor[line_index][j][f] = get_entity_indices(neighbor);

        // match the points on the two sides of the face by their position,
        // removing the shift of periodic faces via the face centers
        dealii::FEValues<dim> & fe_face_n = *fe_values_face[face_neighbor];
        fe_face_n.reinit(typename dealii::Triangulation<dim>::cell_iterator(neighbor));
        std::vector<dealii::Point<dim>> const & points_neighbor = fe_face_n.get_quadrature_points();
        dealii::Tensor<1, dim>                  shift;
        for(unsigned int t = 0; t < n_face_points; ++t)
          shift += (points_cell[t] - points_neighbor[t]) / double(n_face_points);
        double const tolerance = 1e-6 * cell->diameter();
        for(unsigned int t = 0; t < n_face_points; ++t)
        {
          unsigned int match    = dealii::numbers::invalid_unsigned_int;
          double       min_dist = std::numeric_limits<double>::max();
          for(unsigned int t2 = 0; t2 < n_face_points; ++t2)
          {
            double const dist = (points_cell[t] - (points_neighbor[t2] + shift)).norm();
            if(dist < min_dist)
            {
              min_dist = dist;
              match    = t2;
            }
          }
          AssertThrow(min_dist < tolerance,
                      dealii::ExcMessage("Could not match points on face, distance " +
                                         std::to_string(min_dist)));
          geometry.neighbor_point[f * n_face_points + t] = match;
          dealii::Tensor<2, dim> const jac               = fe_face_n.jacobian(match);
          geometry.piola_neighbor[f * n_face_points + t] = jac / determinant(jac);
        }
      }

      // find or insert geometry data
      std::array<long long, dim - 1> key;
      {
        dealii::Point<dim> const center = cell->center();
        double const             h      = cell->minimum_vertex_distance();
        for(unsigned int d = 0, c = 0; d < dim; ++d)
          if(d != averaging_direction)
            key[c++] = std::llround(center[d] / (1e-3 * h));
      }
      std::vector<unsigned int> & candidates = geometry_of_column[key];
      cell_data.geometry_index               = dealii::numbers::invalid_unsigned_int;
      for(unsigned int const c : candidates)
        if(geometry_is_equal(lifting_geometry[c], geometry))
        {
          cell_data.geometry_index = c;
          break;
        }
      if(cell_data.geometry_index == dealii::numbers::invalid_unsigned_int)
      {
        cell_data.geometry_index = lifting_geometry.size();
        candidates.push_back(lifting_geometry.size());
        lifting_geometry.push_back(std::move(geometry));
      }
    }
  }

  // Vector with ghosts for all needed cells, and translation of the indices
  ghost_dofs.compress();
  auto const partitioner =
    std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_dofs, ghost_dofs, mpi_comm);
  velocity_lifting.reinit(partitioner);

  auto const to_local =
    [&](std::array<dealii::types::global_dof_index, 2 * dim + 1> const & global) {
      std::array<unsigned int, 2 * dim + 1> local;
      for(unsigned int e = 0; e < 2 * dim + 1; ++e)
      {
        unsigned int const n_dofs = (e < 2 * dim) ? dofs_per_face : n_cell_dofs;
        local[e]                  = partitioner->global_to_local(global[e]);
        AssertThrow(partitioner->global_to_local(global[e] + n_dofs - 1) == local[e] + n_dofs - 1,
                    dealii::ExcInternalError());
      }
      return local;
    };
  for(unsigned int line_index = 0; line_index < data.lines.size(); ++line_index)
    for(unsigned int j = 0; j < lifting_cell_data[line_index].size(); ++j)
    {
      LiftingCellData & cell_data = lifting_cell_data[line_index][j];
      cell_data.dof_indices       = to_local(global_entities_own[line_index][j]);
      for(unsigned int f = 0; f < 2 * dim; ++f)
        if(cell_data.neighbor_face[f] != dealii::numbers::invalid_unsigned_int &&
           cell_data.neighbor_in_line[f] == dealii::numbers::invalid_unsigned_int)
          cell_data.neighbor_dof_indices[f] = to_local(global_entities_neighbor[line_index][j][f]);
    }

  lifting_constrained_owned_dofs.clear();
  for(unsigned int i = 0; i < owned_dofs.n_elements(); ++i)
    if(constraints.is_constrained(owned_dofs.nth_index_in_set(i)))
      lifting_constrained_owned_dofs.push_back(i);

  lifting_is_set_up   = true;
  lifting_constraints = &constraints;

  unsigned int n_cells = 0;
  for(auto const & cells : lifting_cell_data)
    n_cells += cells.size();
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << "Line plot statistics: lifted gradient for dissipation on "
        << dealii::Utilities::MPI::sum(n_cells, mpi_comm) << " cells with "
        << dealii::Utilities::MPI::sum(static_cast<unsigned int>(lifting_geometry.size()), mpi_comm)
        << " distinct geometries" << std::endl;
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::compute_lifting_on_cell(
  unsigned int const                            line_index,
  unsigned int const                            cell_index_in_line,
  std::vector<dealii::Tensor<2, dim, Number>> & lifting,
  std::vector<dealii::Tensor<1, dim, Number>> & tmp_neighbor,
  std::vector<Number> &                         tmp_array,
  double &                                      max_normal_jump)
{
  LiftingCellData const & cell_data = lifting_cell_data[line_index][cell_index_in_line];
  LiftingGeometry const & geometry  = lifting_geometry[cell_data.geometry_index];

  unsigned int const n             = dof_handler_velocity.get_fe().degree + 1;
  unsigned int const n_face_points = dealii::Utilities::pow(n, dim - 1);
  unsigned int const n_cell_points = dealii::Utilities::pow(n, dim);
  unsigned int const strides[3]    = {1, n, n * n};

  // offset of the point with index t on face f of the cell (excluding the
  // index in normal direction)
  auto const face_offset = [&](unsigned int const f, unsigned int const t) {
    unsigned int const idx[2] = {t % n, t / n};
    unsigned int       offset = 0;
    for(unsigned int e = 0, c = 0; e < dim; ++e)
      if(e != f / 2)
        offset += idx[c++] * strides[e];
    return offset;
  };
  // interpolate the reference velocity in the Gauss points to the point t on
  // face f
  auto const face_value =
    [&](dealii::Tensor<1, dim, Number> const * values, unsigned int const f, unsigned int const t) {
      unsigned int const             offset = face_offset(f, t);
      unsigned int const             stride = strides[f / 2];
      dealii::Tensor<1, dim, Number> result;
      for(unsigned int i = 0; i < n; ++i)
        result += lifting_face_values[f % 2][i] * values[offset + i * stride];
      return result;
    };

  std::vector<dealii::Tensor<1, dim, Number>> const & values_cell =
    reference_velocity_on_line[cell_index_in_line];

  lifting.resize(n_cell_points);
  std::fill(lifting.begin(), lifting.end(), dealii::Tensor<2, dim, Number>());

  for(unsigned int f = 0; f < 2 * dim; ++f)
  {
    unsigned int const                     face_neighbor   = cell_data.neighbor_face[f];
    dealii::Tensor<1, dim, Number> const * values_neighbor = nullptr;
    if(face_neighbor != dealii::numbers::invalid_unsigned_int)
    {
      if(cell_data.neighbor_in_line[f] != dealii::numbers::invalid_unsigned_int)
        values_neighbor = reference_velocity_on_line[cell_data.neighbor_in_line[f]].data();
      else
      {
        tmp_neighbor.resize(n_cell_points);
        read_rt_cell_values(dof_handler_velocity.get_fe().degree,
                            velocity_lifting.begin(),
                            shape_values_eo_n,
                            shape_values_eo_t,
                            cell_data.neighbor_dof_indices[f],
                            tmp_array,
                            tmp_neighbor);
        values_neighbor = tmp_neighbor.data();
      }
    }

    unsigned int const stride = strides[f / 2];
    for(unsigned int t = 0; t < n_face_points; ++t)
    {
      unsigned int const                   idx = f * n_face_points + t;
      dealii::Tensor<1, dim, Number> const u_cell =
        geometry.piola_cell[idx] * face_value(values_cell.data(), f, t);

      // u* - u with central flux u* = {{u}} on interior faces and u* = 0 on
      // Dirichlet boundaries
      dealii::Tensor<1, dim, Number> difference;
      if(values_neighbor != nullptr)
      {
        dealii::Tensor<1, dim, Number> const u_neighbor =
          geometry.piola_neighbor[idx] *
          face_value(values_neighbor, face_neighbor, geometry.neighbor_point[idx]);
        difference = Number(0.5) * (u_neighbor - u_cell);

        // The normal component is continuous for H(div) conforming
        // elements, which we use to check the matching of the face data
        double const scale = (u_cell.norm() + u_neighbor.norm()) * geometry.area_normal[idx].norm();
        if(scale > 0)
          max_normal_jump =
            std::max(max_normal_jump,
                     std::abs(double((u_neighbor - u_cell) * geometry.area_normal[idx])) / scale);
      }
      else
        difference = -u_cell;

      dealii::Tensor<2, dim, Number> const jump =
        outer_product(difference, geometry.area_normal[idx]);
      unsigned int const offset = face_offset(f, t);
      for(unsigned int i = 0; i < n; ++i)
      {
        unsigned int const q = offset + i * stride;
        lifting[q] += (lifting_face_values_by_weight[f % 2][i] / geometry.det_jacobian[q]) * jump;
      }
    }
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::check_lifting_on_cell(
  unsigned int const                                  line_index,
  unsigned int const                                  cell_index_in_line,
  std::vector<dealii::Tensor<2, dim, Number>> const & lifting,
  dealii::FEValues<dim> &                             fe_values,
  dealii::FEFaceValues<dim> &                         fe_face_values,
  dealii::FEFaceValues<dim> &                         fe_face_values_neighbor,
  std::array<double, 5> &                             result) const
{
  typename dealii::DoFHandler<dim>::active_cell_iterator const & cell =
    cells_and_ref_points[line_index][cell_index_in_line].first;
  LiftingCellData const &            cell_data = lifting_cell_data[line_index][cell_index_in_line];
  LiftingGeometry const &            geometry  = lifting_geometry[cell_data.geometry_index];
  dealii::FiniteElement<dim> const & fe        = dof_handler_velocity.get_fe();
  unsigned int const                 n         = fe.degree + 1;
  dealii::QGauss<1> const            gauss_1d(n);
  dealii::FEValuesExtractors::Vector const velocities(0);

  // DoF values of a cell, resolving the constraints in the same way as
  // setup_lifting(), but independently of the compressed indices
  auto const get_dof_values = [&](typename dealii::DoFHandler<dim>::cell_iterator const & c) {
    std::vector<dealii::types::global_dof_index> indices(fe.n_dofs_per_cell());
    c->get_dof_indices(indices);
    std::vector<double> values(fe.n_dofs_per_cell());
    for(unsigned int i = 0; i < indices.size(); ++i)
    {
      auto const line = lifting_constraints->get_constraint_entries(indices[i]);
      if(line != nullptr && line->size() == 1)
        values[i] = velocity_lifting((*line)[0].first);
      else if(lifting_constraints->is_constrained(indices[i]))
        values[i] = 0.;
      else
        values[i] = velocity_lifting(indices[i]);
    }
    return values;
  };
  auto const evaluate = [&](dealii::FEValuesBase<dim> const & fev,
                            std::vector<double> const &       values,
                            unsigned int const                q) {
    dealii::Tensor<1, dim> u;
    for(unsigned int i = 0; i < values.size(); ++i)
      u += values[i] * fev[velocities].value(i, q);
    return u;
  };

  std::vector<double> const values_cell = get_dof_values(cell);

  // integral of the broken gradient, and of the lifting with the Gauss
  // quadrature of the lifting
  fe_values.reinit(cell);
  dealii::Tensor<2, dim> integral_gradient;
  for(unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
  {
    dealii::Tensor<2, dim> gradient;
    for(unsigned int i = 0; i < values_cell.size(); ++i)
      gradient += values_cell[i] * fe_values[velocities].gradient(i, q);
    integral_gradient += gradient * fe_values.JxW(q);
    result[4] += gradient.norm_square() * fe_values.JxW(q);
  }

  unsigned int const     n_cell_points = dealii::Utilities::pow(n, dim);
  std::vector<double>    mass_weights(n_cell_points);
  dealii::Tensor<2, dim> integral_lifting;
  for(unsigned int q = 0; q < n_cell_points; ++q)
  {
    double       weight = 1.;
    unsigned int qq     = q;
    for(unsigned int d = 0; d < dim; ++d, qq /= n)
      weight *= gauss_1d.weight(qq % n);
    mass_weights[q] = weight * std::abs(geometry.det_jacobian[q]);
    dealii::Tensor<2, dim> const r(lifting[q]);
    integral_lifting += r * mass_weights[q];
    result[3] += r.norm_square() * mass_weights[q];
  }

  // face integrals
  dealii::Quadrature<dim - 1> const &  face_quadrature = fe_face_values.get_quadrature();
  dealii::Tensor<2, dim>               integral_flux;
  std::vector<dealii::Tensor<2, dim>>  rhs_test(n_cell_points);
  std::vector<std::array<double, dim>> shape_1d(n);
  for(unsigned int f = 0; f < 2 * dim; ++f)
  {
    fe_face_values.reinit(cell, f);
    dealii::Quadrature<dim> const unit_points =
      dealii::QProjector<dim>::project_to_face(dealii::ReferenceCells::get_hypercube<dim>(),
                                               face_quadrature,
                                               f,
                                               cell->combined_face_orientation(f));
    std::vector<dealii::Point<dim>> const & points = fe_face_values.get_quadrature_points();

    bool const          has_neighbor = cell->has_periodic_neighbor(f) || not cell->at_boundary(f);
    std::vector<double> values_neighbor;
    std::vector<unsigned int> match(face_quadrature.size());
    if(has_neighbor)
    {
      bool const is_periodic = cell->has_periodic_neighbor(f);
      typename dealii::DoFHandler<dim>::cell_iterator const neighbor =
        is_periodic ? cell->periodic_neighbor(f) : cell->neighbor(f);
      unsigned int const face_neighbor =
        is_periodic ? cell->periodic_neighbor_face_no(f) : cell->neighbor_face_no(f);
      fe_face_values_neighbor.reinit(neighbor, face_neighbor);
      values_neighbor = get_dof_values(neighbor);
      std::vector<dealii::Point<dim>> const & points_n =
        fe_face_values_neighbor.get_quadrature_points();
      dealii::Tensor<1, dim> shift;
      for(unsigned int q = 0; q < points.size(); ++q)
        shift += (points[q] - points_n[q]) / double(points.size());
      for(unsigned int q = 0; q < points.size(); ++q)
      {
        double min_dist = std::numeric_limits<double>::max();
        for(unsigned int q2 = 0; q2 < points.size(); ++q2)
          if((points[q] - points_n[q2] - shift).norm() < min_dist)
          {
            min_dist = (points[q] - points_n[q2] - shift).norm();
            match[q] = q2;
          }
        AssertThrow(min_dist < 1e-6 * cell->diameter(), dealii::ExcInternalError());
      }
    }

    for(unsigned int q = 0; q < face_quadrature.size(); ++q)
    {
      dealii::Tensor<1, dim> const u = evaluate(fe_face_values, values_cell, q);
      dealii::Tensor<1, dim> const u_star =
        has_neighbor ? 0.5 * (u + evaluate(fe_face_values_neighbor, values_neighbor, match[q])) :
                       dealii::Tensor<1, dim>();
      dealii::Tensor<1, dim> const normal = fe_face_values.normal_vector(q);
      double const                 JxW    = fe_face_values.JxW(q);
      integral_flux += outer_product(u_star, normal) * JxW;
      dealii::Tensor<2, dim> const jump = outer_product(u_star - u, normal) * JxW;

      for(unsigned int i = 0; i < n; ++i)
        for(unsigned int d = 0; d < dim; ++d)
          shape_1d[i][d] = polynomials_nodal[i].value(unit_points.point(q)[d]);
      for(unsigned int qc = 0; qc < n_cell_points; ++qc)
      {
        double       shape = 1.;
        unsigned int qq    = qc;
        for(unsigned int d = 0; d < dim; ++d, qq /= n)
          shape *= shape_1d[qq % n][d];
        rhs_test[qc] += shape * jump;
      }
    }
  }

  // identity (1)
  double const scale = integral_flux.norm() + integral_gradient.norm();
  if(scale > 0)
    result[0] =
      std::max(result[0], (integral_gradient + integral_lifting - integral_flux).norm() / scale);

  // identity (2)
  for(unsigned int q = 0; q < n_cell_points; ++q)
  {
    result[1] =
      std::max(result[1],
               (dealii::Tensor<2, dim>(lifting[q]) * mass_weights[q] - rhs_test[q]).norm());
    result[2] = std::max(result[2], rhs_test[q].norm());
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::do_evaluate(
  VectorType const & velocity,
  VectorType const & pressure,
  double const       time,
  double const       time_step_size_for_sampling)
{
  dealii::Timer timer;
  using VectorizedArrayType = dealii::VectorizedArray<Number>;
  // increment number of samples
  number_of_samples++;
  accumulated_time += time_step_size_for_sampling;
  time_last = time;

  dealii::FiniteElement<dim> const & fe_u = dof_handler_velocity.get_fe();

  if(rt_operator != nullptr)
  {
    velocity.update_ghost_values();
    dealii::AlignedVector<dealii::Tensor<1, dim, VectorizedArrayType>> eval_field(
      evaluated_dg_values_on_cells.size(1));
    for(unsigned int i = 0; i < list_of_cells_to_evaluate.size(); ++i)
    {
      rt_operator->evaluate_field(velocity, list_of_cells_to_evaluate[i], eval_field);
      std::array<unsigned int, VectorizedArrayType::size()> store_indices;
      for(unsigned int j = 0; j < store_indices.size(); ++j)
        store_indices[j] = j * dim * eval_field.size();
      dealii::vectorized_transpose_and_store(
        false,
        dim * eval_field.size(),
        &eval_field[0][0],
        store_indices.data(),
        &evaluated_dg_values_on_cells(i * VectorizedArrayType::size(), 0)[0]);
    }
  }
  else if(dof_indices_on_cell.empty())
  {
    dof_indices_on_cell.reserve(jacobians_at_nodal_points.size(0));
    std::vector<dealii::types::global_dof_index> dof_indices(fe_u.dofs_per_cell);
    const bool is_rt_element = fe_u.get_name().find("RaviartThomas") != std::string::npos;
    for(const auto & line_points : cells_and_ref_points)
      for(const auto & [cell, _] : line_points)
      {
        cell->get_dof_indices(dof_indices);
        std::array<unsigned int, 2 * dim + 1> indices;
        std::fill(indices.begin(), indices.end(), dealii::numbers::invalid_unsigned_int);
        if(is_rt_element)
        {
          for(unsigned int f = 0; f < 2 * dim + 1; ++f)
            indices[f] =
              velocity.get_partitioner()->global_to_local(dof_indices[f * fe_u.dofs_per_face]);
        }
        else
          indices[0] = velocity.get_partitioner()->global_to_local(dof_indices[0]);
        dof_indices_on_cell.push_back(indices);
      }
  }

  unsigned int total_length = 0;
  for(auto const & line : data.lines)
    total_length += line->n_points;

  std::vector<double>                                  length_local(total_length);
  std::vector<dealii::Tensor<1, dim, double>>          velocity_local(total_length);
  std::vector<double>                                  wall_shear_local(total_length);
  std::vector<dealii::SymmetricTensor<2, dim, double>> reynolds_local(total_length);
  std::vector<double>                                  pressure_local(total_length);
  std::vector<double>                                  reference_pressure_local(data.lines.size());
  std::vector<double>                                  dissipation_local(total_length);
  std::vector<double>                                  grid_size_local(total_length);
  std::vector<double>                                  dissipation_lifted_local(total_length);

  // Weighted second moments <x^2>_z (integrated using the same quadrature/Jacobian
  // weight as the mean computed into the `*_local` vectors above, i.e. NOT an unweighted
  // average over the sample points, since the points along the homogeneous direction are
  // not evenly spaced), used to compute the instantaneous (not time-integrated) spatial
  // variance for the current sample as Var = <x^2>_z - mean^2, where `mean` is the
  // (weighted) mean already computed above and <x^2>_z is this second moment normalized
  // by the same weight sum as the mean (`length_local` for skin friction and dissipation;
  // `pressure_weight_local` for pressure). Velocity has no such vector since its variance
  // is identical to the diagonal entries of the Reynolds stresses.
  std::vector<double> wall_shear_sq_local(total_length);
  std::vector<double> dissipation_sq_local(total_length);
  std::vector<double> pressure_sq_local(total_length);
  std::vector<double> pressure_weight_local(total_length);

  // use quadrature for averaging in homogeneous direction
  const unsigned int              n_q_points_1d = fe_u.degree + 1;
  dealii::QGauss<1>               gauss_1d(n_q_points_1d);
  std::vector<dealii::Point<dim>> points;

  std::vector<dealii::Tensor<1, dim, Number>> velocity_dgq_on_cell(
    jacobians_at_nodal_points.size(1));
  std::vector<Number>                                              tmp_array;
  std::array<dealii::ndarray<VectorizedArrayType, 2, dim - 1>, 20> shapes_2d;

  std::vector<dealii::Tensor<1, dim, VectorizedArrayType>> velocities_in_averaging_direction(
    n_q_points_1d);
  std::vector<dealii::Tensor<2, dim, VectorizedArrayType>>
    velocity_gradients_in_averaging_direction(n_q_points_1d);

  dealii::Table<2, Number> shapes_avg_direction(gauss_1d.size(), polynomials_nodal.size());
  for(unsigned int q = 0; q < gauss_1d.size(); ++q)
    for(unsigned int i = 0; i < polynomials_nodal.size(); ++i)
    {
      std::array<double, 2> val_and_deriv;
      polynomials_nodal[i].value(gauss_1d.point(q)[0], 1, val_and_deriv.data());
      AssertThrow(std::abs(val_and_deriv[0] - (i == q ? 1 : 0)) < 1e-14,
                  dealii::ExcInternalError());
      shapes_avg_direction[q][i] = val_and_deriv[1];
    }

  const unsigned int n_points_in_plane = dealii::Utilities::pow(n_q_points_1d, dim - 1);
  std::vector<dealii::Tensor<1, dim, Number>>          cell_averaged_velocity;
  std::vector<dealii::SymmetricTensor<2, dim, Number>> cell_averaged_reynolds;

  if(rt_operator == nullptr)
    velocity.update_ghost_values();
  if(dof_handler_pressure.get_fe().dofs_per_vertex > 0)
    pressure.update_ghost_values();

  // Copy the velocity into the vector with ghosts for the lifting. The
  // locally owned entries of the vector of the Raviart-Thomas operator are
  // the first ones (the unconstrained DoFs) of the numbering of the
  // DoFHandler; the constrained entries (homogeneous Dirichlet data, or
  // periodic faces that are resolved in the indices) are set to zero.
  std::vector<dealii::Tensor<2, dim, Number>> lifting_on_cell;
  std::vector<dealii::Tensor<1, dim, Number>> lifting_tmp_neighbor;
  double                                      max_normal_jump = 0.;

  // on the first sample, check the lifting against an independent
  // evaluation, see check_lifting_on_cell()
  std::array<double, 5>                      lifting_check_result = {};
  std::unique_ptr<dealii::FEValues<dim>>     check_fe_values;
  std::unique_ptr<dealii::FEFaceValues<dim>> check_fe_face_values, check_fe_face_values_neighbor;
  if(lifting_is_set_up && not checked_normal_jumps)
  {
    unsigned int const n_q = fe_u.degree + 3;
    check_fe_values =
      std::make_unique<dealii::FEValues<dim>>(mapping,
                                              fe_u,
                                              dealii::QGauss<dim>(n_q),
                                              dealii::update_values | dealii::update_gradients |
                                                dealii::update_JxW_values);
    for(auto * ptr : {&check_fe_face_values, &check_fe_face_values_neighbor})
      *ptr = std::make_unique<dealii::FEFaceValues<dim>>(mapping,
                                                         fe_u,
                                                         dealii::QGauss<dim - 1>(fe_u.degree + 1),
                                                         dealii::update_values |
                                                           dealii::update_JxW_values |
                                                           dealii::update_normal_vectors |
                                                           dealii::update_quadrature_points);
  }
  if(lifting_is_set_up)
  {
    unsigned int const n_copy =
      std::min<unsigned int>(velocity.locally_owned_size(), velocity_lifting.locally_owned_size());
    std::copy(velocity.begin(), velocity.begin() + n_copy, velocity_lifting.begin());
    std::fill(velocity_lifting.begin() + n_copy,
              velocity_lifting.begin() + velocity_lifting.locally_owned_size(),
              Number(0));
    for(unsigned int const i : lifting_constrained_owned_dofs)
      velocity_lifting.local_element(i) = Number(0);
    velocity_lifting.update_ghost_values();
  }

  unsigned int counter_cells_p   = 0;
  unsigned int counter_all_cells = 0;
  unsigned int counter_line      = 0;
  unsigned int offset_arrays     = 0;
  for(unsigned int index = 0; index < data.lines.size(); ++index)
  {
    Line<dim> & line = *data.lines[index];

    bool evaluate_velocity      = false;
    bool need_velocity_gradient = false;
    bool need_skin_friction     = false;
    bool need_dissipation       = false;

    for(const std::shared_ptr<Quantity> & quantity : line.quantities)
    {
      // evaluate quantities that involve velocity
      if(quantity_needs_velocity(quantity->type))
      {
        evaluate_velocity = true;
      }
      if(quantity->type == QuantityType::SkinFriction or
         quantity->type == QuantityType::Dissipation)
      {
        need_velocity_gradient = true;
      }
      if(quantity->type == QuantityType::SkinFriction)
      {
        need_skin_friction = true;
      }
      if(quantity->type == QuantityType::Dissipation)
      {
        need_dissipation = true;
      }
    }

    if(need_dissipation)
    {
      bool has_skin_friction_quantity = false;
      for(const auto & quantity : line.quantities)
        if(quantity->type == QuantityType::SkinFriction)
          has_skin_friction_quantity = true;

      AssertThrow(has_skin_friction_quantity,
                  dealii::ExcMessage(
                    "Dissipation requires QuantitySkinFriction to provide viscosity."));
    }

    bool const use_lifting = need_dissipation && lifting_is_set_up &&
                             lifting_cell_data[index].size() == cells_and_ref_points[index].size();
    if(use_lifting)
    {
      reference_velocity_on_line.resize(lifting_cell_data[index].size());
      for(unsigned int j = 0; j < lifting_cell_data[index].size(); ++j)
      {
        reference_velocity_on_line[j].resize(dealii::Utilities::pow(n_q_points_1d, dim));
        read_rt_cell_values(fe_u.degree,
                            velocity_lifting.begin(),
                            shape_values_eo_n,
                            shape_values_eo_t,
                            lifting_cell_data[index][j].dof_indices,
                            tmp_array,
                            reference_velocity_on_line[j]);
      }
    }

    // Do we want to perform averaging on the cell with tensor product first
    // (leads to small aliasing errors for Reynolds stresses, but is faster),
    // and then perform interpolation from 2D data, or do we rather want to
    // evaluate on the plane including the averaging direction first and then
    // perform averaging (more accurate, but also more expensive).
    constexpr unsigned int evaluate_averaging_by_tensor_product = false;

    if(evaluate_velocity == true)
    {
      unsigned int cell_index_in_line = 0;
      for(auto const & [cell, point_list] : cells_and_ref_points[index])
      {
        if(use_lifting)
          compute_lifting_on_cell(index,
                                  cell_index_in_line,
                                  lifting_on_cell,
                                  lifting_tmp_neighbor,
                                  tmp_array,
                                  max_normal_jump);
        if(use_lifting && check_fe_values)
          check_lifting_on_cell(index,
                                cell_index_in_line,
                                lifting_on_cell,
                                *check_fe_values,
                                *check_fe_face_values,
                                *check_fe_face_values_neighbor,
                                lifting_check_result);
        ++cell_index_in_line;

        dealii::Tensor<1, dim, Number> * eval_ptr = nullptr;
        if(rt_operator == nullptr)
        {
          const std::array<unsigned int, 2 * dim + 1> cell_indices =
            dof_indices_on_cell[counter_all_cells];
          // RT elements have all entries set, DG elements only first
          if(cell_indices[1] != dealii::numbers::invalid_unsigned_int)
          {
            read_rt_cell_values(fe_u.degree,
                                velocity.begin(),
                                shape_values_eo_n,
                                shape_values_eo_t,
                                cell_indices,
                                tmp_array,
                                velocity_dgq_on_cell);
            for(unsigned int q = 0; q < velocity_dgq_on_cell.size(); ++q)
            {
              const dealii::Tensor<2, dim> jac = jacobians_at_nodal_points(counter_all_cells, q);
              velocity_dgq_on_cell[q]          = (jac * velocity_dgq_on_cell[q]) / determinant(jac);
            }
          }
          else
          {
            tmp_array.resize(velocity_dgq_on_cell.size());
            for(unsigned int c = 0; c < dim; ++c)
            {
              dealii::internal::EvaluatorTensorProduct<dealii::internal::evaluate_evenodd,
                                                       dim,
                                                       0,
                                                       0,
                                                       Number,
                                                       Number>
                eval(
                  shape_values_eo_dgq.data(), nullptr, nullptr, fe_u.degree + 1, fe_u.degree + 1);
              // DoFs of component c (contiguous block of (degree+1)^dim values)
              // -> tmp_array, interpolated in x-direction.
              eval.template values<0, true, false>(velocity.begin() + cell_indices[0] +
                                                     c * velocity_dgq_on_cell.size(),
                                                   tmp_array.data());
              // In-place interpolation in z-direction (allowed for the last
              // direction, see the assertion in EvaluatorTensorProduct::apply).
              if constexpr(dim == 3)
                eval.template values<2, true, false>(tmp_array.data(), tmp_array.data());
              // Interpolation in y-direction, written with stride `dim` into
              // component c of the interleaved Tensor<1, dim> array.
              eval.template values<1, true, false, dim>(tmp_array.data(),
                                                        &velocity_dgq_on_cell[0][c]);
            }
          }
          eval_ptr = velocity_dgq_on_cell.data();
        }
        else
        {
          eval_ptr = &evaluated_dg_values_on_cells(
            active_cell_index_to_evaluate_index[cell->active_cell_index()], 0);
          if constexpr(evaluate_averaging_by_tensor_product)
          {
            cell_averaged_velocity.resize(n_points_in_plane);
            cell_averaged_reynolds.resize(n_points_in_plane);
            double h_z =
              1.0 /
              inverse_jacobians_on_lines[counter_line][averaging_direction][averaging_direction];
            std::fill(cell_averaged_velocity.begin(),
                      cell_averaged_velocity.end(),
                      dealii::Tensor<1, dim>());
            std::fill(cell_averaged_reynolds.begin(),
                      cell_averaged_reynolds.end(),
                      dealii::SymmetricTensor<2, dim>());
            for(unsigned int iz = 0, i = 0; iz < n_q_points_1d; ++iz)
              for(unsigned int i1 = 0; i1 < cell_averaged_velocity.size(); ++i1, ++i)
              {
                const Number JxW = (h_z * gauss_1d.weight(iz));
                cell_averaged_velocity[i1] += eval_ptr[i] * JxW;
                for(unsigned int d = 0; d < dim; ++d)
                  for(unsigned int e = d; e < dim; ++e)
                    cell_averaged_reynolds[i1][d][e] += eval_ptr[i][d] * JxW * eval_ptr[i][e];
              }
          }
        }

        // Perform averaging in homogeneous direction. Currently, some indices
        // in this part are hard-coded, so the evaluation only works in the last
        // direction.
        AssertThrow(averaging_direction == dim - 1, dealii::ExcNotImplemented());
        const unsigned int n_lanes  = VectorizedArrayType::size();
        const unsigned int n_points = point_list.size();
        const unsigned int n_chunks = (n_points + n_lanes - 1) / n_lanes;
        for(unsigned int p1_v = 0; p1_v < n_chunks; ++p1_v)
        {
          dealii::Point<dim - 1, VectorizedArrayType> point_on_line;
          dealii::Tensor<2, dim, VectorizedArrayType> inv_jac;
          for(unsigned int d = 0; d < dim; ++d)
            inv_jac[d][d] = 1.0;
          for(unsigned int p1 = p1_v * n_lanes, v = 0;
              p1 < std::min((p1_v + 1) * n_lanes, n_points);
              ++p1, ++v)
          {
            for(unsigned int d = 0, c = 0; d < dim; ++d)
              if(d != averaging_direction)
                point_on_line[c++][v] = point_list[p1].second[d];
            dealii::Tensor<2, dim> const inv_jac_v = inverse_jacobians_on_lines[counter_line++];
            for(unsigned int d = 0; d < dim; ++d)
              for(unsigned int e = 0; e < dim; ++e)
                inv_jac[d][e][v] = inv_jac_v[d][e];
          }

          dealii::Tensor<1, dim, VectorizedArrayType> normal;
          dealii::Tensor<1, dim, VectorizedArrayType> tangent;

          Number viscosity = 0.0;
          if(need_skin_friction || need_dissipation)
          {
            bool found_skin_friction = false;
            for(const auto & quantity : line.quantities)
              if(quantity->type == QuantityType::SkinFriction)
              {
                auto q = std::dynamic_pointer_cast<QuantitySkinFriction<dim>>(quantity);
                AssertThrow(q, dealii::ExcInternalError());

                dealii::Tensor<2, dim, VectorizedArrayType> jac = invert(transpose(inv_jac));
                tangent                                         = jac * q->tangent_vector;
                tangent /= tangent.norm();

                if(averaging_direction == 2)
                {
                  normal[0] = tangent[1];
                  normal[1] = -tangent[0];
                }
                else
                  AssertThrow(false, dealii::ExcNotImplemented());

                viscosity           = q->viscosity;
                found_skin_friction = true;
              }
            AssertThrow(found_skin_friction,
                        dealii::ExcMessage(
                          "Dissipation/SkinFriction requires QuantitySkinFriction"));
          }

          VectorizedArrayType const det =
            1.0 / std::abs(inv_jac[averaging_direction][averaging_direction]);
          dealii::internal::compute_values_of_array(shapes_2d.data(),
                                                    polynomials_nodal,
                                                    point_on_line);

          const VectorizedArrayType                            length = det;
          dealii::Tensor<1, dim, VectorizedArrayType>          vel;
          dealii::SymmetricTensor<2, dim, VectorizedArrayType> reynolds;
          VectorizedArrayType                                  skin_friction      = 0;
          VectorizedArrayType                                  skin_friction_sq   = 0;
          VectorizedArrayType                                  dissipation        = 0.0;
          VectorizedArrayType                                  dissipation_sq     = 0.0;
          VectorizedArrayType                                  dissipation_lifted = 0.0;
          if constexpr(!evaluate_averaging_by_tensor_product)
          {
            if(need_velocity_gradient)
              for(unsigned int q1 = 0; q1 < n_q_points_1d; ++q1)
              {
                auto const val_grad =
                  dealii::internal::evaluate_tensor_product_value_and_gradient_shapes<
                    dim - 1,
                    dealii::Tensor<1, dim, Number>,
                    VectorizedArrayType>(shapes_2d.data(),
                                         polynomials_nodal.size(),
                                         eval_ptr + q1 * n_points_in_plane);
                velocities_in_averaging_direction[q1] = val_grad[dim - 1];
                for(unsigned int d = 0; d < dim; ++d)
                  for(unsigned int e = 0; e < dim - 1; ++e)
                    // Note that the derivative in the averaging direction,
                    // hard-coded to `dim-1`, will be reconstructed later
                    // together with applying the inverse Jacobian.
                    velocity_gradients_in_averaging_direction[q1][d][e] = val_grad[e][d];
              }
            for(unsigned int q1 = 0; q1 < n_q_points_1d; ++q1)
            {
              dealii::Tensor<1, dim, VectorizedArrayType> velocity_interpolated;
              VectorizedArrayType const                   JxW = det * gauss_1d.weight(q1);
              if(need_velocity_gradient)
              {
                // Correct the derivative in the averaging direction,
                // hard-coded to `dim-1`.
                dealii::Tensor<1, dim, VectorizedArrayType> z_derivative;
                for(unsigned int q2 = 0; q2 < n_q_points_1d; ++q2)
                  z_derivative +=
                    shapes_avg_direction[q1][q2] * velocities_in_averaging_direction[q2];

                velocity_interpolated = velocities_in_averaging_direction[q1];
                dealii::Tensor<2, dim, VectorizedArrayType> velocity_gradient_interpolated =
                  velocity_gradients_in_averaging_direction[q1];
                for(unsigned int d = 0; d < dim; ++d)
                  velocity_gradient_interpolated[d][dim - 1] = z_derivative[d];

                // Apply inverse Jacobian of the mapping once the gradient with
                // respect to the reference coordinates is set up.
                for(unsigned int d = 0; d < dim; ++d)
                  velocity_gradient_interpolated[d] = inv_jac * velocity_gradient_interpolated[d];

                if(need_dissipation)
                {
                  auto const S         = 0.5 * (velocity_gradient_interpolated +
                                        transpose(velocity_gradient_interpolated));
                  auto       epsilon_q = 2.0 * viscosity * scalar_product(S, S);

                  dissipation += epsilon_q * JxW;
                  dissipation_sq += epsilon_q * epsilon_q * JxW;

                  if(use_lifting)
                  {
                    // lifted gradient G(u) = grad_h u + R(u), see setup_lifting()
                    dealii::Tensor<2, dim, VectorizedArrayType> const lifting =
                      dealii::internal::evaluate_tensor_product_value_shapes<
                        dim - 1,
                        dealii::Tensor<2, dim, Number>,
                        VectorizedArrayType>(shapes_2d.data(),
                                             polynomials_nodal.size(),
                                             lifting_on_cell.data() + q1 * n_points_in_plane);
                    dealii::Tensor<2, dim, VectorizedArrayType> const lifted_gradient =
                      velocity_gradient_interpolated + lifting;
                    auto const S_lifted = 0.5 * (lifted_gradient + transpose(lifted_gradient));
                    dissipation_lifted +=
                      (2.0 * viscosity * scalar_product(S_lifted, S_lifted)) * JxW;
                  }
                }

                if(need_skin_friction)
                {
                  VectorizedArrayType tau_w_q = tangent * (velocity_gradient_interpolated * normal);

                  skin_friction += tau_w_q * JxW;
                  skin_friction_sq += tau_w_q * tau_w_q * JxW;
                }
              }
              else
                velocity_interpolated = dealii::internal::evaluate_tensor_product_value_shapes<
                  dim - 1,
                  dealii::Tensor<1, dim, Number>,
                  VectorizedArrayType>(shapes_2d.data(),
                                       polynomials_nodal.size(),
                                       eval_ptr + q1 * n_points_in_plane);

              for(const std::shared_ptr<Quantity> & quantity : line.quantities)
              {
                if(quantity->type == QuantityType::Velocity)
                {
                  for(unsigned int d = 0; d < dim; ++d)
                    vel[d] += velocity_interpolated[d] * JxW;
                }
                else if(quantity->type == QuantityType::ReynoldsStresses)
                {
                  for(unsigned int d = 0; d < dim; ++d)
                    for(unsigned int e = d; e < dim; ++e)
                      reynolds[d][e] += (velocity_interpolated[d] * JxW) * velocity_interpolated[e];
                }
              }
            }
          }
          else
          {
            if(need_velocity_gradient)
            {
              auto const val_grad =
                dealii::internal::evaluate_tensor_product_value_and_gradient_shapes<
                  dim - 1,
                  dealii::Tensor<1, dim, Number>,
                  VectorizedArrayType>(shapes_2d.data(),
                                       polynomials_nodal.size(),
                                       cell_averaged_velocity.data());
              vel = val_grad[dim - 1];
              dealii::Tensor<2, dim, VectorizedArrayType> grad;
              for(unsigned int d = 0; d < dim; ++d)
              {
                for(unsigned int e = 0; e < dim - 1; ++e)
                  grad[d][e] = val_grad[e][d];
                grad[d] = inv_jac * grad[d];
              }
              if(need_skin_friction)
              {
                skin_friction += tangent * (grad * normal);
              }
            }
            else
              vel = dealii::internal::evaluate_tensor_product_value_shapes<
                dim - 1,
                dealii::Tensor<1, dim, Number>,
                VectorizedArrayType>(shapes_2d.data(),
                                     polynomials_nodal.size(),
                                     cell_averaged_velocity.data());
            reynolds = dealii::internal::evaluate_tensor_product_value_shapes<
              dim - 1,
              dealii::SymmetricTensor<2, dim, Number>,
              VectorizedArrayType>(shapes_2d.data(),
                                   polynomials_nodal.size(),
                                   cell_averaged_reynolds.data());
          }

          for(unsigned int p1 = p1_v * n_lanes, v = 0;
              p1 < std::min((p1_v + 1) * n_lanes, n_points);
              ++p1, ++v)
          {
            const unsigned int p = point_list[p1].first;
            // calculate integrals in homogeneous direction
            length_local[offset_arrays + p] += length[v];

            for(const std::shared_ptr<Quantity> & quantity : line.quantities)
            {
              if(quantity->type == QuantityType::Velocity)
              {
                for(unsigned int d = 0; d < dim; ++d)
                  velocity_local[offset_arrays + p][d] += vel[d][v];
              }
              else if(quantity->type == QuantityType::ReynoldsStresses)
              {
                for(unsigned int d = 0; d < dim; ++d)
                  for(unsigned int e = d; e < dim; ++e)
                    reynolds_local[offset_arrays + p][d][e] += reynolds[d][e][v];
              }
              else if(quantity->type == QuantityType::SkinFriction)
              {
                wall_shear_local[offset_arrays + p] += skin_friction[v];
                wall_shear_sq_local[offset_arrays + p] += skin_friction_sq[v];
              }
              else if(quantity->type == QuantityType::Dissipation)
              {
                dissipation_local[offset_arrays + p] += dissipation[v];
                dissipation_lifted_local[offset_arrays + p] += dissipation_lifted[v];
                dissipation_sq_local[offset_arrays + p] += dissipation_sq[v];

                // Grid size only changes if the mesh moves.
                if(data.ale_formulation or number_of_samples == 1)
                {
                  VectorizedArrayType local_he =
                    std::pow(Number(1.0) / std::abs(determinant(inv_jac)), Number(1.0 / 3.0));

                  grid_size_local[offset_arrays + p] += local_he[v] * det[v];
                }
              }
            }
          }
        }
        ++counter_all_cells;
      }
    }
    else
    {
      // This line does not need the velocity, e.g., a line requesting only QuantityType::Pressure.
      // Skip this line's entries to keep the counters aligned with the caches. The pressure
      // evaluation below uses its own counter.
      for(auto const & cell_and_points : cells_and_ref_points[index])
      {
        ++counter_all_cells;
        counter_line += cell_and_points.second.size();
      }
    }

    for(const std::shared_ptr<Quantity> & quantity : line.quantities)
    {
      // evaluate quantities that involve velocity
      if(quantity->type == QuantityType::Pressure)
      {
        for(auto const & [cell, point_list] : cells_and_ref_points[index])
        {
          evaluator_p->reinit(counter_cells_p);
          ++counter_cells_p;
          evaluator_p->evaluate(dealii::ArrayView<const Number>(
                                  pressure.begin() +
                                    pressure_dof_indices_on_cell[cell->active_cell_index()],
                                  dof_handler_pressure.get_fe().dofs_per_cell),
                                dealii::EvaluationFlags::values);

          for(unsigned int p1 = 0, q = 0; p1 < point_list.size(); ++p1)
            for(unsigned int q1 = 0; q1 < gauss_1d.size(); ++q1, ++q)
            {
              unsigned int const p = point_list[p1].first;

              double det =
                std::abs(evaluator_p->jacobian(q)[averaging_direction][averaging_direction]);
              double JxW = det * gauss_1d.weight(q1);

              if(not evaluate_velocity)
                length_local[offset_arrays + p] += JxW;

              double const p_value = evaluator_p->get_value(q);
              pressure_local[offset_arrays + p] += p_value * JxW;
              pressure_sq_local[offset_arrays + p] += p_value * p_value * JxW;
              pressure_weight_local[offset_arrays + p] += JxW;
            }
        }
      }
      if(quantity->type == QuantityType::PressureCoefficient)
      {
        double length_local   = 0.0;
        double pressure_local = 0.0;

        TYPE vector_cells_and_ref_points = cells_and_ref_points_ref_pressure[index];

        average_pressure_for_given_point(pressure,
                                         vector_cells_and_ref_points,
                                         length_local,
                                         pressure_local);

        // MPI communication
        length_local   = dealii::Utilities::MPI::sum(length_local, mpi_comm);
        pressure_local = dealii::Utilities::MPI::sum(pressure_local, mpi_comm);

        // averaging in space (over homogeneous direction)
        reference_pressure_time_integral_global[index] +=
          (pressure_local / length_local) * time_step_size_for_sampling;
        reference_pressure_last_global[index] = pressure_local / length_local;
      }
    }
    offset_arrays += line.n_points;
  }

  velocity.zero_out_ghost_values();
  if(dof_handler_pressure.get_fe().dofs_per_vertex > 0)
    pressure.zero_out_ghost_values();

  offset_arrays = 0;
  for(unsigned int line = 0; line < data.lines.size(); ++line)
  {
    const unsigned int n_points_on_line = data.lines[line]->n_points;
    mpi_sum_at_root(length_local.data() + offset_arrays, n_points_on_line, mpi_comm);
    for(const std::shared_ptr<Quantity> & quantity : data.lines[line]->quantities)
    {
      // Cells are distributed over processors, therefore we need
      // to sum the contributions of every single processor.
      if(quantity->type == QuantityType::Velocity)
      {
        mpi_sum_at_root(&velocity_local[offset_arrays][0], n_points_on_line * dim, mpi_comm);

        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
          for(unsigned int p = 0; p < n_points_on_line; ++p)
          {
            velocity_time_integral_global[line][p] +=
              (velocity_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            velocity_last_global[line][p] =
              velocity_local[offset_arrays + p] / length_local[offset_arrays + p];
          }
      }
      else if(quantity->type == QuantityType::ReynoldsStresses)
      {
        mpi_sum_at_root(&reynolds_local[offset_arrays][0][0],
                        n_points_on_line * dim * (dim + 1) / 2,
                        mpi_comm);

        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
          for(unsigned int p = 0; p < n_points_on_line; ++p)
          {
            reynolds_time_integral_global[line][p] +=
              (reynolds_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            reynolds_last_global[line][p] =
              reynolds_local[offset_arrays + p] / length_local[offset_arrays + p];
          }
      }
      else if(quantity->type == QuantityType::SkinFriction)
      {
        mpi_sum_at_root(wall_shear_local.data() + offset_arrays, n_points_on_line, mpi_comm);
        mpi_sum_at_root(wall_shear_sq_local.data() + offset_arrays, n_points_on_line, mpi_comm);

        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
          for(unsigned int p = 0; p < n_points_on_line; ++p)
          {
            wall_shear_time_integral_global[line][p] +=
              (wall_shear_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            wall_shear_last_global[line][p] =
              wall_shear_local[offset_arrays + p] / length_local[offset_arrays + p];

            double const mean = wall_shear_last_global[line][p];
            wall_shear_variance_last_global[line][p] =
              wall_shear_sq_local[offset_arrays + p] / length_local[offset_arrays + p] -
              mean * mean;
          }
      }
      else if(quantity->type == QuantityType::Pressure)
      {
        mpi_sum_at_root(pressure_local.data() + offset_arrays, n_points_on_line, mpi_comm);
        mpi_sum_at_root(pressure_sq_local.data() + offset_arrays, n_points_on_line, mpi_comm);
        mpi_sum_at_root(pressure_weight_local.data() + offset_arrays, n_points_on_line, mpi_comm);

        // averaging in space (over homogeneous direction)
        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
          for(unsigned int p = 0; p < n_points_on_line; ++p)
          {
            pressure_time_integral_global[line][p] +=
              (pressure_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            pressure_last_global[line][p] =
              pressure_local[offset_arrays + p] / length_local[offset_arrays + p];

            double const mean = pressure_last_global[line][p];
            pressure_variance_last_global[line][p] =
              pressure_sq_local[offset_arrays + p] / pressure_weight_local[offset_arrays + p] -
              mean * mean;
          }
      }
      else if(quantity->type == QuantityType::Dissipation)
      {
        mpi_sum_at_root(dissipation_local.data() + offset_arrays, n_points_on_line, mpi_comm);
        mpi_sum_at_root(dissipation_sq_local.data() + offset_arrays, n_points_on_line, mpi_comm);
        if(lifting_is_set_up)
          mpi_sum_at_root(dissipation_lifted_local.data() + offset_arrays,
                          n_points_on_line,
                          mpi_comm);
        if(data.ale_formulation or number_of_samples == 1)
          mpi_sum_at_root(grid_size_local.data() + offset_arrays, n_points_on_line, mpi_comm);

        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
          for(unsigned int p = 0; p < n_points_on_line; ++p)
          {
            dissipation_time_integral_global[line][p] +=
              (dissipation_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            dissipation_last_global[line][p] =
              dissipation_local[offset_arrays + p] / length_local[offset_arrays + p];

            dissipation_lifted_time_integral_global[line][p] +=
              (dissipation_lifted_local[offset_arrays + p] / length_local[offset_arrays + p]) *
              time_step_size_for_sampling;
            dissipation_lifted_last_global[line][p] =
              dissipation_lifted_local[offset_arrays + p] / length_local[offset_arrays + p];

            {
              double const mean = dissipation_last_global[line][p];
              dissipation_variance_last_global[line][p] =
                dissipation_sq_local[offset_arrays + p] / length_local[offset_arrays + p] -
                mean * mean;
            }

            if(data.ale_formulation)
            {
              grid_size_time_integral_global[line][p] +=
                (grid_size_local[offset_arrays + p] / length_local[offset_arrays + p]) *
                time_step_size_for_sampling;
            }
            else if(number_of_samples == 1)
            {
              // Store the value directly for a static mesh.
              grid_size_time_integral_global[line][p] =
                grid_size_local[offset_arrays + p] / length_local[offset_arrays + p];
            }
          }
      }
    }
    offset_arrays += n_points_on_line;
  }

  if(lifting_is_set_up && not checked_normal_jumps)
  {
    max_normal_jump = dealii::Utilities::MPI::max(max_normal_jump, mpi_comm);
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      std::cout << "Line plot statistics: maximal relative jump of normal velocity on faces "
                << "for lifting: " << max_normal_jump << std::endl;
    std::array<double, 5> global_result;
    for(unsigned int i = 0; i < 3; ++i)
      global_result[i] = dealii::Utilities::MPI::max(lifting_check_result[i], mpi_comm);
    for(unsigned int i = 3; i < 5; ++i)
      global_result[i] = dealii::Utilities::MPI::sum(lifting_check_result[i], mpi_comm);
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      std::cout << "Line plot statistics: lifting check, relative error of "
                << "int_K (grad u + R) = int_dK u* n: " << global_result[0]
                << ", relative error of (R, l_q) = <(u*-u) n, l_q>: "
                << global_result[1] / global_result[2]
                << ", ||R|| / ||grad_h u|| = " << std::sqrt(global_result[3] / global_result[4])
                << std::endl;
    AssertThrow(global_result[1] <= 1e-8 * global_result[2],
                dealii::ExcMessage("Lifting does not satisfy its definition, wrong face data?"));
    AssertThrow(max_normal_jump < 1e-6,
                dealii::ExcMessage("Normal velocity on faces not continuous, wrong face data "
                                   "for lifting?"));
    checked_normal_jumps = true;
  }

  time_all += timer.wall_time();
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::average_pressure_for_given_point(
  VectorType const & pressure,
  TYPE const &       vector_cells_and_ref_points,
  double &           length_local,
  double &           pressure_local)
{
  dealii::FiniteElement<dim> const &           fe = dof_handler_pressure.get_fe();
  std::vector<double>                          pressure_on_cell(fe.dofs_per_cell);
  std::vector<dealii::types::global_dof_index> dof_indices(fe.dofs_per_cell);

  // use quadrature for averaging in homogeneous direction
  dealii::QGauss<1>                 gauss_1d(fe.degree + 1);
  std::vector<dealii::Point<dim>>   points(gauss_1d.size());  // 1D points
  std::vector<double>               weights(gauss_1d.size()); // 1D weights
  dealii::FEPointEvaluation<1, dim> evaluator(mapping,
                                              fe,
                                              dealii::update_values | dealii::update_jacobians |
                                                dealii::update_quadrature_points |
                                                dealii::update_gradients);

  for(typename TYPE::const_iterator cell_and_ref_point = vector_cells_and_ref_points.begin();
      cell_and_ref_point != vector_cells_and_ref_points.end();
      ++cell_and_ref_point)
  {
    dealii::Point<dim> const p_unit = cell_and_ref_point->second;

    // Find points for Gauss quadrature
    for(unsigned int i = 0; i < gauss_1d.size(); ++i)
      for(unsigned int d = 0; d < dim; ++d)
        points[i][d] = (d == averaging_direction) ? gauss_1d.point(i)[0] : p_unit[d];

    typename dealii::DoFHandler<dim>::active_cell_iterator const cell = cell_and_ref_point->first;
    evaluator.reinit(cell, points);
    cell->get_dof_indices(dof_indices);

    for(unsigned int j = 0; j < dof_indices.size(); ++j)
      pressure_on_cell[j] = pressure(dof_indices[j]);
    evaluator.evaluate(pressure_on_cell,
                       dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);

    for(unsigned int q = 0; q < points.size(); ++q)
    {
      double const p = evaluator.get_value(q);

      double det = std::abs(evaluator.jacobian(q)[averaging_direction][averaging_direction]);
      double JxW = det * gauss_1d.weight(q);

      length_local += JxW;
      pressure_local += p * JxW;
    }
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::assert_all_line_points_are_found() const
{
  std::size_t total_length = 0;
  for(auto const & line : data.lines)
    total_length += line->n_points;

  unsigned int        offset_arrays = 0;
  unsigned int        counter_line  = 0;
  std::vector<double> computed_z_length(total_length, 0.);
  for(unsigned int index = 0; index < data.lines.size(); ++index)
  {
    for(auto const & [_, point_list] : cells_and_ref_points[index])
      for(const auto & point_id : point_list)
        computed_z_length[offset_arrays + point_id.first] +=
          1.0 /
          inverse_jacobians_on_lines[counter_line++][averaging_direction][averaging_direction];
    offset_arrays += data.lines[index]->n_points;
  }
  AssertThrow(counter_line == inverse_jacobians_on_lines.size(),
              dealii::ExcDimensionMismatch(counter_line, inverse_jacobians_on_lines.size()));

  mpi_sum_at_root(computed_z_length.data(), computed_z_length.size(), mpi_comm);

  // on the root process, actually generate the error message in case we
  // failed
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    // Determine the expected length of the channel by finding the smallest
    // non-zero length of the computed lengths (we don't know it at this point
    // and don't want to compute it separately). We expect possible errors to
    // be multiples of this value.
    double expected_length = std::numeric_limits<double>::infinity();
    for(const double a : computed_z_length)
      if(a > 0)
        expected_length = std::min(expected_length, a);
    std::vector<std::array<unsigned int, 2>> points_not_found;
    std::vector<std::array<unsigned int, 3>> points_found_several_times;
    for(unsigned int line = 0, index = 0; line < data.lines.size(); ++line)
    {
      for(unsigned int i = 0; i < data.lines[line]->n_points; ++i, ++index)
        if(computed_z_length[index] == 0)
          points_not_found.push_back(std::array<unsigned int, 2>{{line, i}});
        else if(std::abs(computed_z_length[index] - expected_length) > 1e-12 * expected_length)
          points_found_several_times.push_back(std::array<unsigned int, 3>{
            {line,
             i,
             static_cast<unsigned int>(1.00001 * computed_z_length[index] / expected_length)}});
    }
    if(!points_not_found.empty() || !points_found_several_times.empty())
    {
      std::string error_string = "The identification of points for line plots was not ";
      error_string += "successful. There were " + std::to_string(points_not_found.size()) +
                      " points not found at all ";
      for(const auto & pt : points_not_found)
      {
        error_string += "[on line " + std::to_string(pt[0]) + " coord (";
        for(unsigned int d = 0; d < dim; ++d)
          error_string += std::to_string(global_points[pt[0]][pt[1]][d]) + (d + 1 < dim ? " " : "");
        error_string += ")] ";
      }
      error_string += "and " + std::to_string(points_found_several_times.size()) +
                      " points found on multiple cells ";
      for(const auto & pt : points_found_several_times)
      {
        error_string += "[on line " + std::to_string(pt[0]) + " coord (";
        for(unsigned int d = 0; d < dim; ++d)
          error_string += std::to_string(global_points[pt[0]][pt[1]][d]) + (d + 1 < dim ? " " : "");
        error_string += ") found " + std::to_string(pt[2]) + " times] ";
      }
      error_string += '\n';
      error_string += "Possible reasons are: \n";
      error_string += "  - Point outside mesh (most likely) -> check manifold and tolerances\n";
      error_string += "  - Geometry not uniformly sized in averaging direction -> check geometry\n";
      error_string += "  - Points found on several cells -> check tolerances in" +
                      std::string(" LinePlotCalculatorStatisticsHomogeneous\n");
      error_string += "  - Search for cells surrounding point failed because" +
                      std::string("bounding box around mapping support point was too tight") +
                      " -> check tolerances in LinePlotCalculatorStatisticsHomogeneous";
      AssertThrow(points_not_found.empty() && points_found_several_times.empty(),
                  dealii::ExcMessage(error_string));
    }
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::do_write_output(double const time) const
{
  if(data.time_control_data_statistics.time_control_data.is_active and
     dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    dealii::Timer      timer;
    unsigned int const precision = data.precision;

    // Iterator for lines
    unsigned int line_iterator = 0;
    for(const std::shared_ptr<Line<dim>> & line : data.lines)
    {
      // Write a separate file for every call, distinguished by the simulation
      // time, using enough significant digits to avoid overwriting files.
      std::string filename_prefix =
        data.directory + line->name + "_" + value_to_filename_string(time, precision);

      for(const std::shared_ptr<Quantity> & quantity : line->quantities)
      {
        if(quantity->type == QuantityType::Velocity)
        {
          std::string   filename = filename_prefix + "_velocity" + ".txt";
          std::ofstream f;
          if(clear_files)
          {
            f.open(filename.c_str(), std::ios::trunc);
          }
          else
          {
            f.open(filename.c_str(), std::ios::app);
          }

          print_headline(f, number_of_samples);

          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "x_" + dealii::Utilities::int_to_string(d + 1);
          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "u_" + dealii::Utilities::int_to_string(d + 1);
          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "u_" + dealii::Utilities::int_to_string(d + 1) + "_last";

          f << std::endl;

          // loop over all points
          for(unsigned int p = 0; p < line->n_points; ++p)
          {
            f << std::scientific << std::setprecision(precision);

            // write data
            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left << global_points[line_iterator][p][d];

            // write velocity average over time
            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left
                << velocity_time_integral_global[line_iterator][p][d] / accumulated_time;

            // write last computed (instantaneous) velocity
            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left
                << velocity_last_global[line_iterator][p][d];

            f << std::endl;
          }
          f.close();
        }

        if(quantity->type == QuantityType::ReynoldsStresses)
        {
          std::string   filename = filename_prefix + "_reynoldsstresses" + ".txt";
          std::ofstream f;
          if(clear_files)
          {
            f.open(filename.c_str(), std::ios::trunc);
          }
          else
          {
            f.open(filename.c_str(), std::ios::app);
          }

          print_headline(f, number_of_samples);

          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "x_" + dealii::Utilities::int_to_string(d + 1);

          for(unsigned int i = 0; i < dim; ++i)
          {
            for(unsigned int j = i; j < dim; ++j)
            {
              f << std::setw(precision + 8) << std::left
                << "u_" + dealii::Utilities::int_to_string(i + 1) + "u_" +
                     dealii::Utilities::int_to_string(j + 1);
            }
          }
          for(unsigned int i = 0; i < dim; ++i)
          {
            for(unsigned int j = i; j < dim; ++j)
            {
              f << std::setw(precision + 8) << std::left
                << "u_" + dealii::Utilities::int_to_string(i + 1) + "u_" +
                     dealii::Utilities::int_to_string(j + 1) + "_last";
            }
          }
          f << std::endl;

          // loop over all points
          for(unsigned int p = 0; p < line->n_points; ++p)
          {
            f << std::scientific << std::setprecision(precision);

            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left << global_points[line_iterator][p][d];

            /*
             * The columns "u_iu_j" are the covariance about the mean of the *current averaging
             * interval* I (length T = `accumulated_time`), with <.> = (1/T) int_I <.>_z dt and
             * <.>_z the average in the homogeneous direction:
             *
             *   R_ij = <u_i u_j> - <u_i> <u_j>.
             *
             * The mean velocity <u_i> requires `QuantityType::Velocity` on the same line, which is
             * asserted in `setup()`.
             *
             * Note that I can be the interval since the last write, i.e., every output file holds
             * the covariance about its *own batch mean* <u>_b, which needs to be accounted for when
             * summing over sums of intervals:
             *
             *   R = sum_b w_b (R_b + <u>_b <u>_b^T) - <u> <u>^T,
             *   <u> = sum_b w_b <u>_b.
             *
             * This reproduces exactly the covariance of a single averaging interval covering all
             * batches.
             */
            for(unsigned int i = 0; i < dim; ++i)
            {
              for(unsigned int j = i; j < dim; ++j)
              {
                // equation <u_i' u_j'> = <u_i*u_j> - <u_i> * <u_j>
                f << std::setw(precision + 8) << std::left
                  << reynolds_time_integral_global[line_iterator][p][i][j] / accumulated_time -
                       (velocity_time_integral_global[line_iterator][p][i] / accumulated_time) *
                         (velocity_time_integral_global[line_iterator][p][j] / accumulated_time);
              }
            }

            for(unsigned int i = 0; i < dim; ++i)
            {
              for(unsigned int j = i; j < dim; ++j)
              {
                // last computed (instantaneous) equivalent of <u_i' u_j'>:
                // the covariance in the homogeneous direction of the *last
                // sample only*, <u_i u_j>_z - <u_i>_z <u_j>_z, i.e., the
                // spanwise scatter at one time instant.
                f << std::setw(precision + 8) << std::left
                  << reynolds_last_global[line_iterator][p][i][j] -
                       velocity_last_global[line_iterator][p][i] *
                         velocity_last_global[line_iterator][p][j];
              }
            }

            f << std::endl;
          }
          f.close();
        }

        if(quantity->type == QuantityType::SkinFriction)
        {
          std::shared_ptr<QuantitySkinFriction<dim>> averaging_quantity =
            std::dynamic_pointer_cast<QuantitySkinFriction<dim>>(quantity);

          std::string   filename = filename_prefix + "_wall_shear_stress" + ".txt";
          std::ofstream f;
          if(clear_files)
          {
            f.open(filename.c_str(), std::ios::trunc);
          }
          else
          {
            f.open(filename.c_str(), std::ios::app);
          }

          print_headline(f, number_of_samples);

          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "x_" + dealii::Utilities::int_to_string(d + 1);

          f << std::setw(precision + 8) << std::left << "tau_w";
          f << std::setw(precision + 8) << std::left << "tau_w_last";
          f << std::setw(precision + 8) << std::left << "tau_w_variance" << std::endl;

          // loop over all points
          for(unsigned int p = 0; p < line->n_points; ++p)
          {
            f << std::scientific << std::setprecision(precision);

            // write data
            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left << global_points[line_iterator][p][d];

            // tau_w -> C_f = tau_w / (1/2 rho u²)
            double const viscosity = averaging_quantity->viscosity;
            f << std::setw(precision + 8) << std::left
              << viscosity * wall_shear_time_integral_global[line_iterator][p] / accumulated_time;

            // last computed (instantaneous) wall shear stress
            f << std::setw(precision + 8) << std::left
              << viscosity * wall_shear_last_global[line_iterator][p];

            // discrete variance along the homogeneous direction for the last sample;
            // scales quadratically since tau_w = viscosity * wall_shear
            f << std::setw(precision + 8) << std::left
              << viscosity * viscosity * wall_shear_variance_last_global[line_iterator][p];

            f << std::endl;
          }
          f.close();
        }

        if(quantity->type == QuantityType::Pressure or
           quantity->type == QuantityType::PressureCoefficient)
        {
          std::string   filename = filename_prefix + "_pressure" + ".txt";
          std::ofstream f;

          if(clear_files)
          {
            f.open(filename.c_str(), std::ios::trunc);
          }
          else
          {
            f.open(filename.c_str(), std::ios::app);
          }

          print_headline(f, number_of_samples);

          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "x_" + dealii::Utilities::int_to_string(d + 1);

          f << std::setw(precision + 8) << std::left << "p";
          f << std::setw(precision + 8) << std::left << "p_last";
          f << std::setw(precision + 8) << std::left << "p_variance";

          if(quantity->type == QuantityType::PressureCoefficient)
          {
            f << std::setw(precision + 8) << std::left << "p-p_ref";
            f << std::setw(precision + 8) << std::left << "p-p_ref_last";
            f << std::setw(precision + 8) << std::left << "p-p_ref_variance";
          }

          f << std::endl;

          for(unsigned int p = 0; p < line->n_points; ++p)
          {
            f << std::scientific << std::setprecision(precision);

            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left << global_points[line_iterator][p][d];

            f << std::setw(precision + 8) << std::left
              << pressure_time_integral_global[line_iterator][p] / accumulated_time;

            // last computed (instantaneous) pressure
            f << std::setw(precision + 8) << std::left << pressure_last_global[line_iterator][p];

            // discrete variance along the homogeneous direction for the last sample
            f << std::setw(precision + 8) << std::left
              << pressure_variance_last_global[line_iterator][p];

            if(quantity->type == QuantityType::PressureCoefficient)
            {
              // p - p_ref -> C_p = (p - p_ref) / (1/2 rho u²)
              f << std::setw(precision + 8) << std::left
                << (pressure_time_integral_global[line_iterator][p] -
                    reference_pressure_time_integral_global[line_iterator]) /
                     accumulated_time;

              // last computed (instantaneous) equivalent of p - p_ref
              f << std::setw(precision + 8) << std::left
                << pressure_last_global[line_iterator][p] -
                     reference_pressure_last_global[line_iterator];

              // variance is unaffected by subtracting the (spatially constant) reference
              // pressure, so this is identical to `p_variance`
              f << std::left << pressure_variance_last_global[line_iterator][p];
            }
            f << std::endl;
          }
          f.close();
        }

        if(quantity->type == QuantityType::Dissipation)
        {
          std::string   filename = filename_prefix + "_dissipation" + ".txt";
          std::ofstream f;
          if(clear_files)
          {
            f.open(filename.c_str(), std::ios::trunc);
          }
          else
          {
            f.open(filename.c_str(), std::ios::app);
          }

          print_headline(f, number_of_samples);

          for(unsigned int d = 0; d < dim; ++d)
            f << std::setw(precision + 8) << std::left
              << "x_" + dealii::Utilities::int_to_string(d + 1);

          f << std::setw(precision + 8) << std::left << "epsilon";
          f << std::setw(precision + 8) << std::left << "epsilon_last";
          f << std::setw(precision + 8) << std::left << "epsilon_variance";
          f << std::setw(precision + 8) << std::left << "h_e";
          if(lifting_is_set_up)
          {
            f << std::setw(precision + 8) << std::left << "epsilon_lifted";
            f << std::setw(precision + 8) << std::left << "epsilon_lifted_last";
          }
          f << std::endl;

          // loop over all points
          for(unsigned int p = 0; p < line->n_points; ++p)
          {
            f << std::scientific << std::setprecision(precision);

            // write data
            for(unsigned int d = 0; d < dim; ++d)
              f << std::setw(precision + 8) << std::left << global_points[line_iterator][p][d];

            // write dissipation and average over time
            f << std::setw(precision + 8) << std::left
              << dissipation_time_integral_global[line_iterator][p] / accumulated_time;

            // write last computed (instantaneous) dissipation
            f << std::setw(precision + 8) << std::left << dissipation_last_global[line_iterator][p];

            // write discrete variance along the homogeneous direction for the last sample
            f << std::setw(precision + 8) << std::left
              << dissipation_variance_last_global[line_iterator][p];

            // write grid size: time-averaged if mesh moves, otherwise plain value
            f << std::setw(precision + 8) << std::left
              << (data.ale_formulation ?
                    grid_size_time_integral_global[line_iterator][p] / accumulated_time :
                    grid_size_time_integral_global[line_iterator][p]);

            // write dissipation computed with lifted gradient, averaged over
            // time and the last instantaneous value
            if(lifting_is_set_up)
            {
              f << std::setw(precision + 8) << std::left
                << dissipation_lifted_time_integral_global[line_iterator][p] / accumulated_time;
              f << std::setw(precision + 8) << std::left
                << dissipation_lifted_last_global[line_iterator][p];
            }

            f << std::endl;
          }
          f.close();
        }
      }
      ++line_iterator;
    }
    const_cast<double &>(time_all) += timer.wall_time();
    std::cout << "Accumulated " << number_of_samples
              << " samples on lines in a compute time of t = " << time_all << " s" << std::endl;
  }
}



template<int dim, typename Number>
void
LinePlotCalculatorStatisticsHomogeneous<dim, Number>::reset_time_integral_data()
{
  // Reset sample/time bookkeeping. `do_evaluate()` increments these identically
  // on every rank, so the reset has to happen on every rank as well.
  number_of_samples = 0;
  accumulated_time  = 0.0;

  // The accumulated time-integral quantities themselves are only allocated on
  // rank 0 (see `setup()`), consistent with `do_evaluate()`.
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    for(unsigned int line_iterator = 0; line_iterator < data.lines.size(); ++line_iterator)
    {
      std::fill(velocity_time_integral_global[line_iterator].begin(),
                velocity_time_integral_global[line_iterator].end(),
                dealii::Tensor<1, dim, double>());
      std::fill(wall_shear_time_integral_global[line_iterator].begin(),
                wall_shear_time_integral_global[line_iterator].end(),
                0.0);
      std::fill(reynolds_time_integral_global[line_iterator].begin(),
                reynolds_time_integral_global[line_iterator].end(),
                dealii::SymmetricTensor<2, dim, double>());
      std::fill(dissipation_time_integral_global[line_iterator].begin(),
                dissipation_time_integral_global[line_iterator].end(),
                0.0);
      std::fill(dissipation_lifted_time_integral_global[line_iterator].begin(),
                dissipation_lifted_time_integral_global[line_iterator].end(),
                0.0);
      std::fill(grid_size_time_integral_global[line_iterator].begin(),
                grid_size_time_integral_global[line_iterator].end(),
                0.0);
      std::fill(pressure_time_integral_global[line_iterator].begin(),
                pressure_time_integral_global[line_iterator].end(),
                0.0);
    }

    std::fill(reference_pressure_time_integral_global.begin(),
              reference_pressure_time_integral_global.end(),
              0.0);
  }
}

template class LinePlotCalculatorStatisticsHomogeneous<2, float>;
template class LinePlotCalculatorStatisticsHomogeneous<3, float>;

template class LinePlotCalculatorStatisticsHomogeneous<2, double>;
template class LinePlotCalculatorStatisticsHomogeneous<3, double>;

} // namespace IncNS
} // namespace ExaDG
