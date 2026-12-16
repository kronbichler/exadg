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

#ifndef EXADG_GRID_NESTED_REPARTITIONING_H_
#define EXADG_GRID_NESTED_REPARTITIONING_H_

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>
#include <deal.II/lac/la_parallel_vector.h>

// C/C++
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace ExaDG
{
namespace GridUtilities
{
/**
 * Partitions of a coarser triangulation of a nested pair of triangulations
 * (every cell of the finer one is contained in one cell of the coarser one)
 * that are aligned with the partition of the finer one, such that the
 * transfer between the two moves little data. The triangulations are
 * independent objects (different coarse cells, different space-filling
 * curves), so the containment is found geometrically.
 *
 * The planned owner is described with respect to the actual (source)
 * partition of the coarser triangulation: a vector in the layout of its
 * global active cell indices holding the planned owner rank, as needed by
 * TriangulationDescription::Utilities::create_description_from_triangulation(),
 * and an ordering key of each cell (the global active cell index on the
 * finest triangulation of its first descendant) that gives the order along
 * the space-filling curve of the finest triangulation on all levels.
 */
namespace NestedRepartitioning
{
using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;

/**
 * Planned owner and ordering key of the cells of a triangulation, see above.
 */
struct Partition
{
  VectorType owner;
  VectorType key;
};

/**
 * Description of the nodes: the node of each process and the communicator
 * of the processes of this node. With ranks_per_node > 0, nodes of this
 * many consecutive ranks are emulated (testing on a single machine).
 */
struct NodeLayout
{
  NodeLayout(MPI_Comm const comm, unsigned int const ranks_per_node)
  {
    unsigned int const my_rank = dealii::Utilities::MPI::this_mpi_process(comm);
    int ierr = MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, my_rank, MPI_INFO_NULL, &comm_node);
    AssertThrowMPI(ierr);
    if(ranks_per_node > 0)
    {
      MPI_Comm comm_split;
      ierr = MPI_Comm_split(comm_node, my_rank / ranks_per_node, my_rank, &comm_split);
      AssertThrowMPI(ierr);
      ierr = MPI_Comm_free(&comm_node);
      AssertThrowMPI(ierr);
      comm_node = comm_split;
    }
    // the node is identified by the world rank of its first process
    unsigned int node_id = my_rank;
    ierr                 = MPI_Bcast(&node_id, 1, MPI_UNSIGNED, 0, comm_node);
    AssertThrowMPI(ierr);
    node_of_rank = dealii::Utilities::MPI::all_gather(comm, node_id);
    std::vector<unsigned int> ids(node_of_rank);
    std::sort(ids.begin(), ids.end());
    n_nodes       = std::unique(ids.begin(), ids.end()) - ids.begin();
    ranks_in_node = dealii::Utilities::MPI::all_gather(comm_node, my_rank);

    // the ranks of each node in ascending order, nodes ordered by their id
    std::map<unsigned int, unsigned int> index_of_id;
    for(unsigned int i = 0; i < n_nodes; ++i)
      index_of_id[ids[i]] = i;
    ranks_of_node.resize(n_nodes);
    node_index_of_rank.resize(node_of_rank.size());
    index_in_node.resize(node_of_rank.size());
    for(unsigned int r = 0; r < node_of_rank.size(); ++r)
    {
      unsigned int const node = index_of_id[node_of_rank[r]];
      node_index_of_rank[r]   = node;
      index_in_node[r]        = ranks_of_node[node].size();
      ranks_of_node[node].push_back(r);
    }
  }

  /**
   * The ranks per node, assuming the same number on all nodes.
   */
  unsigned int
  ranks_per_node() const
  {
    return std::max<unsigned int>(1, node_of_rank.size() / n_nodes);
  }

  /**
   * The leader of the group of @p rank when every @p stride-th rank is
   * active: with a stride up to the ranks per node, the first of each
   * @p stride consecutive ranks of the node, which keeps the groups within
   * the nodes; with larger strides, the first rank of the first node of each
   * group of stride / ranks_per_node() consecutive nodes.
   */
  unsigned int
  leader(unsigned int const rank, unsigned int const stride) const
  {
    unsigned int const node = node_index_of_rank[rank];
    if(stride <= ranks_of_node[node].size())
      return ranks_of_node[node][index_in_node[rank] / stride * stride];
    unsigned int const nodes_per_group = std::max<unsigned int>(1, stride / ranks_per_node());
    return ranks_of_node[std::min(node / nodes_per_group * nodes_per_group, n_nodes - 1)][0];
  }

  ~NodeLayout()
  {
    if(comm_node != MPI_COMM_NULL)
      MPI_Comm_free(&comm_node);
  }

  NodeLayout(NodeLayout const &) = delete;
  NodeLayout &
  operator=(NodeLayout const &) = delete;

  MPI_Comm                  comm_node = MPI_COMM_NULL;
  std::vector<unsigned int> node_of_rank;
  std::vector<unsigned int> ranks_in_node;
  unsigned int              n_nodes = 0;

  std::vector<std::vector<unsigned int>> ranks_of_node;
  std::vector<unsigned int>              node_index_of_rank;
  std::vector<unsigned int>              index_in_node;
};

namespace internal
{
/**
 * Rank owning a global active cell index of a triangulation whose processes
 * own contiguous ranges of indices, given the first index of each process.
 */
inline unsigned int
find_owner(std::vector<dealii::types::global_cell_index> const & range_starts,
           dealii::types::global_cell_index const                index)
{
  return std::upper_bound(range_starts.begin(), range_starts.end(), index) - range_starts.begin() -
         1;
}

template<int dim>
std::vector<dealii::types::global_cell_index>
get_range_starts(dealii::Triangulation<dim> const & tria)
{
  auto const partitioner = tria.global_active_cell_index_partitioner().lock();
  AssertThrow(partitioner->locally_owned_range().n_intervals() <= 1,
              dealii::ExcMessage("Expected contiguous ranges of global active cell indices"));
  dealii::types::global_cell_index const start =
    partitioner->locally_owned_size() > 0 ? partitioner->locally_owned_range().nth_index_in_set(0) :
                                            0;
  std::vector<dealii::types::global_cell_index> starts =
    dealii::Utilities::MPI::all_gather(tria.get_mpi_communicator(), start);
  std::vector<unsigned int> const n_owned =
    dealii::Utilities::MPI::all_gather(tria.get_mpi_communicator(),
                                       partitioner->locally_owned_size());
  // processes without cells start where the next process starts
  dealii::types::global_cell_index next = tria.n_global_active_cells();
  for(unsigned int r = starts.size(); r-- > 0;)
  {
    if(n_owned[r] == 0)
      starts[r] = next;
    next = starts[r];
  }
  return starts;
}

/**
 * Send items to other processes and return the items received, including
 * the ones of this process to itself.
 */
template<typename T>
std::vector<T>
exchange(MPI_Comm const comm, std::map<unsigned int, std::vector<T>> & items)
{
  unsigned int const my_rank = dealii::Utilities::MPI::this_mpi_process(comm);
  std::vector<T>     result;
  if(auto it = items.find(my_rank); it != items.end())
  {
    result = std::move(it->second);
    items.erase(it);
  }
  for(auto & [rank, received] : dealii::Utilities::MPI::some_to_some(comm, items))
    result.insert(result.end(), received.begin(), received.end());
  return result;
}
} // namespace internal

/**
 * For each locally owned active cell of the triangulation @p finer (in the
 * order of active_cell_iterators()), the global active cell index of the
 * cell of the triangulation @p coarser containing its center. The geometric
 * search uses the vertices of the triangulations (MappingQ1), as in the
 * setup of the anisotropic transfer.
 */
template<int dim>
std::vector<dealii::types::global_cell_index>
find_coarser_cells(dealii::Triangulation<dim> const & finer,
                   dealii::Triangulation<dim> const & coarser)
{
  std::vector<dealii::Point<dim>> centers;
  for(auto const & cell : finer.active_cell_iterators())
    if(cell->is_locally_owned())
      centers.push_back(cell->center());

  dealii::Utilities::MPI::RemotePointEvaluation<dim> rpe;
  rpe.reinit(centers, coarser, dealii::MappingQ1<dim>());
  AssertThrow(rpe.all_points_found(),
              dealii::ExcMessage(
                "Cell centers of the finer triangulation outside the coarser one"));

  // the type must be supported by the communication of the
  // RemotePointEvaluation, so use double for the (exactly representable)
  // index
  std::vector<double> result, buffer;
  auto const          function =
    [&](dealii::ArrayView<double> const &                                             values,
        typename dealii::Utilities::MPI::RemotePointEvaluation<dim>::CellData const & cell_data) {
      for(unsigned int i = 0; i < cell_data.cells.size(); ++i)
      {
        typename dealii::Triangulation<dim>::active_cell_iterator const cell = {
          &coarser, cell_data.cells[i].first, cell_data.cells[i].second};
        for(unsigned int q = cell_data.reference_point_ptrs[i];
            q < cell_data.reference_point_ptrs[i + 1];
            ++q)
          values[q] = cell->global_active_cell_index();
      }
    };
  rpe.template evaluate_and_process<double>(result, buffer, function);

  std::vector<dealii::types::global_cell_index> indices(result.size());
  for(unsigned int i = 0; i < result.size(); ++i)
    indices[i] = static_cast<dealii::types::global_cell_index>(result[i]);
  return indices;
}

/**
 * For each locally owned cell of the coarser triangulation, the planned
 * owners of its children, each with the smallest ordering key among the
 * children of that owner, sorted by owner.
 */
using Children = std::vector<std::vector<std::pair<unsigned int, std::uint64_t>>>;

/**
 * Collect the children of the cells of @p coarser, with the planned owner
 * and the ordering key of the cells of @p finer given by @p finer_partition,
 * or the actual owner and the global active cell index if nullptr.
 * @p coarser_cells is the result of find_coarser_cells().
 */
template<int dim>
Children
collect_children(dealii::Triangulation<dim> const &                    finer,
                 Partition const *                                     finer_partition,
                 std::vector<dealii::types::global_cell_index> const & coarser_cells,
                 dealii::Triangulation<dim> const &                    coarser)
{
  MPI_Comm const     comm    = coarser.get_mpi_communicator();
  unsigned int const my_rank = dealii::Utilities::MPI::this_mpi_process(comm);

  // reduce locally: (coarser cell, owner) -> smallest key
  std::map<std::pair<dealii::types::global_cell_index, unsigned int>, std::uint64_t> local;
  unsigned int                                                                       count = 0;
  for(auto const & cell : finer.active_cell_iterators())
    if(cell->is_locally_owned())
    {
      dealii::types::global_cell_index const index = cell->global_active_cell_index();
      unsigned int const                     owner =
        finer_partition ? static_cast<unsigned int>(finer_partition->owner[index]) : my_rank;
      std::uint64_t const key =
        finer_partition ? static_cast<std::uint64_t>(finer_partition->key[index]) : index;
      auto const entry = std::make_pair(coarser_cells[count++], owner);
      auto const it    = local.find(entry);
      if(it == local.end())
        local.emplace(entry, key);
      else
        it->second = std::min(it->second, key);
    }
  AssertDimension(count, coarser_cells.size());

  // send to the actual owner of the coarser cell
  std::vector<dealii::types::global_cell_index> const starts = internal::get_range_starts(coarser);
  std::map<unsigned int, std::vector<std::array<std::uint64_t, 3>>> to_send;
  for(auto const & [entry, key] : local)
    to_send[internal::find_owner(starts, entry.first)].push_back(
      {{entry.first, entry.second, key}});
  std::vector<std::array<std::uint64_t, 3>> const received = internal::exchange(comm, to_send);

  auto const partitioner = coarser.global_active_cell_index_partitioner().lock();
  Children   children(partitioner->locally_owned_size());
  for(auto const & [index, owner, key] : received)
  {
    auto & list = children[partitioner->global_to_local(index)];
    auto   it =
      std::find_if(list.begin(), list.end(), [o = owner](auto const & p) { return p.first == o; });
    if(it == list.end())
      list.emplace_back(owner, key);
    else
      it->second = std::min(it->second, key);
  }
  for(auto & list : children)
  {
    AssertThrow(!list.empty(), dealii::ExcMessage("Coarser cell without children"));
    std::sort(list.begin(), list.end());
  }
  return children;
}

/**
 * The partition in which each cell of @p coarser is owned by the planned
 * owner of its first child, i.e., the child with the smallest key.
 */
template<int dim>
Partition
inject(dealii::Triangulation<dim> const & coarser, Children const & children)
{
  Partition result;
  result.owner.reinit(coarser.global_active_cell_index_partitioner().lock());
  result.key.reinit(result.owner);
  for(unsigned int i = 0; i < children.size(); ++i)
  {
    auto const first =
      std::min_element(children[i].begin(), children[i].end(), [](auto const & a, auto const & b) {
        return a.second < b.second;
      });
    result.owner.local_element(i) = first->first;
    result.key.local_element(i)   = first->second;
  }
  return result;
}

/**
 * Balance the partition @p injected within each node: every process keeps
 * its first cells in the order of the keys up to the average of its node,
 * the remaining cells of the node fill the remaining capacity of the
 * processes of the node in the order of the keys and ranks. Cells never
 * change the node, so the node imbalance of @p injected remains.
 */
template<int dim>
Partition
balance_in_node(dealii::Triangulation<dim> const & coarser,
                Partition const &                  injected,
                NodeLayout const &                 nodes)
{
  MPI_Comm const comm        = coarser.get_mpi_communicator();
  auto const     partitioner = coarser.global_active_cell_index_partitioner().lock();

  // send (index, key) to the planned owner
  std::map<unsigned int, std::vector<std::array<std::uint64_t, 2>>> to_owner;
  for(unsigned int i = 0; i < partitioner->locally_owned_size(); ++i)
    to_owner[static_cast<unsigned int>(injected.owner.local_element(i))].push_back(
      {{partitioner->local_to_global(i),
        static_cast<std::uint64_t>(injected.key.local_element(i))}});
  std::vector<std::array<std::uint64_t, 2>> mine = internal::exchange(comm, to_owner);
  std::sort(mine.begin(), mine.end(), [](auto const & a, auto const & b) {
    return a[1] < b[1] || (a[1] == b[1] && a[0] < b[0]);
  });

  // quotas within the node
  std::vector<std::uint64_t> const n_cells =
    dealii::Utilities::MPI::all_gather(nodes.comm_node, std::uint64_t(mine.size()));
  unsigned int const n_procs   = n_cells.size();
  unsigned int const node_rank = dealii::Utilities::MPI::this_mpi_process(nodes.comm_node);
  std::uint64_t      total     = 0;
  for(std::uint64_t const n : n_cells)
    total += n;
  std::vector<std::uint64_t> quota(n_procs), excess_start(n_procs + 1, 0),
    free_start(n_procs + 1, 0);
  for(unsigned int p = 0; p < n_procs; ++p)
  {
    quota[p]            = total / n_procs + (p < total % n_procs ? 1 : 0);
    excess_start[p + 1] = excess_start[p] + (n_cells[p] > quota[p] ? n_cells[p] - quota[p] : 0);
    free_start[p + 1]   = free_start[p] + (quota[p] > n_cells[p] ? quota[p] - n_cells[p] : 0);
  }
  AssertDimension(excess_start.back(), free_start.back());

  // assign: keep the first cells up to the quota, the excess cells go to
  // the free capacity of the node in order
  std::map<unsigned int, std::vector<std::array<std::uint64_t, 2>>> to_source;
  std::vector<dealii::types::global_cell_index> const starts = internal::get_range_starts(coarser);
  unsigned int                                        target = 0;
  for(std::uint64_t j = 0; j < mine.size(); ++j)
  {
    unsigned int owner = nodes.ranks_in_node[node_rank];
    if(j >= quota[node_rank])
    {
      std::uint64_t const position = excess_start[node_rank] + (j - quota[node_rank]);
      while(free_start[target + 1] <= position)
        ++target;
      owner = nodes.ranks_in_node[target];
    }
    to_source[internal::find_owner(starts, mine[j][0])].push_back({{mine[j][0], owner}});
  }

  Partition result;
  result.owner.reinit(injected.owner);
  result.key = injected.key;
  for(auto const & [index, owner] : internal::exchange(comm, to_source))
    result.owner.local_element(partitioner->global_to_local(index)) = owner;
  return result;
}

/**
 * Print the statistics of the transfer between a finer triangulation and
 * the coarser one for which @p children were collected, with the cells of
 * the coarser triangulation owned according to @p coarser_owner (the
 * actual owner if nullptr), moving @p bytes_per_cell per coarse cell and
 * child owner as in the anisotropic transfer.
 */
template<int dim>
void
print_statistics(std::string const &                label,
                 dealii::Triangulation<dim> const & coarser,
                 Children const &                   children,
                 VectorType const *                 coarser_owner,
                 NodeLayout const &                 nodes,
                 unsigned int const                 bytes_per_cell)
{
  MPI_Comm const     comm    = coarser.get_mpi_communicator();
  unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(comm);
  unsigned int const my_rank = dealii::Utilities::MPI::this_mpi_process(comm);

  // per rank: owned cells, cells received (all / off-node) as owner of
  // children, cells sent off-node as owner of the coarse cell
  // last three entries: cells with a remote child, with an off-node child,
  // all cells
  std::vector<double> per_rank(4 * n_procs + 3, 0.);
  double * const      moved = per_rank.data() + 4 * n_procs;
  for(unsigned int i = 0; i < children.size(); ++i)
  {
    unsigned int const owner =
      coarser_owner ? static_cast<unsigned int>(coarser_owner->local_element(i)) : my_rank;
    per_rank[owner] += 1;
    bool remote = false, off = false;
    for(auto const & [child_owner, key] : children[i])
      if(child_owner != owner)
      {
        remote = true;
        per_rank[n_procs + child_owner] += 1;
        if(nodes.node_of_rank[child_owner] != nodes.node_of_rank[owner])
        {
          off = true;
          per_rank[2 * n_procs + child_owner] += 1;
          per_rank[3 * n_procs + owner] += 1;
        }
      }
    moved[0] += remote;
    moved[1] += off;
    moved[2] += 1;
  }
  int const ierr =
    MPI_Allreduce(MPI_IN_PLACE, per_rank.data(), per_rank.size(), MPI_DOUBLE, MPI_SUM, comm);
  AssertThrowMPI(ierr);

  if(my_rank == 0)
  {
    struct MinMaxAvg
    {
      double min = 1e300, max = 0, sum = 0;
      void
      add(double const v)
      {
        min = std::min(min, v);
        max = std::max(max, v);
        sum += v;
      }
    };
    double const kib = bytes_per_cell / 1024.;
    MinMaxAvg    cells, recv, recv_off;
    for(unsigned int r = 0; r < n_procs; ++r)
    {
      cells.add(per_rank[r]);
      recv.add(per_rank[n_procs + r] * kib);
      recv_off.add(per_rank[2 * n_procs + r] * kib);
    }
    std::map<unsigned int, std::array<double, 3>> per_node; // cells, MB recv, MB send off-node
    for(unsigned int r = 0; r < n_procs; ++r)
    {
      auto & n = per_node[nodes.node_of_rank[r]];
      n[0] += per_rank[r];
      n[1] += per_rank[2 * n_procs + r] * bytes_per_cell / 1e6;
      n[2] += per_rank[3 * n_procs + r] * bytes_per_cell / 1e6;
    }
    MinMaxAvg node_cells, node_recv, node_send;
    for(auto const & [node, n] : per_node)
    {
      node_cells.add(n[0]);
      node_recv.add(n[1]);
      node_send.add(n[2]);
    }
    double const avg      = cells.sum / n_procs;
    double const node_avg = node_cells.sum / per_node.size();
    auto const   percent  = [&](double const v) { return 100. * v / std::max(1., moved[2]); };
    std::cout << std::defaultfloat << std::setprecision(4) << "  " << label << ":" << std::endl
              << "    coarse cells per process min " << cells.min << " avg " << avg << " max "
              << cells.max << " (max/avg " << cells.max / avg << "), per node min/avg "
              << node_cells.min / node_avg << " max/avg " << node_cells.max / node_avg << std::endl
              << "    coarse cells with a remote child " << percent(moved[0])
              << "%, with an off-node child " << percent(moved[1]) << "%" << std::endl
              << "    KiB received per process and transfer avg " << recv.sum / n_procs << " max "
              << recv.max << ", off-node avg " << recv_off.sum / n_procs << " max " << recv_off.max
              << std::endl
              << "    MB off-node per node and transfer, received avg "
              << node_recv.sum / per_node.size() << " max " << node_recv.max << ", sent max "
              << node_send.max << std::endl;
  }
}

/**
 * Dry run of the nested repartitioning of the chain of triangulations
 * @p fine -> @p trias[0] -> @p trias[1] -> ... (from fine to coarse): print
 * the statistics of the transfers between consecutive triangulations for
 * the actual partitions, the injection of the ownership of the next finer
 * level, and the injection balanced within each node. No triangulation is
 * changed.
 */
template<int dim>
void
print_dry_run(dealii::Triangulation<dim> const &                      fine,
              std::vector<dealii::Triangulation<dim> const *> const & trias,
              unsigned int const                                      ranks_per_node,
              unsigned int const                                      bytes_per_cell)
{
  MPI_Comm const   comm = fine.get_mpi_communicator();
  NodeLayout const nodes(comm, ranks_per_node);
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << std::endl
              << "Dry run of nested coarse partitions, "
              << dealii::Utilities::MPI::n_mpi_processes(comm) << " processes on " << nodes.n_nodes
              << " nodes, " << bytes_per_cell << " bytes per coarse cell:" << std::endl;

  // planned partitions of the finer level for the two variants; nullptr on
  // the fine level (actual partition)
  std::unique_ptr<Partition>         injected, balanced;
  dealii::Triangulation<dim> const * finer = &fine;
  for(unsigned int l = 0; l < trias.size(); ++l)
  {
    dealii::Triangulation<dim> const & coarser = *trias[l];
    if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << " Transfer " << finer->n_global_active_cells() << " -> "
                << coarser.n_global_active_cells() << " cells:" << std::endl;
    std::vector<dealii::types::global_cell_index> const cells = find_coarser_cells(*finer, coarser);

    // current partitions of both levels
    {
      Children const children = collect_children(*finer, nullptr, cells, coarser);
      print_statistics<dim>(
        "p4est partitions (current)", coarser, children, nullptr, nodes, bytes_per_cell);
    }

    // injection from the injected partition of the finer level
    {
      Children const children = collect_children(*finer, injected.get(), cells, coarser);
      auto           next     = std::make_unique<Partition>(inject(coarser, children));
      print_statistics<dim>("injection", coarser, children, &next->owner, nodes, bytes_per_cell);
      injected = std::move(next);
    }

    // injection from the balanced partition of the finer level, then
    // balanced within the node
    {
      Children const  children = collect_children(*finer, balanced.get(), cells, coarser);
      Partition const inj      = inject(coarser, children);
      auto            next     = std::make_unique<Partition>(balance_in_node(coarser, inj, nodes));
      print_statistics<dim>(
        "injection balanced in node", coarser, children, &next->owner, nodes, bytes_per_cell);
      balanced = std::move(next);
    }
    finer = &coarser;
  }
}


/**
 * Compute the planned partitions of the chain of triangulations
 * @p fine -> @p trias[0] -> @p trias[1] -> ... (from fine to coarse): each
 * cell is owned by the planned owner of its first child on the next finer
 * level (the actual owner on @p fine), balanced within each node if
 * @p balance_within_node is set. With @p owner_maps (one per entry of
 * @p trias, empty functions for none), the owner is replaced by the result of
 * the map, see plan_rank_reduction(). The
 * result holds one partition per entry of @p trias, in the layout of the
 * actual (source) partition of the respective triangulation.
 */
template<int dim>
std::vector<Partition>
compute_partitions(dealii::Triangulation<dim> const &                      fine,
                   std::vector<dealii::Triangulation<dim> const *> const & trias,
                   NodeLayout const &                                      nodes,
                   bool const                                              balance_within_node,
                   std::vector<std::function<unsigned int(unsigned int)>> const & owner_maps = {})
{
  AssertThrow(owner_maps.empty() || owner_maps.size() == trias.size(),
              dealii::ExcMessage("Need one owner map per triangulation"));
  std::vector<Partition> partitions;
  partitions.reserve(trias.size());
  dealii::Triangulation<dim> const * finer = &fine;
  for(dealii::Triangulation<dim> const * coarser : trias)
  {
    std::vector<dealii::types::global_cell_index> const cells =
      find_coarser_cells(*finer, *coarser);
    Children const children =
      collect_children(*finer, partitions.empty() ? nullptr : &partitions.back(), cells, *coarser);
    Partition injected = inject(*coarser, children);
    if(!owner_maps.empty() && owner_maps[partitions.size()])
      for(unsigned int i = 0; i < injected.owner.locally_owned_size(); ++i)
        injected.owner.local_element(i) =
          owner_maps[partitions.size()](static_cast<unsigned int>(injected.owner.local_element(i)));
    partitions.push_back(balance_within_node ? balance_in_node(*coarser, injected, nodes) :
                                               std::move(injected));
    finer = coarser;
  }
  return partitions;
}

/**
 * The stride of active ranks (see NodeLayout::leader()) for a sequence of
 * levels with @p n_dofs unknowns, from fine to coarse: the smallest stride
 * with at least @p min_dofs_per_rank unknowns per active rank, such that each
 * stride is a multiple of the one of the next finer level by at most
 * @p max_fan_in, i.e., a leader receives from at most this many ranks. The
 * strides are divisors of the ranks per node, which keeps all nodes active,
 * and then the ranks per node times divisors of the number of nodes.
 */
inline std::vector<unsigned int>
compute_rank_strides(std::vector<double> const & n_dofs,
                     unsigned int const          n_ranks,
                     NodeLayout const &          nodes,
                     double const                min_dofs_per_rank,
                     unsigned int const          max_fan_in)
{
  unsigned int const        rpn = nodes.ranks_per_node();
  std::vector<unsigned int> allowed;
  for(unsigned int d = 1; d <= rpn; ++d)
    if(rpn % d == 0)
      allowed.push_back(d);
  for(unsigned int g = 2; g <= nodes.n_nodes; ++g)
    if(nodes.n_nodes % g == 0)
      allowed.push_back(rpn * g);

  std::vector<unsigned int> strides;
  unsigned int              stride = 1;
  for(double const dofs : n_dofs)
  {
    auto const dofs_per_rank = [&](unsigned int const s) { return dofs / ((n_ranks + s - 1) / s); };
    if(dofs_per_rank(stride) < min_dofs_per_rank)
    {
      unsigned int best = stride;
      for(unsigned int const candidate : allowed)
        if(candidate > stride && candidate % stride == 0 &&
           candidate <= static_cast<std::uint64_t>(max_fan_in) * stride)
        {
          best = candidate;
          if(dofs_per_rank(candidate) >= min_dofs_per_rank)
            break;
        }
      stride = best;
    }
    strides.push_back(stride);
  }
  return strides;
}

/**
 * The ranks owning cells on a sequence of levels from fine to coarse and how
 * the owners of a level follow from those of the next finer one, see
 * plan_rank_reduction().
 */
struct RankReductionPlan
{
  // the number of ranks owning cells on each level
  std::vector<unsigned int> n_active_ranks;
  // the owner of a cell given the owner of its first child on the next finer
  // level; empty function where the level keeps the owners
  std::vector<std::function<unsigned int(unsigned int)>> owner_maps;
};

/**
 * Plan the ranks of a sequence of levels with @p n_dofs unknowns (fine to
 * coarse) such that each owning rank has at least @p min_dofs_per_rank
 * unknowns, with at most @p max_fan_in ranks merged into one from a level to
 * the next coarser one. The policies differ in which ranks remain:
 * - "Spread": every stride-th rank, first within each node, then the first
 *   node of each group of nodes, see NodeLayout::leader(); all nodes stay
 *   active as long as possible.
 * - "Compact": the lowest ranks (by node and position within the node), such
 *   that the coarse levels are packed onto the first nodes.
 * - "NodeFirst": every f-th rank within each node down to
 *   @p min_ranks_per_node ranks per node (0: ranks per node divided by
 *   @p max_fan_in, i.e., a single step), then the high nodes are removed,
 *   node j going to node j / g, and with one node left, the ranks of that
 *   node are reduced further.
 */
inline RankReductionPlan
plan_rank_reduction(std::string const &         policy,
                    std::vector<double> const & n_dofs,
                    NodeLayout const &          nodes,
                    double const                min_dofs_per_rank,
                    unsigned int const          max_fan_in,
                    unsigned int const          min_ranks_per_node)
{
  unsigned int const n_ranks = nodes.node_of_rank.size();
  unsigned int const rpn     = nodes.ranks_per_node();
  RankReductionPlan  plan;
  auto const         enough = [&](double const dofs, unsigned int const ranks) {
    return dofs / std::max(1u, ranks) >= min_dofs_per_rank;
  };
  // the smallest factor in [2, max_fan_in] (among those accepted by 'valid')
  // that reaches the threshold, otherwise the largest valid one, 1 if none
  auto const choose_factor = [&](double const dofs, unsigned int const ranks, auto const & valid) {
    unsigned int best = 1;
    for(unsigned int f = 2; f <= max_fan_in; ++f)
      if(valid(f))
      {
        best = f;
        if(enough(dofs, (ranks + f - 1) / f))
          break;
      }
    return best;
  };
  auto const virtual_rank = [&nodes, rpn](unsigned int const r) {
    return nodes.node_index_of_rank[r] * rpn + nodes.index_in_node[r];
  };
  auto const rank_of = [&nodes](unsigned int const node, unsigned int const local) {
    return nodes
      .ranks_of_node[node][std::min<std::size_t>(local, nodes.ranks_of_node[node].size() - 1)];
  };

  if(policy == "Spread")
  {
    std::vector<unsigned int> const strides =
      compute_rank_strides(n_dofs, n_ranks, nodes, min_dofs_per_rank, max_fan_in);
    unsigned int previous = 1;
    for(unsigned int const s : strides)
    {
      plan.n_active_ranks.push_back((n_ranks + s - 1) / s);
      if(s == previous)
        plan.owner_maps.emplace_back();
      else
        plan.owner_maps.emplace_back(
          [&nodes, s](unsigned int const r) { return nodes.leader(r, s); });
      previous = s;
    }
  }
  else if(policy == "Compact")
  {
    unsigned int active = n_ranks;
    for(double const dofs : n_dofs)
    {
      unsigned int const f =
        enough(dofs, active) ? 1 : choose_factor(dofs, active, [](unsigned int) { return true; });
      active = (active + f - 1) / f;
      plan.n_active_ranks.push_back(active);
      if(f == 1)
        plan.owner_maps.emplace_back();
      else
        plan.owner_maps.emplace_back([=](unsigned int const r) {
          unsigned int const v = virtual_rank(r) / f;
          return rank_of(v / rpn, v % rpn);
        });
    }
  }
  else if(policy == "NodeFirst")
  {
    unsigned int const min_per_node =
      min_ranks_per_node > 0 ? min_ranks_per_node : std::max(1u, rpn / max_fan_in);
    unsigned int local_stride = 1, active_nodes = nodes.n_nodes;
    for(double const dofs : n_dofs)
    {
      unsigned int const                        per_node = (rpn + local_stride - 1) / local_stride;
      unsigned int const                        active   = per_node * active_nodes;
      std::function<unsigned int(unsigned int)> map;
      if(!enough(dofs, active))
      {
        auto const in_node_valid = [&, per_node](unsigned int const f, unsigned int const minimum) {
          return rpn % (local_stride * f) == 0 && per_node / f >= minimum;
        };
        unsigned int f = 1, g = 1;
        if(active_nodes > 1 && per_node > min_per_node)
          f = choose_factor(dofs, active, [&](unsigned int f) {
            return in_node_valid(f, min_per_node);
          });
        if(f == 1 && active_nodes > 1)
          g = choose_factor(dofs, active, [](unsigned int) { return true; });
        if(f == 1 && g == 1)
          f = choose_factor(dofs, active, [&](unsigned int f) { return in_node_valid(f, 1); });
        if(f > 1)
        {
          unsigned int const stride = local_stride * f;
          map                       = [=, &nodes](unsigned int const r) {
            return rank_of(nodes.node_index_of_rank[r], nodes.index_in_node[r] / stride * stride);
          };
          local_stride = stride;
        }
        else if(g > 1)
        {
          map = [=, &nodes](unsigned int const r) {
            return rank_of(nodes.node_index_of_rank[r] / g, nodes.index_in_node[r]);
          };
          active_nodes = (active_nodes + g - 1) / g;
        }
      }
      plan.n_active_ranks.push_back((rpn + local_stride - 1) / local_stride * active_nodes);
      plan.owner_maps.push_back(map);
    }
  }
  else
    AssertThrow(false, dealii::ExcMessage("Unknown rank reduction policy " + policy));
  return plan;
}

/**
 * Add the periodicity of @p source to @p target, a triangulation of the same
 * coarse mesh: the pairs of boundary ids and the direction of the periodic
 * faces of the coarse cells of @p source.
 */
template<int dim>
void
copy_periodicity(dealii::Triangulation<dim> const & source, dealii::Triangulation<dim> & target)
{
  std::vector<unsigned int> local;
  for(auto const & [face, neighbor] : source.get_periodic_face_map())
    if(face.first->level() == 0 && face.second % 2 == 0)
      for(unsigned int const v :
          {static_cast<unsigned int>(face.first->face(face.second)->boundary_id()),
           static_cast<unsigned int>(
             neighbor.first.first->face(neighbor.first.second)->boundary_id()),
           face.second / 2})
        local.push_back(v);
  std::set<std::array<unsigned int, 3>> triples;
  for(auto const & list : dealii::Utilities::MPI::all_gather(source.get_mpi_communicator(), local))
    for(unsigned int i = 0; i + 2 < list.size(); i += 3)
      triples.insert({{list[i], list[i + 1], list[i + 2]}});

  std::vector<
    dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>>
    pairs;
  for(auto const & [b1, b2, direction] : triples)
    dealii::GridTools::collect_periodic_faces(
      target, dealii::types::boundary_id(b1), dealii::types::boundary_id(b2), direction, pairs);
  if(!pairs.empty())
    target.add_periodicity(pairs);
}

/**
 * A parallel::fullydistributed::Triangulation created from a source
 * triangulation with a prescribed partition, see create_triangulation().
 * Optionally keeps the source alive, e.g. to derive the coarsening sequence
 * of a multigrid hierarchy from it, which deal.II only supports for
 * parallel::distributed::Triangulation, see
 * MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence().
 */
template<int dim>
class RepartitionedTriangulation : public dealii::parallel::fullydistributed::Triangulation<dim>
{
public:
  RepartitionedTriangulation(MPI_Comm const                                    comm,
                             std::shared_ptr<dealii::Triangulation<dim> const> source)
    : dealii::parallel::fullydistributed::Triangulation<dim>(comm), source(std::move(source))
  {
  }

  /**
   * The source triangulation if kept, otherwise nullptr.
   */
  std::shared_ptr<dealii::Triangulation<dim> const> const &
  get_source() const
  {
    return source;
  }

private:
  std::shared_ptr<dealii::Triangulation<dim> const> source;
};

/**
 * Create a parallel::fullydistributed::Triangulation with the cells of
 * @p source owned according to @p partition (in the layout of the global
 * active cell indices of @p source), with the manifolds of @p source and the
 * periodicity added by @p add_periodicity (called after the creation; if
 * empty, the periodicity of @p source is copied). With @p keep_source, the result keeps @p source alive, see
 * RepartitionedTriangulation.
 */
template<int dim>
std::shared_ptr<RepartitionedTriangulation<dim>>
create_triangulation(std::shared_ptr<dealii::Triangulation<dim> const> const & source,
                     Partition const &                                         partition,
                     std::function<void(dealii::Triangulation<dim> &)> const & add_periodicity,
                     bool const                                                keep_source)
{
  auto tria = std::make_shared<RepartitionedTriangulation<dim>>(source->get_mpi_communicator(),
                                                                keep_source ? source : nullptr);
  for(dealii::types::manifold_id const id : source->get_manifold_ids())
    if(id != dealii::numbers::flat_manifold_id)
      tria->set_manifold(id, source->get_manifold(id));
  tria->create_triangulation(
    dealii::TriangulationDescription::Utilities::create_description_from_triangulation(
      *source, partition.owner));
  if(add_periodicity)
    add_periodicity(*tria);
  else
    copy_periodicity(*source, *tria);
  return tria;
}

} // namespace NestedRepartitioning
} // namespace GridUtilities
} // namespace ExaDG

#endif /* EXADG_GRID_NESTED_REPARTITIONING_H_ */
