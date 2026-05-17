"""
Boundary management utilities.

This module defines the data structures that record how two lattice boundaries
are merged and provides run-time utilities to query the dynamic status
(`edge_indices`, `label`, `if_delete`) of every node in the system.

All docstrings follow the NumPy style guideline required by the project
convention.
"""

from typing import Sequence

from ..data_type.data_type_management import Coord
from ..schemas.node import Node


class BoundaryGroup:
    """Container for a single boundary merge operation.

    The class simply stores *static* information about one call of
    :py:meth:`lattice_builder.lattice_builder_core.core.Lattice.connect_boundary`:

    * ``old`` coordinates that are replaced/removed (``grp.old``)
    * ``new`` coordinates that are kept (``grp.new``)
    * ``edge_index`` a **set** with exactly one integer identifying the
      *boundary* produced by this merge.  It will later be used for
      visualization or further topological analysis.
    * ``inherit_rate`` multiplicative factor that determines how the
      connectivity of the *old* nodes is transferred to the *new* nodes.

    Notes
    -----
    The object is intentionally lightweight - no validation logic is carried
    out here. All checks are performed at a higher level (``connect_boundary``).
    """

    def __init__(
        self,
        old_boundary: Sequence[Coord],
        new_boundary: Sequence[Coord],
        edge_index: set[int],
        inherit_rate: float,
    ):
        # Store boundary coordinates as tuples of ints to avoid ambiguities with numpy arrays
        self.old = tuple(tuple(map(int, coord)) for coord in old_boundary)
        self.new = tuple(tuple(map(int, coord)) for coord in new_boundary)
        # edge_index is always a set
        self.edge_index = set(edge_index) if edge_index else set()
        self.inherit_rate = inherit_rate


class BoundaryManager:
    """
    Manages multiple BoundaryGroup instances and provides dynamic node status.
    """

    def __init__(self):
        self._groups: list[BoundaryGroup] = []

    def add_group(self, group: BoundaryGroup) -> None:
        """Register a :class:`BoundaryGroup` instance.

        Parameters
        ----------
        group : BoundaryGroup
            The boundary merge record to be stored. The manager keeps the
            *insertion order*, therefore the first added group owns the
            smallest ``edge_index``.
        """
        self._groups.append(group)

    def get_node_status(self, node: Node) -> dict:
        """Return run-time status of *node* w.r.t. all boundary merges.

        The method is *purely functional* - it never mutates the internal
        state of either the manager or the incoming :class:`~Node`.

        Parameters
        ----------
        node : Node
            Target node whose status is queried.

        Returns
        -------
        dict
            Dictionary with three keys

            ``edge_indices`` : set of int
                All ``edge_index`` values the node is associated with, taking
                into account *equivalent* nodes (same Hamiltonian index).

            ``label`` : int | None
                Consecutive 0-based label that distinguishes *non-equivalent*
                nodes **within the same edge set**. If the node does not
                participate in any boundary merge the value is ``None``.

            ``if_delete`` : bool
                ``True`` if the node is *logically* removed by the merge
                operation (i.e. it appears in ``grp.old``); otherwise ``False``.
        """
        # Normalize node id to tuple of ints for comparison with boundary groups
        id_tuple = tuple(map(int, node.id))
        participating_groups: list[BoundaryGroup] = []
        labels: list[int] = []
        delete_flags: list[bool] = []

        # First, find boundary groups directly involving this node
        for grp in self._groups:
            if id_tuple in grp.old:
                idx = grp.old.index(id_tuple)
                labels.append(idx)
                participating_groups.append(grp)
                delete_flags.append(True)
            if id_tuple in grp.new:
                idx = grp.new.index(id_tuple)
                labels.append(idx)
                participating_groups.append(grp)
                delete_flags.append(False)

        if hasattr(node, "_manager") and node._manager is not None:
            # get the index of the node
            node_index = node._manager.get_index_by_id(id_tuple)
            if node_index is not None:
                # get all equivalent nodes with the same index
                equivalent_nodes = node._manager.get_ids_by_index(node_index)

                # find the participating boundary groups for each equivalent node
                for equiv_coord in equivalent_nodes:
                    equiv_tuple = tuple(map(int, equiv_coord))
                    if equiv_tuple != id_tuple:
                        for grp in self._groups:
                            if equiv_tuple in grp.old and grp not in participating_groups:
                                participating_groups.append(grp)
                            elif equiv_tuple in grp.new and grp not in participating_groups:
                                participating_groups.append(grp)

        if not participating_groups:
            return {"edge_indices": set(), "label": None, "if_delete": False}

        combined_edge_indices: set[int] = set()
        for grp in participating_groups:
            combined_edge_indices.update(grp.edge_index)

        def _edge_set_for_coord(coord_t: tuple[int, int]) -> set[int]:
            """Compute edge_index set for a given coordinate, ignoring labels (no recursion)."""
            es: set[int] = set()
            # direct membership
            for gp in self._groups:
                if coord_t in gp.old or coord_t in gp.new:
                    es.update(gp.edge_index)
                    continue

                # equivalent coordinate membership
                if hasattr(node, "_manager") and node._manager is not None:
                    idx_tmp = node._manager.get_index_by_id(coord_t)
                    if idx_tmp is None:
                        continue
                    for eq in node._manager.get_ids_by_index(idx_tmp):
                        if eq in gp.old or eq in gp.new:
                            es.update(gp.edge_index)
                            break
            return es

        target_edge_set = combined_edge_indices.copy()

        def _coord_deleted(coord_t: tuple[int, int]) -> bool:
            """Return True if *coord_t* is removed in any boundary group."""
            for gp in self._groups:
                if coord_t in gp.old:
                    return True
            return False

        alive_coords: list[tuple[int, int]] = []
        if hasattr(node, "_manager") and node._manager is not None:
            for coord_t in node._manager.node_dict:
                if _coord_deleted(coord_t):
                    continue
                if _edge_set_for_coord(coord_t) == target_edge_set:
                    alive_coords.append(coord_t)

        alive_coords.sort()

        coord_to_label: dict[tuple[int, int], int] = {}
        for rank, coord in enumerate(alive_coords):
            coord_to_label[coord] = rank
            if hasattr(node, "_manager") and node._manager is not None:
                idx_tmp = node._manager.get_index_by_id(coord)
                if idx_tmp is not None:
                    for equiv in node._manager.get_ids_by_index(idx_tmp):
                        coord_to_label[equiv] = rank

        label_val = coord_to_label.get(id_tuple, None)

        # Shared node across multiple boundaries gets label -1 for visualization.
        if len(alive_coords) == 1 and len(combined_edge_indices) == 2:
            label_val = -1

        return {
            "edge_indices": combined_edge_indices,
            "label": label_val,
            "if_delete": any(delete_flags) if delete_flags else False,
        }
