"""GraphBuilder converts Lattice instance into a NetworkX.DiGraph.

The builder is a thin compatibility layer that bridges the *lattice* data
model (MappingManager / Hamiltonian) with a canonical *networkx* directed
graph representation.  It intentionally **copies** the legacy extraction
logic from :pyclass:`~lattice_builder.plotting.graph_generator.GraphGenerator`
so that Phase 1 characterisation tests pass unchanged when later we migrate
Visualizer to rely on this new implementation.

Notes
-----
This implementation focuses on correctness and API stability rather than
performance.  Large-scale performance optimisations will be addressed in
Phase 8 once functional parity has been verified by the test-suite.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from ..lattice_builder_core.core import Lattice
from ..plotting.utils import extract_non_zero_elements

# type alias reused across the codebase
Coord = tuple[int, int]


class GraphBuilder:  # noqa: D101 – concise docstring below
    """Factory class producing :class:`networkx.DiGraph` from *lattice*."""

    @classmethod
    def from_lattice(cls, lattice: Lattice) -> nx.DiGraph:  # noqa: D401,E501
        """Construct :class:`networkx.DiGraph` representing *lattice*.

        Parameters
        ----------
        lattice : Lattice
            Concrete lattice instance providing `map_manager` and
            `hamiltonian` attributes.

        Raises
        ------
        TypeError
            If *lattice* is not an instance of :class:`~lattice_builder.lattice_builder_core.core.Lattice`.
        ValueError
            If *lattice* lacks required attributes (``map_manager`` or ``hamiltonian``).

        Returns
        -------
        nx.DiGraph
            Directed graph whose nodes correspond to lattice coordinates and
            whose edges correspond to non-zero Hamiltonian entries.
        """

        # --- Basic validation --------------------------------------------------
        from lattice_builder.lattice_builder_core.core import Lattice as _Lat

        if not isinstance(lattice, _Lat):
            raise TypeError(f"GraphBuilder.from_lattice expects a Lattice instance, got {type(lattice)!r} instead.")

        if not hasattr(lattice, "map_manager") or not hasattr(lattice, "hamiltonian"):
            raise ValueError("Provided Lattice instance is missing required attributes.")

        G: nx.DiGraph = nx.DiGraph()

        # ------------------------------------------------------------------
        # Nodes
        # ------------------------------------------------------------------
        for node in lattice.map_manager.node_dict.values():
            # Base dump of static fields (id, index, value, color_idx)
            attrs: dict[str, Any] = node.model_dump()

            # Dynamic properties exposed via property accessors
            attrs["edge_indices"] = sorted(node.edge_indices)
            attrs["label"] = node.label
            attrs["if_delete"] = node.if_delete

            # Use coordinate tuple as unique node key
            G.add_node(node.id, **attrs)

        # ------------------------------------------------------------------
        # Edges (direction: column -> row to mimic GraphGenerator semantics)
        # ------------------------------------------------------------------
        rows, cols, data = extract_non_zero_elements(lattice.hamiltonian)  # type: ignore[arg-type]

        for target_idx, source_idx, weight in zip(rows, cols, data):
            # Map indices back to possibly multiple coordinates
            src_coords = lattice.get_coordinates_from_index(int(source_idx))
            tgt_coords = lattice.get_coordinates_from_index(int(target_idx))

            if src_coords is None or tgt_coords is None:
                continue  # Should not happen but guard for safety

            # Cartesian product because MappingManager may map multiple coords
            for s in src_coords:
                for t in tgt_coords:
                    s_coord: Coord = tuple(s)  # type: ignore[arg-type]
                    t_coord: Coord = tuple(t)  # type: ignore[arg-type]
                    G.add_edge(s_coord, t_coord, weight=float(round(weight, 3)))

        return G

    # ------------------------------------------------------------------
    # Experimental helper: build Graph directly from JSON
    # ------------------------------------------------------------------

    @staticmethod
    def from_json(json_str: str) -> nx.DiGraph:  # noqa: D401
        """Build :class:`networkx.DiGraph` directly from node-link JSON string."""
        from lattice_builder.io import json_to_graph

        return json_to_graph(json_str)
