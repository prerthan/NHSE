"""Core graph manager for Topological Graph Model (v2).

The :class:`~topological_graph_model.core.tgm.TGM` class orchestrates the
lifecycle of nodes and their connections, providing a thin convenience layer
around the :pyclass:`Node` primitive.

Only the functionality required by the current refactor milestones is
implemented – namely node creation plus symmetric ``connect`` / ``disconnect``
methods operating on node interfaces. Additional responsibilities (paths,
serialization, random generation, etc.) will be added in later stages.
"""

from __future__ import annotations

from typing import Dict

from .iface import Iface
from .node import Node


class TGM:
    """Topological Graph Model manager (v2)."""

    def __init__(self) -> None:  # noqa: D401 – simple constructor
        self._nodes: Dict[str, Node] = {}
        self._id_counter: int = 0

    # --------------------------------------------------------------------- #
    # Node management helpers
    # --------------------------------------------------------------------- #

    def _generate_node_id(self) -> str:
        """Return a fresh node identifier ("n0", "n1", …)."""
        nid = f"n{self._id_counter}"
        self._id_counter += 1
        return nid

    def create_node(self) -> str:
        """Instantiate a new :class:`Node` and return its identifier."""
        nid = self._generate_node_id()
        self._nodes[nid] = Node(node_id=nid)
        return nid

    # --------------------------------------------------------------------- #
    # Dunder helpers
    # --------------------------------------------------------------------- #

    def __getitem__(self, node_id: str) -> Node:
        return self._nodes[node_id]

    # --------------------------------------------------------------------- #
    # Connectivity API
    # --------------------------------------------------------------------- #

    def connect(
        self,
        node_a_id: str,
        iface_a: Iface,
        node_b_id: str,
        iface_b: Iface,
    ) -> None:
        """Connect two node interfaces bidirectionally.

        This is a *thin* wrapper that delegates validation to
        :py:meth:`Node.connect`.
        """
        node_a = self._nodes[node_a_id]
        node_b = self._nodes[node_b_id]
        node_a.connect(node_b, iface_a, iface_b)

    def disconnect(self, node_id: str, iface: Iface) -> None:
        """Sever the link present at *iface* on *node_id* from both sides."""
        node = self._nodes[node_id]
        remote = node.get_connection(iface)
        if remote is None:
            return  # Nothing connected

        remote_node_id, remote_iface = remote
        remote_node = self._nodes[remote_node_id]

        # Clear both ends
        node.disconnect(iface)
        remote_node.disconnect(remote_iface)

    # --------------------------------------------------------------------- #
    # Convenience accessors – useful for testing
    # --------------------------------------------------------------------- #

    @property
    def nodes(self) -> Dict[str, Node]:  # noqa: D401 – property
        """Return the internal node mapping (read-only reference)."""
        return self._nodes

    # ------------------------------------------------------------------ #
    # Path extraction utilities (Milestone 2.1)
    # ------------------------------------------------------------------ #

    def _build_undirected_adj(self) -> Dict[str, set[str]]:
        """Return an *undirected* adjacency list derived from node connections."""
        adj: Dict[str, set[str]] = {nid: set() for nid in self._nodes}
        for nid, node in self._nodes.items():
            for remote in node.connections.values():
                if remote is None:
                    continue
                remote_nid, _ = remote
                adj[nid].add(remote_nid)
                # Symmetric addition – ensure key exists
                adj.setdefault(remote_nid, set()).add(nid)
        return adj

    # NOTE: The previous 'extract_paths' API (node-sequence version) has been
    # removed in favour of the richer :pymeth:`extract_geodesics` which returns
    # explicit :class:`~topological_graph_model.core_v2.link.Link` sequences.
    # Keeping a stub that raises helps catch outdated calls early.
    def extract_paths(self, *args, **kwargs):  # type: ignore[override]
        """Deprecated – use :pymeth:`extract_geodesics` instead."""
        raise NotImplementedError(
            "'extract_paths' is deprecated. Use 'extract_geodesics' instead."
        )

    # ------------------------------------------------------------------ #
    # Ring (closed path) detection (Milestone 2.2)
    # ------------------------------------------------------------------ #

    def is_closed(self, geodesic: list["Link"]) -> bool:  # noqa: F821 – forward ref
        """Return ``True`` if *geodesic* forms a closed ring.

        A geodesic is *closed* when the **target node** of its final link is
        directly connected (in any direction) to the **source node** of its
        first link. Self-loops (single link connecting a node to itself) are
        **not** considered closed rings – at least *three* distinct links are
        required.
        """

        from .link import Link  # local import to avoid circular

        if len(geodesic) < 3:
            return False

        first: Link = geodesic[0]
        last: Link = geodesic[-1]
        start_node = first.source_node_id
        end_node = last.target_node_id

        # Trivial closure: path already loops back to start
        if start_node == end_node:
            return True

        node_u = self._nodes[start_node]
        for remote in node_u.connections.values():
            if remote is None:
                continue
            remote_nid, _ = remote
            if remote_nid == end_node:
                return True
        return False

    # ------------------------------------------------------------------ #
    # Detailed path (Link sequence) extraction -------------------------- #
    # ------------------------------------------------------------------ #

    def _iface_pair(self, node_a: str, node_b: str) -> tuple[Iface, Iface]:
        """Return the (iface_a, iface_b) pair connecting *node_a* -> *node_b*.

        Assumes exactly one edge exists between the two nodes. If none found,
        raises ``ValueError``.
        """
        for iface_a, remote in self._nodes[node_a].connections.items():
            if remote is None:
                continue
            remote_nid, remote_iface = remote
            if remote_nid == node_b:
                return iface_a, remote_iface
        raise ValueError(f"Nodes {node_a} and {node_b} are not directly connected")

    def extract_geodesics(self) -> list[list["Link"]]:  # noqa: F821 – forward ref
        """Return straight geodesics as ordered ``Link`` sequences.

        The algorithm performs *bidirectional* expansion from each yet-unvisited
        undirected edge.  Starting with an arbitrary orientation, it first walks
        **forward** by repeatedly taking the *opposite* interface at the current
        node (thus enforcing straightness).  After hitting a dead-end, it then
        walks **backward** from the *initial* edge in the reverse direction.  The
        concatenation of ``backward[::-1] + forward`` forms the complete
        geodesic.  This two-sided growth prevents the earlier issue where a
        multi-edge straight line got cut into two separate sequences depending on
        the iteration order of nodes.
        """

        from .link import Link  # Local import to avoid circular dependency

        def opposite(iface: Iface) -> Iface:
            opp_map = {
                Iface.LEFT: Iface.RIGHT,
                Iface.RIGHT: Iface.LEFT,
                Iface.UP: Iface.DOWN,
                Iface.DOWN: Iface.UP,
            }
            return opp_map[iface]

        detailed: list[list[Link]] = []
        visited_edges: set[frozenset[tuple[str, Iface]]] = set()

        # Helper to advance one step along straight direction
        def step(node_id: str, iface_in: Iface) -> tuple[str, Iface, str, Iface] | None:
            """Return (*src*, *src_iface_out*, *tgt*, *tgt_iface_in*) or ``None``."""
            iface_out = opposite(iface_in)
            remote = self._nodes[node_id].connections.get(iface_out)
            if remote is None:
                return None
            tgt_nid, tgt_iface_in = remote
            return node_id, iface_out, tgt_nid, tgt_iface_in

        for nid, node in self._nodes.items():
            for iface, remote in node.connections.items():
                if remote is None:
                    continue
                remote_nid, remote_iface = remote

                edge_key = frozenset({(nid, iface), (remote_nid, remote_iface)})
                if edge_key in visited_edges:
                    continue  # already part of some path

                # ------------------ initialise ------------------ #
                start_link = Link(
                    source_node_id=nid,
                    source_iface=iface,
                    target_node_id=remote_nid,
                    target_iface=remote_iface,
                )

                path_forward: list[Link] = [start_link]
                visited_edges.add(edge_key)

                # ------------------ forward walk ---------------- #
                curr_src = remote_nid
                iface_in = remote_iface
                while True:
                    nxt = step(curr_src, iface_in)
                    if nxt is None:
                        break
                    src, src_iface_out, tgt, tgt_iface_in = nxt
                    edge_key = frozenset({(src, src_iface_out), (tgt, tgt_iface_in)})
                    if edge_key in visited_edges:
                        break
                    path_forward.append(
                        Link(
                            source_node_id=src,
                            source_iface=src_iface_out,
                            target_node_id=tgt,
                            target_iface=tgt_iface_in,
                        )
                    )
                    visited_edges.add(edge_key)
                    curr_src, iface_in = tgt, tgt_iface_in

                # ------------------ backward walk --------------- #
                # Mirror of forward but starting at *nid* entering via *iface*.
                path_backward: list[Link] = []
                curr_src = nid
                iface_in = iface  # initial incoming iface is *iface*
                while True:
                    nxt = step(curr_src, iface_in)
                    if nxt is None:
                        break
                    src, src_iface_out, tgt, tgt_iface_in = nxt
                    edge_key = frozenset({(src, src_iface_out), (tgt, tgt_iface_in)})
                    if edge_key in visited_edges:
                        break
                    path_backward.append(
                        Link(
                            source_node_id=src,
                            source_iface=src_iface_out,
                            target_node_id=tgt,
                            target_iface=tgt_iface_in,
                        )
                    )
                    visited_edges.add(edge_key)
                    curr_src, iface_in = tgt, tgt_iface_in

                # Combine backward (reverse direction & order) + forward
                # We need to reverse the **orientation** of each backward link so that
                # its target node becomes the source of the next link.  Using
                # ``reversed`` from the :pyclass:`~topological_graph_model.core.link.Link`
                # model ensures correct directionality, while the list reversal
                # guarantees contiguous ordering along the full geodesic.
                path_backward_reoriented: list[Link] = [
                    lnk.reversed() for lnk in reversed(path_backward)
                ]

                detailed.append(path_backward_reoriented + path_forward)

        return detailed
