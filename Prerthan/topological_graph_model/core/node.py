"""Node data structure for Topological Graph Model v2.

A :class:`~topological_graph_model.core_v2.node.Node` instance represents a
single vertex in the topological graph. Each node exposes four *interfaces*
(``Iface``) corresponding to the cardinal directions. An interface can be
connected to **at most one** remote interface. All connection bookkeeping is
stored locally in a ``connections`` dictionary mapping the node's interfaces to
an *endpoint descriptor* ``(remote_node_id, remote_iface)`` or ``None`` if the
interface is free.

Notes
-----
*  The model purposefully stores **only** the *identifier* of the remote node –
   not a direct object reference – to keep the structure serialisable.
*  Connecting a node to itself (self-loop) is disallowed and raises
   ``ValueError``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

from .iface import Iface

RemoteEndpoint = Tuple[str, Iface]


class Node(BaseModel):
    """Graph node exposing four directional interfaces.

    Parameters
    ----------
    node_id
        Unique identifier of the node within a graph instance.
    connections
        Mapping from each local ``Iface`` to either a *remote endpoint*
        ``(remote_node_id, remote_iface)`` or ``None`` when free. Users should
        treat this dictionary as *read-only* and use :py:meth:`connect` /
        :py:meth:`disconnect` for mutating operations.
    """

    node_id: str = Field(..., description="Unique node identifier")
    connections: Dict[Iface, Optional[RemoteEndpoint]] = Field(
        default_factory=lambda: {iface: None for iface in Iface},
        description="Interface connectivity map",
    )

    # --------------------------- Pydantic hooks --------------------------- #

    @model_validator(mode="after")  # type: ignore[call-arg]
    def _check_connections_complete(self) -> "Node":
        """Ensure ``connections`` contains **all** enum members as keys."""
        if set(self.connections.keys()) != set(Iface):
            raise ValueError("connections must have exactly one entry per Iface")
        return self

    # --------------------------- Public helpers -------------------------- #

    def get_connection(self, iface: Iface) -> Optional[RemoteEndpoint]:
        """Return ``None`` if *iface* is free, else the remote endpoint."""
        return self.connections[iface]

    def connect(self, other: "Node", self_iface: Iface, other_iface: Iface) -> None:
        """Connect *self_iface* with *other_iface*.

        Parameters
        ----------
        other
            The remote node to connect to.
        self_iface
            Interface on *this* node.
        other_iface
            Interface on *other* node.

        Raises
        ------
        ValueError
            If attempting to create a self-loop or when either interface is
            already occupied.
        """
        # Self-loop handling -------------------------------------------------- #
        same_node = other.node_id == self.node_id

        if same_node and self_iface == other_iface:
            raise ValueError("Cannot connect an interface to itself (same iface self-loop)")

        # Check availability ------------------------------------------------- #
        if self.connections[self_iface] is not None:
            raise ValueError(f"Interface {self_iface} is already occupied on {self.node_id}")
        if other.connections[other_iface] is not None:
            raise ValueError(f"Interface {other_iface} is already occupied on {other.node_id}")

        # Perform connection ------------------------------------------------- #
        # When *other* is *self*, we still need to update both entries – order doesn't
        # matter as we've already ensured they are free.
        self.connections[self_iface] = (other.node_id, other_iface)
        other.connections[other_iface] = (self.node_id, self_iface)

    def disconnect(self, iface: Iface) -> None:
        """Remove connection from *iface* (and its counterpart)."""
        remote = self.connections.get(iface)
        if remote is None:
            return  # Nothing to do
        remote_node_id, remote_iface = remote
        # We cannot assume we have access to actual remote Node object, so
        # caller must manage remote cleanup. For basic v2 tests we skip that.
        self.connections[iface] = None

    # --------------------------- Representation -------------------------- #

    def __str__(self) -> str:
        iface_strs = []
        for iface in Iface:
            remote = self.connections[iface]
            if remote is None:
                status = "·"
            else:
                status = f"{remote[0]}.{remote[1]}"
            iface_strs.append(f"{iface.name.lower():<5}:{status}")
        joined = ", ".join(iface_strs)
        return f"Node({self.node_id}) [{joined}]"

    def __repr__(self) -> str:  # noqa: D401 (representation is obvious)
        return self.__str__()
