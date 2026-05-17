"""Data model representing a connection (edge) between two nodes.

The :class:`~topological_graph_model.core_v2.link.Link` model is a lightweight
container that captures **where** a connection starts and ends within the
2-D topological grid. Each endpoint is defined by:

1. the *node identifier* and
2. the *interface* of that node (one of the :class:`~topological_graph_model.core_v2.iface.Iface` enum
   members).

The model purposefully does **not** hold references to actual :class:`Node`
objects. This design keeps the data layer fully serialisable and agnostic of
runtime object identity – a prerequisite for network transfer and persistent
storage.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from .iface import Iface


class Link(BaseModel):
    """A directed link between two node interfaces."""

    source_node_id: str = Field(..., description="Identifier of the *source* node.")
    source_iface: Iface = Field(..., description="Interface on the source node that emits the link.")
    target_node_id: str = Field(..., description="Identifier of the *target* node.")
    target_iface: Iface = Field(..., description="Interface on the target node that receives the link.")

    @model_validator(mode="after")  # type: ignore[call-arg]
    def _check_not_self_loop(self) -> "Link":
        """Ensure that a link does not connect a node to itself via the same interface."""
        if self.source_node_id == self.target_node_id and self.source_iface == self.target_iface:
            raise ValueError("Self-looping a node via the same interface is disallowed.")
        return self

    # Convenience helpers ------------------------------------------------- #

    def endpoints(self) -> tuple[tuple[str, Iface], tuple[str, Iface]]:
        """Return both endpoints as ``((src_id, src_iface), (tgt_id, tgt_iface))`` tuple."""
        return (self.source_node_id, self.source_iface), (
            self.target_node_id,
            self.target_iface,
        )

    def reversed(self) -> "Link":
        """Return a *new* :class:`Link` with source and target swapped."""
        return Link(
            source_node_id=self.target_node_id,
            source_iface=self.target_iface,
            target_node_id=self.source_node_id,
            target_iface=self.source_iface,
        )

    # Representation ------------------------------------------------------ #

    def __str__(self) -> str:
        src = f"{self.source_node_id}.{self.source_iface}"
        tgt = f"{self.target_node_id}.{self.target_iface}"
        return f"{src} -> {tgt}"
