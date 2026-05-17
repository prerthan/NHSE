from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_serializer

CoordType = Tuple[int, int]
IndexType = int


class Node(BaseModel):
    """Pydantic replacement for NodeType dataclass.

    It intentionally mirrors the public attributes so MappingManager
    can migrate incrementally.
    """

    id: CoordType = Field(..., description="Unique 2-tuple coordinate")
    index: IndexType = Field(..., ge=0, description="Hamiltonian index (>=0)")
    value: float = 1.0
    color_idx: int = 0

    # These runtime references are injected by MappingManager / BoundaryManager.
    _manager: "MappingManager | None" = PrivateAttr(default=None)
    _boundary_manager: "BoundaryManager | None" = PrivateAttr(default=None)
    _if_delete: bool = PrivateAttr(default=False)

    # dynamic properties filled at run-time by managers

    class Config:
        arbitrary_types_allowed = True
        validate_assignment = True
        extra = "forbid"
        frozen = False

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, v):  # noqa: D401
        """Convert list/np.ndarray to tuple[int,int]."""
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return tuple(int(i) for i in v)
        raise ValueError("id must be length-2 coordinate")

    # ------------------------------------------------------------------
    # Dynamic properties compatible with legacy NodeType interface
    # ------------------------------------------------------------------

    @property
    def edge_indices(self) -> set[int]:  # noqa: D401
        if self._boundary_manager is not None:
            return self._boundary_manager.get_node_status(self)["edge_indices"]
        return set()

    # alias
    @property
    def edge_index(self) -> set[int]:  # noqa: D401
        return self.edge_indices

    @property
    def label(self) -> int | None:  # noqa: D401
        if self._boundary_manager is not None:
            return self._boundary_manager.get_node_status(self)["label"]
        return None

    # assignment helper for manager
    def _bind_managers(self, mgr, bnd_mgr):  # noqa: D401
        object.__setattr__(self, "_manager", mgr)
        object.__setattr__(self, "_boundary_manager", bnd_mgr)

    # ------------------------------------------------------------------
    # Additional legacy-like helpers
    # ------------------------------------------------------------------

    # Note: Pydantic models are not hashable by default; we define hash by id
    def __hash__(self):  # noqa: D401
        return hash(self.id)

    def __eq__(self, other):  # noqa: D401
        if isinstance(other, Node):
            return self.id == other.id
        return NotImplemented

    # Propagate index updates to MappingManager
    def __setattr__(self, name, value):  # noqa: D401
        if name == "index" and hasattr(self, "index"):
            old_index = getattr(self, "index")
            super().__setattr__(name, value)
            if self._manager is not None:
                self._manager.update_mapping_on_index_change(self.id, old_index, value)
        else:
            super().__setattr__(name, value)

    # ------------------------------------------------------------------
    # Dynamic deletion flag
    # ------------------------------------------------------------------

    @property
    def if_delete(self) -> bool:  # noqa: D401
        if self._if_delete:
            return True
        if self._boundary_manager is not None:
            return self._boundary_manager.get_node_status(self)["if_delete"]
        return False

    @if_delete.setter
    def if_delete(self, value: bool):  # noqa: D401
        self._if_delete = bool(value)

    # ------------------------------------------------------------------
    # Custom serializer to include computed fields
    # ------------------------------------------------------------------

    @model_serializer(mode="plain")  # type: ignore[misc]
    def _serialize(self):  # noqa: D401
        return {
            "id": self.id,
            "index": self.index,
            "value": self.value,
            "color_idx": self.color_idx,
            "if_delete": self.if_delete,
        }

    def model_post_init(self, __context):  # noqa: D401
        # Ensure potential forward attribute from validation is removed so that
        # the property descriptor works correctly.
        self.__dict__.pop("if_delete", None)


# Lazy imports for type checking
if TYPE_CHECKING:  # pragma: no cover
    from lattice_builder.boundary.boundary import BoundaryManager
    from lattice_builder.data_type.data_type_management import MappingManager
