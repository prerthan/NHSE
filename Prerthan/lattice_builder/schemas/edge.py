from __future__ import annotations

from typing import Tuple

from pydantic import BaseModel, Field

CoordType = Tuple[int, int]


class Edge(BaseModel):
    """Directed weighted edge between two coordinates."""

    source: CoordType = Field(...)
    target: CoordType = Field(...)
    weight: float = Field(...)
    label: str | None = None

    class Config:
        validate_assignment = True
        extra = "forbid"
