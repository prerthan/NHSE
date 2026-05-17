"""Topological Graph Model data layer (v2).

This package contains the second-generation (v2) data structures which are
intended to replace the legacy implementation found under
``topological_graph_model.core``.
"""

from .iface import Iface
from .link import Link
from .node import Node
from .tgm import TGM

__all__ = [
    "Iface",
    "Link",
    "Node",
    "TGM",
    "generate_random_tgm_v2",
]

# Re-export convenience util
from .random_tgm import generate_random_tgm_v2
