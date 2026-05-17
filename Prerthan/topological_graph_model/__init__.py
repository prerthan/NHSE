"""Top-level convenience exports for Topological Graph Model v2.

The legacy *v1* modules have been removed.  For backward compatibility we
re-export the **v2** implementations under the same symbols so that client code
importing ``topological_graph_model.TGM`` continues to work without changes.
"""

# NOTE: Keep imports local to avoid import-time overhead for users that only
# need a subset of the functionality.

# Core re-export ----------------------------------------------------------- #

# Random TGM generator ----------------------------------------------------- #
from .core.iface import Iface  # noqa: F401
from .core.random_tgm import generate_random_tgm  # noqa: F401
from .core.tgm import TGM  # noqa: F401 – public API

# Visualisation ------------------------------------------------------------ #
from .tgm_visualization.visualization import visualize_tgm  # noqa: F401

# Explicit re-export list
__all__ = [
    "TGM",
    "generate_random_tgm",
    "visualize_tgm",
    "Iface",
]
