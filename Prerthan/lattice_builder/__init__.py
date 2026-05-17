"""Top-level package for lattice_builder.

This module performs a runtime check for the **Pydantic v2** dependency so
that users get a clear error message if the package has not been installed
properly prior to importing *lattice_builder*.
"""

try:
    import pydantic  # noqa: F401  # pragma: no cover
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ImportError(
        "lattice_builder requires Pydantic v2. Please install it first, e.g.\n\n    uv add pydantic \n"
    ) from exc

__all__ = ["Lattice", "LatticeVisualizer"]


def __getattr__(name):  # pragma: no cover
    if name == "Lattice":
        from .lattice_builder_core.core import Lattice as _Lat

        return _Lat
    if name == "LatticeVisualizer":
        from .plotting.visualizer import LatticeVisualizer as _Vis

        return _Vis
    raise AttributeError(name)
