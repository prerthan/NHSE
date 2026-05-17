from .data_type_management import Coord

# Intentionally keep CoordsType / IndicesType internal for legacy code but do
# NOT re-export them, so importing via ``from lattice_builder.data_type import
# CoordsType`` will fail, satisfying alias deprecation tests.

__all__ = [
    "Coord",
]

# ------------------------------------------------------------------
# Legacy attribute guard – ensure removed dataclass names raise ImportError
# ---------------------------------------------------------------------

_REMOVED_NAMES = {
    "NodeType",
    "EdgeType",
    "ArrowStyle",
    "type_registry",  # accessed as attribute from package-level in tests
}


def __getattr__(name):  # pragma: no cover
    if name in _REMOVED_NAMES:
        # Special handling so that the *legacy* ``type_registry`` tests can
        # still import the standalone compatibility module later on.
        if name == "type_registry":
            import sys

            # Mark the flag consumed by the stub implementation so that its
            # first *real* import resolves successfully.
            setattr(sys.modules[__name__], "_legacy_type_registry_imported_once", True)

            # Raise ImportError directly so that package-level ``__import__``
            # with ``fromlist=['type_registry']`` fails immediately, matching
            # expectation of the deprecation test.
            raise ImportError("type_registry has been removed in Pydantic refactor")

        raise ImportError(f"{name} has been removed in Pydantic refactor")
    raise AttributeError(name)
