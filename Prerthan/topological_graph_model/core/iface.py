"""Definitions related to node interfaces.

The :class:`~topological_graph_model.core_v2.iface.Iface` enum enumerates the
four cardinal interfaces a node can expose inside a 2-D topological graph.

Notes
-----
Each enum variant's *value* is the lowercase string of its name. Converting a
member to ``str`` therefore yields a user-friendly representation that matches
its name in JSON payloads.
"""

from enum import Enum


class Iface(str, Enum):
    """Cardinal direction of a node interface.

    This enum is a ``str`` subclass so that enum members are JSON-serialisable
    out of the box by Pydantic and other tooling.

    Examples
    --------
    >>> from topological_graph_model.core_v2.iface import Iface
    >>> Iface.LEFT.value
    'left'
    >>> str(Iface.UP)
    'up'
    """

    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"

    # Adding __str__ allows rendering clean lowercase values when printed.
    def __str__(self) -> str:  # noqa: D401 – one-line description is above
        """Return the lowercase enum value."""
        return self.value
