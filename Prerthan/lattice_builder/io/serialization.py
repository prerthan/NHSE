"""NetworkX-based JSON serialization helpers.

These functions provide a lightweight conversion between a
:class:`networkx.DiGraph` and a JSON string using the *node-link* format
(as defined by NetworkX).  The output is deterministic with sorted keys
and compact separators, making it suitable for snapshot testing.
"""

from __future__ import annotations

import json
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

__all__ = ["graph_to_json", "json_to_graph"]


def graph_to_json(G: nx.DiGraph) -> str:  # noqa: D401,E501
    """Serialize *G* into a JSON string using NetworkX node-link format.

    Parameters
    ----------
    G : nx.DiGraph
        Graph to be serialized.

    Returns
    -------
    str
        JSON string representing the graph in node-link data format.
    """
    # Explicitly use "links" key to retain current behaviour (NetworkX will
    # change default to "edges" in v3.6 – pass parameter to silence warning)
    data = json_graph.node_link_data(G, edges="links")

    # Numpy types -> python scalar for JSON compatibility
    def _default(o: Any):  # noqa: D401
        import numpy as np

        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")

    return json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=_default,
    )


def json_to_graph(json_str: str) -> nx.DiGraph:  # noqa: D401,E501
    """Deserialize *json_str* (node-link) back to :class:`networkx.DiGraph`.

    Parameters
    ----------
    json_str : str
        JSON string previously produced by :pyfunc:`graph_to_json`.

    Returns
    -------
    nx.DiGraph
        Reconstructed directed graph instance.
    """
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise ValueError("Invalid JSON string for graph deserialization") from exc

    if not isinstance(data, dict) or "nodes" not in data or "links" not in data:
        raise ValueError("JSON does not conform to NetworkX node-link schema")

    # Maintain compatibility with pre-v3.6 defaults
    return json_graph.node_link_graph(data, edges="links")
