"""Matplotlib-based visualisation for the **v2** Topological Graph Model.

The drawing is intentionally minimal but already supports:

* Square node glyphs with labels.
* Interface markers (left/right/up/down) placed around the square.
* Arrows following the *detailed* path extracted via
  :py:meth:`topological_graph_model.core_v2.tgm.TGM.extract_paths_detailed`.

This module is **independent** of the legacy visualiser found under
``tgm_visualization`` so that both versions can coexist.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from topological_graph_model.core.iface import Iface
from topological_graph_model.core.tgm import TGM

# --------------------------------------------------------------------------- #
# Helper geometry
# --------------------------------------------------------------------------- #


def iface_offset(square_size: float = 1.0) -> Dict[Iface, tuple[float, float]]:
    """Return offset vector (dx, dy) from node centre for each ``Iface``."""
    half = square_size / 2
    return {
        Iface.LEFT: (-half, 0.0),
        Iface.RIGHT: (half, 0.0),
        Iface.UP: (0.0, half),
        Iface.DOWN: (0.0, -half),
    }


# --------------------------------------------------------------------------- #
# Main drawing routine
# --------------------------------------------------------------------------- #


def visualize_tgm(
    tgm: TGM,
    *,
    square_size: float = 1.0,
    spacing: float = 2.0,
    figsize: tuple[int, int] = (8, 6),
    path_colors: List[str] | None = None,
    show: bool = True,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Visualise a v2 ``TGM`` using matplotlib.

    Parameters
    ----------
    tgm
        Graph to draw.
    square_size
        Length of node square side.
    spacing
        Grid spacing when auto-placing nodes.
    figsize
        Figure size when *ax* is ``None``.
    path_colors
        Optional list of colour names used cyclically for distinct paths.
    show
        Whether to immediately call ``plt.show()``.
    ax
        Existing matplotlib Axes to draw into. If ``None`` a fresh figure is
        created.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the drawing; useful for saving to file instead of
        immediate display.
    """

    if path_colors is None:
        path_colors = [
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red",
            "tab:purple",
            "tab:brown",
            "tab:pink",
            "tab:gray",
            "tab:olive",
            "tab:cyan",
        ]

    # -------------------------------------------------------------------- #
    # Layout – simple square grid based on insertion order
    # -------------------------------------------------------------------- #
    node_ids = list(tgm.nodes.keys())
    if not node_ids:
        raise ValueError("TGM contains no nodes to visualise")

    import math

    n = len(node_ids)
    grid_size = int(math.ceil(n**0.5))
    positions: Dict[str, tuple[float, float]] = {}
    for idx, nid in enumerate(node_ids):
        row, col = divmod(idx, grid_size)
        positions[nid] = (col * spacing, -row * spacing)

    # -------------------------------------------------------------------- #
    # Prepare figure/axes
    # -------------------------------------------------------------------- #
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    offsets = iface_offset(square_size)

    # Node drawing -------------------------------------------------------- #
    for nid, (cx, cy) in positions.items():
        half = square_size / 2
        rect = Rectangle(
            (cx - half, cy - half),
            square_size,
            square_size,
            fill=False,
            edgecolor="black",
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(cx, cy, nid, ha="center", va="center", fontsize=10)

        # Interface dots (regardless of connection status for clarity)
        for iface, (dx, dy) in offsets.items():
            ax.plot(cx + dx, cy + dy, marker="o", color="black", markersize=3)

    # Path colouring ------------------------------------------------------ #
    detailed_paths = tgm.extract_geodesics()
    path_colour_map = {idx: path_colors[idx % len(path_colors)] for idx in range(len(detailed_paths))}

    # Build per-path interface map: node -> set[iface]
    path_node_ifaces: list[dict[str, set[Iface]]] = []
    for seq in detailed_paths:
        m: dict[str, set[Iface]] = {}
        for link in seq:
            m.setdefault(link.source_node_id, set()).add(link.source_iface)
            m.setdefault(link.target_node_id, set()).add(link.target_iface)
        path_node_ifaces.append(m)

    # Inter-node dashed lines (undirected appearance)
    for path_idx, link_seq in enumerate(detailed_paths):
        color = path_colour_map[path_idx]
        for link in link_seq:
            src_pos = positions[link.source_node_id]
            tgt_pos = positions[link.target_node_id]
            dx_src, dy_src = offsets[link.source_iface]
            dx_tgt, dy_tgt = offsets[link.target_iface]
            start = (src_pos[0] + dx_src, src_pos[1] + dy_src)
            end = (tgt_pos[0] + dx_tgt, tgt_pos[1] + dy_tgt)
            patch = FancyArrowPatch(
                start,
                end,
                arrowstyle="-",
                color=color,
                linewidth=1.3,
                linestyle="--",
                connectionstyle="arc3,rad=0.3",
            )
            ax.add_patch(patch)

    # Intra-node solid lines fully across squares
    for path_idx, node_ifaces in enumerate(path_node_ifaces):
        color = path_colour_map[path_idx]
        for nid, ifaces in node_ifaces.items():
            cx, cy = positions[nid]
            half = square_size / 2
            # Horizontal straight – draw even if only one of the interfaces is
            # occupied (chain endpoints). The full-width line visually
            # emphasises the geodesic direction through the node.
            if Iface.LEFT in ifaces or Iface.RIGHT in ifaces:
                ax.add_line(Line2D([cx - half, cx + half], [cy, cy], color=color, linewidth=2.0))

            # Vertical straight
            if Iface.UP in ifaces or Iface.DOWN in ifaces:
                ax.add_line(Line2D([cx, cx], [cy + half, cy - half], color=color, linewidth=2.0))

    # -------------------------------------------------------------------- #
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()

    if show:
        plt.show()

    return ax
