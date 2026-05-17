# model/visualization.py
from functools import partial
from typing import Any, Literal, Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.colors import Normalize as MplNormalize
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from plotly.colors import sample_colorscale

# noqa: D401
from ..data_type.data_type_management import Coord
from ..lattice_builder_core.core import Lattice
from ..schemas.arrow_style import ArrowStyle
from ..schemas.edge import Edge
from .interactive_plotting_package import InteractiveEigensystem
from .utils import map_curve_on_grid, map_state_on_lattice_matrix, nan_none_filter


class BasePlotMixin:
    """Base plotting functionality mixin class providing common plotting configuration and methods"""

    def _setup_plot_params(self):
        """Set basic plot parameters with default values"""
        self.fontsize = getattr(self, "fontsize", 20)
        self.node_size = getattr(self, "node_size", 300)
        self.alpha = getattr(self, "alpha", 0.6)

    def _create_figure_if_needed(self, ax):
        """Create new figure if no axes provided"""
        if ax is None:
            return plt.subplots()
        return ax.get_figure(), ax

    def _apply_style_context(self, func, *args, **kwargs):
        """Apply matplotlib rc context without external style files"""
        import matplotlib as mpl

        with mpl.rc_context():
            return func(*args, **kwargs)


class InteractivePlotMixin:
    """Interactive plotting functionality mixin class"""

    # --- Attributes provided by parent classes (GraphGenerator / LatticeVisualizer) ---
    pos: dict[Coord, Coord]
    model: Any
    hover_annotation: Any

    def _create_hover_annotations(self, ax: Axes) -> None:
        """Create hover annotation functionality for nodes"""
        # Create annotation object
        self.hover_annotation = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(20, 20),
            textcoords="offset points",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9),
            arrowprops=dict(arrowstyle="->"),
        )
        self.hover_annotation.set_visible(False)

        # Connect mouse event
        ax.figure.canvas.mpl_connect("motion_notify_event", self._on_hover)

    def _on_hover(self, event):
        """Mouse hover event handler"""
        if event.inaxes != self.hover_annotation.axes:
            return

        # Check if mouse is over a node
        for coord, pos in self.pos.items():
            distance = np.sqrt((event.xdata - pos[0]) ** 2 + (event.ydata - pos[1]) ** 2)
            if distance < 0.3:  # Adjust this value to change detection range
                # Get node information and display
                node_info = self._get_node_info(coord)
                self._show_hover_info(event, pos, node_info)
                return

        # Hide annotation
        self.hover_annotation.set_visible(False)
        event.canvas.draw_idle()

    def _get_node_info(self, coord: Coord) -> str:
        """Return human-readable information of the node at *coord*.

        The method leverages the :py:meth:`pydantic.BaseModel.model_dump` output
        (which in turn calls the custom ``_serialize`` method defined on
        :class:`lattice_builder.schemas.node.Node`) to avoid manual string
        concatenation and ensure consistency whenever the model fields change
        in the future.
        """
        # Prefer graph-resident data (post-refactor) and fall back to model.map_manager
        node_dict: dict[str, object] | None = None

        if hasattr(self, "graph") and coord in getattr(self, "graph"):
            node_dict = dict(self.graph.nodes[coord])

        if node_dict is None and hasattr(self.model, "map_manager"):
            node_obj = self.model.map_manager.get_node_by_id(coord)  # type: ignore[attr-defined]
            if node_obj is not None:
                node_dict = node_obj.model_dump()

        if node_dict is None:
            return f"Coordinate: {coord}\n(Node information not available)"

        # Inject dynamic fields if missing
        node_dict.setdefault(
            "edge_indices",
            sorted(getattr(node_obj, "edge_indices", [])) if "node_obj" in locals() else [],
        )
        label_val = node_dict.get("label") or getattr(node_obj, "label", None) if "node_obj" in locals() else None
        if label_val is not None:
            node_dict["label"] = label_val

        # Build info lines (keep original ordering where possible)
        preferred_order = [
            "id",
            "index",
            "edge_indices",
            "value",
            "color_idx",
            "label",
            "if_delete",
        ]

        info_lines: list[str] = []
        for key in preferred_order:
            if key in node_dict:
                pretty_key = key.replace("_", " ").title()
                info_lines.append(f"{pretty_key}: {node_dict[key]}")

        # Boundary details (if any)
        if hasattr(self.model, "boundary_dict"):
            boundary_info = self._get_boundary_info_for_node(coord)
            if boundary_info:
                info_lines.append("Boundary information:")
                info_lines.extend(boundary_info)

        return "\n".join(info_lines)

    def _get_boundary_info_for_node(self, coord: Coord) -> list:
        """Get boundary information for a node"""
        boundary_info = []
        if hasattr(self.model, "boundary_dict"):
            for node_id, boundaries in self.model.boundary_dict.items():
                for boundary_name, coords in boundaries.items():
                    if coord in [tuple(c) for c in coords]:
                        boundary_info.append(f"  - {node_id}.{boundary_name}")
        return boundary_info

    def _show_hover_info(self, event, pos, info_text):
        """Display hover annotation ensuring the entire box stays within axes.

        The text inside the annotation is always left-aligned. Offset and
        anchoring are adapted dynamically so that the rendered annotation
        bounding box does not overflow the axes area (similar to macOS
        context-menu behaviour).
        """
        ax = event.inaxes
        if ax is None:
            return

        # ---- Initial placement -------------------------------------------------
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        x_mid = (x_min + x_max) / 2.0
        y_mid = (y_min + y_max) / 2.0

        dx = 20 if pos[0] < x_mid else -20  # horizontal offset in points
        dy = 20 if pos[1] < y_mid else -20  # vertical offset in points

        # Configure annotation basic properties
        ann = self.hover_annotation
        ann.xy = pos
        ann.set_text(info_text)
        ann.set_ha("left")  # always left-align text
        ann.set_va("bottom" if pos[1] < y_mid else "top")
        ann.set_position((dx, dy))
        ann.set_visible(True)

        # ---- Adjust to fit inside axes ----------------------------------------
        # Renderer needed to obtain accurate pixel extents
        renderer = event.canvas.get_renderer()
        if renderer is None:
            event.canvas.draw()  # ensure renderer exists
            renderer = event.canvas.get_renderer()

        # Convert margin from pixels to points
        margin_px = 4
        px_to_pt = 72.0 / event.canvas.figure.dpi

        # Obtain bounding boxes in display (pixel) coordinates
        bbox = ann.get_window_extent(renderer=renderer)
        ax_bbox = ax.get_window_extent(renderer=renderer)

        shift_x_px = 0.0
        shift_y_px = 0.0

        # Horizontal overflow checks
        if bbox.x0 < ax_bbox.x0 + margin_px:
            shift_x_px = (ax_bbox.x0 + margin_px) - bbox.x0
        elif bbox.x1 > ax_bbox.x1 - margin_px:
            shift_x_px = (ax_bbox.x1 - margin_px) - bbox.x1

        # Vertical overflow checks
        if bbox.y0 < ax_bbox.y0 + margin_px:
            shift_y_px = (ax_bbox.y0 + margin_px) - bbox.y0
        elif bbox.y1 > ax_bbox.y1 - margin_px:
            shift_y_px = (ax_bbox.y1 - margin_px) - bbox.y1

        # Apply additional shifts if needed
        if shift_x_px or shift_y_px:
            dx_pt, dy_pt = ann.get_position()  # current offset in points
            dx_pt += shift_x_px * px_to_pt
            dy_pt += shift_y_px * px_to_pt
            ann.set_position((dx_pt, dy_pt))

        event.canvas.draw_idle()


class StatePlotMixin:
    """State plotting functionality mixin class"""

    # --- Attributes supplied by parent class ---
    color_scheme: str
    fontsize: int
    _create_figure_if_needed: Any
    _get_state_lattice_matrix: Any

    def plot_state_plt(self, state: np.ndarray, ax: Optional[Axes] = None) -> None:
        """Plot the state using matplotlib via imshow"""
        fig, ax = self._create_figure_if_needed(ax)
        assert ax is not None, "Axis object should not be None after figure creation"

        x, y, grid_matrix = self._get_state_lattice_matrix(state)
        extent = (x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5)

        im = ax.imshow(grid_matrix, cmap=self.color_scheme, extent=extent, origin="lower")  # type: ignore[arg-type]

        # Configure colorbar
        cbar = fig.colorbar(im, ax=ax, cmap=self.color_scheme, fraction=0.046, pad=0.04)  # type: ignore[arg-type]
        cbar.ax.tick_params(labelrotation=45, labelsize=self.fontsize)
        cbar.set_label(r"$|\psi|^2$", fontsize=self.fontsize, loc="center")

        # Set axis labels
        ax.set_xlabel("x sites", fontsize=self.fontsize)
        ax.set_ylabel("y sites", fontsize=self.fontsize)
        ax.tick_params(axis="both", which="major", labelsize=self.fontsize)

        if ax is None:
            plt.show()

    def plot_state(
        self,
        state: np.ndarray,
        plotType: Literal["2D", "3D"] = "2D",
        plot_name=r"$|\psi|^2$",
    ):
        """Create interactive 2D/3D state plots using Plotly"""
        x, y, grid_matrix = self._get_state_lattice_matrix(state)

        if plotType == "3D":
            fig = go.Figure(data=[go.Surface(z=grid_matrix, x=x, y=y)])
            fig.update_layout(
                autosize=False,
                width=700,
                height=700,
                scene=dict(
                    xaxis_title=dict(text="x site", font=dict(size=self.fontsize)),
                    yaxis_title=dict(text="y site", font=dict(size=self.fontsize)),
                    zaxis_title=dict(text=plot_name, font=dict(size=self.fontsize)),
                ),
                font=dict(size=self.fontsize),
            )
        elif plotType == "2D":
            fig = px.imshow(
                grid_matrix,
                x=x,
                y=y,
                labels=dict(x="x sites", y="y sites"),
                color_continuous_scale=self.color_scheme,
                origin="lower",
            )
            fig.update_layout(width=600, height=600, font=dict(size=self.fontsize))
        else:
            raise ValueError("Invalid plotType. Choose '2D' or '3D'.")

        return fig


# NOTE: GraphGenerator dependency removed – now built on GraphBuilder graph
class LatticeVisualizer(BasePlotMixin, InteractivePlotMixin, StatePlotMixin):
    """
    Enhanced lattice visualizer with interactive features and reduced code redundancy.

    Features:
    - Interactive node hover information showing NodeType attributes
    - Unified plotting interface for both matplotlib and plotly
    - Modular design with mixins for different visualization capabilities
    """

    def __init__(self, lattice: Lattice, style: Optional[str] = None):
        """Initialize LatticeVisualizer.

        Parameters
        ----------
        lattice : Lattice
            The lattice model instance to visualize.
        style : str, optional
            Ignored. Kept for backward compatibility.
        """
        if not isinstance(lattice, Lattice):
            raise TypeError("Expected 'lattice' to be an instance of Lattice")

        self.model = lattice

        # Keep quick alias
        self.graph = self.model.graph

        # --------------------------------------------------------------
        # Parameter validation
        # --------------------------------------------------------------
        if self.graph.number_of_nodes() == 0:
            raise ValueError("Provided lattice contains no nodes – cannot initialise visualizer")

        # Attributes populated on demand inside _prepare_view()
        self.nodes: list = []
        self.pos: dict = {}
        self.label: dict = {}
        self.node_color: list = []
        self.edges: list = []
        self.edge_weight: dict = {}
        self.edge_index: dict = {}
        self.value: dict = {}
        self._valid_nodes_set: set = set()
        self._has_boundary_groups: bool = False

        # ------------------------------------------------------------------
        # Default visualization parameters
        # ------------------------------------------------------------------
        self.style = None  # Style functionality has been removed
        self.fontsize = 20
        self.node_size = 300
        self.linewidth = 2
        self.color_scheme = "hot"
        self.alpha = 0.6
        self.mutation_scale = self.node_size * 0.01

        # Arrow style settings
        self.arrow_style_setting: ArrowStyle = ArrowStyle(
            right_arrow=("-|>", "green"),
            left_arrow=("<|-", "green"),
            double_arrow=("-", "black"),
        )

        # Interactive annotation object (lazy initialization)
        self.hover_annotation = None

        # Initialise caches with default 'glue' mode to maintain backward compatibility
        self._prepare_view("glue")

    def visualize_lattice(
        self,
        ax: Optional[Axes] = None,
        mode: Literal["glue", "real"] = "glue",
        interactive: bool = True,
    ) -> Optional[Figure]:
        """
        Visualize lattice structure

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes to plot on. If None, creates a new figure.
        mode : str, default "glue"
            The mode of visualization.

            * "glue" – boundary‐glue view.
            * "real" – real‐distribution view.
        interactive : bool, default True
            Whether to enable interactive hover functionality
        """

        # Prepare view dependant objects
        self._prepare_view(mode)

        if self.graph.number_of_nodes() == 0 or not self.pos:
            raise ValueError("Graph has no drawable nodes – check lattice definition")

        def _plot_implementation():
            # Correctly handle the scope of ax parameter
            nonlocal ax
            fig, ax = self._create_figure_if_needed(ax)

            G = self.graph
            if self._has_boundary_groups:
                # Legacy view – highlight nearest neighbour edges only
                edges_new, _ = self._edge_filter_nn()
                nn_edge_set = {(e.source, e.target) for e in edges_new}

                arrow_style_all = self.__arrow_style(use_diff=False)
                arrow_style = {k: v for k, v in arrow_style_all.items() if k in nn_edge_set}
            else:
                # Pruned view – draw all valid edges including cross-boundary
                arrow_style = self.__arrow_style(use_diff=False)

            # Set up plot parameters
            self._setup_plot_params()

            # Draw nodes and labels
            nx.draw_networkx_nodes(
                G,
                self.pos,
                nodelist=list(self.pos.keys()),
                node_size=self.node_size,
                node_color=self.node_color,  # type: ignore[arg-type]
                alpha=self.alpha,
                ax=ax,
            )
            nx.draw_networkx_labels(
                G,
                self.pos,
                labels={k: v for k, v in self.label.items() if k in self.pos},
                font_size=self.fontsize,
                ax=ax,
            )

            # Draw edges
            self.__draw_edges_with_arrow_style(arrow_style, ax)

            # Optional features
            if mode == "glue":
                if hasattr(self.model, "boundary_dict"):
                    self._highlight_boundary_nodes(ax)

            # Enable interactive features
            if interactive:
                self._create_hover_annotations(ax)

            ax.set_axis_off()

            # Always return the created Figure for downstream uses
            return fig

        return self._apply_style_context(_plot_implementation)

    def _add_node_info_boxes(self, ax: Axes) -> None:
        """Add node information boxes (for TGMLattice etc.)"""
        if not hasattr(self.model, "coords_dict"):
            return

        colors = ["red", "blue", "green", "orange", "purple", "brown", "pink", "gray"]

        for i, (node_id, coords) in enumerate(self.model.coords_dict.items()):
            if len(coords) > 0:
                x_coords = coords[:, 0]
                y_coords = coords[:, 1]
                x_min, x_max = x_coords.min() - 0.5, x_coords.max() + 0.5
                y_min, y_max = y_coords.min() - 0.5, y_coords.max() + 0.5

                color = colors[i % len(colors)]
                rect = patches.Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    fill=False,
                    edgecolor=color,
                    linewidth=2,
                    linestyle="--",
                    alpha=0.7,
                )
                ax.add_patch(rect)

                # Add label
                if hasattr(self.model, "node_shape_dict") and node_id in self.model.node_shape_dict:
                    shape = self.model.node_shape_dict[node_id]
                    label = f"{node_id}\n{shape[0]}×{shape[1]}"
                else:
                    label = f"{node_id}\n{len(coords)} nodes"

                ax.text(
                    x_min + 0.1,
                    y_max - 0.3,
                    label,
                    fontsize=10,
                    color=color,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8),
                )

    def _highlight_boundary_nodes(self, ax: Axes) -> None:
        """Highlight boundary nodes (for TGMLattice)"""
        if not hasattr(self.model, "boundary_dict"):
            return

        # Collect all boundary nodes
        boundary_nodes: set[Coord] = set()
        multi_boundary_nodes: dict[Coord, list[str]] = {}

        for node_id, boundaries in self.model.boundary_dict.items():
            for boundary_name, coords in boundaries.items():
                for coord in coords:
                    coord_tuple = tuple(coord)
                    if coord_tuple in boundary_nodes:
                        if coord_tuple not in multi_boundary_nodes:
                            multi_boundary_nodes[coord_tuple] = []
                        multi_boundary_nodes[coord_tuple].append(f"{node_id}.{boundary_name}")
                    boundary_nodes.add(coord_tuple)

        # Highlight multi-boundary nodes
        for coord, boundaries in multi_boundary_nodes.items():
            if coord in self.pos:
                x, y = self.pos[coord]
                circle = patches.Circle((x, y), 0.15, color="red", alpha=0.7, linewidth=3, fill=False)
                ax.add_patch(circle)

    def interactive_plot(
        self,
        spectrum: np.ndarray,
        states: np.ndarray,
        plotType: Literal["2D", "3D"] = "2D",
        state_name=r"$|\psi|^2$",
    ):
        """Create interactive eigenstate visualization"""
        plot_method = partial(self.plot_state, plotType=plotType, plot_name=state_name)
        interactive_plot = InteractiveEigensystem(spectrum, states, plot_method, self.fontsize)
        interactive_plot.run()

    def plot_profile(self, state, func_list, line_width=5, k=0.5, colorscale="blugrn"):
        """Create 3D plots with heatmap and automatically assign colors"""
        x, y, z = self._get_state_lattice_matrix(state)
        x, y = np.meshgrid(x, y)
        x, y, z = nan_none_filter(x, y, z)

        fig = go.Figure()
        z_min = np.nanmin(z)

        # Color mapping
        num_funcs = len(func_list)
        color_indices = np.linspace(0, 1, num_funcs + 10)
        colors = sample_colorscale(colorscale, color_indices)

        # Draw function curves
        for i, func in enumerate(func_list):
            slice_mask = map_curve_on_grid(x, y, func, k)
            x_slice, y_slice, z_slice = x[slice_mask], y[slice_mask], z[slice_mask]

            # Add 3D curve
            fig.add_trace(
                go.Scatter3d(
                    x=x_slice,
                    y=y_slice,
                    z=z_slice,
                    mode="lines",
                    line=dict(color=colors[-1], width=line_width),
                )
            )

            # Add bottom projection
            fig.add_trace(
                go.Scatter3d(
                    x=x_slice,
                    y=y_slice,
                    z=[z_min + 0.05 * np.abs(z_min)] * len(x_slice),
                    mode="lines",
                    line=dict(color=colors[-1], dash="dash", width=line_width),
                )
            )

        # Add heatmap bottom surface
        x_flat, y_flat = x.flatten(), y.flatten()
        z_flat = np.full_like(x_flat, z_min)
        z_color = z.flatten()

        fig.add_trace(
            go.Scatter3d(
                x=x_flat,
                y=y_flat,
                z=z_flat,
                mode="markers",
                marker=dict(size=3, color=z_color, colorscale=self.color_scheme, opacity=1),
            )
        )

        fig.update_layout(
            scene=dict(xaxis_title="X Sites", yaxis_title="Y Sites", zaxis_title="log|P|"),
            height=800,
            width=1000,
            font=dict(size=self.fontsize),
            showlegend=False,
        )

        return fig

    def _get_state_lattice_matrix(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get lattice matrix representation of the state"""
        coords = np.asarray(self.model.get_all_coords())
        x_min, x_max = int(coords[:, 0].min()), int(coords[:, 0].max())
        y_min, y_max = int(coords[:, 1].min()), int(coords[:, 1].max())

        grid_matrix = map_state_on_lattice_matrix(self.model, state)
        x = np.arange(x_min, x_max + 1)
        y = np.arange(y_min, y_max + 1)
        return x, y, grid_matrix

    def _edge_filter_nn(
        self,
    ) -> tuple[list[Edge], dict[tuple[Coord, Coord], float | None]]:
        """Filter nearest neighbor edges"""
        edges_new: list[Edge] = []
        edge_weight_new: dict[tuple[Coord, Coord], float | None] = {}
        distance_cache: dict[tuple[Coord, Coord], float] = {}

        for edge in self.edges:
            source, target = edge.source, edge.target
            if (source, target) not in distance_cache:
                distance_cache[(source, target)] = np.hypot(source[0] - target[0], source[1] - target[1])

            if distance_cache[(source, target)] <= 1:
                edges_new.append(edge)
                edge_weight_new[(source, target)] = self.edge_weight[(source, target)]

        return edges_new, edge_weight_new

    def __arrow_style(self, use_diff: bool = False):
        """Determine arrow style"""
        arrow_style: dict[tuple[Coord, Coord], tuple[str, str, float]] = {}
        weight_diff = self.calculate_edge_weight_differences()

        diff_values = np.array(
            [self.edge_weight[(u, v)] if diff == 0 else diff for (u, v), diff in weight_diff.items()]
        )

        if diff_values.size == 0:
            return arrow_style

        norm = MplNormalize(
            vmin=float(np.min(np.abs(diff_values))),
            vmax=float(np.max(np.abs(diff_values))),
        )

        for (u, v), diff in weight_diff.items():
            if (u, v) not in arrow_style and (v, u) not in arrow_style:
                base_val = float(diff if diff != 0 else self.edge_weight.get((u, v), 0.0) or 0.0)
                linewidth = self.linewidth + 4.0 * norm(np.abs(base_val)) if use_diff else self.linewidth

                if diff > 0:
                    arrow_color = str(self.arrow_style_setting.right_arrow[1])
                    style = (
                        self.arrow_style_setting.right_arrow[0],
                        arrow_color,
                        linewidth,
                    )
                elif diff < 0:
                    arrow_color = str(self.arrow_style_setting.left_arrow[1])
                    style = (
                        self.arrow_style_setting.left_arrow[0],
                        arrow_color,
                        linewidth,
                    )
                else:
                    arrow_color = str(self.arrow_style_setting.double_arrow[1])
                    style = (
                        self.arrow_style_setting.double_arrow[0],
                        arrow_color,
                        linewidth,
                    )

                arrow_style[(u, v)] = style

        return arrow_style

    def __draw_edges_with_arrow_style(self, arrow_styles, ax):
        """Draw edges with arrow styles"""
        mutation_scale = plt.rcParams.get("arrow.mutation_scale", self.mutation_scale)

        for (u, v), style in arrow_styles.items():
            start, end = self.pos[u], self.pos[v]
            direction = np.array(end) - np.array(start)
            distance = np.linalg.norm(direction)

            if distance != 0:
                direction = direction / distance
                radius = 0.15
                start = start + direction * radius
                end = end - direction * radius

                # prepare tuples for ArrowPatch
                posA: tuple[float, float] = (float(start[0]), float(start[1]))
                posB: tuple[float, float] = (float(end[0]), float(end[1]))

                arrow = FancyArrowPatch(  # type: ignore[arg-type]
                    posA,
                    posB,
                    arrowstyle=style[0],
                    mutation_scale=mutation_scale,
                    color=style[1],
                    linewidth=style[2],
                )
                ax.add_patch(arrow)

    def calculate_edge_weight_differences(self):  # noqa: D401
        """Compute weight differences for each directed pair (u,v)/(v,u)."""
        weight_diff = {}

        for u, v, data in self.graph.edges(data=True):
            if u not in self._valid_nodes_set or v not in self._valid_nodes_set:
                continue
            rev = self.graph.get_edge_data(v, u, default=None)
            if rev is not None:
                weight_uv = data.get("weight", 0)
                weight_vu = rev.get("weight", 0)
                weight_diff[(u, v)] = round(weight_uv - weight_vu, 3)

        return weight_diff

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _prepare_view(self, mode: Literal["glue", "real"] = "glue") -> None:
        """Populate node/edge caches for the chosen *mode*."""

        from lattice_builder.schemas.edge import Edge

        if mode not in {"glue", "real"}:
            raise ValueError("mode must be 'glue' or 'real'")

        if mode == "glue":
            # include *all* nodes to illustrate boundary glue
            self.nodes = list(self.model.map_manager.node_dict.values())
        else:
            # real distribution – only keep nodes not deleted
            self.nodes = [n for n in self.model.map_manager.node_dict.values() if not n.if_delete]

        # Position mapping (2-D integer coords → themselves)
        self.pos = {n.id: n.id for n in self.nodes}

        # Edge / value helpers common
        self.edge_index = {n.id: n.edge_index for n in self.nodes}
        self.value = {n.id: n.value for n in self.nodes}

        # Boundary grouping detection
        has_edge_idx = any(bool(n.edge_indices) for n in self.nodes)
        self._has_boundary_groups = (mode == "glue") and has_edge_idx

        # Colour & labels
        if self._has_boundary_groups:
            all_indices = sorted({i for n in self.nodes for i in n.edge_indices})
            import matplotlib.pyplot as plt

            if not all_indices:
                cmap_colors = []
            else:
                cmap = plt.cm.get_cmap("tab10", max(len(all_indices), 3))
                cmap_colors = [cmap(i % cmap.N) for i in range(len(all_indices))]

            idx_to_color = {idx: cmap_colors[i] for i, idx in enumerate(all_indices)}

            def _color_for(n):
                if not n.edge_indices:
                    return (0.8, 0.8, 0.8, 1.0)
                if len(n.edge_indices) == 1:
                    return idx_to_color.get(next(iter(n.edge_indices)), (0.8, 0.8, 0.8, 1.0))
                import numpy as np

                cols = [idx_to_color[i] for i in n.edge_indices if i in idx_to_color]
                return tuple(np.mean(cols, axis=0)) if cols else (0.8, 0.8, 0.8, 1.0)

            self.node_color = [_color_for(n) for n in self.nodes]
            self.label = {n.id: n.label for n in self.nodes if n.label is not None}
        else:
            self.node_color = [(0.8, 0.8, 0.8, 1.0) for _ in self.nodes]
            self.label = {}

        # Build edges set respecting mode
        self.edges = []
        self.edge_weight = {}
        self._valid_nodes_set = {n.id for n in self.nodes}

        for u, v, data in self.graph.edges(data=True):
            if u not in self._valid_nodes_set or v not in self._valid_nodes_set:
                continue
            w = float(data.get("weight", 0.0))
            self.edges.append(Edge(source=u, target=v, weight=w))
            self.edge_weight[(u, v)] = round(w, 3)

        self.graph = self.model.graph

    def refresh(self):  # noqa: D401
        """Recompute internal graph/node caches from current lattice state."""

        # Rebuild graph via GraphBuilder
        self.model.graph = self.graph

        # Re-run __init__ logic partially to update nodes/edges caches
        self.__init__(self.model)  # type: ignore[misc]
