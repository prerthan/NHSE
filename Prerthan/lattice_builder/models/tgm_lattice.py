import math
from typing import Literal, Union

import numpy as np

from topological_graph_model import TGM

from ..data_type.data_type_management import Coord
from ..lattice_builder_core import Lattice


class TGMLattice(Lattice):
    """
    Lattice model based on a Topological Graph Model (TGM).

    This class creates a subgrid for each TGM node and connects them according
    to TGM paths. It supports two ways to specify subgrid shapes and performs
    dynamic layout, boundary merging, Hamiltonian construction, and eigensystem
    analysis.

    Parameters
    ----------
    tgm : TGM
        Instance of the topological graph model.
    node_shape : tuple[int, int] or dict[str, tuple[int, int]]
        Subgrid shape for nodes. If a tuple is provided, all nodes use the same
        shape. If a dict is provided, each node_id maps to its specific shape.
    path_alpha_mode : {'uniform', 'random'}, default 'uniform'
        Mode for generating path alpha values.
    alpha_cap : float, default 1.0
        Maximum value for path alpha.
    if_connect_boundary : bool, default True
        Whether to connect subgrid boundaries to form the full lattice.

    Attributes
    ----------
    node_shape_dict : dict[str, tuple[int, int]]
        Mapping from node_id to its subgrid shape.
    coords_dict : dict[str, np.ndarray]
        Coordinates of subgrid points for each node.
    boundary_dict : dict[str, dict[str, list[Coord]]]
        Subgrid boundary coordinates (left, right, up, down) for each node.
    hamiltonian : np.ndarray
        Full lattice Hamiltonian matrix.
    """

    def __init__(
        self,
        tgm: TGM,
        node_shape: Union[tuple[int, int], dict[str, tuple[int, int]]],
        path_alpha_mode: Literal["uniform", "random"] = "uniform",
        alpha_cap: float = 1.0,
        if_connect_boundary: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        tgm : TGM
            The topological graph model.
        node_shape : Union[tuple[int, int], dict[str, tuple[int, int]]]
            The shape of each node. If tuple, all nodes will have the same shape.
            If dict, each node_id maps to its specific shape.
        path_alpha_mode : Literal['uniform', 'random']
            The mode of the path alpha.
        alpha_cap : float
            The cap of the path alpha.
        if_connect_boundary : bool
            If connect the boundary.
        """
        self.tgm = tgm
        self.node_shape = node_shape
        self.nodes = self.tgm.nodes
        self.num_nodes = len(self.nodes)

        # New TGM v2 API ---------------------------------------------------- #
        # v2 no longer exposes ``paths``; instead we derive *straight* geodesics
        # (horizontal / vertical lines) using :py:meth:`TGM.extract_geodesics`.
        self.geodesics = self.tgm.extract_geodesics()  # list[list[Link]]
        self.num_paths = len(self.geodesics)

        self.node_shape_dict = self._process_node_shape(node_shape)
        self._validate_boundary_compatibility()
        self.alpha_path_dict = self._set_alpha_for_path(path_alpha_mode, alpha_cap=alpha_cap)
        self.layout = self._dynamic_layout()

        # 存储每个节点的子格点坐标和边界
        self.coords_dict: dict[str, np.ndarray] = {}
        self.boundary_dict: dict[str, dict[str, list[Coord]]] = {}
        self.node_state_matrix_dict: dict[str, np.ndarray] = {}

        self.parse_nodes_state()

        # 调用基类构造函数，自动初始化并执行 create_lattice() 与 prune_hamiltonian()
        super().__init__()

    def _process_node_shape(
        self, node_shape: Union[tuple[int, int], dict[str, tuple[int, int]]]
    ) -> dict[str, tuple[int, int]]:
        """
        Process node_shape parameter and return a dict mapping each node_id to its shape.

        Parameters
        ----------
        node_shape : Union[tuple[int, int], dict[str, tuple[int, int]]]
            Node shape specification.

        Returns
        -------
        dict[str, tuple[int, int]]
            Mapping from node_id to (nx, ny) shape.
        """
        if isinstance(node_shape, tuple):
            # 如果是元组，所有节点使用相同形状
            return {node_id: node_shape for node_id in self.nodes.keys()}
        elif isinstance(node_shape, dict):
            # 如果是字典，检查是否所有节点都有指定形状
            missing_nodes = set(self.nodes.keys()) - set(node_shape.keys())
            if missing_nodes:
                raise ValueError(f"Missing node shapes for nodes: {missing_nodes}")
            extra_nodes = set(node_shape.keys()) - set(self.nodes.keys())
            if extra_nodes:
                raise ValueError(f"Specified shapes for non-existent nodes: {extra_nodes}")
            return node_shape.copy()
        else:
            raise TypeError(f"node_shape must be tuple or dict, got {type(node_shape)}")

    def _validate_boundary_compatibility(self) -> None:
        """
        Validate that connected boundaries will have compatible sizes.
        """
        boundary_conn = self._parse_boundary_connection()

        for (node1, dir1), (node2, dir2) in boundary_conn.items():
            shape1 = self.node_shape_dict[node1]
            shape2 = self.node_shape_dict[node2]

            # 计算边界长度
            def get_boundary_length(shape: tuple[int, int], direction: str) -> int:
                nx, ny = shape
                if direction in ["left", "right"]:
                    return ny
                elif direction in ["up", "down"]:
                    return nx
                else:
                    raise ValueError(f"Unknown direction: {direction}")

            length1 = get_boundary_length(shape1, dir1)
            length2 = get_boundary_length(shape2, dir2)

            if length1 != length2:
                raise ValueError(
                    f"Boundary size mismatch: Node {node1}'s {dir1} boundary length is {length1}, "
                    f"but node {node2}'s {dir2} boundary length is {length2}.\n"
                    f"Please adjust node shapes to match boundary lengths."
                )

    def create_lattice(self) -> None:
        """
        Create the lattice by initializing each node's subgrid，并只实现 node_lattice 内部的 exp(alpha) 跃迁连接。
        """
        coords = []
        for node_id, position in self.layout.items():
            coords_node = self._init_node_lattice(node_id, position)
            coords.extend(coords_node)  # 修正：用 extend 平铺所有节点
            self.coords_dict[node_id] = coords_node
        self.add_nodes_from_coords(coords)
        self.hamiltonian = np.zeros((len(coords), len(coords)))

        alpha_dict = self._parse_node()  # {node_id: (horizontal_alpha, vertical_alpha)}
        # 只做 node_lattice 内部连接
        for node_id, coords_node in self.coords_dict.items():
            coords_set = set(tuple(c) for c in coords_node)
            alpha_x, alpha_y = alpha_dict[node_id]
            for coord in coords_node:
                for delta, alpha, axis in [
                    ((1, 0), alpha_x, 0),
                    ((-1, 0), alpha_x, 0),
                    ((0, 1), alpha_y, 1),
                    ((0, -1), alpha_y, 1),
                ]:
                    neighbor = (coord[0] + delta[0], coord[1] + delta[1])
                    if neighbor in coords_set:
                        self.add_hopping(coord, neighbor, np.exp(alpha * delta[axis]))
                        self.add_hopping(neighbor, coord, np.exp(-alpha * delta[axis]))

        # --- 恢复：允许边界连接重复（这是程序的精髓） ---
        boundary_conn = self._parse_boundary_connection()  # { (node1, dir1): (node2, dir2), ... }
        for (node1, dir1), (node2, dir2) in boundary_conn.items():
            boundary1 = self.boundary_dict[node1][dir1]
            boundary2 = self.boundary_dict[node2][dir2]
            if len(boundary1) != len(boundary2):
                raise ValueError(
                    f"Boundary size mismatch: Node {node1}'s {dir1} boundary length is {len(boundary1)}, "
                    f"but node {node2}'s {dir2} boundary length is {len(boundary2)}.\n"
                    f"Please adjust node shapes to match boundary lengths."
                )
            # 保证连接时一个顺时针、一个逆时针
            self.connect_boundary(boundary1, list(reversed(boundary2)))

    def _init_node_lattice(self, node_id: str, position: tuple[int, int]) -> np.ndarray:
        """
        生成 ``node_id`` 对应的子格点。

        根据 ``self.node_shape`` 和起始位置 *position* 计算子格点坐标，
        返回坐标数组并同步更新 ``coords_dict`` / ``boundary_dict``。
        """
        nx, ny = self.node_shape_dict[node_id]
        x0, y0 = position
        coords = [(x0 + i, y0 + j) for i in range(nx) for j in range(ny)]
        coords = np.array(coords)
        # 保存子格点坐标
        self.coords_dict[node_id] = coords
        # 计算边界，并保证顺时针排序
        xs, ys = coords[:, 0], coords[:, 1]
        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()
        # 顺时针排列所有边界节点，首尾不重复（包含所有角点，交由 boundary_connection 处理重复）
        left = [(xmin, y) for y in range(ymin, ymax + 1)]  # 从下到上，含角点
        up = [(x, ymax) for x in range(xmin, xmax + 1)]  # 从左到右，含角点
        right = [(xmax, y) for y in range(ymax, ymin - 1, -1)]  # 从上到下，含角点
        down = [(x, ymin) for x in range(xmax, xmin - 1, -1)]  # 从右到左，含角点
        self.boundary_dict[node_id] = {
            "left": left,
            "up": up,
            "right": right,
            "down": down,
        }

        return coords

    def _dynamic_layout(self, margin: int = 3) -> dict[str, tuple[int, int]]:
        """
        为所有实际用到的节点分配动态布局坐标。

        根据各子格子尺寸和额外间隔 ``margin`` 计算节点间距，
        按 node_id 排序后，均匀铺满接近正方形的网格。

        Parameters
        ----------
        margin : int, optional
            子格子之间的额外间隔，默认 3
        返回
        -------
        layout : dict[str, tuple[int, int]]
            每个 node_id 的物理起始坐标 (x, y)
        """

        # 1. 使用所有节点
        node_ids = sorted(list(self.nodes.keys()))
        n = self.num_nodes
        grid_size = math.ceil(n**0.5)

        # 计算最大步长以确保所有子格子都能适配
        max_nx = max(self.node_shape_dict[nid][0] for nid in node_ids)
        max_ny = max(self.node_shape_dict[nid][1] for nid in node_ids)
        step_x = max_nx + margin
        step_y = max_ny + margin

        layout = {}
        for idx, nid in enumerate(node_ids):
            row = idx // grid_size
            col = idx % grid_size
            x = col * step_x
            y = -row * step_y  # 向下展开
            layout[nid] = (x, y)
        return layout

    def _parse_node(self) -> dict[str, tuple[float, float]]:
        """Return per-node ``(alpha_x, alpha_y)`` coupling constants.

        This function calculates the non-reciprocal hopping parameters \\(α_x, α_y\\)
        for each node based on the geodesics passing through it.

        Algorithm
        -----------
        1.  The method iterates through each geodesic and each link within it.
        2.  For each link, it considers both the **source** and **target** nodes.
        3.  The axis of the hopping parameter (`alpha_x` or `alpha_y`) is
            determined locally for each end of the link, based on the interface
            used. A horizontal interface (`LEFT`/`RIGHT`) affects `alpha_x`, and
            a vertical one (`UP`/`DOWN`) affects `alpha_y`.
        4.  The *sign* of alpha is determined by the **direction of entry**
            into the node for that geodesic segment.
            -   **Target Node**: The entry interface is simply `link.target_iface`.
            -   **Source Node**: The link *exits* via `link.source_iface`, so the
                path is considered to have *entered* from the opposite side.
        5.  The sign mapping is as follows:
            -   Entry from `LEFT` or `DOWN` results in a **positive** `+α`.
            -   Entry from `RIGHT` or `UP` results in a **negative** `-α`.

        This approach correctly handles complex geodesics that may bend or
        self-intersect, as the `alpha` components are assigned based on the
        local traversal direction at each node. If multiple geodesics assign
        an alpha to the same axis of the same node, the one processed last
        will take precedence.
        """
        from topological_graph_model.core.iface import Iface  # local import

        # Pre-allocate dictionary with zeros
        alpha_dict: dict[str, list[float]] = {nid: [0.0, 0.0] for nid in self.nodes.keys()}

        # Sign convention based on ENTRY direction
        sign_map = {
            Iface.LEFT: +1.0,
            Iface.RIGHT: -1.0,
            Iface.DOWN: +1.0,
            Iface.UP: -1.0,
        }

        # Opposite map to find entry face from exit face
        opp_map = {
            Iface.LEFT: Iface.RIGHT,
            Iface.RIGHT: Iface.LEFT,
            Iface.UP: Iface.DOWN,
            Iface.DOWN: Iface.UP,
        }

        horizontal_ifaces = {Iface.LEFT, Iface.RIGHT}

        for gidx, geo in enumerate(self.geodesics):
            if not geo:
                continue
            alpha_mag = float(self.alpha_path_dict[gidx])

            for link in geo:
                # --- Process Source Node ---
                # The link EXITS the source node via `source_iface`.
                source_exit_iface = link.source_iface
                axis_idx_source = 0 if source_exit_iface in horizontal_ifaces else 1
                # The effective ENTRY to the node for this geodesic is the opposite face.
                source_entry_iface = opp_map[source_exit_iface]
                sign_source = sign_map[source_entry_iface]
                alpha_dict[link.source_node_id][axis_idx_source] = sign_source * alpha_mag

                # --- Process Target Node ---
                # The link ENTERS the target node via `target_iface`.
                target_entry_iface = link.target_iface
                axis_idx_target = 0 if target_entry_iface in horizontal_ifaces else 1
                sign_target = sign_map[target_entry_iface]
                alpha_dict[link.target_node_id][axis_idx_target] = sign_target * alpha_mag

        # Convert list → tuple for immutability in downstream code
        return {nid: (ax, ay) for nid, (ax, ay) in alpha_dict.items()}

    def _set_alpha_for_path(
        self, strategy: Literal["uniform", "random"] = "uniform", alpha_cap: float = 1.0
    ) -> dict[int, float]:
        """Assign a non-reciprocal hopping strength *α* to each geodesic.

        Returns
        -------
        dict[int, float]
            Mapping from geodesic index (0 … ``self.num_paths`` − 1) to α.
        """
        if strategy == "uniform":
            alpha_list = np.ones(self.num_paths) * alpha_cap
        elif strategy == "random":
            alpha_list = np.random.uniform(0.1, alpha_cap, self.num_paths)

        return {idx: alpha for idx, alpha in enumerate(alpha_list)}

    def _parse_boundary_connection(self) -> dict[tuple[str, str], tuple[str, str]]:
        """Derive *boundary connections* (edge pairing) from TGM links.

        Returns
        -------
        dict[tuple[str, str], tuple[str, str]]
            Mapping ``(node_id, iface) -> (remote_node_id, remote_iface)``
            for every physical link in the graph.  *iface* uses plain string
            values ("left", "right", …) to stay compatible with legacy code.
        """

        boundary_connection_dict: dict[tuple[str, str], tuple[str, str]] = {}
        for geo in self.geodesics:
            for link in geo:
                boundary_connection_dict[(link.source_node_id, str(link.source_iface))] = (
                    link.target_node_id,
                    str(link.target_iface),
                )
        return boundary_connection_dict

    def _get_state_on_node(self, node_id: str, state: np.ndarray) -> np.ndarray:
        """
        获取指定 node 的子格点上的波函数分布，输出 shape=(num_state, nx, ny)。

        Parameters
        ----------
        node_id : str
            目标子格点 id。
        state : np.ndarray
            总格点的波函数（shape=(N,) 或 (N, n_states)）。

        Returns
        -------
        state_matrix : np.ndarray
            shape=(num_state, nx, ny)
        """
        coords = np.asarray(self.coords_dict[node_id])
        x_min, x_max = int(coords[:, 0].min()), int(coords[:, 0].max())
        y_min, y_max = int(coords[:, 1].min()), int(coords[:, 1].max())
        nx, ny = x_max - x_min + 1, y_max - y_min + 1

        if state.ndim == 1:
            state = state.reshape(-1, 1)  # (N, 1)

        n_states = state.shape[1]
        state_matrix = np.full((n_states, nx, ny), np.nan, dtype=state.dtype)

        for coord in coords:
            x_idx = int(coord[0] - x_min)
            y_idx = int(coord[1] - y_min)
            idx = self.get_indices_from_coordinates(coord)
            state_matrix[:, x_idx, y_idx] = state[idx, :]

        return state_matrix

    def parse_nodes_state(self) -> dict[str, np.ndarray]:
        """
        一次性解析所有 node 的本征态空间分布，全部缓存到 self.node_state_matrix_dict。
        """
        self.node_state_matrix_dict = {}
        for node_id in self.coords_dict.keys():
            self.node_state_matrix_dict[node_id] = self._get_state_on_node(node_id, self.states)
        return self.node_state_matrix_dict
