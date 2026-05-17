# lattice_test/lattice_builder_core.py

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp

from ..boundary.boundary import BoundaryGroup, BoundaryManager
from ..data_type.data_type_management import Coord, MappingManager
from .eigensystem_mixin import EigensystemMixin
from .utils import ensure_iterable


class Lattice(EigensystemMixin, ABC):
    """
    Abstract base class for lattice Hamiltonian models.

    This class provides core functionality for constructing a lattice Hamiltonian,
    pruning the Hamiltonian matrix, and computing eigensystems. Subclasses must
    implement the `create_lattice` method to define the specific lattice structure.

    Attributes
    ----------
    spectrum : Optional[np.ndarray]
        Eigenvalue spectrum of the Hamiltonian.
    states : Optional[np.ndarray]
        Eigenstates corresponding to the spectrum.
    states_left : Optional[np.ndarray]
        Left eigenstates for non-Hermitian evolution.
    states_right : Optional[np.ndarray]
        Right eigenstates for non-Hermitian evolution.
    hamiltonian : Union[sp.spmatrix, np.ndarray]
        Hamiltonian matrix of the lattice.
    edge_idx : int
        Counter for assigning edge indices in boundary merges.
    map_manager : MappingManager
        Manager for node-to-index mappings.
    boundary_manager : BoundaryManager
        Manager for boundary merge operations.
    """

    def __init__(self):
        """
        Initialize the Lattice base class.

        Sets up internal managers, creates the lattice, and prunes the Hamiltonian.
        """
        self.spectrum: Optional[np.ndarray] = None
        self.states: Optional[np.ndarray] = None

        # states for evolution
        self.states_left: Optional[np.ndarray] = None
        self.states_right: Optional[np.ndarray] = None

        self.hamiltonian: Union[sp.spmatrix, np.ndarray]

        self.edge_idx = 0

        self.map_manager = MappingManager()
        self.boundary_manager = BoundaryManager()
        self.map_manager.boundary_manager = self.boundary_manager

        self.create_lattice()
        self.prune_hamiltonian()

        # Graph cache placeholder (lazy construction via GraphBuilder)
        self._graph_cache = None  # type: ignore[attr-defined]

    @abstractmethod
    def create_lattice(self) -> None:
        """
        Build the lattice Hamiltonian and initialize node mapping.

        Concrete subclasses must implement this method to define the lattice geometry
        and populate the `hamiltonian` attribute with the adjacency structure.

        Returns
        -------
        None
        """
        pass

    def get_all_coords(self) -> list[Coord]:
        return self.map_manager.get_all_ids()

    def get_unique_coords(self) -> list[Coord]:
        return self.map_manager.get_unique_id_with_index()

    def get_indices_from_coordinates(self, coordinates) -> np.ndarray | None:
        """
        Map coordinates to their corresponding node indices.

        Parameters
        ----------
        coordinates : CoordType or CoordsType
            Single coordinate tuple or list of coordinate tuples.

        Returns
        -------
        np.ndarray or None
            Array of mapped indices, or None if no indices found.
        """

        coordinates = ensure_iterable(coordinates, target_shape="Coords")

        # 使用 MappingManager 将坐标映射为索引
        indices = []
        for coord in coordinates:
            index = self.map_manager.get_index_by_id(coord)
            if index is not None:
                indices.append(index)

        indices = np.asarray(indices)
        if indices.size == 0:
            return None
        return indices

    def get_coordinates_from_index(self, index: int) -> np.ndarray | None:
        """
        Map node index to its corresponding coordinate(s).

        Parameters
        ----------
        index : int
            Node index or sequence of indices.

        Returns
        -------
        np.ndarray or None
            Array of coordinates corresponding to the index, or None if not found.
        """
        if not isinstance(index, int):
            try:
                index = int(index)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{index} should be an integer") from exc
        coords = self.map_manager.get_ids_by_index(index)
        if not coords:
            return None
        return np.asarray(coords)

    def remove_nodes_from_coords(self, coords) -> None:
        """
        Remove nodes specified by coordinates from the lattice.

        Parameters
        ----------
        coords : CoordType or CoordsType
            Coordinate or list of coordinates of nodes to remove.

        Returns
        -------
        None
        """
        coords = ensure_iterable(coords, target_shape="Coords")
        if coords.size == 0:
            return
        indices_deleted = self.get_indices_from_coordinates(coords)
        # set hamiltonian
        if self.hamiltonian is None:
            raise ValueError("Hamiltonian should be set")

        # find the indices to keep
        indices_keep = np.setdiff1d(np.arange(self.hamiltonian.shape[0]), indices_deleted)

        # delete the rows and columns of the hamiltonian
        self.hamiltonian = np.delete(self.hamiltonian, indices_deleted, axis=0)
        self.hamiltonian = np.delete(self.hamiltonian, indices_deleted, axis=1)

        # update the mapping
        indices_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(indices_keep)}

        for coord in coords:
            self.map_manager.remove_mapping(coord)

        for coord in self.map_manager.id_to_index.keys():
            idx = self.map_manager.id_to_index[coord]
            new_idx = indices_mapping.get(idx)
            self.__update_node_index(coord, new_idx)

        # Invalidate cached graph as topology changed
        self._invalidate_graph_cache()

    def _remove_connections_within_list(self, coords) -> None:
        """
        Remove connections among a list of nodes in the lattice.

        This method updates the Hamiltonian adjacency matrix by zeroing entries
        between all pairs in `coords`, effectively disconnecting them.

        Parameters
        ----------
        coords : CoordsType or np.ndarray
            List of coordinate tuples or 2D NumPy array of coordinates.

        Returns
        -------
        None
        """
        # 将坐标映射到对应的索引
        indices = self.get_indices_from_coordinates(coords)

        # 创建用于索引剪枝的二维索引数组
        mat_indices = np.ix_(indices, indices)

        # 移除这些点之间的连接
        self.hamiltonian[mat_indices] = 0

        # Edges changed; invalidate cached graph
        self._invalidate_graph_cache()

    def __update_node_index(self, coord, new_index):
        """
        Update the mapping index for a single node coordinate.

        Parameters
        ----------
        coord : CoordType
            Coordinate of the node.
        new_index : int
            New index to assign to the node.

        Returns
        -------
        None
        """
        self.map_manager.update_index_by_id(coord, new_index)

    def __change_node_property(self, coords, properties: dict | list[dict]):
        """
        Change properties of specified nodes in bulk.

        Parameters
        ----------
        coords : CoordsType
            List of node coordinates whose properties will be updated.
        properties : dict or list of dict
            Dictionary or list of dictionaries with node property keys and new values.

        Returns
        -------
        None
        """
        coords = ensure_iterable(coords, target_shape="Coords")
        for p, coord in zip(properties, coords):
            self.map_manager.change_node_property(coord, p)

    def add_nodes_from_coords(self, coords) -> None:
        """
        Add nodes to the lattice from a list of coordinates.

        This method creates NodeType instances for each coordinate and registers
        them with the MappingManager.

        Parameters
        ----------
        coords : CoordsType or np.ndarray
            Iterable of coordinate tuples to add as nodes.

        Returns
        -------
        None
        """
        coords = ensure_iterable(coords, target_shape="Coords")
        for coord in coords:
            # ensure coordinate is a hashable tuple
            if not isinstance(coord, tuple):
                coord = tuple(int(c) for c in coord)

            idx = self.map_manager.get_index_by_id(coord)  # 查找索引，如果不存在可以自定义逻辑生成
            if idx is None:
                idx = len(self.map_manager.id_to_index)  # 为新坐标生成一个新的索引
            self.map_manager.add_node(coord, idx)

        # Topology updated; invalidate cached graph
        self._invalidate_graph_cache()

    def disconnect_nodes(self, coords) -> None:
        """
        Disconnect specified nodes from the Hamiltonian without removing them.

        Parameters
        ----------
        coords : CoordsType or np.ndarray
            Iterable of coordinates identifying nodes to disconnect.

        Returns
        -------
        None
        """
        coords = ensure_iterable(coords, target_shape="Coords")

        indices = self.get_indices_from_coordinates(coords)
        self.hamiltonian[indices, :] = 0
        self.hamiltonian[:, indices] = 0

        self.__change_node_property(coords, properties=[{"if_delete": True} for i in range(len(coords))])

        # Adjacency updated; invalidate cached graph
        self._invalidate_graph_cache()

    def __mark_boundary_index(
        self,
        boundary1: list[Coord],
        boundary2: list[Coord],
        inherit_rate: float = 1,
    ) -> set[int]:
        """
        Record a boundary merge group and generate new edge_index.

        Parameters
        ----------
        boundary1 : CoordsType
            Boundary nodes to be replaced.
        boundary2 : CoordsType
            Boundary nodes to retain.
        inherit_rate : float, default=1
            The rate for inheriting connections.

        Returns
        -------
        set[int]
            The new edge_index set for this boundary connection.
        """
        # 每次边界连接时全局索引递增
        self.edge_idx += 1
        current_edge_index = self.edge_idx

        boundary1 = ensure_iterable(boundary1, target_shape="Coords")
        boundary2 = ensure_iterable(boundary2, target_shape="Coords")

        # 每次边界连接只分配一个新的edge_index
        # 不再合并现有的edge_indices，避免无限累积
        new_edge_indices = {current_edge_index}

        grp = BoundaryGroup(boundary1, boundary2, edge_index=new_edge_indices, inherit_rate=inherit_rate)
        self.boundary_manager.add_group(grp)

        return new_edge_indices

    def connect_boundary(
        self,
        boundary1: list[Coord],
        boundary2: list[Coord],
        inherit_rate: float = 1,
    ) -> None:
        """
        Replace boundary1 by boundary2 and establish boundary connection.

        Each call to this method will generate a new edge_index and increment the global counter.

        Parameters
        ----------
        boundary1 : CoordsType
            Boundary being replaced
        boundary2 : CoordsType
            Boundary being kept
        inherit_rate : float, default=1
            The rate of inheriting the connection
        """
        # 标记边界索引并获取新的edge_index集合
        self.__mark_boundary_index(boundary1, boundary2, inherit_rate=inherit_rate)

        boundary1 = ensure_iterable(boundary1, target_shape="Coords")
        boundary2 = ensure_iterable(boundary2, target_shape="Coords")

        indices1 = self.get_indices_from_coordinates(boundary1)
        indices2 = self.get_indices_from_coordinates(boundary2)

        # diagnose the input data
        # avoid repetitive mapping
        [indices1, indices2], idx = np.unique(np.array([indices1, indices2]), axis=1, return_index=True)
        boundary1 = np.asarray(boundary1)[idx]
        boundary2 = np.asarray(boundary2)[idx]

        # avoid self mapping
        indices_without_self_mapping = indices1 != indices2
        # judge whether indices_without_self_mapping is empty
        if not indices_without_self_mapping.any():
            return
        indices1 = indices1[indices_without_self_mapping]
        indices2 = indices2[indices_without_self_mapping]
        boundary2 = boundary2[indices_without_self_mapping]
        boundary1 = boundary1[indices_without_self_mapping]

        # disconnect connection within boundary1
        self._remove_connections_within_list(boundary1)

        # map the old coordinates to the new indices
        for i, coord1 in enumerate(boundary1):
            idx1 = self.get_indices_from_coordinates(coord1).item()
            idx2 = indices2[i]
            # The `points_new` inherit the connection of the `points_old`
            self.hamiltonian[idx2, :] += self.hamiltonian[idx1, :] * inherit_rate
            self.hamiltonian[:, idx2] += self.hamiltonian[:, idx1] * inherit_rate

            # Find out all coordinates being labeled by idx1
            points_identical = self.get_coordinates_from_index(idx1)

            # remove connections of old points
            self.disconnect_nodes(points_identical)

            if len(points_identical) == 1:
                self.__update_node_index(coord1, idx2)
            else:
                for point_identical in points_identical:
                    self.__update_node_index(point_identical, idx2)

        # 完成所有连接操作后，刷新缓存的 networkx 图
        self._invalidate_graph_cache()

    def disconnect_pairs(self, pairs):
        """
        Disconnect edges between pairs of nodes
        :param pairs:
        :return:
        """
        pairs = np.asarray(pairs)
        if pairs.ndim == 2:
            pairs = pairs.reshape(-1, 2, 2)
        coord1 = pairs[:, 0]
        coord2 = pairs[:, 1]
        indices1 = self.get_indices_from_coordinates(coord1)
        indices2 = self.get_indices_from_coordinates(coord2)
        if indices1 is None or indices2 is None:
            return None
        self.hamiltonian[indices1, indices2] = 0
        self.hamiltonian[indices2, indices1] = 0

        # 边被修改，重建图缓存
        self._invalidate_graph_cache()

    def prune_hamiltonian(self) -> None:
        """
        对哈密顿量 hamiltonian 进行剪枝，移除零行和零列（孤立的顶点）。
        """
        # 计算每行和每列的绝对值和
        if sp.issparse(self.hamiltonian):
            H_abs = self.hamiltonian.copy()
            H_abs.data = np.abs(H_abs.data)
            row_sum = np.array(H_abs.sum(axis=1)).flatten()
            col_sum = np.array(H_abs.sum(axis=0)).flatten()
        else:
            row_sum = np.abs(self.hamiltonian).sum(axis=1)
            col_sum = np.abs(self.hamiltonian).sum(axis=0)

        # 找到非零行和非零列的索引
        non_zero_indices = np.where((row_sum + col_sum) > 0)[0]

        coords_to_delete = [coord for coord, idx in self.map_manager.id_to_index.items() if idx not in non_zero_indices]

        self.remove_nodes_from_coords(coords_to_delete)

        indices_delete = np.setdiff1d(np.arange(self.hamiltonian.shape[0]), non_zero_indices)
        indices_delete = [idx for idx in indices_delete if idx not in self.map_manager.index_to_ids.keys()]
        indices_keep = np.setdiff1d(np.arange(self.hamiltonian.shape[0]), indices_delete)

        self.hamiltonian = np.delete(self.hamiltonian, indices_delete, axis=0)
        self.hamiltonian = np.delete(self.hamiltonian, indices_delete, axis=1)

        indices_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(indices_keep)}

        for coord in self.map_manager.id_to_index.keys():
            idx = self.map_manager.id_to_index[coord]
            new_idx = indices_mapping.get(idx)
            self.__update_node_index(coord, new_idx)

        # Invalidate cached graph as topology changed
        self._invalidate_graph_cache()

    def add_hopping(self, coord1, coord2, hopping: float):
        """
        set hopping between two nodes
        :param coord1: source coordinates
        :param coord2: target coordinates
        :param hopping: hopping strength
        :return: None
        """
        coord1 = ensure_iterable(coord1, target_shape="Coords")
        coord2 = ensure_iterable(coord2, target_shape="Coords")
        indices1 = self.get_indices_from_coordinates(coord1)
        indices2 = self.get_indices_from_coordinates(coord2)
        if indices1 is None or indices2 is None:
            return None
        self.hamiltonian[indices2, indices1] = hopping

        # Edge weight changed – invalidate cached graph
        self._invalidate_graph_cache()

    # @torch.no_grad()
    # def time_evolution(self, time_list: np.ndarray, initial_state: np.ndarray, if_normalize: bool=True) -> np.ndarray:
    #     """
    #     Evolute the initial state with the Hamiltonian using PyTorch.
    #     :param time_list: array of time points
    #     :param initial_state: initial state vector
    #     :param if_normalize: whether to normalize the state vector
    #     :return: array of state vectors at each time point
    #     """
    #     if self.hamiltonian is None:
    #         raise ValueError("Hamiltonian should be set")
    #     print(f'hamiltonian shape: {self.hamiltonian.shape}')

    #     # Check if the shape of the initial state is correct
    #     if initial_state.shape[0] != self.hamiltonian.shape[0]:
    #         raise ValueError(f"The shape of the initial state {initial_state.shape} "
    #                          f"cannot match the Hamiltonian {self.hamiltonian.shape}")

    #     # Check the available device
    #     if torch.cuda.is_available():
    #         device = torch.device("cuda")
    #     elif torch.backends.mps.is_available():
    #         device = torch.device("mps")
    #     else:
    #         device = torch.device("cpu")
    #     print(device)

    #     # calculate the evolution operator per dt
    #     dt = time_list[1] - time_list[0]
    #     U = linalg.expm(-1j * self.hamiltonian * dt)

    #     # Convert the data to torch tensors
    #     U_torch = torch.tensor(U, dtype=torch.complex64, device=device)
    #     initial_state = torch.tensor(initial_state, dtype=torch.complex64, device=device)
    #     state_time = torch.zeros((len(time_list), self.hamiltonian.shape[0]), dtype=torch.complex64, device=device)

    #     # Compute the time evolution
    #     U_t = U_torch
    #     for idx, t in enumerate(tqdm(time_list)):
    #         psi_t = U_t @ initial_state
    #         # make sure the state is normalized
    #         if if_normalize:
    #             psi_t = psi_t / torch.sum(psi_t.abs() ** 2)

    #         state_time[idx] = psi_t
    #         U_t = U_t @ U_torch

    #     # Convert back to numpy array
    #     state_time = state_time.cpu().numpy()
    #     return state_time

    def get_lattice_embedding(
        self, state: np.ndarray, cartesian: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
        """
        Get the state embedding on lattice for visualization.
        :param state: state vector
        :param cartesian: whether to return the cartesian coordinates
        :return: x_range, y_range, state_matrix
        the shape for state_matrix is (x_range, y_range)
        """
        coords = np.asarray(self.get_all_coords())
        x_min, x_max = int(coords[:, 0].min()), int(coords[:, 0].max())
        y_min, y_max = int(coords[:, 1].min()), int(coords[:, 1].max())

        x_range = np.arange(x_min, x_max + 1)
        y_range = np.arange(y_min, y_max + 1)

        state_matrix = np.full((len(x_range), len(y_range)), np.nan, dtype=state.dtype)

        coords = self.get_all_coords()
        for coord in coords:
            x_idx = int(coord[0] - x_min)
            y_idx = int(coord[1] - y_min)
            # the index of the matrix is [x_idx, y_idx]
            state_idx = self.get_indices_from_coordinates(coord)
            state_matrix[x_idx, y_idx] = state[state_idx][0]

        if cartesian:
            return x_range, y_range, state_matrix.T
        else:
            return state_matrix

    # --------------------------------------------------------------
    # Serialization helpers (experimental, Pydantic-friendly)
    # --------------------------------------------------------------

    # (Old export() helper removed; use to_json() instead)

    # Pydantic-like schema helper (simplified)
    @classmethod
    def model_json_schema(cls) -> dict:  # noqa: D401
        """Return a dummy (non-empty) JSON schema for compatibility tests."""
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": cls.__name__,
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "shape": {"type": "array", "items": {"type": "integer"}},
                "nodes": {"type": "array"},
                "edges": {"type": "array"},
            },
        }

    # ------------------------------------------------------------------
    # Graph API (Phase 3)
    # ------------------------------------------------------------------

    @property
    def graph(self):  # noqa: D401
        """Return (and lazily build) NetworkX graph for this lattice."""
        from lattice_builder.graph_core import GraphBuilder  # local import

        if self._graph_cache is None:
            self._graph_cache = GraphBuilder.from_lattice(self)
        return self._graph_cache

    # Public serialization helpers -------------------------------------------------

    def to_json(self) -> str:  # noqa: D401
        """Serialize lattice graph to JSON (node-link format)."""
        from lattice_builder.io import graph_to_json  # local import

        return graph_to_json(self.graph)

    @classmethod
    def from_json(cls, json_str: str):  # noqa: D401
        """Reconstruct *cls* from *json_str* (MVP: node set only).

        The generic implementation instantiates the object **without** running
        the subclass constructor to avoid unknown mandatory parameters.  Only
        basic managers and the node mapping are restored, sufficient for
        equality checks on ``graph.nodes`` in Phase-3 tests.  Subclasses may
        override for full Hamiltonian recovery.
        """
        import numpy as np

        from lattice_builder.io import json_to_graph
        from lattice_builder.schemas import Node

        # Build graph from JSON first
        graph = json_to_graph(json_str)

        # Create uninitialised instance (bypass __init__)
        obj = cls.__new__(cls)

        # Manually set minimal attributes expected by GraphBuilder and others
        obj.spectrum = None
        obj.states = None
        obj.states_left = None
        obj.states_right = None
        obj.hamiltonian = np.array([])
        obj.edge_idx = 0

        obj.map_manager = MappingManager()
        obj.boundary_manager = BoundaryManager()
        obj.map_manager.boundary_manager = obj.boundary_manager

        # Reconstruct nodes in MappingManager
        for coord, data in graph.nodes(data=True):
            index = int(data.get("index", 0))
            node = Node(
                id=coord,
                index=index,
                value=data.get("value", 1.0),
                color_idx=data.get("color_idx", 0),
            )
            obj.map_manager.add_node(node)

        # Cache graph directly to avoid rebuilding
        obj._graph_cache = graph

        return obj

    def _invalidate_graph_cache(self) -> None:
        """Clear the lazily-built NetworkX graph cache.

        Any structural modification on the lattice (adding/removing nodes or
        changing hopping terms) must reset the cached graph so that subsequent
        access via ``self.graph`` always reflects the latest state.  The
        attribute is created during ``__init__`` therefore suppress static
        type checker complaints when accessing it dynamically.
        """
        self._graph_cache = None  # type: ignore[attr-defined]
