from typing import TYPE_CHECKING, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from lattice_builder.schemas import Node

    from ..boundary.boundary import BoundaryManager

# Type aliases
Coord = tuple[int, int]
Index = int

# Attempt runtime import of the new Pydantic Node model for type reflection.
try:
    # Local import to avoid mandatory dependency during bootstrapping.
    from lattice_builder.schemas import Node  # type: ignore  # noqa: WPS433
except Exception:  # pragma: no cover -- Node may not yet be implemented.
    Node = None  # type: ignore


class MappingManager:
    def __init__(self):
        # Mapping of node coordinates to their Hamiltonian index
        self.id_to_index: dict[Coord, Index] = {}
        # Mapping of Hamiltonian index to set of node coordinates
        self.index_to_ids: dict[Index, set[Coord]] = {}
        # Dictionary of Pydantic Node instances keyed by coordinate
        self.node_dict: dict[Coord, "Node"] = {}
        # Optional boundary manager for dynamic node status
        self._boundary_manager: Optional["BoundaryManager"] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_coord_tuple(value) -> Coord:
        """Convert incoming *value* to a hashable 2-tuple coordinate if needed."""

        if isinstance(value, tuple):
            return value  # already fine
        if isinstance(value, np.ndarray):
            if value.size == 2:
                return tuple(int(x) for x in value.tolist())  # type: ignore[return-value]
        if isinstance(value, list):
            if len(value) == 2:
                return tuple(int(x) for x in value)  # type: ignore[return-value]
        return value  # type: ignore[return-value]

    def add_node(self, coord: Union[Coord, "Node"], index: Index | None = None):
        """
        Register a new node and its coordinate-to-index mapping.

        Parameters
        ----------
        coord : Coord | Node
            Coordinate tuple for the new node or Node instance.
        index : Index | None, optional
            Hamiltonian index to assign to the node or None if using Node instance.

        Returns
        -------
        None
        """
        from lattice_builder.schemas import Node  # local import to avoid circular

        # Determine Node instance to store
        if isinstance(coord, Node):
            node = coord
            if index is not None:
                # ensure index matches
                node.index = index  # type: ignore
            coord = node.id
        else:
            # create new Node
            if index is None:
                raise ValueError("index must be provided when adding tuple coord")
            coord_conv = self._to_coord_tuple(coord)
            node = Node(id=coord_conv, index=index)

        self.id_to_index[node.id] = node.index

        if node.index not in self.index_to_ids:
            self.index_to_ids[node.index] = set()
        self.index_to_ids[node.index].add(node.id)

        # store Node instance
        self.node_dict[node.id] = node

        # bind runtime refs
        node._bind_managers(self, self._boundary_manager)

    def remove_mapping(self, coord: Coord):
        """
        Remove the mapping and node object for a given coordinate.

        Parameters
        ----------
        coord : Coord
            Coordinate tuple of the node to remove.

        Returns
        -------
        None
        """
        coord = self._to_coord_tuple(coord)
        index = self.id_to_index.pop(coord, None)
        if index is not None and index in self.index_to_ids:
            self.index_to_ids[index].remove(coord)
            if not self.index_to_ids[index]:  # 如果没有其他坐标映射到该索引，删除该索引
                del self.index_to_ids[index]

        # 同时从 node_dict 中移除该节点
        if coord in self.node_dict:
            del self.node_dict[coord]

    def update_mappings(self, node_id: Coord, old_index: Index, new_index: Index):
        """
        Update internal mappings when a node's index changes.

        Parameters
        ----------
        node_id : Coord
            Coordinate tuple of the node.
        old_index : Index
            Previous Hamiltonian index.
        new_index : Index
            New Hamiltonian index.

        Returns
        -------
        None
        """
        # 更新 id_to_index
        node_id = self._to_coord_tuple(node_id)
        self.id_to_index[node_id] = new_index

        # 更新 index_to_ids，移除旧索引
        if old_index in self.index_to_ids:
            self.index_to_ids[old_index].discard(node_id)
            if not self.index_to_ids[old_index]:  # 如果旧索引没有关联的 id 了，删除它
                del self.index_to_ids[old_index]

        # 更新新索引的映射
        if new_index not in self.index_to_ids:
            self.index_to_ids[new_index] = set()
        self.index_to_ids[new_index].add(node_id)

    def get_index_by_id(self, node_id: Coord) -> Optional[Index]:
        """
        Get the Hamiltonian index for a given node coordinate.

        Parameters
        ----------
        node_id : Coord
            Coordinate tuple of the node.

        Returns
        -------
        Optional[Index]
            Corresponding index, or None if not mapped.
        """
        node_id = self._to_coord_tuple(node_id)
        index = self.id_to_index.get(node_id)
        return index

    def get_ids_by_index(self, index: Index) -> Optional[list[Coord]]:
        """
        Get node coordinates associated with a Hamiltonian index.

        Parameters
        ----------
        index : Index
            Hamiltonian index.

        Returns
        -------
        Optional[list[Coord]]
            List of coordinate tuples mapped to the index, or None.
        """
        # Return a *list* of coordinates or empty list to fit callers expecting sequence
        coord_set = self.index_to_ids.get(index)
        if coord_set is None:
            return []
        return list(coord_set)

    def update_index_by_id(self, node_id: Coord, new_index: Index):
        """
        Change a node's index and update all related mappings.

        Parameters
        ----------
        node_id : Coord
            Coordinate tuple of the node.
        new_index : Index
            New Hamiltonian index to assign.

        Raises
        ------
        KeyError
            If the node coordinate does not exist in the current mapping.

        Returns
        -------
        None
        """
        node_id = self._to_coord_tuple(node_id)
        if node_id not in self.id_to_index:
            raise KeyError(f"Node {node_id} does not exist in the mapping.")

        # 获取当前的 index
        old_index = self.id_to_index[node_id]

        # 更新映射
        self.update_mappings(node_id, old_index, new_index)

    def get_node_by_id(self, node_id: Coord) -> Optional["Node"]:
        """
        Retrieve the Node instance for a given coordinate.

        Parameters
        ----------
        node_id : Coord
            Coordinate tuple of the node.

        Returns
        -------
        Optional[Node]
            Node instance if found, else None.
        """
        node_id = self._to_coord_tuple(node_id)
        return self.node_dict.get(node_id)

    def get_node_by_index(self, node_index: Index) -> Optional["Node"]:
        """
        Retrieve a Node instance associated with a given index.

        Parameters
        ----------
        node_index : Index
            Hamiltonian index.

        Returns
        -------
        Optional[Node]
            One Node instance mapped to the index, or None.
        """
        coord_set = self.get_ids_by_index(node_index)
        if coord_set:
            coord = next(iter(coord_set))  # 获取集合中的一个坐标
            return self.get_node_by_id(coord)
        return None

    def get_unique_id_with_index(self) -> list[Coord]:
        """
        Get coordinates for indices that map to a single node.

        Returns
        -------
        list[Coord]
            List of coordinate tuples for indices that are uniquely mapped.
        """
        unique_coords = []

        # 遍历 index_to_ids 映射，查找每个索引只对应一个坐标的情况
        for index, coords_set in self.index_to_ids.items():
            for coord in coords_set:
                if self.node_dict[coord].if_delete is False:
                    unique_coords.append(coord)
        return unique_coords

    def change_node_property(self, node_id: Coord, property_dict: dict = None):
        """
        Modify properties of a node given its coordinate.

        Parameters
        ----------
        node_id : Coord
            Coordinate tuple of the node to update.
        property_dict : dict, optional
            Dictionary of attribute names and values to set on the node.

        Raises
        ------
        ValueError
            If `property_dict` is None.
        KeyError
            If the node_id does not exist.
        AttributeError
            If a property name is not valid for NodeType.

        Returns
        -------
        None
        """
        if property_dict is None:
            raise ValueError("property_dict 不能为空。")

        # 获取节点对象
        node_id = self._to_coord_tuple(node_id)
        node = self.get_node_by_id(node_id)

        if node is None:
            raise KeyError(f"节点 {node_id} 不存在。")

        # 遍历 property_dict 并设置对应的属性
        cls = type(node)
        for property_name, value in property_dict.items():
            try:
                setattr(node, property_name, value)
            except (AttributeError, Exception) as exc:
                # Pydantic raises ValidationError for unknown attributes
                from pydantic_core import ValidationError as _PydanticValidationError

                if isinstance(exc, _PydanticValidationError):
                    raise AttributeError(f"NodeType 不包含属性 '{property_name}'") from exc
                raise AttributeError(f"NodeType 不包含属性 '{property_name}'") from exc

    def get_all_ids(self) -> list[Coord]:
        ids = set([node_id for node_id in self.id_to_index])
        return list(ids)

    # ------------------------------------------------------------------
    # Compatibility shim for NodeType.index.setter
    # ------------------------------------------------------------------

    def update_mapping_on_index_change(self, node_id: Coord, old_index: Index, new_index: Index) -> None:
        """Alias to :pymeth:`update_mappings` kept for backward-compatibility."""

        self.update_mappings(node_id, old_index, new_index)

    # ------------------------------------------------------------------
    # BoundaryManager attachment
    # ------------------------------------------------------------------

    @property
    def boundary_manager(self):  # noqa: D401
        return self._boundary_manager

    @boundary_manager.setter
    def boundary_manager(self, bm):  # noqa: D401
        self._boundary_manager = bm
        # propagate to existing nodes
        for node in self.node_dict.values():
            node._bind_managers(self, bm)
