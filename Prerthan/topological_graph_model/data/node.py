from typing import List, Optional

from pydantic import BaseModel, Field
from typing_extensions import Literal


class InterfaceProperty(BaseModel):
    direction: Optional[Literal["in", "out"]] = None  # 该接口在路径中是入口还是出口/未占用


class Interfaces(BaseModel):
    left: InterfaceProperty = Field(default_factory=InterfaceProperty)
    right: InterfaceProperty = Field(default_factory=InterfaceProperty)
    up: InterfaceProperty = Field(default_factory=InterfaceProperty)
    down: InterfaceProperty = Field(default_factory=InterfaceProperty)
    horizontal_path_id: Optional[str] = None  # left/right 共用
    vertical_path_id: Optional[str] = None  # up/down 共用


class Node(BaseModel):
    node_id: str
    interfaces: Interfaces = Field(default_factory=Interfaces)

    def get_avail_interfaces(self, path_id: Optional[str]) -> List[str]:
        """返回未被占用且 path_id 匹配的接口名列表。"""
        result = []
        for iface in ["left", "right", "up", "down"]:
            prop = getattr(self.interfaces, iface)
            if prop.direction is not None:
                continue
            # 判断所属方向的 path_id
            if iface in ["left", "right"]:
                pid = self.interfaces.horizontal_path_id
            else:
                pid = self.interfaces.vertical_path_id
            if pid is None or pid == path_id:
                result.append(iface)
        return result

    def occupy(
        self,
        path_id: str,
        input_iface: str,
        direction: Optional[Literal["in", "out"]] = None,
    ) -> "Node":
        """
        占用单个接口（left/right/up/down），direction 可选，默认根据接口自动推断。
        仅设置 input_iface，不动配对接口。
        """
        iface_to_dir_group = {
            "left": "horizontal",
            "right": "horizontal",
            "up": "vertical",
            "down": "vertical",
        }
        if input_iface not in iface_to_dir_group:
            raise ValueError("input_iface must be one of 'left', 'right', 'up', 'down'")
        dir_group = iface_to_dir_group[input_iface]
        # 检查 path_id 是否已被占用
        if dir_group == "horizontal":
            pid = self.interfaces.horizontal_path_id
            if pid is not None and pid != path_id:
                raise ValueError(f"horizontal_path_id 已被占用: {pid}")
            self.interfaces.horizontal_path_id = path_id
        else:
            pid = self.interfaces.vertical_path_id
            if pid is not None and pid != path_id:
                raise ValueError(f"vertical_path_id 已被占用: {pid}")
            self.interfaces.vertical_path_id = path_id
        # direction 默认自动推断
        if direction is None:
            if input_iface in ["left", "up"]:
                direction = "in"
            else:
                direction = "out"
        self.interfaces.__setattr__(input_iface, InterfaceProperty(direction=direction))
        return self

    def validate_pair_consistency(self):
        left_iface, right_iface = self.interfaces.left, self.interfaces.right
        if left_iface.direction is not None or right_iface.direction is not None:
            assert left_iface.direction != right_iface.direction, "left/right direction 必须互斥"

        up_iface, down_iface = self.interfaces.up, self.interfaces.down
        if up_iface.direction is not None or down_iface.direction is not None:
            assert up_iface.direction != down_iface.direction, "up/down direction 必须互斥"

    def __str__(self):
        s = f"Node {self.node_id}:\n"
        for iface, prop in self.interfaces.model_dump().items():
            if iface in ["left", "right", "up", "down"]:
                s += f"  {iface:<5} direction={prop['direction']}\n"
            else:
                s += f"  {iface:<5} = {prop}\n"
        return s

    def __repr__(self):
        return self.__str__()
