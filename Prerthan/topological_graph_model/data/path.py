from typing import List, Optional
from pydantic import BaseModel, Field, model_validator


class IntracellPath(BaseModel):
    """
    表示节点内的穿越 (node_id, iface1 -> iface2)。
    iface1/iface2 必须为平行接口（left/right 或 up/down），允许一端为 None。
    """

    node_id: str
    iface1: Optional[str] = None
    iface2: Optional[str] = None

    @model_validator(mode="after")
    def check_parallel(cls, values):
        iface1 = values.iface1
        iface2 = values.iface2
        parallel = {"left": "right", "right": "left", "up": "down", "down": "up"}
        # 只在两者都不为 None 时检查平行性
        if iface1 is not None and iface2 is not None:
            if iface1 not in parallel or iface2 not in parallel:
                raise ValueError(f"iface1/iface2 必须为 left/right/up/down 或 None，当前: {iface1}, {iface2}")
            if iface2 != parallel[iface1]:
                raise ValueError(f"iface1={iface1}, iface2={iface2} 不平行，必须配对如 left/right 或 up/down")
        return values

    def __str__(self):
        return f"({self.node_id}, {self.iface1}->{self.iface2})"

    def __repr__(self):
        return self.__str__()


class Path(BaseModel):
    """
    管理一条路径，由多个 IntracellPath 组成。
    """

    path_id: str
    intracell_sequence: List[IntracellPath] = Field(default_factory=list)

    def add_intracell(self, node_id: str, iface1: Optional[str], iface2: Optional[str]) -> "Path":
        self.intracell_sequence.append(IntracellPath(node_id=node_id, iface1=iface1, iface2=iface2))
        return self

    def __str__(self):
        s = f"Path {self.path_id} (length={len(self.intracell_sequence)}):\n"
        for seg in self.intracell_sequence:
            s += f"  {seg}\n"
        return s

    def __repr__(self):
        return self.__str__()

    def node_interface_sequence(self) -> list[dict]:
        """
        Returns the sequence of node-interface pairs traversed by this path.

        Returns
        -------
        list of dict
            Each dict has keys 'node_id' and 'iface', representing the node and interface in order.
        """
        sequence = []
        for seg in self.intracell_sequence:
            if seg.iface1 is not None:
                sequence.append({"node_id": seg.node_id, "iface": seg.iface1})
            if seg.iface2 is not None:
                sequence.append({"node_id": seg.node_id, "iface": seg.iface2})
        return sequence
