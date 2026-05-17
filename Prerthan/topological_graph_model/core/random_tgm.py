"""Random TGM generator (v2).

Utility to create small random graphs for testing and demos.  Guarantees:
* Total node count ≤ ``max_nodes``.
* Each geodesic extracted via ``extract_paths_detailed`` has length ≤ ``max_path_len``.
* No interface is occupied more than once.

The generator is *best-effort*: if constraints cannot be satisfied within a
reasonable number of attempts (e.g. very small limits), it returns the current
partial graph.
"""

from __future__ import annotations

import random
from typing import Optional

from .iface import Iface
from .tgm import TGM

__all__ = [
    "generate_random_tgm",
]


def generate_random_tgm(
    *,
    max_nodes: int = 20,
    max_path_len: int = 8,
    rng: Optional[random.Random] = None,
) -> TGM:
    """Return a randomly connected TGM respecting given limits.

    Parameters
    ----------
    max_nodes
        Upper bound on number of nodes.
    max_path_len
        Upper bound on links per geodesic (after extraction).
    rng
        Optional ``random.Random`` instance for reproducibility.
    """

    if rng is None:
        rng = random.Random()

    tgm = TGM()
    iface_list = list(Iface)

    # Always start with one isolated node
    nodes = [tgm.create_node()]

    def random_free_iface(nid: str) -> Optional[Iface]:
        rng.shuffle(iface_list)
        for iface in iface_list:
            if tgm[nid].get_connection(iface) is None:
                return iface
        return None

    attempts = 0
    max_attempts = max_nodes * 12

    while len(nodes) < max_nodes and attempts < max_attempts:
        attempts += 1
        # pick source node with free iface
        src = rng.choice(nodes)
        iface_src = random_free_iface(src)
        if iface_src is None:
            continue

        # decide whether to connect to existing node or new node
        if rng.random() < 0.6 and len(nodes) < max_nodes:  # create new node
            tgt = tgm.create_node()
            nodes.append(tgt)
        else:
            tgt = rng.choice(nodes)
            if tgt == src:
                continue
        iface_tgt = random_free_iface(tgt)
        if iface_tgt is None:
            continue

        try:
            tgm.connect(src, iface_src, tgt, iface_tgt)
        except ValueError:
            continue

        # quick check: path lengths ok; if exceeded, rollback
        too_long = False
        for seq in tgm.extract_geodesics():
            if len(seq) > max_path_len:
                too_long = True
                break
        if too_long:
            # rollback by disconnecting we just added
            tgm.disconnect(src, iface_src)
            # if new node became isolated remove it
            if tgt not in tgm.nodes or all(v is None for v in tgm[tgt].connections.values()):
                if tgt in tgm.nodes:
                    del tgm.nodes[tgt]
                    nodes.remove(tgt)
            continue

    return tgm


# Backward-compat alias ---------------------------------------------------- #

generate_random_tgm_v2 = generate_random_tgm  # type: ignore[invalid-name]
