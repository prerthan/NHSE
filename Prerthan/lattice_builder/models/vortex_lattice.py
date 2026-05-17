from dataclasses import dataclass

import numpy as np

from ..lattice_builder_core.core import Lattice


@dataclass
class Alpha:
    loop: float = 0
    r: float = 0


@dataclass
class alpha:
    h: float = 0
    v: float = 0


class VortexLattice(Lattice):
    def __init__(self, L: int, l: int, alpha1: Alpha, alpha2: alpha, T: float = 1, t: float = 1):
        self.L = L
        self.l = l
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.T = T
        self.t = t

        super().__init__()

    def create_lattice(self) -> None:
        # Create the large square
        coords = [(i, j) for i in range(-self.L, self.L) for j in range(-self.L, self.L)]
        self.add_nodes_from_coords(coords)

        # recognize the small square
        sub_coords = [(i, j) for i in range(-self.l, self.l) for j in range(-self.l, self.l)]

        self.hamiltonian = np.zeros(shape=(len(coords), len(coords)))

        for i, j in coords:
            current_site = (i, j)
            current_idx = self.get_indices_from_coordinates(current_site)
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                neighbor_site = (i + dx, j + dy)
                neighbor_idx = self.get_indices_from_coordinates(neighbor_site)
                if neighbor_idx is not None:
                    # sub square hopping
                    if current_site in sub_coords:
                        self.hamiltonian[current_idx, neighbor_idx] = self.t * np.exp(
                            -self.alpha2.h * dx - self.alpha2.v * dy
                        )
                        self.hamiltonian[neighbor_idx, current_idx] = self.t * np.exp(
                            self.alpha2.h * dx + self.alpha2.v * dy
                        )

                    # hopping for the rest of the lattice
                    elif neighbor_site not in sub_coords and current_site not in sub_coords:
                        # check if cock-wise or anticlockwise
                        x0 = current_site[0]
                        y0 = current_site[1]
                        x1 = neighbor_site[0]
                        y1 = neighbor_site[1]
                        if x0 == x1 and (x0, 0) in sub_coords:
                            self.hamiltonian[current_idx, neighbor_idx] = np.exp(self.alpha1.r * (y0 - y1))
                            self.hamiltonian[neighbor_idx, current_idx] = np.exp(self.alpha1.r * (y1 - y0))

                        elif y0 == y1 and (0, y0) in sub_coords:
                            self.hamiltonian[current_idx, neighbor_idx] = np.exp(self.alpha1.r * (x0 - x1))
                            self.hamiltonian[neighbor_idx, current_idx] = np.exp(self.alpha1.r * (x1 - x0))

                        else:
                            r0_vec = np.array([x0, y0])
                            r1_vec = np.array([x1, y1])
                            dr_vec = r1_vec - r0_vec
                            cross = np.cross(dr_vec, r0_vec)
                            if cross > 0:
                                self.hamiltonian[current_idx, neighbor_idx] = self.T * np.exp(self.alpha1.loop)
                                self.hamiltonian[neighbor_idx, current_idx] = self.T * np.exp(-self.alpha1.loop)
