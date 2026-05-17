from typing import Literal

import numpy as np

from ..lattice_builder_core import Lattice

boundary_type = Literal["PBC", "OBC"]


class SquareLattice(Lattice):
    def __init__(
        self,
        shape: list[int, int] | None = None,
        hopping_strength: list[float, float, float, float] | np.ndarray | None = None,
        boundary_condition: list[boundary_type, boundary_type] | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
    ):
        """
        Create a square lattice.

        Parameters:
        shape: list[int, int]
            The shape of the lattice. (x, y)
        hopping_strength: list[float, float] | np.ndarray
            The hopping strength for the x and y direction. (t_x, alpha_x, t_y, alpha_y)
            |x+1> <x|: t_x exp(alpha_x),
            |x> <x+1|: t_x exp(-alpha_x),
            |y+1> <y|: t_y exp(alpha_y),
            |y> <y+1|: t_y exp(-alpha_y)
        boundary_condition: list[str, str]
            The boundary condition of the lattice along the x and y direction. ('periodic', 'periodic')
        """
        # ------------------------------------------------------------------
        # Backward-compatibility layer
        # ------------------------------------------------------------------
        # If *shape* is not provided, fall back to ``width``/``height``.
        if shape is None:
            if width is None or height is None:
                raise TypeError("Either `shape` or both `width` and `height` must be provided.")
            shape = [width, height]

        # Provide sensible defaults when arguments are omitted for the
        # simplified constructor used in the new test-suite.
        if hopping_strength is None:
            hopping_strength = [1.0, 0.0, 1.0, 0.0]
        if boundary_condition is None:
            boundary_condition = ["OBC", "OBC"]

        self.shape = shape
        self.tx, self.ax, self.ty, self.ay = hopping_strength
        self.bc_x = boundary_condition[0]
        self.bc_y = boundary_condition[1]
        super().__init__()

    def create_lattice(self):
        # define the coordinates of the lattice
        coords = [(i, j) for i in range(self.shape[0]) for j in range(self.shape[1])]
        size = len(coords)
        self.hamiltonian = np.zeros((size, size))
        self.add_nodes_from_coords(coords)

        # set hopping
        for i in range(size):
            x, y = coords[i]
            # x direction
            if x < self.shape[0] - 1:
                self.add_hopping((x, y), (x + 1, y), self.tx * np.exp(self.ax))
                self.add_hopping((x + 1, y), (x, y), self.tx * np.exp(-self.ax))
            # y direction
            if y < self.shape[1] - 1:
                self.add_hopping((x, y), (x, y + 1), self.ty * np.exp(self.ay))
                self.add_hopping((x, y + 1), (x, y), self.ty * np.exp(-self.ay))

        # recognize the boundary
        left_boundary = [(0, j) for j in range(self.shape[1])]
        right_boundary = [(self.shape[0] - 1, j) for j in range(self.shape[1])]
        upper_boundary = [(i, self.shape[1] - 1) for i in range(self.shape[0])]
        lower_boundary = [(i, 0) for i in range(self.shape[0])]

        # connect the boundary
        if self.bc_x == "PBC":
            self.connect_boundary(left_boundary, right_boundary)
        if self.bc_y == "PBC":
            self.connect_boundary(upper_boundary, lower_boundary)
