import numpy as np

from ..lattice_builder_core import Lattice


class PerpendicularLocalizationModel(Lattice):
    def __init__(self, shape: np.ndarray, hopping_strength: np.ndarray):
        """
        Create a perpendicular localization model.
        The system is separated into two subsystems, the left one is subsystem A, and the right one is subsystem B.
        Both subsystems feature a 2D square lattice with homogeneous hopping strength.
        The two subsystems are connected at x = 0
        The boundary condition for the whole system is PBC in the y direction and OBC in the x direction.

        Parameters:
        shape: np.ndarray
            The shape of the lattice. (num_site_x, num_site_y)
        hopping_strength: np.ndarray
            The hopping strength for the two subsystems. (tA_x, tA_y, aA_x, aA_y, tB_x, tB_y, aB_x, aB_y)
            for subsystem A:
                the hopping strength for |i+1, j> <i, j| is tA_x*exp(aA_x)
                the hopping strength for |i-1, j> <i, j| is tA_x*exp(-aA_x)
                the hopping strength for |i, j+1> <i, j| is tA_y*exp(aA_y)
                the hopping strength for |i, j-1> <i, j| is tA_y*exp(-aA_y)
            for subsystem B:
                the hopping strength for |i+1, j> <i, j| is tB_x*exp(aB_x)
                the hopping strength for |i-1, j> <i, j| is tB_x*exp(-aB_x)
                the hopping strength for |i, j+1> <i, j| is tB_y*exp(aB_y)
                the hopping strength for |i, j-1> <i, j| is tB_y*exp(-aB_y)
        """
        self.shape = shape
        self.num_x, self.num_y = shape
        (
            self.tA_x,
            self.tA_y,
            self.aA_x,
            self.aA_y,
            self.tB_x,
            self.tB_y,
            self.aB_x,
            self.aB_y,
        ) = hopping_strength
        super().__init__()

    def create_lattice(self):
        # initialize the system
        coords = [(i, j) for i in np.arange(-self.num_x, self.num_x + 1) for j in range(self.num_y)]
        dimension = len(coords)
        self.hamiltonian = np.zeros((dimension, dimension))
        self.add_nodes_from_coords(coords)

        # set hopping for subsystem A (x<0)
        for i in range(-self.num_x, 0):
            for j in range(self.num_y - 1):
                # hopping in x direction
                self.add_hopping((i, j), (i + 1, j), self.tA_x * np.exp(self.aA_x))
                self.add_hopping((i + 1, j), (i, j), self.tA_x * np.exp(-self.aA_x))
                # hopping in y direction
                self.add_hopping((i, j), (i, j + 1), self.tA_y * np.exp(self.aA_y))
                self.add_hopping((i, j + 1), (i, j), self.tA_y * np.exp(-self.aA_y))

        # set hopping for subsystem B (x>=0)
        for i in range(0, self.num_x + 1):
            for j in range(self.num_y - 1):
                # hopping in x direction
                self.add_hopping((i, j), (i + 1, j), self.tB_x * np.exp(self.aB_x))
                self.add_hopping((i + 1, j), (i, j), self.tB_x * np.exp(-self.aB_x))
                # hopping in y direction
                self.add_hopping((i, j), (i, j + 1), self.tB_y * np.exp(self.aB_y))
                self.add_hopping((i, j + 1), (i, j), self.tB_y * np.exp(-self.aB_y))

        # connect the boundary
        upper_boundary = [(i, self.num_y - 1) for i in range(-self.num_x, self.num_x + 1)]
        lower_boundary = [(i, 0) for i in range(-self.num_x, self.num_x + 1)]
        self.connect_boundary(upper_boundary, lower_boundary)
