import numpy as np

from ..lattice_builder_core.core import Lattice


class HatanoNelson(Lattice):
    def __init__(
        self,
        length: int,
        t1: float,
        t2: float,
        if_connect_boundary: bool = True,
    ):
        """
        Initialize a 1D Hatano-Nelson lattice model.

        Parameters
        ----------
        length : int
            Number of lattice sites.
        t1 : float
            Hopping strength for forward hopping (|i+1> to |i>).
        t2 : float
            Hopping strength for backward hopping (|i> to |i+1>).
        if_connect_boundary : bool, default=True
            Whether to connect the first and last sites (periodic boundary).

        Returns
        -------
        None
        """
        self.length = length
        self.t1 = t1
        self.t2 = t2
        self.if_connect_boundary = if_connect_boundary
        super().__init__()

    def create_lattice(self):
        # define the coordinates of the lattice
        coords = [(i, 0) for i in range(self.length)]
        size = len(coords)
        self.hamiltonian = np.zeros((size, size))
        self.add_nodes_from_coords(coords)

        # set hopping
        for i in range(size - 1):
            self.add_hopping((i, 0), (i + 1, 0), self.t1)
            self.add_hopping((i + 1, 0), (i, 0), self.t2)

        # connect the boundary
        if self.if_connect_boundary:
            self.connect_boundary((0, 0), (self.length - 1, 0))
