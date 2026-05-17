import numpy as np

from ..lattice_builder_core.core import Lattice


class CrossLattice(Lattice):
    def __init__(
        self,
        length_or_shape: int | tuple[int, int, int, int, int] | np.ndarray | None = None,
        width: int | None = None,
        alpha: float = 0.0,
        *,
        length: int | None = None,
        shape: tuple[int, int, int, int, int] | np.ndarray | None = None,
        if_connect_boundary: bool = True,
        if_twist: bool = False,
        couple_strength: float = 1.0,
    ) -> None:
        """
        Initialize a cross-lattice model with optional boundary and twist features.

        This constructor supports either symmetric length/width specification or
        explicit shape definition for backwards compatibility.

        Parameters
        ----------
        length_or_shape : int or tuple[int, int, int, int, int] or np.ndarray, optional
            If int, interpreted as symmetric length for all sides. If tuple or array,
            explicitly defines (x_left, x_right, y_lower, y_upper, width).
        width : int, optional
            Half-width of the lattice arm. Required only when `length_or_shape` is int.
        alpha : float, default 0.0
            Non-reciprocal hopping parameter; scaling factor exp(±alpha).
        length : int, optional
            Legacy alias for symmetric length (mutually exclusive with first arg).
        shape : tuple[int, int, int, int, int] or np.ndarray, optional
            Legacy alias for explicit shape (mutually exclusive with first arg).
        if_connect_boundary : bool, default True
            Whether to connect outer boundaries (self-intersecting lattice).
        if_twist : bool, default False
            Whether to apply a Möbius twist to the lattice.
        couple_strength : float, default 1.0
            Coupling strength between connected boundaries.

        Raises
        ------
        ValueError
            If required width is not provided when first argument is int, or
            if both length and shape are provided simultaneously.

        Returns
        -------
        None
        """

        # ------------------------------------------------------------------
        # Normalise user input --------------------------------------------------
        # ------------------------------------------------------------------
        # Resolve possible aliases/legacy signatures ---------------------------
        if shape is not None:
            # Explicit shape provided via keyword argument
            if length_or_shape is not None or length is not None:
                raise ValueError("`shape` is mutually exclusive with `length`/`length_or_shape`.")
            length_or_shape = shape  # Treat uniformly below

        if length is not None:
            if length_or_shape is not None:
                raise ValueError("Specify `length` either positionally or via keyword, but not both.")
            length_or_shape = length

        if length_or_shape is None:
            raise ValueError("You must provide either `length` or `shape` (positional or keyword argument).")

        # ------------------------------------------------------------------
        # Parse finalised `length_or_shape` value ---------------------------
        # ------------------------------------------------------------------
        if isinstance(length_or_shape, (tuple, list, np.ndarray)):
            # Explicit shape provided ------------------------------------------------
            if width is not None:
                # Warn user that width will be ignored
                import warnings

                warnings.warn(
                    "`width` argument is ignored when an explicit `shape` is provided.",
                    stacklevel=2,
                )

            self.shape = tuple(length_or_shape)
            if len(self.shape) != 5:
                raise ValueError("`shape` must have five elements: (x_left, x_right, y_lower, y_upper, width).")
            self.width = self.shape[-1]
        else:
            # Symmetric length/width form ------------------------------------------
            if width is None:
                raise ValueError("When the first argument is an integer length, the `width` argument must be supplied.")

            length = int(length_or_shape)
            self.shape = (length, length, length, length, int(width))
            self.width = int(width)

        self.alpha = float(alpha)
        # Boundary connection options
        self.if_connect_boundary = bool(if_connect_boundary)
        self.if_twist = bool(if_twist)
        self.couple_strength = float(couple_strength)

        # Call parent constructor ---------------------------------------------------
        super().__init__()

    def create_lattice(self):
        # define the left and right boundary for the band x
        x_limitation_left = -np.abs(self.shape[0])
        x_limitation_right = np.abs(self.shape[1])
        boundary_x_left = [(x_limitation_left, j) for j in range(-self.width, self.width + 1)]
        boundary_x_right = [(x_limitation_right, j) for j in range(-self.width, self.width + 1)]

        # define the upper and lower boundary for the band y
        y_limitation_upper = np.abs(self.shape[3])
        y_limitation_lower = -np.abs(self.shape[2])
        boundary_y_upper = [(j, y_limitation_upper) for j in range(-self.width, self.width + 1)]
        boundary_y_lower = [(j, y_limitation_lower) for j in range(-self.width, self.width + 1)]

        # define the coordinates of the two bands
        band_x = [
            (i, j) for i in range(x_limitation_left, x_limitation_right + 1) for j in range(-self.width, self.width + 1)
        ]
        band_y = [
            (j, i)
            for i in range(y_limitation_lower, y_limitation_upper + 1)
            for j in range(-self.width, self.width + 1)
        ]

        coords = set(band_x + band_y)
        size = len(coords)
        self.hamiltonian = np.zeros((size, size))
        self.add_nodes_from_coords(coords)

        # set hopping
        for coord in coords:
            for delta in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                neighbor = (coord[0] + delta[0], coord[1] + delta[1])
                if neighbor in coords:
                    self.add_hopping(coord, neighbor, 1)
                    self.add_hopping(neighbor, coord, 1)

                if coord in band_x and neighbor in band_x:
                    if delta[0] != 0:
                        self.add_hopping(coord, neighbor, np.exp(self.alpha * delta[0]))
                        self.add_hopping(neighbor, coord, np.exp(-self.alpha * delta[0]))

                if coord in band_y and neighbor in band_y:
                    if delta[1] != 0:
                        self.add_hopping(coord, neighbor, np.exp(self.alpha * delta[1]))
                        self.add_hopping(neighbor, coord, np.exp(-self.alpha * delta[1]))

        if self.if_connect_boundary:
            boundary_x_left = boundary_x_left[::-1]
            boundary_x_right = boundary_x_right[::-1]
            if self.if_twist:
                boundary_x_left = boundary_x_left[::-1]
                # boundary_x_right = boundary_x_right[::-1]

            self.connect_boundary(boundary_x_left, boundary_y_upper, inherit_rate=self.couple_strength)
            self.connect_boundary(boundary_x_right, boundary_y_lower, inherit_rate=self.couple_strength)
