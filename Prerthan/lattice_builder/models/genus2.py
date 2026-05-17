import numpy as np

from ..lattice_builder_core.core import Lattice


class Genus2(Lattice):
    def __init__(
        self,
        num_site_y: int,
        num_site_x: int,
        cutL: int,
        horizon_hopping: np.ndarray | None = None,
        vertical_hopping: np.ndarray | None = None,
        if_connect_boundary: bool = True,
    ):
        """
        Initialize a genus-2 lattice grid and its Hamiltonian parameters.

        Parameters
        ----------
        num_site_y : int
            Number of sites along the Y dimension.
        num_site_x : int
            Number of sites along the X dimension.
        cutL : int
            Number of sites to cut at each corner to form the genus-2 surface.
        horizon_hopping : array-like, optional
            Hopping parameters for horizontal edges, shape (3, 2).
            Defaults to uniform ones if not provided.
        vertical_hopping : array-like, optional
            Hopping parameters for vertical edges, shape (3, 2).
            Defaults to uniform ones if not provided.
        if_connect_boundary : bool, default=True
            Whether to connect the boundary edges to close the genus-2 surface.

        """
        self.num_site_y = num_site_y
        self.num_site_x = num_site_x
        self.cutL = cutL

        self.horizon_hopping = horizon_hopping if horizon_hopping is not None else np.ones((3, 2))
        self.vertical_hopping = vertical_hopping if vertical_hopping is not None else np.ones((3, 2))

        self.if_connect_boundary = if_connect_boundary

        super().__init__()

    def create_lattice(self):
        """
        Construct the genus-2 lattice Hamiltonian and initialize nodes.

        This method sets up the square grid adjacency matrix, applies octagonal
        corner cuts to form the genus-2 surface, and connects boundaries if
        `self.if_connect_boundary` is True.

        Returns
        -------
        None
        """
        # initialize the Hamiltonian matrix and node coordinates
        self.hamiltonian = np.zeros(
            (self.num_site_x * self.num_site_y, self.num_site_x * self.num_site_y),
            dtype=float,
        )
        coords = [(i, j) for i in range(self.num_site_y) for j in range(self.num_site_x)]

        self.add_nodes_from_coords(coords)

        self.initialize_square_grid()
        self.octagonal_grid_adjacency_matrix_generator()
        if self.if_connect_boundary:
            self.boundary_connection()

    def initialize_square_grid(self):
        """
        Build adjacency matrix for a square grid within the genus-2 surface.

        The method populates `self.hamiltonian` with horizontal and vertical hopping
        terms based on `self.horizon_hopping` and `self.vertical_hopping`.

        Returns
        -------
        None
        """

        # horizontal connectivity
        for i in range(self.num_site_y):
            for j in range(self.num_site_x - 1):
                coord0 = (i, j)
                coord1 = (i, j + 1)
                site = self.get_indices_from_coordinates(coord0)
                site_horizon = self.get_indices_from_coordinates(coord1)
                zone = self._zone_recognition(coord0).flatten()
                # hop to the right
                self.hamiltonian[site_horizon, site] = self.horizon_hopping[zone[0], 1]
                # hop to the left
                self.hamiltonian[site, site_horizon] = self.horizon_hopping[zone[0], 0]

        # vertical connectivity
        for i in range(self.num_site_y - 1):
            for j in range(self.num_site_x):
                coord0 = (i, j)
                coord1 = (i + 1, j)
                site = self.get_indices_from_coordinates(coord0)
                site_ver = self.get_indices_from_coordinates(coord1)
                zone = self._zone_recognition(coord0).flatten()
                # 向下跳跃
                self.hamiltonian[site, site_ver] = self.horizon_hopping[zone[1], 0]
                # 向上跳跃
                self.hamiltonian[site_ver, site] = self.horizon_hopping[zone[1], 1]

    def octagonal_grid_adjacency_matrix_generator(self):
        """
        修改邻接矩阵以生成八边形网格结构，通过裁剪四个角落。
        """
        m, n, cutL = self.num_site_y, self.num_site_x, self.cutL
        # 生成裁剪的坐标组，坐标从0开始
        cut_coord_upper_left = [(i, j) for i in range(cutL) for j in range(cutL) if i + j < cutL - 1]  # 左上角
        cut_coord_upper_right = [(i, n - j - 1) for i in range(cutL) for j in range(cutL) if i + j < cutL - 1]  # 右上角
        cut_coord_lower_left = [(m - i - 1, j) for i in range(cutL) for j in range(cutL) if i + j < cutL - 1]  # 左下角
        cut_coord_lower_right = [
            (m - i - 1, n - j - 1) for i in range(cutL) for j in range(cutL) if i + j < cutL - 1
        ]  # 右下角

        cut_coords = cut_coord_upper_left + cut_coord_upper_right + cut_coord_lower_left + cut_coord_lower_right

        # 移除这些坐标的连接
        self.remove_nodes_from_coords(cut_coords)

    def boundary_connection(self):
        """
        连接边界以形成 genus-2 表面。
        """
        cutL = self.cutL - 1
        m, n = self.num_site_y, self.num_site_x

        # boundary recognition
        boundary_cl = [(0, i) for i in range(cutL, n - cutL)]
        boundary_ul = [(i, n - cutL + i - 1) for i in range(cutL + 1)][::-1]
        boundary_uc = [(i, n - 1) for i in range(cutL, m - cutL)][::-1]
        boundary_ur = [(m - cutL - 1 + i, n - i - 1) for i in range(cutL + 1)][::-1]
        boundary_cr = [(m - 1, i) for i in range(n - cutL - 1, cutL - 1, -1)][::-1]
        boundary_lr = [(m - 1 - i, cutL - i) for i in range(cutL + 1)]
        boundary_lc = [(i, 0) for i in range(m - cutL - 1, cutL - 1, -1)]
        boundary_ll = [(cutL - i, i) for i in range(cutL + 1)]

        # mapping connection
        self.connect_boundary(boundary_ul, boundary_ll)
        self.connect_boundary(boundary_ur, boundary_lr)
        self.connect_boundary(boundary_cl, boundary_uc)
        self.connect_boundary(boundary_lc, boundary_cr)

    def _zone_recognition(self, coordinates):
        """
        Recognize and classify each coordinate zone relative to grid edges.

        Parameters
        ----------
        coordinates : tuple or array-like
            Single coordinate tuple (y, x) or array of such coordinates.

        Returns
        -------
        np.ndarray
            Array of shape (n_points, 2) with zone indices (0, 1, or 2) for each
            dimension, indicating proximity to edges or center.
        """
        coordinates = np.asarray(coordinates)
        if len(coordinates.shape) == 1:
            coordinates = np.asarray([coordinates])

        zone_list = np.zeros(shape=(len(coordinates), 2), dtype=int)

        for n, coordinate in enumerate(coordinates):
            zone = [0, 0]  # temporary storage for zone indices in each dimension

            for i, length in zip([0, 1], [self.num_site_y, self.num_site_x]):
                if coordinate[i] < self.cutL - 1:
                    zone[i] = 0  # near upper/left edge
                elif self.cutL - 1 <= coordinate[i] <= length - self.cutL:
                    zone[i] = 1  # central zone
                elif coordinate[i] > length - self.cutL:
                    zone[i] = 2  # near lower/right edge

            zone_list[n] = zone

        return zone_list

    @staticmethod
    def hopping_setting(a, b, c, d):
        left_hop = np.array([np.exp(-c), np.exp(b), np.exp(d)])
        right_hop = np.array([np.exp(c), np.exp(-b), np.exp(-d)])
        up_hop = np.array([np.exp(-a), np.exp(b), np.exp(a)])
        down_hop = np.array([np.exp(a), np.exp(-b), np.exp(-a)])

        horizon_hopping = np.vstack((left_hop, right_hop)).T / np.max(np.exp(np.abs([a, b, c, d])))
        vertical_hopping = np.vstack((up_hop, down_hop)).T / np.max(np.exp(np.abs([a, b, c, d])))

        return horizon_hopping, vertical_hopping
