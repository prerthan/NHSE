import numpy as np
import scipy.sparse as sp

from ..lattice_builder_core.core import Lattice


def create_bezier_curve(x0, y0, x1, y1, r0):
    """
    Create Bezier curve from (x0, y0) to (x1, y1), with offset controlled by vector (dy * r0, -dx * r0).

    Parameters:
    - x0, y0: Starting point coordinates
    - x1, y1: Ending point coordinates
    - r0: Constant vector used to calculate offset

    Returns:
    - (x, y): Coordinate list of Bezier curve
    """
    # Calculate midpoint
    mid_x = (x0 + x1) / 2
    mid_y = (y0 + y1) / 2

    # Calculate direction vector
    dx = x1 - x0
    dy = y1 - y0

    # Calculate offset (clockwise 90° rotation and scale by r0)
    offset_x = dy * r0
    offset_y = -dx * r0

    # Control point
    control_x = mid_x + offset_x
    control_y = mid_y + offset_y

    # Bezier curve parameters
    t = np.linspace(0, 1, 100)
    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * control_x + t**2 * x1
    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * control_y + t**2 * y1

    return x, y


def extract_non_zero_elements(
    matrix: np.ndarray | sp.spmatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract the non-zero elements of a matrix
    :param matrix:
    :return: rows,  cols, data
    """
    # If hamiltonian is sparse matrix, directly extract non-zero elements
    if sp.issparse(matrix):
        H_coo = matrix.tocoo()
        rows = H_coo.row
        cols = H_coo.col
        data = H_coo.data
    else:
        rows, cols = np.nonzero(matrix)
        data = matrix[rows, cols]

    return np.asarray(rows), np.asarray(cols), np.asarray(data)


def map_state_on_lattice_coord(model: Lattice, state: np.ndarray, with_identical_site: bool = True) -> np.ndarray:
    """
    map the state onto the scr
    :param model: model that generates the state
    :param state: state of the scr
    :param with_identical_site: whether to include identical sites
    :return: the 3D coordinates of the state (x-y plane is the scr plane, z is the amplitude of state)
    """
    state_lattice = []

    # Decide which lattices to embed
    if with_identical_site:
        coords = model.get_all_coords()
    else:
        coords = model.get_unique_coords()

    for coord in coords:
        x, y = coord
        idx = model.get_indices_from_coordinates(coord)
        z = state[int(idx)]
        state_lattice.append([x, y, z])

    return np.array(state_lattice)


def map_state_on_lattice_matrix(model: Lattice, state: np.ndarray) -> np.ndarray:
    state_coord = map_state_on_lattice_coord(model, state, with_identical_site=True)
    x_min = state_coord[:, 0].min()
    x_max = state_coord[:, 0].max()
    y_min = state_coord[:, 1].min()
    y_max = state_coord[:, 1].max()

    x_range = int(x_max - x_min + 1)
    y_range = int(y_max - y_min + 1)

    # Note that dimensions are swapped here, matrix size is (y_range, x_range)
    state_matrix = np.full((y_range, x_range), np.nan)

    for coord in state_coord:
        x_idx = int(coord[0] - x_min)
        y_idx = int(coord[1] - y_min)
        # Matrix index is [y_idx, x_idx]
        state_matrix[y_idx, x_idx] = coord[2]

    return state_matrix


def map_curve_on_grid(x, y, curve_func: callable, k: float = 0.5):
    """
    Map curve onto grid, with precision dynamically adjusted based on curve function gradient
    :param x: x grid
    :param y: y grid
    :param curve_func: Function representing curve equation f(x, y) = 0
    :param k: Dynamic adjustment constant factor
    :return: Curve mask
    """
    x0 = np.asarray(list(set(x)))
    y0 = np.asarray(list(set(y)))

    dense_x = np.linspace(x0[0], x0[-1], len(x0) * 10)
    dense_y = np.linspace(y0[0], y0[-1], len(y0) * 10)
    dense_x, dense_y = np.meshgrid(dense_x, dense_y)

    # Evaluate curve function values on dense grid
    curve_values = curve_func(dense_x, dense_y)

    # Calculate grid spacing
    dx = dense_x[0, 1] - dense_x[0, 0]
    dy = dense_y[1, 0] - dense_y[0, 0]

    dx0 = x0[1] - x0[0]
    dy0 = y0[1] - y0[0]
    dr = np.abs(0.5 * np.min([dx0, dy0]))

    # Calculate gradient of curve function
    grad_y, grad_x = np.gradient(curve_values, dy, dx)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # Calculate dynamically adjusted precision threshold
    precision = grad_mag * np.min([dx, dy]) * k

    # Find approximate points satisfying curve equation
    dense_mask = np.abs(curve_values) < precision
    dense_coords = np.array([dense_x[dense_mask], dense_y[dense_mask]]).T

    # Create mask on original grid by finding nearest points in dense grid
    mask = np.zeros_like(x, dtype=bool)

    for coord in dense_coords:
        diff = np.sqrt((x - coord[0]) ** 2 + (y - coord[1]) ** 2)
        check = diff < dr
        if np.sum(check) == 0:
            continue
        closest_idx = np.unravel_index(np.argmin(diff), diff.shape)
        mask[closest_idx] = True

    return mask


def nan_none_filter(x, y, z):
    # Filter out the values where z is NaN or None
    valid_mask = ~np.isnan(z)
    x_filtered = x[valid_mask]
    y_filtered = y[valid_mask]
    z_filtered = z[valid_mask]
    return x_filtered, y_filtered, z_filtered
