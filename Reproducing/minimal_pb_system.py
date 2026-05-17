"""
Minimal PB System Analysis

This script analyzes the eigenspectrum of a PB system using
topological graph models and visualizes the results in the complex plane.
"""

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from lattice_builder.models import TGMLattice
from topological_graph_model import TGM, Iface
from tqdm import tqdm

# =============================================================================
# Utility Functions
# =============================================================================


def compute_lambda(p, E, Lv, alpha_h):
    """
    Compute theoretical eigenvalues for the transfer matrix (lambda_p).

    Parameters
    ----------
    p : array_like
        Momentum values.
    E : complex
        Energy value.
    Lv : int
        Lattice size in vertical direction.
    alpha_h : float
        Non-reciprocal hopping strength.

    Returns
    -------
    np.ndarray
        Concatenated lambda_plus and lambda_minus values.
    """
    cos_term = 2 * np.cos(p * np.pi / (Lv + 1))
    base = E - cos_term
    discriminant = np.complex128(base**2 - 4)
    sqrt_term = np.sqrt(discriminant)
    lambda_plus = np.exp(alpha_h) * (base + sqrt_term) / 2
    lambda_minus = np.exp(alpha_h) * (base - sqrt_term) / 2
    return np.concatenate([lambda_plus, lambda_minus])


def compute_lambda_vectorized(p_values, E_grid, Lv, alpha_h):
    """
    Vectorized computation of theoretical eigenvalues for the transfer matrix.

    Parameters
    ----------
    p_values : np.ndarray
        Array of momentum values, shape (n_p,).
    E_grid : np.ndarray
        Grid of energy values, shape (n_real, n_imag).
    Lv : int
        Lattice size in vertical direction.
    alpha_h : float
        Non-reciprocal hopping strength.

    Returns
    -------
    np.ndarray
        Lambda values, shape (n_real, n_imag, 2*n_p).
    """
    # Reshape for broadcasting: p_values -> (1, 1, n_p)
    p_broadcast = p_values.reshape(1, 1, -1)

    # Reshape E_grid for broadcasting: E_grid -> (n_real, n_imag, 1)
    E_broadcast = E_grid[:, :, np.newaxis]

    # Compute cos term with broadcasting
    cos_term = 2 * np.cos(p_broadcast * np.pi / (Lv + 1))

    # Compute base term with broadcasting
    base = E_broadcast - cos_term

    # Compute discriminant and sqrt term
    discriminant = base**2 - 4
    sqrt_term = np.sqrt(discriminant.astype(np.complex128))

    # Compute lambda values
    exp_factor = np.exp(alpha_h)
    lambda_plus = exp_factor * (base + sqrt_term) / 2
    lambda_minus = exp_factor * (base - sqrt_term) / 2

    # Concatenate along the last axis
    lambda_all = np.concatenate([lambda_plus, lambda_minus], axis=-1)

    return lambda_all


def calculate_ratio_vectorized(lambda_array):
    """
    Vectorized calculation of ratio for arrays of lambda values.

    Parameters
    ----------
    lambda_array : np.ndarray
        Array of lambda values, shape (..., n_lambda).

    Returns
    -------
    np.ndarray
        Array of ratio values, shape (...).
    """
    # Compute absolute values
    abs_lambda = np.abs(lambda_array)

    # Count elements with |lambda| > 1 and |lambda| < 1
    a = np.sum(abs_lambda > 1, axis=-1)
    b = np.sum(abs_lambda < 1, axis=-1)

    # Handle division by zero
    mask_zero = (a == 0) | (b == 0)

    # Compute ratios
    ratio = np.minimum(a / np.maximum(b, 1), b / np.maximum(a, 1))
    ratio = np.minimum(ratio, 1.0)

    # Set ratio to 0 where division by zero would occur
    ratio[mask_zero] = 0.0

    return ratio


def compute_ratio_grid_vectorized(E_grid, p_values, L, alpha):
    """
    Compute ratio values for a grid of energies using vectorized operations.

    Parameters
    ----------
    E_grid : np.ndarray
        Grid of complex energy values, shape (n_real, n_imag).
    p_values : np.ndarray
        Array of momentum values.
    L : int
        Lattice size parameter.
    alpha : float
        Non-reciprocal hopping strength.

    Returns
    -------
    np.ndarray
        Grid of ratio values, shape (n_real, n_imag).
    """
    # Compute lambda values for all grid points at once
    lambda_grid = compute_lambda_vectorized(p_values, E_grid, L, alpha)

    # Compute ratios for all grid points at once
    ratio_grid = calculate_ratio_vectorized(lambda_grid)

    return ratio_grid


def calculate_ratio(arr):
    """
    Calculate ratio of complex array elements with |z| > 1 vs |z| < 1.

    Parameters
    ----------
    arr : np.ndarray
        Complex array.

    Returns
    -------
    float
        Ratio value (always <= 1).
    """
    abs_arr = np.abs(arr)
    a = np.sum(abs_arr > 1)
    b = np.sum(abs_arr < 1)

    # Avoid division by zero
    if a == 0 or b == 0:
        return 0.0

    # Calculate ratio and ensure it's less than 1
    ratio = min(a / b, b / a)
    return min(ratio, 1.0)


def compute_eigensystem(matrix):
    """
    Compute eigenvalues and left/right eigenvectors of a non-Hermitian matrix.

    This function assumes the input matrix is diagonalizable and ensures
    biorthogonal normalization conditions.

    Parameters
    ----------
    matrix : array_like
        Input non-Hermitian square matrix (n x n).

    Returns
    -------
    tuple
        eigenvalues : np.ndarray
            Array of eigenvalues (n,).
        right_eigenvectors : np.ndarray
            Right eigenvector matrix (n x n), each column is a right eigenvector.
            Satisfies A @ R = R @ diag(eigenvalues).
        left_eigenvectors : np.ndarray
            Left eigenvector matrix (n x n), each column is a left eigenvector.
            Satisfies L^H @ A = diag(eigenvalues) @ L^H and L^H @ R = I.

    Raises
    ------
    ValueError
        If input matrix is not square, or if the right eigenvector matrix
        is singular (indicating the original matrix is defective or
        numerically unstable).
    """
    # Ensure input is complex numpy array
    matrix = np.asarray(matrix, dtype=np.complex128)

    # Check if matrix is square
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Input must be a square matrix.")

    eigenvalues, right_eigenvectors = np.linalg.eig(matrix)

    try:
        R_inv = np.linalg.inv(right_eigenvectors)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Right eigenvector matrix is singular. This may indicate that "
            "the input matrix is defective (non-diagonalizable) or "
            "numerically unstable. Cannot compute left eigenvectors via "
            "inv(R)^H method."
        )

    left_eigenvectors = R_inv.conj().T

    return eigenvalues, right_eigenvectors, left_eigenvectors


# =============================================================================
# Visualization Functions
# =============================================================================


def plot_spectrum_complex(
    spectrum: np.ndarray,
    l2_norms: np.ndarray,
    ratios: np.ndarray,
    L: int,
    alpha: float,
    *,
    cmap: str = "viridis",
    grid_resolution: int = 1000,
):
    """
    Plot the spectrum in the complex plane with ratio=0 regions highlighted.

    Each eigen-energy point is coloured according to its associated L2 norm and
    regions where ratio equals zero are highlighted with a light green overlay.

    Parameters
    ----------
    spectrum : np.ndarray
        One-dimensional array of complex eigen-energies.
    l2_norms : np.ndarray
        One-dimensional array of L2 norms associated with spectrum.
    ratios : np.ndarray
        One-dimensional array of ratio values associated with spectrum.
    L : int
        Lattice size parameter.
    alpha : float
        Non-reciprocal hopping strength.
    cmap : str, optional
        Matplotlib colormap name used for the scatter plot. Default is 'viridis'.
    grid_resolution : int, optional
        Resolution of the grid for computing ratio=0 regions. Default is 1000.

    Returns
    -------
    tuple
        fig : matplotlib.figure.Figure
            Figure instance containing the plot.
        ax : matplotlib.axes.Axes
            Axes instance of the plot.
    """
    # Ensure numpy arrays with correct dtype
    spectrum_arr = np.asarray(spectrum, dtype=np.complex128)
    l2_arr = np.asarray(l2_norms, dtype=np.float64)
    ratios_arr = np.asarray(ratios, dtype=np.float64)

    # Determine the plotting range based on spectrum
    real_min, real_max = spectrum_arr.real.min(), spectrum_arr.real.max()
    imag_min, imag_max = spectrum_arr.imag.min(), spectrum_arr.imag.max()

    # Add some padding to the range
    real_range = real_max - real_min
    imag_range = imag_max - imag_min
    padding = 0.1
    real_min -= padding * real_range
    real_max += padding * real_range
    imag_min -= padding * imag_range
    imag_max += padding * imag_range

    # Create a grid for computing ratio values
    real_grid = np.linspace(real_min, real_max, grid_resolution)
    imag_grid = np.linspace(imag_min, imag_max, grid_resolution)
    Real, Imag = np.meshgrid(real_grid, imag_grid)
    E_grid = Real + 1j * Imag

    # Compute ratio for each grid point using vectorized operations
    p_values = np.arange(1, L + 1)

    print("Computing ratio values for grid points (vectorized)...")
    ratio_grid = compute_ratio_grid_vectorized(E_grid, p_values, L, alpha)

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot ratio=0 regions with green overlay
    mask_ratio_zero = np.isclose(ratio_grid, 0.0, atol=1e-6)
    contour_set = None
    if mask_ratio_zero.any():
        contour_set = ax.contourf(
            Real,
            Imag,
            mask_ratio_zero.astype(int),
            levels=[0.5, 1.5],
            colors=["green"],
            alpha=0.3,
        )

    # Scatter plot for all eigen-energies
    norm = mcolors.Normalize(vmin=l2_arr.min(), vmax=l2_arr.max())
    scatter = ax.scatter(
        spectrum_arr.real,
        spectrum_arr.imag,
        c=l2_arr,
        cmap=cmap,
        norm=norm,
        s=40,
        edgecolors="black",
        linewidth=0.5,
        label="Spectrum",
        zorder=5,
    )

    # Add colorbar
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("L2 Norm", fontsize=12)

    # Customize axes
    ax.set_xlabel("Re(E)", fontsize=12)
    ax.set_ylabel("Im(E)", fontsize=12)
    # ax.set_title("Spectrum in Complex Plane with ratio=0 Regions", fontsize=14)
    ax.grid(True, alpha=0.3)

    # Create custom legend including ratio=0 regions
    legend_elements = [scatter]
    legend_labels = ["Spectrum"]

    if contour_set is not None:
        # Create a custom patch for the ratio=0 regions
        ratio_zero_patch = mpatches.Patch(
            color="green", alpha=0.3, label="ratio = 0 regions"
        )
        legend_elements.append(ratio_zero_patch)
        legend_labels.append("ratio = 0 regions")

    ax.legend(legend_elements, legend_labels)

    return fig, ax


# =============================================================================
# Main Computation
# =============================================================================


def main():
    """Main computation and analysis routine."""

    # System parameters
    L0 = 30  # Lattice size for node 0
    L = 30  # Lattice size for node 1
    alpha = 1  # Non-reciprocal hopping strength

    # Create TGM abstract model
    tgm = TGM()
    n0 = tgm.create_node()
    n1 = tgm.create_node()

    # Define connections
    tgm.connect(n0, Iface.UP, n1, Iface.UP)
    tgm.connect(n0, Iface.RIGHT, n1, Iface.DOWN)

    # Create lattice model
    node_shape = {
        n0: (L0, L0),
        n1: (L0, L),
    }

    model = TGMLattice(tgm, node_shape, alpha_cap=alpha)
    model.create_lattice()
    model.compute_eigensystem()

    # Extract eigensystem
    spectrum = model.spectrum
    states = model.states
    p_values = np.arange(1, L + 1)

    # Analyze states on specific node
    node_id = "n0"
    state_on_nodes = model.parse_nodes_state()

    # Compute analysis metrics
    ratios = []
    correlations = []
    l2_norms = []

    print("Analyzing eigenspectrum...")
    for pick in tqdm(range(len(spectrum))):
        # Extract state on node
        state_on_node = np.log(np.abs(state_on_nodes[node_id][pick]) ** 2 + 1e-60)
        energy = spectrum[pick]

        # Compute theoretical lambda values
        lambda_energy = compute_lambda(p_values, energy, L, alpha)
        ratio = calculate_ratio(lambda_energy)

        # Compute diagonal correlations
        diag1 = np.diagonal(state_on_node, offset=1)
        diag_neg1 = np.diagonal(state_on_node, offset=-1)

        l2_norm = np.linalg.norm(diag1 - diag_neg1)
        correlation = np.corrcoef(diag1, diag_neg1)[0, 1]

        # Store results
        ratios.append(ratio)
        correlations.append(correlation)
        l2_norms.append(l2_norm)

    # Visualize results
    fig, ax = plot_spectrum_complex(
        np.array(spectrum), np.array(l2_norms), np.array(ratios), L, alpha
    )
    plt.savefig("output/ratio_vs_l2_norm.pdf", bbox_inches="tight")


# =============================================================================
# Script Entry Point
# =============================================================================

if __name__ == "__main__":
    main()
