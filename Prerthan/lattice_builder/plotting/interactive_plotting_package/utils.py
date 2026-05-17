# interactive_plotting_package/utils.py

import socket
import numpy as np
from typing import Union, List


def get_free_port() -> int:
    """
    Get a random available port number.

    Uses a socket to bind to port 0, which automatically assigns
    an available port, then returns that port number.

    Returns
    -------
    int
        Available port number.

    Examples
    --------
    >>> port = get_free_port()
    >>> print(f"Available port: {port}")
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def get_indices_from_values(
    array: np.ndarray,
    target_values: Union[float, complex, List[Union[float, complex]], np.ndarray],
) -> np.ndarray:
    """
    Find indices of array elements that match target values.

    Uses numpy.isclose for floating-point comparison to handle
    numerical precision issues.

    Parameters
    ----------
    array : np.ndarray
        Array to search in.
    target_values : float, complex, list, or np.ndarray
        Value(s) to search for. If not iterable, will be converted to a list.

    Returns
    -------
    np.ndarray
        Array of indices where matches were found.

    Examples
    --------
    >>> arr = np.array([1.0, 2.0, 3.0, 2.0])
    >>> indices = get_indices_from_values(arr, 2.0)
    >>> print(indices)  # [1, 3]

    >>> indices = get_indices_from_values(arr, [1.0, 3.0])
    >>> print(indices)  # [0, 2]
    """
    # Convert target_values to a list if it's not iterable
    if not isinstance(target_values, (list, tuple, np.ndarray)):
        target_values = [target_values]

    # Use np.isclose to compare each target value and combine results
    mask = np.any([np.isclose(array, value) for value in target_values], axis=0)

    # Find matching indices
    indices = np.where(mask)[0]

    return indices
