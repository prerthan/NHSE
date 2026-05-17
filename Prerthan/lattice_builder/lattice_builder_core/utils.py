"""
Utility functions for data type conversion and validation.

This module provides utility functions for:
- Ensuring input data is iterable and converting to appropriate iterable types
- Converting input data to corresponding types: IndicesType, CoordsType or CoordType
"""

from typing import Any, Literal, Union

import numpy as np

from ..data_type.data_type_management import Coord, Index


def ensure_iterable(input_data, target_shape: Literal["Indices", "Coords", "Nodes"]) -> Union[np.ndarray, Any]:
    """
    Ensure input data is iterable and convert to appropriate iterable type.

    Parameters:
    - input_data: Can be list, tuple, set, or np.ndarray
    - target_shape: Target type ["Indices", "Coords", "Nodes"]

    Returns:
    - np.ndarray or converted data based on target_shape
    """
    # Check if it's a set
    if isinstance(input_data, set):
        input_data = list(input_data)

    # Convert to NumPy array
    input_data = np.asarray(input_data)
    dim = input_data.ndim

    if target_shape == "Indices":
        if dim == 0:
            return input_data.reshape(
                1,
            )
        elif dim == 1:
            return input_data  # Return IndicesType

    elif target_shape == "Coords":
        return input_data.reshape(-1, 2)

    elif target_shape == "Nodes":
        if dim == 0:
            return input_data.item()
        elif dim == 1:
            return list(input_data)

    return input_data


def ensure_type_conversion(
    input_data: Any, target_dtype: Literal["auto", "index", "coord"] = "auto"
) -> Union[list[Index], list[Coord], Coord]:
    """
    Convert input data to corresponding type: IndicesType, CoordsType or CoordType.

    Parameters:
    - input_data: Can be list or np.ndarray
    - target_dtype: Specify conversion type.

      * 'auto'  – automatic detection
      * 'index' – force index conversion
      * 'coord' – force coordinate conversion

    Returns:
    - IndicesType, CoordsType or single CoordType
    """
    # Convert input to NumPy array
    input_data = np.asarray(input_data)

    # Decide conversion method based on target_dtype
    if target_dtype == "auto":
        # Automatic type detection
        if input_data.dtype in [int, np.int32, np.int64]:
            # Integer type, convert to index
            if input_data.ndim == 1:
                return tuple(map(int, input_data))  # Single CoordType
            else:
                return [tuple(map(int, row)) for row in input_data]  # IndicesType list
        elif input_data.dtype in [float, np.float32, np.float64]:
            # Float type, convert to coordinates
            if input_data.ndim == 1:
                return tuple(map(float, input_data))  # Single CoordType
            else:
                return [tuple(map(float, row)) for row in input_data]  # CoordsType list
        else:
            raise TypeError("Cannot automatically identify input data type.")

    elif target_dtype == "index":
        # Force conversion to index
        if input_data.ndim == 1:
            return tuple(map(int, input_data))  # Single index
        else:
            raise TypeError("Input data cannot be converted to IndicesType.")

    elif target_dtype == "coord":
        # Force conversion to coordinates
        if input_data.ndim == 1:
            return tuple(map(float, input_data))  # Single coordinate
        else:
            raise TypeError("Input data cannot be converted to CoordsType.")

    else:
        raise ValueError("Invalid target_dtype parameter.")
