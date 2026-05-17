# interactive_plotting_package/__init__.py

"""
Interactive Plotting Package
============================

A Python package for interactive visualization of eigensystems.

This package provides tools for creating interactive dashboards to visualize
energy spectra and corresponding eigenstates using Plotly and Dash.

Classes
-------
InteractiveEigensystem : class
    Main class for creating interactive eigensystem visualizations.

Examples
--------
>>> import numpy as np
>>> from interactive_plotting_package import InteractiveEigensystem
>>>
>>> # Create some example data
>>> energies = np.array([1.0, 2.0, 3.0])
>>> states = np.random.random((100, 3))
>>>
>>> # Create and run the interactive visualization
>>> viz = InteractiveEigensystem(energies, states)
>>> viz.run()
"""

from .eigensystem import InteractiveEigensystem

__version__ = "0.1.0"
__all__ = ["InteractiveEigensystem"]
