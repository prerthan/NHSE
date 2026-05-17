import numpy as np
from typing import Union, Callable, Optional, Tuple, Any
from dash import Dash, dcc, html, Input, Output, dash
from .plot_functions import plot_spectrum, default_plot_method
from .utils import get_indices_from_values, get_free_port


class InteractiveEigensystem:
    """
    Interactive visualization class for eigensystem analysis.

    This class provides an interactive dashboard for visualizing energy spectra
    and corresponding eigenstates using Plotly and Dash.

    Parameters
    ----------
    eigenenergies : np.ndarray
        Array of complex or real eigenvalues representing the energy spectrum.
    eigenstates : np.ndarray
        2D array where each column represents an eigenstate corresponding
        to the eigenvalues. Shape should be (n_positions, n_states).
    plot_method : callable, optional
        Custom plotting function with signature plot_method(state).
        If None, uses the default plotting method.
    fontsize : int, default=20
        Font size for plot labels and titles.

    Attributes
    ----------
    spectrum : np.ndarray
        The eigenvalue spectrum.
    states : np.ndarray
        The eigenstates array.
    spectrum_type : str
        Type of spectrum, either 'real' or 'complex'.
    plot_method : callable
        Function used for plotting eigenstates.
    fontsize : int
        Font size for plots.
    app : Dash
        The Dash application instance.

    Examples
    --------
    >>> energies = np.array([1.0, 2.0, 3.0])
    >>> states = np.random.random((100, 3))
    >>> viz = InteractiveEigensystem(energies, states)
    >>> viz.run()
    """

    def __init__(
        self,
        eigenenergies: np.ndarray,
        eigenstates: np.ndarray,
        plot_method: Optional[Callable[[np.ndarray], Any]] = None,
        fontsize: int = 20,
    ) -> None:
        # Validate input dimensions
        if eigenstates.shape[1] != len(eigenenergies):
            raise ValueError(
                f"Number of eigenstates ({eigenstates.shape[1]}) must match "
                f"number of eigenvalues ({len(eigenenergies)})"
            )

        self.spectrum = np.asarray(eigenenergies)
        self.states = np.asarray(eigenstates)
        self.spectrum_type = "real" if np.allclose(np.imag(self.spectrum), 0) else "complex"

        self.plot_method = plot_method if plot_method is not None else default_plot_method
        self.fontsize = fontsize

        # Initialize Dash app
        self.app = Dash(__name__)
        self._setup_layout()
        self._add_callbacks()

    def _setup_layout(self) -> None:
        """
        Set up the Dash application layout.

        Creates a two-panel layout with spectrum visualization on the left
        and eigenstate visualization on the right.
        """
        # Create initial spectrum plot
        fig_spectrum = plot_spectrum(self.spectrum, self.fontsize)
        fig_spectrum.update_layout(clickmode="event+select")

        # Create initial state plot (average of all states)
        initial_state = np.mean(np.abs(self.states) ** 2, axis=1)
        fig_state = self.plot_method(initial_state)

        self.app.layout = html.Div(
            [
                html.Div(
                    [
                        html.H3("Energy Spectrum", style={"text-align": "center"}),
                        dcc.Graph(id="spectrum", figure=fig_spectrum),
                    ],
                    style={
                        "width": "50%",
                        "display": "inline-block",
                        "margin": "0",
                        "vertical-align": "top",
                        "padding": "10px",
                    },
                ),
                html.Div(
                    [
                        html.H3("Eigenstate", style={"text-align": "center"}),
                        dcc.Graph(id="state", figure=fig_state),
                    ],
                    style={
                        "width": "50%",
                        "display": "inline-block",
                        "margin": "0",
                        "vertical-align": "top",
                        "padding": "10px",
                    },
                ),
            ],
            style={
                "display": "flex",
                "justify-content": "space-between",
                "gap": "10px",
                "font-family": "Arial, sans-serif",
            },
        )

    def _add_callbacks(self) -> None:
        """
        Add Dash callback functions for interactivity.

        Sets up callbacks to handle user interactions with the spectrum plot
        and update the eigenstate visualization accordingly.
        """

        @self.app.callback(
            [Output("state", "figure"), Output("spectrum", "figure")],
            [Input("spectrum", "clickData"), Input("spectrum", "selectedData")],
        )
        def update_state(click_data: dict, selected_data: dict) -> Tuple[Any, Any]:
            """
            Update eigenstate plot based on spectrum selection.

            Parameters
            ----------
            click_data : dict
                Data from single click events on the spectrum plot.
            selected_data : dict
                Data from selection events on the spectrum plot.

            Returns
            -------
            tuple
                Updated state figure and spectrum figure.
            """
            # Create base spectrum figure
            fig_spectrum = plot_spectrum(self.spectrum, self.fontsize)
            fig_spectrum.update_layout(clickmode="event+select")

            if not selected_data or not selected_data.get("points"):
                return dash.no_update, dash.no_update

            num_points = len(selected_data["points"])

            try:
                if num_points == 1:
                    # Single point selection
                    if not click_data or not click_data.get("points"):
                        return dash.no_update, dash.no_update

                    energy = self._extract_energy_from_point(click_data["points"][0])
                    indices = get_indices_from_values(self.spectrum, energy)

                    if len(indices) == 0:
                        return dash.no_update, dash.no_update

                    # Calculate probability density
                    state = np.mean(np.abs(self.states[:, indices]) ** 2, axis=1)
                    fig_state = self.plot_method(state)

                    # Highlight selected point in red
                    point_index = click_data["points"][0]["pointIndex"]
                    colors = ["red" if i == point_index else "blue" for i in range(len(self.spectrum))]
                    fig_spectrum.data[0].marker.color = colors

                    return fig_state, fig_spectrum

                elif num_points > 1:
                    # Multiple points selection
                    energies = np.array([self._extract_energy_from_point(p) for p in selected_data["points"]])

                    indices = get_indices_from_values(self.spectrum, energies)

                    if len(indices) == 0:
                        return dash.no_update, dash.no_update

                    # Calculate average probability density for selected states
                    state = np.mean(np.abs(self.states[:, indices]) ** 2, axis=1)
                    fig_state = self.plot_method(state)

                    # Add selection rectangle to spectrum plot
                    if "range" in selected_data:
                        selected_range = selected_data["range"]
                        fig_spectrum.add_shape(
                            type="rect",
                            x0=selected_range["x"][0],
                            x1=selected_range["x"][1],
                            y0=selected_range["y"][0],
                            y1=selected_range["y"][1],
                            line=dict(color="red", width=2),
                            fillcolor="rgba(255,0,0,0.1)",
                        )

                    return fig_state, fig_spectrum

            except (KeyError, IndexError, ValueError) as e:
                print(f"Error in callback: {e}")
                return dash.no_update, dash.no_update

            return dash.no_update, dash.no_update

    def _extract_energy_from_point(self, point: dict) -> Union[float, complex]:
        """
        Extract energy value from a plot point.

        Parameters
        ----------
        point : dict
            Point data from plotly click/selection event.

        Returns
        -------
        float or complex
            The energy value, real or complex depending on spectrum type.
        """
        if self.spectrum_type == "complex":
            return complex(point["x"]) + 1j * complex(point["y"])
        else:
            return float(point["y"])

    def run(self, debug: bool = True, port: Optional[int] = None) -> None:
        """
        Run the Dash application.

        Parameters
        ----------
        debug : bool, default=True
            Whether to run the app in debug mode.
        port : int, optional
            Port number to run the app on. If None, a random available
            port will be selected.

        Notes
        -----
        This method will start the Dash server and block until the
        application is terminated.
        """
        if port is None:
            port = get_free_port()

        print(f"Starting Interactive Eigensystem Viewer on port {port}")
        print(f"Open http://localhost:{port} in your browser")
        print(f"Spectrum type: {self.spectrum_type}")
        print(f"Number of states: {self.states.shape[1]}")
        print(f"State dimension: {self.states.shape[0]}")

        try:
            self.app.run(debug=debug, port=port, host="127.0.0.1")
        except Exception as e:
            print(f"Error running application: {e}")
            raise
