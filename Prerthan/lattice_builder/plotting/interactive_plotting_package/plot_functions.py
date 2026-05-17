import plotly.express as px
import plotly.graph_objects as go
import numpy as np


def plot_spectrum(spectrum: np.ndarray, fontsize: int = 20) -> go.Figure:
    """
    Plot the energy spectrum using Plotly.

    Creates either a scatter plot for real spectra (energy vs index) or
    a complex plane plot for complex spectra (real vs imaginary parts).

    Parameters
    ----------
    spectrum : np.ndarray
        Array of eigenvalues, can be real or complex.
    fontsize : int, default=20
        Font size for plot labels and titles.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure object containing the spectrum visualization.

    Examples
    --------
    >>> spectrum = np.array([1.0, 2.0, 3.0])
    >>> fig = plot_spectrum(spectrum)
    """
    # Check if the spectrum is real or complex
    if np.allclose(np.imag(spectrum), 0):
        # Real spectrum: plot energy vs index
        fig = px.scatter(
            x=np.arange(len(spectrum)),
            y=spectrum.real,
            labels={"x": "Index", "y": "Energy"},
        )
        fig.update_layout(
            xaxis_title="Index",
            yaxis_title="Energy",
            width=600,
            height=600,
            font=dict(size=fontsize),
        )
    else:
        # Complex spectrum: plot in complex plane
        fig = px.scatter(
            x=spectrum.real,
            y=spectrum.imag,
            labels={"x": "Re(E)", "y": "Im(E)"},
            hover_data={"index": np.arange(len(spectrum))},
        )
        fig.update_layout(
            xaxis_title="Re(E)",
            yaxis_title="Im(E)",
            width=600,
            height=600,
            font=dict(size=fontsize),
        )

    # Add hover information
    fig.update_traces(hovertemplate="<b>Index:</b> %{pointNumber}<br>" + "<b>Energy:</b> %{y}<br>" + "<extra></extra>")

    return fig


def default_plot_method(state: np.ndarray, xaxis_title: str = "Position", yaxis_title: str = "|ψ|²") -> go.Figure:
    """
    Default plotting method for eigenstates.

    Creates a line plot of the eigenstate probability density.

    Parameters
    ----------
    state : np.ndarray
        1D array representing the eigenstate or probability density.
    xaxis_title : str, default='Position'
        Label for the x-axis.
    yaxis_title : str, default='|ψ|²'
        Label for the y-axis.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure object containing the state visualization.

    Examples
    --------
    >>> state = np.random.random(100)
    >>> fig = default_plot_method(state)
    """
    fig = px.line(
        x=np.arange(len(state)),
        y=np.real(state),
        labels={"x": xaxis_title, "y": yaxis_title},
    )
    fig.update_layout(
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        width=700,
        height=700,
        showlegend=False,
    )

    # Improve line appearance
    fig.update_traces(
        line=dict(width=2),
        hovertemplate="<b>Position:</b> %{x}<br>" + f"<b>{yaxis_title}:</b> %{{y:.4f}}<br>" + "<extra></extra>",
    )

    return fig
