"""Layout helpers for conformal prediction visualizations.

This module provides shared layout and axes management functions to eliminate
code duplication in fcod/plots.py and plots/*.py.
"""

from __future__ import annotations

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec


def get_or_create_axes(
    ax: Axes | None = None,
    figsize: tuple[float, float] = (6, 4)
) -> tuple[Figure, Axes]:
    """Get the provided axes or create a new figure and axes.

    Parameters
    ----------
    ax : Axes | None, optional
        Existing axes to use. If None, new axes will be created.
    figsize : tuple[float, float], default (6, 4)
        Figure size if creating new axes.

    Returns
    -------
    tuple[Figure, Axes]
        Figure and axes objects.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def make_density_gridspec(
    fig: Figure,
    density_height: float | int,
    std_height: float | int | None = None
) -> GridSpec:
    """Create a gridspec for plots with a density panel.

    Parameters
    ----------
    fig : Figure
        Figure to add gridspec to.
    density_height : float | int
        Height ratio for the density panel.
    std_height : float | int | None, optional
        Height ratio for the standard panel. If None, uses 1.0.

    Returns
    -------
    GridSpec
        Configured gridspec object.
    """
    std_height = std_height or 1.0
    gs = fig.add_gridspec(
        2, 1, height_ratios=[density_height, std_height], hspace=0.05
    )
    return gs


def apply_common_labels(
    ax: Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend_loc: str | None = None,
) -> None:
    """Apply common labels and formatting to an axes.

    Parameters
    ----------
    ax : Axes
        Axes to format.
    xlabel : str | None, optional
        X-axis label.
    ylabel : str | None, optional
        Y-axis label.
    title : str | None, optional
        Plot title.
    legend_loc : str | None, optional
        Legend location.
    """
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if legend_loc:
        ax.legend(loc=legend_loc)
