"""Layout helpers for conformal prediction visualizations.

This module provides shared layout and axes management functions to eliminate
code duplication in fcod/plots.py and plots/*.py.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec


def get_or_create_axes(
    ax: Optional[Axes] = None, 
    figsize: Tuple[float, float] = (6, 4)
) -> Tuple[Figure, Axes]:
    """Get the provided axes or create a new figure and axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        The axes to use. If None, a new figure and axes are created.
    figsize : tuple of float, default=(6, 4)
        The figure size (width, height) in inches if a new figure is created.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def make_density_gridspec(
    fig: Figure, 
    density_height: Union[float, int], 
    std_height: Optional[Union[float, int]] = None
) -> GridSpec:
    """Create a gridspec for plots with a density panel.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to add the gridspec to.
    density_height : float or int
        Height of the density panel (typically 1-3).
    std_height : float or int, optional
        Height of the standard panel. If None, uses the remaining space.

    Returns
    -------
    gridspec : matplotlib.gridspec.GridSpec
        A gridspec with two rows: density panel and standard panel.
    """
    if std_height is None:
        # Use the remaining vertical space
        height_ratios = [density_height, 1]
    else:
        height_ratios = [density_height, std_height]
    
    return fig.add_gridspec(2, 1, height_ratios=height_ratios, hspace=0.1)


def apply_common_labels(
    ax: Axes,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    legend_loc: Optional[str] = None,
) -> None:
    """Apply common labels and formatting to an axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to format.
    xlabel : str, optional
        The x-axis label.
    ylabel : str, optional
        The y-axis label.
    title : str, optional
        The plot title.
    legend_loc : str, optional
        The legend location. If provided, the legend is drawn at this location.
    """
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if legend_loc is not None:
        ax.legend(loc=legend_loc)