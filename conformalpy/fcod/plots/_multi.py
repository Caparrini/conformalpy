"""Multi-feature and interaction FCOD plots.

This module provides grid-based FCOD visualizations for multiple features
and 2D interaction heatmaps.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.fcod.plots._curves import plot_fcod as _plot_single_fcod
from conformalpy.plots._layout import get_or_create_axes
from conformalpy.plots._outcomes_taxonomy import OUTCOME_LABELS


def plot_multi_feature_fcod(
    fcod_results: dict[str, dict[str, object]],
    *,
    outcomes: list[str] | None = None,
    n_cols: int = 2,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    figsize_per_plot: tuple[float, float] | None = None,
    share_y: bool = False,
) -> tuple[plt.Figure, np.ndarray]:
    """Create a grid of FCOD plots for multiple features.

    Parameters
    ----------
    fcod_results : dict
        Mapping feature names to FCOD result dicts.
    outcomes : list of str, optional
        Outcome keys to show.
    n_cols : int, default=2
        Number of columns in the grid.
    show_ci : bool, default=True
        Show confidence bands.
    ci_alpha : float, default=0.2
        Band opacity.
    figsize_per_plot : tuple of float, optional
        Size of each subplot.
    share_y : bool, default=False
        Share y-axis across all subplots.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : numpy.ndarray
        Array of axes objects.
    """
    if figsize_per_plot is None:
        figsize_per_plot = (5, 4)

    n_features = len(fcod_results)
    n_rows = int(np.ceil(n_features / n_cols))

    figsize = (figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharey=share_y)

    if n_features == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (feature_name, fcod) in enumerate(fcod_results.items()):
        ax = axes[i]
        _fig, ax = _plot_single_fcod(
            fcod,
            outcomes=outcomes,
            ax=ax,
            show_ci=show_ci,
            ci_alpha=ci_alpha,
            title=feature_name,
            xlabel=feature_name,
            legend_loc="upper right" if i == 0 else None,
        )

        if i > 0:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()

    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig, axes


def plot_interaction_fcod(
    interaction_result: dict,
    *,
    ax: plt.Axes | None = None,
    cmap: str = "RdYlGn",
    vmin: float = 0,
    vmax: float = 1,
    feature_name_x: str | None = None,
    feature_name_y: str | None = None,
    title: str | None = None,
    colorbar_label: str = "Proportion",
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot 2D interaction FCOD as a heatmap.

    Parameters
    ----------
    interaction_result : dict
        Result from compute_interaction_fcod.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    cmap : str, default="RdYlGn"
        Colormap for the heatmap.
    vmin : float, default=0
        Minimum value for colormap.
    vmax : float, default=1
        Maximum value for colormap.
    feature_name_x : str, optional
        X-axis feature name.
    feature_name_y : str, optional
        Y-axis feature name.
    title : str, optional
        Plot title.
    colorbar_label : str, default="Proportion"
        Label for the colorbar.
    figsize : tuple of float, optional
        Figure size.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    if figsize is None:
        figsize = (7, 6)

    fig, ax_main = get_or_create_axes(ax, figsize)

    grid1 = interaction_result["grid1"]
    grid2 = interaction_result["grid2"]
    values = interaction_result["values"]
    outcome = interaction_result.get("outcome", "")

    X, Y = np.meshgrid(grid1, grid2)

    im = ax_main.pcolormesh(X, Y, values.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")

    cbar = plt.colorbar(im, ax=ax_main)
    cbar.set_label(colorbar_label)

    if feature_name_x is None:
        feature_name_x = "Feature 1"
    if feature_name_y is None:
        feature_name_y = "Feature 2"
    ax_main.set_xlabel(feature_name_x)
    ax_main.set_ylabel(feature_name_y)

    if title is None:
        outcome_label = OUTCOME_LABELS.get(outcome, outcome)
        title = f"Interaction FCOD: {outcome_label}"
    ax_main.set_title(title)

    return fig, ax_main
