"""Stacked area and bar FCOD plots.

This module provides stacked visualization of outcome FCODs with support
for both area and bar rendering modes.
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.plots._density import draw_density
from conformalpy.plots._layout import apply_common_labels, get_or_create_axes, make_density_gridspec
from conformalpy.plots._outcomes_taxonomy import (
    OUTCOME_COLORS,
    OUTCOME_LABELS_SHORT,
)
from conformalpy.plots._outcomes_taxonomy import (
    detect_outcome_keys as _detect_outcome_keys,
)

DENSITY_COLOR = "#888888"
DENSITY_ALPHA = 0.5


def plot_stacked_fcod(
    fcod_result: dict[str, object],
    *,
    outcomes: list[str] | None = None,
    ax: plt.Axes | None = None,
    kind: Literal["area", "bars"] = "area",
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend_loc: str = "upper right",
    figsize: tuple[float, float] | None = None,
    show_density: bool = False,
    density_type: Literal["histogram", "rug"] = "histogram",
    feature_values: np.ndarray | None = None,
    density_color: str = DENSITY_COLOR,
    density_alpha: float = DENSITY_ALPHA,
    density_height: float = 0.12,
    n_density_bins: int = 30,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot stacked area chart of outcome FCODs.

    Parameters
    ----------
    fcod_result : dict
        Result from ``compute_fcod_*``.
    outcomes : list of str, optional
        Outcome keys to stack. Auto-detected if omitted.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes to plot onto.
    kind : {"area", "bars"}, default="area"
        Rendering kind: "area" for stacked area, "bars" for bar chart.
    colors : dict of str->str, optional
        Outcome color mapping.
    labels : dict of str->str, optional
        Outcome legend labels.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    title : str, optional
        Plot title.
    legend_loc : str, default="upper right"
        Legend location string.
    figsize : tuple of float, optional
        Figure size.
    show_density : bool, default=False
        Show density subplot.
    density_type : {"histogram", "rug"}, default="histogram"
        Density type.
    feature_values : np.ndarray, optional
        Raw feature values. Required if ``show_density=True``.
    density_color : str, default="#888888"
        Density color.
    density_alpha : float, default=0.5
        Density opacity.
    density_height : float, default=0.12
        Relative height of density subplot.
    n_density_bins : int, default=30
        Histogram bins.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.fcod import compute_fcod
    >>> from conformalpy.fcod.plots import plot_stacked_fcod
    >>> # Generate synthetic data
    >>> X_test = np.random.randn(100, 1)
    >>> prediction_sets = [{0, 1} if x > 0 else {0} for x in X_test.flatten()]
    >>> y_true = [0 if x > 0 else 1 for x in X_test.flatten()]
    >>> # Compute FCOD
    >>> fcod = compute_fcod(X_test.flatten(), prediction_sets, y_true, n_grid=10)
    >>> # Plot stacked area
    >>> fig, ax = plot_stacked_fcod(fcod, xlabel="Feature Value", kind="area")
    """
    if show_density and feature_values is None:
        raise ValueError("feature_values must be provided when show_density=True")

    if figsize is None:
        figsize = (8, 5)

    fig, ax_main = get_or_create_axes(ax, figsize)

    if outcomes is None:
        outcomes = _detect_outcome_keys(fcod_result)

    filtered_outcomes = [o for o in outcomes if o in fcod_result]

    if labels is None:
        labels = OUTCOME_LABELS_SHORT
    if colors is None:
        colors = OUTCOME_COLORS

    grid = np.asarray(fcod_result["grid"])

    data_arrays = [np.asarray(fcod_result[o]) for o in filtered_outcomes]

    if kind == "area":
        ax_main.stackplot(
            grid,
            *data_arrays,
            labels=[labels.get(o, o) for o in filtered_outcomes],
            colors=[colors.get(o, "#333333") for o in filtered_outcomes],
            alpha=0.8,
        )
    elif kind == "bars":
        bar_width = (grid[1] - grid[0]) if len(grid) > 1 else 0.1
        for _i, (outcome, y_vals) in enumerate(zip(filtered_outcomes, data_arrays, strict=True)):
            ax_main.bar(
                grid,
                y_vals,
                width=bar_width * 0.9,
                label=labels.get(outcome, outcome),
                color=colors.get(outcome, "#333333"),
                alpha=0.8,
            )
    else:
        raise ValueError(f"kind must be 'area' or 'bars', got {kind}")

    if show_density and density_type == "histogram":
        gs = make_density_gridspec(fig, density_height=density_height)
        density_ax = fig.add_subplot(gs[0, 0])
        draw_density(
            density_ax,
            np.asarray(feature_values),
            grid,
            kind="histogram",
            color=density_color,
            alpha=density_alpha,
            n_bins=n_density_bins,
        )
        density_ax.set_ylabel("Count", fontsize=9)
        density_ax.tick_params(axis="y", labelsize=8)
        density_ax.set_xlim(grid.min(), grid.max())
        plt.setp(density_ax.get_xticklabels(), visible=False)

    elif show_density and density_type == "rug":
        draw_density(
            ax_main,
            np.asarray(feature_values),
            grid,
            kind="rug",
            color=density_color,
            alpha=density_alpha,
        )

    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")
    if ylabel is None:
        ylabel = "Proportion"
    if title is None:
        title = f"Outcome Distribution: {xlabel}"

    apply_common_labels(
        ax_main,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend_loc=legend_loc,
    )

    ax_main.set_ylim(0, 1)
    ax_main.set_xlim(grid.min(), grid.max())
    ax_main.grid(True, alpha=0.3)

    return fig, ax_main


def plot_fcod_class_column(
    ax_main: plt.Axes,
    ax_density: plt.Axes | None,
    fcod_result: dict[str, object],
    feature_values: np.ndarray | None = None,
    colors: dict[str, str] | None = None,
    outcomes: list[str] | None = None,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    show_density: bool = False,
    density_type: str = "histogram",
    density_color: str = DENSITY_COLOR,
    density_alpha: float = DENSITY_ALPHA,
    n_density_bins: int = 30,
    title: str | None = None,
    legend_loc: str | None = None,
) -> None:
    """Plot FCOD curves for a single class column.

    This is a helper function used by plot_fcod_class_split.

    Parameters
    ----------
    ax_main : matplotlib.axes.Axes
        Main axes to plot on.
    ax_density : matplotlib.axes.Axes, optional
        Density axes, if applicable.
    fcod_result : dict
        FCOD result dict.
    feature_values : np.ndarray, optional
        Feature values for density.
    colors : dict of str->str, optional
        Outcome colors.
    outcomes : list of str, optional
        Outcome keys to plot.
    show_ci : bool, default=True
        Show confidence bands.
    ci_alpha : float, default=0.2
        CI band opacity.
    show_density : bool, default=False
        Show density.
    density_type : str, default="histogram"
        Density type.
    density_color : str, default="#888888"
        Density color.
    density_alpha : float, default=0.5
        Density opacity.
    n_density_bins : int, default=30
        Histogram bins.
    title : str, optional
        Plot title.
    legend_loc : str, optional
        Legend location.
    """
    if outcomes is None:
        outcomes = _detect_outcome_keys(fcod_result)

    if colors is None:
        colors = OUTCOME_COLORS

    grid = np.asarray(fcod_result["grid"])

    for outcome in outcomes:
        if outcome not in fcod_result:
            continue
        y = np.asarray(fcod_result[outcome])
        color = colors.get(outcome, "#333333")

        ax_main.plot(grid, y, color=color, label=outcome)

        if show_ci:
            lower = fcod_result.get(f"{outcome}_lower")
            upper = fcod_result.get(f"{outcome}_upper")
            if lower is not None and upper is not None:
                ax_main.fill_between(
                    grid,
                    np.asarray(lower),
                    np.asarray(upper),
                    color=color,
                    alpha=ci_alpha,
                )

    if show_density and ax_density is not None and feature_values is not None:
        draw_density(
            ax_density,
            np.asarray(feature_values),
            grid,
            kind="histogram",
            color=density_color,
            alpha=density_alpha,
            n_bins=n_density_bins,
        )
        ax_density.set_ylabel("Count", fontsize=9)
        ax_density.tick_params(axis="y", labelsize=8)
        ax_density.set_xlim(grid.min(), grid.max())
        plt.setp(ax_density.get_xticklabels(), visible=False)

    if title:
        ax_main.set_title(title)
    if legend_loc:
        ax_main.legend(loc=legend_loc)
    ax_main.set_ylim(0, None)
    ax_main.grid(True, alpha=0.3)
