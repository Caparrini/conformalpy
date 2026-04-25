"""FCOD curve plotting functions.

This module provides the main FCOD plotting functions for visualizing
Feature-Conditioned Outcome Distributions with confidence intervals
and density visualization.
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.plots._density import draw_density
from conformalpy.plots._layout import apply_common_labels, get_or_create_axes, make_density_gridspec
from conformalpy.plots._outcomes_taxonomy import (
    OUTCOME_COLORS,
    OUTCOME_LABELS,
)
from conformalpy.plots._outcomes_taxonomy import (
    detect_outcome_keys as _detect_outcome_keys,
)

DENSITY_COLOR = "#888888"
DENSITY_ALPHA = 0.5
N_DENSITY_BINS = 30


def plot_fcod(
    fcod_result: dict[str, object],
    *,
    outcomes: list[str] | None = None,
    ax: plt.Axes | None = None,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    linewidth: float = 1.5,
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
    n_density_bins: int = N_DENSITY_BINS,
    show_legend: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot FCOD curves for a single feature.

    Parameters
    ----------
    fcod_result : dict
        Result from ``compute_fcod_*``. Must have ``"grid"``
        and outcome keys (``"SC"``, ``"SI"``, ``"TS"``, etc.).
    outcomes : list of str, optional
        Outcome keys to plot. Auto-detected from ``fcod_result`` if omitted.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axes to plot onto. Creates a new figure if ``None``.
    show_ci : bool, default=True
        Plot confidence interval bands when available.
    ci_alpha : float, default=0.2
        Opacity of CI bands.
    colors : dict of str->str, optional
        Outcome color mapping.
    labels : dict of str->str, optional
        Outcome legend labels.
    linewidth : float, default=1.5
        Line width.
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
        Show data density subplot.
    density_type : {"histogram", "rug"}, default="histogram"
        Density subplot type.
    feature_values : np.ndarray, optional
        Raw feature values for density visualization.
        Must be set if ``show_density=True``.
    density_color : str, default="#888888"
        Density bar color.
    density_alpha : float, default=0.5
        Density bar opacity.
    density_height : float, default=0.12
        Relative height of density subplot.
    n_density_bins : int, default=30
        Histogram bins.
    show_legend : bool, default=True
        Whether to show legend.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The main axes object.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.fcod import compute_fcod
    >>> from conformalpy.fcod.plots import plot_fcod
    >>> # Generate synthetic data
    >>> X_test = np.random.randn(100, 1)
    >>> prediction_sets = [{0, 1} if x > 0 else {0} for x in X_test.flatten()]
    >>> y_true = [0 if x > 0 else 1 for x in X_test.flatten()]
    >>> # Compute FCOD
    >>> fcod = compute_fcod(X_test.flatten(), prediction_sets, y_true, n_grid=10)
    >>> # Plot
    >>> fig, ax = plot_fcod(fcod, xlabel="Feature Value")
    """
    if show_density and feature_values is None:
        raise ValueError("feature_values must be provided when show_density=True")

    if not outcomes:
        outcomes = _detect_outcome_keys(fcod_result)

    filtered_outcomes = [o for o in outcomes if o in fcod_result]
    if not filtered_outcomes:
        raise ValueError("No outcome keys found in fcod_result")

    if colors is None:
        colors = OUTCOME_COLORS
    if labels is None:
        labels = OUTCOME_LABELS

    grid = np.asarray(fcod_result["grid"])
    x_min, x_max = float(grid.min()), float(grid.max())

    fig, ax_main = get_or_create_axes(ax, figsize)

    density_ax = None

    for outcome in filtered_outcomes:
        y_values = np.asarray(fcod_result[outcome])
        if show_ci:
            ci_lower = fcod_result.get(f"{outcome}_lower")
            ci_upper = fcod_result.get(f"{outcome}_upper")
        else:
            ci_lower = None
            ci_upper = None

        label = labels.get(outcome, outcome)
        color = colors.get(outcome, "#333333")

        ax_main.plot(grid, y_values, color=color, label=label, linewidth=linewidth)

        if show_ci and ci_lower is not None and ci_upper is not None:
            ax_main.fill_between(
                grid,
                np.asarray(ci_lower),
                np.asarray(ci_upper),
                color=color,
                alpha=ci_alpha,
            )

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
        density_ax.set_xlim(x_min, x_max)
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

    feature_name = fcod_result.get("feature_name", str(grid[0]))
    if xlabel is None:
        xlabel = str(feature_name)

    apply_common_labels(
        ax_main,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend_loc=legend_loc if show_legend else None,
    )

    ax_main.set_ylim(bottom=0.0)
    ax_main.set_xlim(x_min, x_max)

    return fig, ax_main


def plot_model_comparison_fcod(
    fcod_results: dict[str, dict[str, object]],
    *,
    outcome: str = "SC",
    ax: plt.Axes | None = None,
    show_ci: bool = True,
    ci_alpha: float = 0.15,
    colors: dict[str, str] | None = None,
    linestyles: dict[str, str] | None = None,
    linewidth: float = 2.0,
    xlabel: str | None = None,
    title: str | None = None,
    legend_loc: str = "best",
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Compare FCODs from multiple models for a single outcome.

    Parameters
    ----------
    fcod_results : dict
        Mapping model names to FCOD result dicts.
    outcome : str, default="SC"
        Outcome key to compare (e.g. "SC", "SI").
    ax : matplotlib.axes.Axes, optional
        Axes to plot onto.
    show_ci : bool, default=True
        Show confidence bands.
    ci_alpha : float, default=0.15
        Band opacity.
    colors : dict of str->str, optional
        Model color mapping.
    linestyles : dict of str->str, optional
        Model linestyle mapping.
    linewidth : float, default=2.0
        Curve line width.
    xlabel : str, optional
        X-axis label.
    title : str, optional
        Plot title.
    legend_loc : str, default="best"
        Legend location.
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
        figsize = (8, 5)

    fig, ax_main = get_or_create_axes(ax, figsize)

    if colors is None:
        palette = plt.cm.tab10.colors
        colors = {name: palette[i % len(palette)] for i, name in enumerate(fcod_results.keys())}

    if linestyles is None:
        linestyles = {m: "-" for m in fcod_results}

    for model_name, fcod in fcod_results.items():
        color = colors.get(model_name, "#333333")
        ls = linestyles.get(model_name, "-")
        grid = np.asarray(fcod["grid"])
        values = np.asarray(fcod[outcome])

        ax_main.plot(grid, values, color=color, linestyle=ls, linewidth=linewidth, label=model_name)

        if show_ci and f"{outcome}_lower" in fcod and f"{outcome}_upper" in fcod:
                ax_main.fill_between(
                    grid,
                    np.asarray(fcod[f"{outcome}_lower"]),
                    np.asarray(fcod[f"{outcome}_upper"]),
                    color=color,
                    alpha=ci_alpha,
                )

    if xlabel is None:
        first_fcod = next(iter(fcod_results.values()))
        xlabel = str(first_fcod.get("feature_name", "Feature Value"))

    ax_main.set_xlabel(xlabel, fontsize=10)
    ax_main.set_ylabel("Proportion", fontsize=10)

    if title is None:
        title = f"Model Comparison: {outcome}"
    ax_main.set_title(title, fontsize=12)

    ax_main.legend(loc=legend_loc)
    ax_main.set_ylim(0, None)
    ax_main.grid(True, alpha=0.3)

    return fig, ax_main


def detect_outcomes(fcod_result: dict[str, object]) -> list[str]:
    """Auto-detect outcome keys from an FCOD result dict.

    Parameters
    ----------
    fcod_result : dict
        FCOD result dict.

    Returns
    -------
    list of str
        Detected outcome keys.
    """
    return _detect_outcome_keys(fcod_result)
