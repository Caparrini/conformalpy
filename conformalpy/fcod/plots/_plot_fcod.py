"""Plot Feature-Conditioned Outcome Distribution curves.

Provides the main `plot_fcod` function for visualizing FCOD curves with
confidence intervals, density histograms, and multi-feature layouts.
"""

import warnings
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.fcod.plots._density import draw_density_histogram
from conformalpy.fcod.plots._layout import apply_common_labels, make_density_gridspec
from conformalpy.fcod.plots._outcomes_taxonomy import OUTCOME_LABELS, detect_outcomes

DEFAULT_DENSITY_COLOR = "#888888"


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
    density_color: str = DEFAULT_DENSITY_COLOR,
    density_alpha: float = 0.5,
    density_height: float = 0.12,
    n_density_bins: int = 30,
    std_height: float | None = None,
    show_legend: bool = True,
) -> plt.Axes | tuple[plt.Axes, plt.Axes] | plt.Figure:
    """Plot FCOD curves for a single feature.

    Parameters:
        fcod_result: Result from ``compute_fcod_*``. Must have ``"grid"``
            and outcome keys (``"SC"``, ``"SI"``, ``"TS"``, etc.).
        outcomes: Outcome keys to plot. Auto-detected from ``fcod_result`` if
            omitted.
        ax: Matplotlib axes to plot onto. Creates a new figure if ``None``.
        show_ci: Plot confidence interval bands when available.
        ci_alpha: Opacity of CI bands.
        colors: Outcome color mapping.
        labels: Outcome legend labels.
        linewidth: Line width.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Plot title.
        legend_loc: Legend location string.
        figsize: Figure size.
        show_density: Show data density subplot.
        density_type: Density subplot type.
        feature_values: Raw feature values for density visualization.
            Must be set if ``show_density=True``.
        density_color: Density bar color.
        density_alpha: Density bar opacity.
        density_height: Relative height of density subplot.
        n_density_bins: Histogram bins.
        std_height: Relative height of std subplot (class-split mode only).
        show_legend: Whether to show legend.

    Returns:
        The main axes, or ``(main_ax, density_ax)`` if density subplot
        was created, or a Figure if in class-split mode.
    """
    has_std = std_height is not None and std_height > 0

    if show_density:
        if feature_values is None:
            raise ValueError("feature_values must be provided when show_density=True")
        if density_type == "histogram" and not has_std:
            warnings.warn("std support is removed", UserWarning, stacklevel=2)

    # Auto-detect outcomes
    if outcomes is None:
        outcomes = detect_outcomes(fcod_result)

    filtered_outcomes = [o for o in outcomes if o in fcod_result]
    if not filtered_outcomes:
        raise ValueError("No outcome keys found in fcod_result")

    # Default labels and colors
    if labels is None:
        labels = OUTCOME_LABELS
    if colors is None:
        from conformalpy.fcod.plots._outcomes_taxonomy import OUTCOME_COLORS

        colors = OUTCOME_COLORS

    grid = np.asarray(fcod_result["grid"])
    x_min, x_max = float(grid.min()), float(grid.max())

    fig: plt.Figure
    ax_main: plt.Axes

    # Create axes
    if ax is not None:
        fig = ax.figure
        ax_main = ax
        density_ax = None
    else:
        fig, ax_main = plt.subplots(figsize=figsize)
        density_ax = None

    # Plot outcome curves
    for outcome in filtered_outcomes:
        y_values = np.asarray(fcod_result[outcome])
        if not show_ci:
            ci_lower = None
            ci_upper = None
        else:
            ci_lower = fcod_result.get(f"{outcome}_lower")
            ci_upper = fcod_result.get(f"{outcome}_upper")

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
        density_ax, _ = make_density_gridspec(fig, density_height=density_height)
        draw_density_histogram(
            density_ax,
            np.asarray(feature_values),
            n_bins=n_density_bins,
            xlim=(x_min, x_max),
            color=density_color,
            alpha=density_alpha,
            ylabel="Count",
        )
        ax_main.get_yaxis().tick_params(labelleft=False)

    if show_density and density_type == "rug":
        warnings.warn("Rug plots are deprecated", DeprecationWarning, stacklevel=2)

    feature_name = fcod_result.get("feature_name", str(grid[0]))
    if xlabel is None:
        xlabel = str(feature_name)

    apply_common_labels(
        ax_main,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
        legend_loc=legend_loc,
        ylim_bottom=0.0,
        xlim=(x_min, x_max),
    )
    if not show_legend:
        import contextlib

        with contextlib.suppress(AttributeError, TypeError):
            ax_main.get_legend().remove()

    if density_ax is not None:
        return ax_main, density_ax
    return ax_main
