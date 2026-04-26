"""Stacked area FCOD plot for single feature with optional density."""

import warnings
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.fcod.plots._outcomes_taxonomy import OUTCOME_LABELS_SHORT, detect_outcomes


def plot_stacked_fcod(
    fcod_result: dict[str, object],
    *,
    outcomes: list[str] | None = None,
    ax: plt.Axes | None = None,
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
    density_color: str = "#888888",
    density_alpha: float = 0.5,
    density_height: float = 0.12,
    n_density_bins: int = 30,
) -> plt.Axes | tuple[plt.Axes, plt.Axes]:
    """Plot stacked area chart of outcome FCODs.

    Parameters:
        fcod_result: Result from ``compute_fcod_*``.
        outcomes: Outcome keys to stack. Auto-detected if omitted.
        ax: Matplotlib axes to plot onto.
        colors: Outcome color mapping.
        labels: Outcome legend labels.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Plot title.
        legend_loc: Legend location string.
        figsize: Figure size.
        show_density: Show density subplot.
        density_type: Density type: "histogram" or "rug".
        feature_values: Raw feature values. Required if ``show_density=True``.
        density_color: Density color.
        density_alpha: Density opacity.
        density_height: Relative height of density subplot.
        n_density_bins: Histogram bins.

    Returns:
        The main axes, or ``(main_ax, density_ax)`` if histogram density.
    """
    if show_density and feature_values is None:
        raise ValueError("feature_values must be provided when show_density=True")

    if figsize is None:
        figsize = (8, 5)

    # Create figure and axes
    if ax is None:
        fig = plt.figure(figsize=figsize)
    else:
        fig = ax.figure

    has_density_hist = show_density and density_type == "histogram"

    if density_height is None:
        density_height = 0.12

    if has_density_hist:
        gs = fig.add_gridspec(
            nrows=2,
            ncols=1,
            height_ratios=[1 - density_height, density_height],
            hspace=0.05,
        )
        ax_main = fig.add_subplot(gs[0])
        ax_density = fig.add_subplot(gs[1], sharex=ax_main)
    else:
        ax_main = fig.add_subplot(111) if ax is None else ax
        ax_density = None

    # Auto-detect outcomes
    if outcomes is None:
        outcomes = detect_outcomes(fcod_result)
    filtered_outcomes = [o for o in outcomes if o in fcod_result]

    if labels is None:
        labels = OUTCOME_LABELS_SHORT
    if colors is None:
        from conformalpy.fcod.plots._outcomes_taxonomy import OUTCOME_COLORS

        colors = OUTCOME_COLORS

    grid = np.asarray(fcod_result["grid"])

    # Stack outcomes
    y_stack = np.vstack([fcod_result[o] for o in filtered_outcomes])

    ax_main.stackplot(
        grid,
        y_stack,
        labels=[labels.get(o, o) for o in filtered_outcomes],
        colors=[colors.get(o, "#333333") for o in filtered_outcomes],
        alpha=0.8,
    )

    if has_density_hist:
        ax_density.hist(
            np.asarray(feature_values),
            bins=n_density_bins,
            range=(float(grid.min()), float(grid.max())),
            color=density_color,
            alpha=density_alpha,
            edgecolor="white",
            linewidth=0.5,
        )
        ax_density.set_ylabel("Count", fontsize=9)
        ax_density.tick_params(axis="y", labelsize=8)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    elif show_density and density_type == "rug":
        warnings.warn("Rug plots deprecated", DeprecationWarning, stacklevel=2)

    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")
    if ylabel is None:
        ylabel = "Proportion"
    if title is None:
        title = f"Outcome Distribution: {xlabel}"

    if has_density_hist:
        ax_density.set_xlabel(xlabel)
    else:
        ax_main.set_xlabel(xlabel)

    ax_main.set_ylabel(ylabel)
    ax_main.set_title(title)
    ax_main.legend(loc=legend_loc)
    ax_main.set_ylim(0, 1)
    ax_main.set_xlim(grid.min(), grid.max())
    ax_main.grid(True, alpha=0.3)

    if ax_density is not None:
        return ax_main, ax_density

    return ax_main
