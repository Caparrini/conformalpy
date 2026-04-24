"""Density visualization helpers for FCOD plots.

Provides rug plots and histograms for showing data density at the margins
of FCOD plots.
"""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_DENSITY_COLOR = "#888888"
DEFAULT_DENSITY_ALPHA = 0.5
MAX_RUG_POINTS = 5000
DEFAULT_RUG_SEED = 42


def draw_density_histogram(
    ax: plt.Axes,
    feature_values: np.ndarray,
    n_bins: int,
    xlim: tuple[float, float],
    color: str = DEFAULT_DENSITY_COLOR,
    alpha: float = DEFAULT_DENSITY_ALPHA,
    ylabel: str | None = "Count",
) -> None:
    """Draw a histogram of feature values below the main FCOD plot.

    Parameters:
        ax: Axes to draw on. Should be created with sharex on parent axes.
        feature_values: Raw feature values.
        n_bins: Number of histogram bins.
        xlim: X-axis limits for the histogram.
        color: Histogram bar color.
        alpha: Histogram bar transparency.
        ylabel: Y-axis label. Pass None to hide.
    """
    if feature_values is None or len(feature_values) == 0:
        return

    x_min, x_max = xlim
    mask = (feature_values >= x_min) & (feature_values <= x_max)
    hist_values = feature_values[mask]

    ax.hist(
        hist_values,
        bins=n_bins,
        range=(x_min, x_max),
        color=color,
        alpha=alpha,
        edgecolor="white",
        linewidth=0.5,
    )

    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlim(*xlim)

    plt.setp(ax.get_xticklabels(), visible=False)


def draw_rug(
    ax: plt.Axes,
    feature_values: np.ndarray,
    xlim: tuple[float, float],
    color: str = DEFAULT_DENSITY_COLOR,
    alpha: float = DEFAULT_DENSITY_ALPHA,
) -> None:
    """Draw a rug plot at y=0 on the main axes.

    Used for showing data density without taking up extra vertical space.

    Parameters:
        ax: Axes to draw on.
        feature_values: Raw feature values (any array-like).
        xlim: (min, max) x-limits to restrict rug marks.
        color: Mug mark color.
        alpha: Mug mark opacity.
    """
    x_min, x_max = xlim
    mask = (feature_values >= x_min) & (feature_values <= x_max)
    rug_values = feature_values[mask]

    # Subsample if too many points
    if len(rug_values) > MAX_RUG_POINTS:
        rng = np.random.default_rng(DEFAULT_RUG_SEED)
        rug_values = rng.choice(rug_values, MAX_RUG_POINTS, replace=False)

    ax.plot(
        rug_values,
        np.zeros_like(rug_values),
        "|",
        color=color,
        alpha=alpha,
        markersize=8,
        markeredgewidth=0.5,
    )


def draw_density(
    ax: plt.Axes,
    feature_values: np.ndarray | None,
    xlim: tuple[float, float],
    density_type: Literal["histogram", "rug"] = "histogram",
    density_ax: plt.Axes | None = None,
    show_density_ax: bool = False,
    n_bins: int = 30,
    color: str = DEFAULT_DENSITY_COLOR,
    alpha: float = DEFAULT_DENSITY_ALPHA,
) -> None:
    """Draw density visualization for feature values.

    Parameters:
        ax: Main plot axes.
        feature_values: Raw feature values.
        xlim: (min, max) x-limits.
        density_type: "histogram" or "rug". When "histogram", requires ``density_ax``.
        density_ax: Density subplot axes (for histogram type).
        show_density_ax: Whether to render the density subplot.
        n_bins: Number of histogram bins.
        color: Density color.
        alpha: Density opacity.
    """
    if feature_values is None or len(feature_values) == 0:
        return

    if density_type == "histogram":
        if density_ax is None or not show_density_ax:
            return
        draw_density_histogram(density_ax, feature_values, n_bins, xlim, color=color, alpha=alpha)
    elif density_type == "rug":
        draw_rug(ax, feature_values, xlim, color=color, alpha=alpha)
