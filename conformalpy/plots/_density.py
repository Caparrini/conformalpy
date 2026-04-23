"""Density plotting helpers for conformal prediction visualizations.

This module provides shared density rendering functions to eliminate
code duplication in fcod/plots.py.
"""

from __future__ import annotations

import numpy as np
from typing import Literal

# Named constants for density plotting
MAX_RUG_POINTS = 5000
DEFAULT_DENSITY_COLOR = "#888888"
DEFAULT_DENSITY_ALPHA = 0.6
RUG_SEED = 42


def draw_density(
    ax,
    values: np.ndarray,
    grid: np.ndarray,
    kind: Literal["histogram", "rug"],
    *,
    color: str = DEFAULT_DENSITY_COLOR,
    alpha: float = DEFAULT_DENSITY_ALPHA,
    n_bins: int = 30,
    max_rug_points: int = MAX_RUG_POINTS,
    seed: int = RUG_SEED,
) -> None:
    """Draw density representation (histogram or rug) on the given axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to draw on.
    values : np.ndarray
        The data values to represent as density.
    grid : np.ndarray
        The grid points for density evaluation (used for histogram binning).
    kind : {"histogram", "rug"}
        The type of density representation to draw.
    color : str, default="#888888"
        Color for the density representation.
    alpha : float, default=0.6
        Transparency for the density representation.
    n_bins : int, default=30
        Number of bins for histogram representation.
    max_rug_points : int, default=5000
        Maximum number of points to display in rug representation.
    seed : int, default=42
        Random seed for rug point subsampling (for reproducibility).
    """
    if len(values) == 0:
        return  # Nothing to draw

    if kind == "histogram":
        # Draw histogram
        ax.hist(
            values,
            bins=n_bins,
            alpha=alpha,
            color=color,
            edgecolor="none",
            density=True,
        )
    elif kind == "rug":
        # Draw rug plot (subsample if too many points)
        if len(values) > max_rug_points:
            # Use deterministic subsampling for reproducibility
            rng = np.random.RandomState(seed)
            indices = rng.choice(len(values), size=max_rug_points, replace=False)
            values_to_plot = values[indices]
        else:
            values_to_plot = values
            
        # Draw rug as vertical lines at the bottom of the axes
        # Use a fixed position at the bottom (5% of axes height from bottom)
        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min
        rug_y_min = y_min  # Start at the bottom
        rug_y_max = y_min + 0.05 * y_range  # Height of 5% of the y-range
        # Draw each line individually so they appear in ax.lines (for test compatibility)
        for x in values_to_plot:
            ax.plot([x, x], [rug_y_min, rug_y_max], color=color, alpha=alpha, linewidth=1)
    else:
        raise ValueError(f"kind must be 'histogram' or 'rug', got {kind}")