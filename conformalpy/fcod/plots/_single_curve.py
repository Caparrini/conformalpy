"""Plot helper that renders a single FCOD curve with optional CI bands.

Used internally by other plotting functions.
"""


import matplotlib.pyplot as plt
import numpy as np


def plot_single_curve(
    ax: plt.Axes,
    grid: np.ndarray,
    y_values: np.ndarray,
    y_lower: np.ndarray | None = None,
    y_upper: np.ndarray | None = None,
    color: str = "#333333",
    label: str | None = None,
    linewidth: float = 1.5,
    ci_alpha: float = 0.15,
    show_ci: bool = True,
) -> None:
    """Plot a single FCOD outcome curve with optional confidence intervals."""
    ax.plot(grid, y_values, color=color, linewidth=linewidth, label=label)

    if show_ci and y_lower is not None and y_upper is not None:
        ax.fill_between(grid, y_lower, y_upper, color=color, alpha=ci_alpha)
