"""Shared layout helpers for FCOD and plots modules.

Provides utilities for creating figure layouts with GridSpec, handling
density subplots, and setting common axis labels.
"""

import matplotlib.pyplot as plt

DEFAULT_FIGSIZE: tuple[float, float] = (8, 5)


def get_or_create_axes(
    ax: plt.Axes | None,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Get or create a figure and axes."""
    if figsize is None:
        figsize = DEFAULT_FIGSIZE
    if ax is None:
        fig, axes = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
        axes = ax
    return fig, axes


def make_density_gridspec(
    fig: plt.Figure,
    density_height: float | None = None,
    std_height: float | None = None,
) -> tuple[plt.GridSpec, int, int | None, int | None]:
    """Create a GridSpec for main + density/optional std subplots.

    Returns the GridSpec and the row indices for main, density, and std subplots.
    """
    if density_height is None:
        density_height = 0.12
    if std_height is None:
        std_height = 0.15

    has_density = density_height > 0
    has_std = std_height > 0

    n_rows = 1 + (1 if has_density else 0) + (1 if has_std else 0)
    height_ratios = [1.0]

    row_offset = 1
    if has_density:
        height_ratios.append(density_height)
    if has_std:
        height_ratios.append(std_height)

    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=1,
        height_ratios=height_ratios,
        hspace=0.05,
    )

    density_idx: int | None = row_offset if has_density else None
    std_idx: int | None = row_offset + (1 if has_density else 0) if has_std else None

    return gs, 0, density_idx, std_idx


def apply_common_labels(
    ax: plt.Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend_loc: str | None = "best",
    ylim_bottom: float | None = None,
    xlim: tuple[float, float] | None = None,
) -> None:
    """Apply common labels and formatting to an axes.

    Args:
        ax: Matplotlib Axes to format.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Plot title. Or None to hide.
        legend_loc: Legend location string. Or None to hide legend.
        ylim_bottom: Y-axis lower limit.
        xlim: (min, max) of axis limits.
    """
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    elif ylabel is None or isinstance(ax.figure, plt.Figure):
        ax.set_xlabel("Feature Value", fontsize=10)

    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)

    if title:
        ax.set_title(title, fontsize=12, pad=6)

    if legend_loc:
        lgd = ax.get_legend()
        if lgd:
            lgd.set_bbox_to_anchor((1.02, 1.02))
        else:
            ax.legend(loc=legend_loc)

    if ylim_bottom is not None:
        current_top, _ = ax.get_ylim()
        ax.set_ylim(bottom=ylim_bottom, top=current_top)

    if xlim:
        ax.set_xlim(xlim)

    ax.grid(True, alpha=0.3)
