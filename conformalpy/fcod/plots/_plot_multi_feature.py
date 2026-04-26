"""Multi-feature FCOD grid plot."""

import matplotlib.pyplot as plt
import numpy as np


def plot_multi_feature_fcod(
    fcod_results: dict[str, dict[str, object]],
    *,
    outcomes: list[str] | None = None,
    n_cols: int = 2,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    figsize_per_plot: tuple[float, float] | None = None,
    share_y: bool = False,
) -> plt.Figure:
    """Create a grid of FCOD plots for multiple features.

    Parameters:
        fcod_results: Mapping feature names → FCOD result dicts.
        outcomes: Outcome keys to show.
        n_cols: Number of columns in the grid.
        show_ci: Show confidence bands.
        ci_alpha: Band opacity.
        figsize_per_plot: Size of each subplot.
        share_y: Share y-axis across all subplots.

    Returns:
        Figure containing all subplots.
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
        ax = plot_fcod(
            fcod,
            outcomes=outcomes,
            ax=ax,
            show_ci=show_ci,
            ci_alpha=ci_alpha,
            title=feature_name,
            xlabel=feature_name,
            legend_loc="upper right" if i == 0 else None,
        )

        # Hide legend on all but the first plot
        if i > 0 and ax.get_legend():
            ax.get_legend().remove()

    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig


def plot_fcod(
    *,
    fcod_result: dict[str, object],
    outcomes: list[str] | None = None,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    ax: plt.Axes | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    legend_loc: str | None = None,
) -> plt.Axes:
    """Plot FCOD curves for a single feature.

    Thin wrapper around ``._curves.plot_fcod``.
    """
    from ._curves import plot_fcod as _plot_single

    fig, ax_ret = _plot_single(
        fcod_result=fcod_result,
        outcomes=outcomes,
        show_ci=show_ci,
        ci_alpha=ci_alpha,
        ax=ax,
        title=title,
        xlabel=xlabel,
        legend_loc=legend_loc,
        show_legend=legend_loc is not None,
    )
    return ax_ret
