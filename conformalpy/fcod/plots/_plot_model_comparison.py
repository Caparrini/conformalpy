"""FCOD model comparison plot."""

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.fcod.plots._layout import get_or_create_axes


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
) -> plt.Axes:
    """Compare FCODs from multiple models for a single outcome.

    Parameters:
        fcod_results: Mapping model names → FCOD result dicts.
        outcome: Outcome key to compare (e.g. "SC", "SI").
        ax: Axes to plot onto.
        show_ci: Show confidence bands.
        ci_alpha: Band opacity.
        colors: Model color mapping.
        linestyles: Model linestyle mapping.
        linewidth: Curve line width.
        xlabel: X-axis label.
        title: Plot title.
        legend_loc: Legend location.
        figsize: Figure size.

    Returns:
        Axes with the plot.
    """
    if figsize is None:
        figsize = (8, 5)

    fig, axes = get_or_create_axes(ax, figsize)
    ax = axes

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

        ax.plot(grid, values, color=color, linestyle=ls, linewidth=linewidth, label=model_name)

        if show_ci and f"{outcome}_lower" in fcod and f"{outcome}_upper" in fcod:
                ax.fill_between(
                    grid,
                    np.asarray(fcod[f"{outcome}_lower"]),
                    np.asarray(fcod[f"{outcome}_upper"]),
                    color=color,
                    alpha=ci_alpha,
                )

    if xlabel is None:
        first_fcod = next(iter(fcod_results.values()))
        xlabel = str(first_fcod.get("feature_name", "Feature Value"))

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Proportion", fontsize=10)

    if title is None:
        title = f"Model Comparison: {outcome}"
    ax.set_title(title, fontsize=12)

    ax.legend(loc=legend_loc)
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)

    return ax
