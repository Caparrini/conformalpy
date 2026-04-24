"""FCOD plots in class-split mode (one column per class)."""


import matplotlib.pyplot as plt
import numpy as np


def plot_fcod_class_split(
    fcod_by_class: dict[int, dict[str, object]],
    *,
    features: list[str] | None = None,
    outcomes: list[str] | None = None,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    colors_by_class: dict[int, dict[str, str]] | None = None,
    feature_values_by_class: dict[int, np.ndarray] | None = None,
    class_names: dict[int, str] | None = None,
    show_density: bool = False,
    density_type: str = "histogram",
    density_color: str = "#888888",
    density_alpha: float = 0.5,
    density_height: float = 0.12,
    n_density_bins: int = 30,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Plot FCOD curves grouped by class.

    Creates a side-by-side layout with one column per class, showing
    the FCOD curves for each outcome.

    Parameters:
        fcod_by_class: Mapping class index → FCOD result dict.
        features: Feature to plot. Required.
        outcomes: Outcome keys to plot. Auto-detected if omitted.
        show_ci: Show confidence bands.
        ci_alpha: Band opacity.
        colors_by_class: Color mapping per class (for outcomes).
        feature_values_by_class: Per-class feature values for density.
            Required if ``show_density=True``.
        class_names: Display names per class.
        show_density: Show density subplot.
        density_type: Density type.
        density_color: Density color.
        density_alpha: Density opacity.
        density_height: Density subplot height.
        n_density_bins: histogram bins.
        figsize: Figure size.
        title: Figure title.

    Returns:
        Figure containing the subplot grid.
    """
    if not fcod_by_class:
        raise ValueError("fcod_by_class must not be empty")

    if features is None or len(features) == 0:
        raise ValueError("features must be provided")

    if show_density and feature_values_by_class is None:
        raise ValueError("feature_values_by_class must be provided when show_density=True")

    classes = list(fcod_by_class.keys())
    n_cols = len(classes)
    n_features = len(features)
    n_rows_per_feature = 2 if (show_density and density_type == "histogram") else 1
    n_rows = n_features * n_rows_per_feature

    if class_names is None:
        class_names = {cls: f"Class {cls}" for cls in classes}

    if colors_by_class is None:
        from ._outcomes_taxonomy import OUTCOME_COLORS
        colors_by_class = {cls: OUTCOME_COLORS for cls in classes}

    if figsize is None:
        figsize = (n_cols * 5, n_rows * 4)

    fig, axes = plt.subplots(nrows=n_rows_per_feature, ncols=n_cols, figsize=figsize)
    if n_rows_per_feature == 1:
        axes = np.atleast_1d(axes)

    for col_idx, cls in enumerate(classes):
        fcod = fcod_by_class[cls]
        colors = colors_by_class.get(cls, {})

        if n_rows_per_feature == 1:
            ax_main = axes[col_idx]
            ax_density = None
        else:
            ax_main = axes[0, col_idx]
            ax_density = axes[1, col_idx]

        # Call _plot_class_column_single to draw
        _plot_class_column_single(
            ax_main=ax_main,
            ax_density=ax_density,
            fcod_result=fcod,
            feature_values=feature_values_by_class.get(cls) if feature_values_by_class else None,
            colors=colors,
            outcomes=outcomes,
            show_ci=show_ci,
            ci_alpha=ci_alpha,
            show_density=show_density,
            density_type=density_type,
            density_color=density_color,
            density_alpha=density_alpha,
            n_density_bins=n_density_bins,
            title=class_names.get(cls, f"Class {cls}"),
            legend_loc="upper right" if n_features == 1 else "upper right" if col_idx == 0 else None,
        )

        if n_rows_per_feature == 1:
            ax_main.set_title(class_names.get(cls, f"Class {cls}"))

    if title:
        fig.suptitle(title, y=1.01)

    return fig


def _plot_class_column_single(
    ax_main: plt.Axes,
    ax_density: plt.Axes | None,
    fcod_result: dict[str, object],
    feature_values: np.ndarray | None,
    colors: dict[str, str] | None,
    outcomes: list[str] | None,
    show_ci: bool,
    ci_alpha: float,
    show_density: bool,
    density_type: str,
    density_color: str,
    density_alpha: float,
    n_density_bins: int,
    title: str | None,
    legend_loc: str | None,
) -> None:
    """Helper to draw a single class column."""
    from conformalpy.fcod.plots._density import draw_density_histogram

    from ._outcomes_taxonomy import OUTCOME_COLORS, detect_outcomes

    if outcomes is None:
        outcomes = detect_outcomes(fcod_result)

    if colors is None:
        colors = OUTCOME_COLORS

    grid = np.asarray(fcod_result["grid"])

    for outcome in outcomes:
        y = np.asarray(fcod_result[outcome])
        color = colors.get(outcome, "#333333")
        ax_main.plot(grid, y, color=color, label=outcome)

        if show_ci:
            lower = fcod_result.get(f"{outcome}_lower")
            upper = fcod_result.get(f"{outcome}_upper")
            if lower is not None and upper is not None:
                ax_main.fill_between(grid, np.asarray(lower), np.asarray(upper), color=color, alpha=ci_alpha)

    if show_density and ax_density is not None and feature_values is not None:
        draw_density_histogram(
            ax_density,
            np.asarray(feature_values),
            n_bins=n_density_bins,
            xlim=(float(grid.min()), float(grid.max())),
            color=density_color,
            alpha=density_alpha,
            ylabel="Count",
        )

    ax_main.set_title(title)
    if legend_loc:
        ax_main.legend(loc=legend_loc)
    ax_main.set_ylim(0, None)
    ax_main.grid(True, alpha=0.3)
