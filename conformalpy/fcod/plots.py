"""
Visualization functions for Feature-Conditioned Outcome Distributions.

This module provides publication-quality plotting functions for FCODs,
including confidence interval visualization and model comparison plots.
"""

import warnings
from typing import Literal, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

# Default color scheme for outcomes (colorblind-friendly)
OUTCOME_COLORS = {
    "SC": "#2ecc71",  # Green - correct and confident
    "SI": "#e74c3c",  # Red - incorrect and confident (failure)
    "TS0": "#f7dc6f",  # Light yellow - uncertain covered, true=0
    "TS1": "#f39c12",  # Yellow-orange - uncertain covered, true=1
    "TS": "#f1c40f",  # Bright yellow - merged uncertain (TS0+TS1)
    "MC": "#f39c12",  # Yellow-orange - multi-set covered (multiclass)
    "MU": "#c0392b",  # Dark red - multi-set uncovered (multiclass)
    "Empty": "#95a5a6",  # Gray - empty sets
}

OUTCOME_COLORS_BY_CLASS = {
    0: {  # Light tones
        "SC": "#82e0aa",
        "SI": "#f1948a",
        "TS0": "#fdebd0",
        "TS1": "#f8c471",
        "TS": "#f9e154",  # Light yellow - merged uncertain
        "MC": "#f8c471",
        "MU": "#f1948a",
        "Empty": "#d5dbdb",
    },
    1: {  # Dark tones
        "SC": "#1a9850",
        "SI": "#c0392b",
        "TS0": "#f7dc6f",
        "TS1": "#e67e22",
        "TS": "#d4ac0d",  # Dark yellow - merged uncertain
        "MC": "#e67e22",
        "MU": "#c0392b",
        "Empty": "#95a5a6",
    },
}

CLASS_HATCH_PATTERNS: dict[int, str | None] = {
    0: None,  # solid fill
    1: "///",  # diagonal lines
}

OUTCOME_LABELS = {
    "SC": "Single Correct (SC)",
    "SI": "Single Incorrect (SI)",
    "TS0": "Uncertain, true=0 (TS0)",
    "TS1": "Uncertain, true=1 (TS1)",
    "TS": "Uncertain (TS)",
    "MC": "Multi-set Covered (MC)",
    "MU": "Multi-set Uncovered (MU)",
    "Empty": "Empty Set",
}

OUTCOME_LABELS_SHORT = {
    "SC": "SC",
    "SI": "SI",
    "TS0": "TS0",
    "TS1": "TS1",
    "TS": "TS",
    "MC": "MC",
    "MU": "MU",
    "Empty": "Empty",
}

# Canonical outcome keys for auto-detection from FCOD results
_BINARY_OUTCOME_KEYS = {"SC", "SI", "TS0", "TS1", "Empty"}
_MULTICLASS_OUTCOME_KEYS = {"SC", "SI", "MC", "MU", "Empty"}


def _detect_outcome_keys(fcod_result: dict) -> list[str]:
    """Detect which outcome keys are present in an FCOD result dict."""
    if "MC" in fcod_result or "MU" in fcod_result:
        return ["SC", "SI", "MC", "MU"]
    if "TS" in fcod_result:  # merged binary
        return ["SC", "SI", "TS"]
    return ["SC", "SI", "TS0", "TS1"]


def plot_fcod(
    fcod_result: dict,
    outcomes: Optional[list[str]] = None,
    ax: Optional[plt.Axes] = None,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    colors: Optional[dict[str, str]] = None,
    labels: Optional[dict[str, str]] = None,
    linewidth: float = 2.0,
    xlabel: Optional[str] = None,
    ylabel: str = "Proportion",
    title: Optional[str] = None,
    legend_loc: str = "best",
    figsize: tuple[float, float] = (8, 5),
    show_density: bool = False,
    density_type: Literal["histogram", "rug"] = "histogram",
    feature_values: Optional[np.ndarray] = None,
    density_color: str = "#888888",
    density_alpha: float = 0.5,
    density_height: float = 0.15,
    n_density_bins: int = 30,
    fcod_by_class: Optional[dict[int, dict]] = None,
    feature_values_by_class: Optional[dict[int, np.ndarray]] = None,
    class_names: Optional[dict[int, str]] = None,
    colors_by_class: Optional[dict[int, dict[str, str]]] = None,
) -> Union[plt.Axes, tuple[plt.Axes, plt.Axes], plt.Figure]:
    """
    Plot Feature-Conditioned Outcome Distribution curves.

    Parameters
    ----------
    fcod_result : dict
        Result from compute_fcod, compute_fcod_with_ci, or similar.
        Must contain 'grid' and outcome arrays.

    outcomes : list of str, optional
        Which outcomes to plot. Default: ["SC", "SI", "TS0", "TS1"].
        Empty is excluded by default as it's usually near zero.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.

    show_ci : bool, default=True
        Whether to show confidence interval bands (if available).

    ci_alpha : float, default=0.2
        Transparency for confidence interval bands.

    colors : dict, optional
        Custom color mapping for outcomes.

    labels : dict, optional
        Custom label mapping for outcomes in legend.

    linewidth : float, default=2.0
        Line width for FCOD curves.

    xlabel : str, optional
        X-axis label. If None, uses feature_name from fcod_result.

    ylabel : str, default="Proportion"
        Y-axis label.

    title : str, optional
        Plot title. If None, auto-generates based on feature name.

    legend_loc : str, default="best"
        Legend location.

    figsize : tuple, default=(8, 5)
        Figure size if creating new figure.

    show_density : bool, default=False
        Whether to show data density visualization. Helps identify
        regions with sparse data where FCOD estimates may be unreliable.

    density_type : {"histogram", "rug"}, default="histogram"
        Type of density visualization:
        - "histogram": Marginal histogram below the FCOD
        - "rug": Rug plot marks on the x-axis

    feature_values : array-like, optional
        Original feature values for density visualization.
        Required if show_density=True.

    density_color : str, default="#888888"
        Color for density visualization.

    density_alpha : float, default=0.5
        Transparency for density visualization.

    density_height : float, default=0.15
        Height of histogram subplot as fraction of total figure height.
        Only used when density_type="histogram".

    n_density_bins : int, default=30
        Number of bins for histogram. Only used when density_type="histogram".

    fcod_by_class : dict[int, dict], optional
        When provided, creates a side-by-side layout with one column per class.
        Keys are class indices, values are FCOD result dicts.
        Mutually exclusive with using ``fcod_result`` alone.

    feature_values_by_class : dict[int, np.ndarray], optional
        Per-class feature values for density visualization.
        Required when ``show_density=True`` and ``fcod_by_class`` is used.

    class_names : dict[int, str], optional
        Display names per class for column titles.
        Default: ``{cls: f"Class {cls}"}``.

    colors_by_class : dict[int, dict[str, str]], optional
        Color mapping per class. Default: ``OUTCOME_COLORS_BY_CLASS``.

    Returns
    -------
    ax : matplotlib.axes.Axes or tuple of Axes or matplotlib.figure.Figure
        The axes with the plot. If show_density=True with histogram,
        returns tuple (main_ax, density_ax). If ``fcod_by_class`` is
        provided, returns a Figure with one column per class.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.fcod import compute_fcod_with_ci, plot_fcod
    >>> feature = np.random.randn(500)
    >>> pred_sets = [{0} if f > 0 else {0, 1} for f in feature]
    >>> y_true = np.random.randint(0, 2, 500)
    >>> fcod = compute_fcod_with_ci(feature, pred_sets, y_true, n_bootstrap=50)
    >>> ax = plot_fcod(fcod)
    >>> plt.show()

    With density visualization:

    >>> ax = plot_fcod(fcod, show_density=True, feature_values=feature)
    >>> plt.show()
    """
    # --- Class-split mode ---
    if fcod_by_class is not None:
        if show_density and feature_values_by_class is None:
            raise ValueError(
                "feature_values_by_class must be provided when show_density=True and fcod_by_class is used"
            )

        if colors_by_class is None:
            colors_by_class = OUTCOME_COLORS_BY_CLASS

        if class_names is None:
            class_names = {cls: f"Class {cls}" for cls in fcod_by_class}

        classes = list(fcod_by_class.keys())
        n_cols = len(classes)
        has_density_hist = show_density and density_type == "histogram"
        n_rows = 2 if has_density_hist else 1
        height_ratios = [1 - density_height, density_height] if has_density_hist else [1.0]

        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(n_rows, n_cols, height_ratios=height_ratios, hspace=0.05, wspace=0.15)

        for col_idx, cls in enumerate(classes):
            fcod_cls = fcod_by_class[cls]
            cls_colors = colors_by_class.get(cls, OUTCOME_COLORS)
            fv = feature_values_by_class[cls] if feature_values_by_class is not None else None

            ax_main = fig.add_subplot(gs[0, col_idx])

            plot_fcod(
                fcod_cls,
                outcomes=outcomes,
                ax=ax_main,
                show_ci=show_ci,
                ci_alpha=ci_alpha,
                colors=cls_colors,
                labels=labels,
                linewidth=linewidth,
                xlabel=None if has_density_hist else xlabel,
                ylabel=ylabel if col_idx == 0 else "",
                title=class_names.get(cls, f"Class {cls}"),
                legend_loc=legend_loc,
                show_density=show_density and density_type == "rug",
                density_type="rug",
                feature_values=fv,
                density_color=density_color,
                density_alpha=density_alpha,
                n_density_bins=n_density_bins,
            )

            if has_density_hist:
                ax_main.set_xlabel("")
                plt.setp(ax_main.get_xticklabels(), visible=False)
                if fv is not None:
                    ax_density = fig.add_subplot(gs[1, col_idx], sharex=ax_main)
                    grid = fcod_cls["grid"]
                    grid_min, grid_max = grid.min(), grid.max()
                    ax_density.hist(
                        np.asarray(fv),
                        bins=n_density_bins,
                        range=(grid_min, grid_max),
                        color=density_color,
                        alpha=density_alpha,
                        edgecolor="white",
                        linewidth=0.5,
                    )
                    ax_density.set_ylabel("Count", fontsize=9)
                    ax_density.tick_params(axis="y", labelsize=8)
                    _xlabel = xlabel if xlabel is not None else fcod_cls.get("feature_name", "Feature Value")
                    ax_density.set_xlabel(_xlabel)

        if title is not None:
            fig.suptitle(title, y=1.01)

        return fig

    # Validate density parameters
    if show_density and feature_values is None:
        raise ValueError("feature_values must be provided when show_density=True")

    density_ax = None

    # Create figure with density subplot if needed
    if show_density and density_type == "histogram" and ax is None:
        # Use GridSpec for histogram below main plot
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 1, height_ratios=[1 - density_height, density_height], hspace=0.05)
        ax = fig.add_subplot(gs[0])
        density_ax = fig.add_subplot(gs[1], sharex=ax)
    elif ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if outcomes is None:
        outcomes = _detect_outcome_keys(fcod_result)
        # Filter outcomes with negligible contribution (avoids ghost legend entries)
        outcomes = [o for o in outcomes if o in fcod_result and np.max(np.abs(fcod_result[o])) > 1e-6]

    if colors is None:
        colors = OUTCOME_COLORS

    if labels is None:
        labels = OUTCOME_LABELS

    grid = fcod_result["grid"]

    for outcome in outcomes:
        if outcome not in fcod_result:
            continue

        color = colors.get(outcome, "#333333")
        label = labels.get(outcome, outcome)
        values = fcod_result[outcome]

        # Plot main line
        ax.plot(grid, values, color=color, linewidth=linewidth, label=label)

        # Plot confidence interval if available
        if show_ci:
            lower_key = f"{outcome}_lower"
            upper_key = f"{outcome}_upper"
            if lower_key in fcod_result and upper_key in fcod_result:
                ax.fill_between(
                    grid,
                    fcod_result[lower_key],
                    fcod_result[upper_key],
                    color=color,
                    alpha=ci_alpha,
                )

    # Add density visualization
    if show_density and feature_values is not None:
        feature_values = np.asarray(feature_values)
        grid_min, grid_max = grid.min(), grid.max()

        if density_type == "rug":
            # Rug plot on x-axis of main plot
            # Filter to values within grid range
            mask = (feature_values >= grid_min) & (feature_values <= grid_max)
            rug_values = feature_values[mask]

            # Subsample if too many points
            max_rug_points = 5000
            if len(rug_values) > max_rug_points:
                rng = np.random.default_rng(42)
                rug_values = rng.choice(rug_values, max_rug_points, replace=False)

            # Draw rug marks
            ax.plot(
                rug_values,
                np.zeros_like(rug_values),
                "|",
                color=density_color,
                alpha=density_alpha,
                markersize=8,
                markeredgewidth=0.5,
            )

        elif density_type == "histogram" and density_ax is not None:
            # Histogram below main plot
            density_ax.hist(
                feature_values,
                bins=n_density_bins,
                range=(grid_min, grid_max),
                color=density_color,
                alpha=density_alpha,
                edgecolor="white",
                linewidth=0.5,
            )
            density_ax.set_ylabel("Count", fontsize=9)
            density_ax.tick_params(axis="y", labelsize=8)
            # Hide x-axis labels on density plot (shared with main)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.set_xlabel("")

    # Labels and formatting
    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")

    # Set xlabel on density_ax if it exists, otherwise on main ax
    if density_ax is not None:
        density_ax.set_xlabel(xlabel)
    else:
        ax.set_xlabel(xlabel)

    ax.set_ylabel(ylabel)

    if title is None:
        feature_name = fcod_result.get("feature_name", "Feature")
        title = f"Outcome FCOD: {feature_name}"
    ax.set_title(title)

    ax.legend(loc=legend_loc)
    ax.set_ylim(0, None)  # Start y-axis at 0

    # Grid for readability
    ax.grid(True, alpha=0.3)

    # Return both axes if histogram density was created
    if density_ax is not None:
        return ax, density_ax

    return ax


def plot_stacked_fcod(
    fcod_result: dict,
    outcomes: Optional[list[str]] = None,
    ax: Optional[plt.Axes] = None,
    colors: Optional[dict[str, str]] = None,
    labels: Optional[dict[str, str]] = None,
    xlabel: Optional[str] = None,
    ylabel: str = "Proportion",
    title: Optional[str] = None,
    show_title: bool = True,
    legend_loc: str = "upper right",
    figsize: tuple[float, float] = (8, 5),
    show_density: bool = False,
    density_type: Literal["histogram", "rug"] = "histogram",
    feature_values: Optional[np.ndarray] = None,
    density_color: str = "#888888",
    density_alpha: float = 0.5,
    density_height: float = 0.15,
    n_density_bins: int = 30,
    fcod_by_class: Optional[dict[int, dict]] = None,
    feature_values_by_class: Optional[dict[int, np.ndarray]] = None,
    class_names: Optional[dict[int, str]] = None,
    colors_by_class: Optional[dict[int, dict[str, str]]] = None,
    show_std: bool = False,
    std_height: float = 0.15,
    std_ylim: Optional[tuple[float, float]] = None,
) -> Union[plt.Axes, tuple[plt.Axes, plt.Axes], plt.Figure]:
    """
    Plot stacked area chart of outcome FCODs.

    Shows how the proportion of each outcome varies across the feature
    range, with areas stacking to 1.0.

    Parameters
    ----------
    fcod_result : dict
        Result from compute_fcod or similar. Ignored when ``fcod_by_class``
        is provided.

    outcomes : list of str, optional
        Which outcomes to include. Default: ["SC", "SI", "TS0", "TS1"].

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
        Ignored when ``fcod_by_class`` is provided.

    colors : dict, optional
        Custom color mapping for outcomes.

    labels : dict, optional
        Custom label mapping for outcomes.

    xlabel : str, optional
        X-axis label.

    ylabel : str, default="Proportion"
        Y-axis label.

    title : str, optional
        Plot title.

    show_title : bool, default=True
        If False, no title is drawn (the ``title`` argument is ignored).

    legend_loc : str, default="upper right"
        Legend location.

    figsize : tuple, default=(8, 5)
        Figure size if creating new figure.

    show_density : bool, default=False
        Whether to show data density visualization. Helps identify
        regions with sparse data where FCOD estimates may be unreliable.

    density_type : {"histogram", "rug"}, default="histogram"
        Type of density visualization:
        - "histogram": Marginal histogram below the stacked area
        - "rug": Rug plot marks on the x-axis

    feature_values : array-like, optional
        Original feature values for density visualization.
        Required if show_density=True (single-class mode).

    density_color : str, default="#888888"
        Color for density visualization.

    density_alpha : float, default=0.5
        Transparency for density visualization.

    density_height : float, default=0.15
        Height of histogram subplot as fraction of total figure height.
        Only used when density_type="histogram".

    n_density_bins : int, default=30
        Number of bins for histogram. Only used when density_type="histogram".

    fcod_by_class : dict[int, dict], optional
        When provided, creates a side-by-side layout with one column per class.
        Keys are class indices, values are FCOD result dicts.
        When set, ``fcod_result`` is ignored.

    feature_values_by_class : dict[int, np.ndarray], optional
        Per-class feature values for density histogram.
        Required when ``show_density=True`` and ``fcod_by_class`` is used.

    class_names : dict[int, str], optional
        Display names per class for column titles.
        Default: ``{cls: f"Class {cls}"}``.

    colors_by_class : dict[int, dict[str, str]], optional
        Color mapping per class. Default: ``OUTCOME_COLORS_BY_CLASS``.

    show_std : bool, default=False
        Whether to show a std-deviation subplot per column (class-split mode only).
        Requires ``{outcome}_std`` keys in the FCOD result dicts.

    std_height : float, default=0.15
        Relative height of the std subplot (class-split mode only).

    std_ylim : tuple[float, float], optional
        Fixed y-limits for all std axes (class-split mode only).

    Returns
    -------
    ax : matplotlib.axes.Axes or tuple of Axes or matplotlib.figure.Figure
        The axes with the plot. If show_density=True with histogram,
        returns tuple (main_ax, density_ax). If ``fcod_by_class`` is
        provided, returns a Figure with one column per class.
    """
    # --- Class-split mode ---
    if fcod_by_class is not None:
        if show_density and feature_values_by_class is None:
            raise ValueError(
                "feature_values_by_class must be provided when show_density=True and fcod_by_class is used"
            )

        if colors_by_class is None:
            colors_by_class = {cls: OUTCOME_COLORS for cls in fcod_by_class}

        if class_names is None:
            class_names = {cls: f"Class {cls}" for cls in fcod_by_class}

        classes = list(fcod_by_class.keys())
        first_fcod = next(iter(fcod_by_class.values()))
        _outcomes = outcomes if outcomes is not None else _detect_outcome_keys(first_fcod)
        if outcomes is None and "Empty" in first_fcod:
            _outcomes = _outcomes + ["Empty"]

        has_std = any(f"{o}_std" in first_fcod for o in _outcomes)
        _show_std = show_std
        if show_std and not has_std:
            warnings.warn(
                "show_std=True but no '_std' keys found in fcod_result. Skipping std panel.",
                UserWarning,
                stacklevel=2,
            )
            _show_std = False

        height_ratios = [1.0]
        if show_density and density_type == "histogram":
            height_ratios.append(density_height)
        if _show_std:
            height_ratios.append(std_height)

        n_subrows = len(height_ratios)
        n_cols = len(classes)
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(n_subrows, n_cols, height_ratios=height_ratios, hspace=0.08, wspace=0.15)

        # Shared x-limits across all classes
        _all_grids = [fcod_by_class[cls]["grid"] for cls in classes]
        _shared_xlim = (
            min(g.min() for g in _all_grids),
            max(g.max() for g in _all_grids),
        )

        for col_idx, cls in enumerate(classes):
            fcod_cls = fcod_by_class[cls]
            cls_colors = colors_by_class.get(cls, OUTCOME_COLORS)
            fv = feature_values_by_class[cls] if feature_values_by_class is not None else None

            ax_main = fig.add_subplot(gs[0, col_idx])
            row_offset = 1
            ax_density = None
            ax_std = None

            if show_density and density_type == "histogram":
                ax_density = fig.add_subplot(gs[row_offset, col_idx], sharex=ax_main)
                row_offset += 1

            if _show_std:
                ax_std = fig.add_subplot(gs[row_offset, col_idx], sharex=ax_main)

            _plot_fcod_class_column(
                ax_main=ax_main,
                ax_density=ax_density,
                ax_std=ax_std,
                fcod_result=fcod_cls,
                feature_values=fv,
                colors=cls_colors,
                outcomes=_outcomes,
                n_density_bins=n_density_bins,
                std_ylim=std_ylim,
                show_legend=True,
                column_title=class_names.get(cls, f"Class {cls}"),
                xlim=_shared_xlim,
                show_ylabel=(col_idx == 0),
                hatch=CLASS_HATCH_PATTERNS.get(cls),
            )

            # Handle rug density (not managed by _plot_fcod_class_column)
            if show_density and density_type == "rug" and fv is not None:
                fv_arr = np.asarray(fv)
                grid = fcod_cls["grid"]
                grid_min, grid_max = grid.min(), grid.max()
                mask = (fv_arr >= grid_min) & (fv_arr <= grid_max)
                rug_values = fv_arr[mask]
                max_rug_points = 5000
                if len(rug_values) > max_rug_points:
                    rng = np.random.default_rng(42)
                    rug_values = rng.choice(rug_values, max_rug_points, replace=False)
                ax_main.plot(
                    rug_values,
                    np.zeros_like(rug_values),
                    "|",
                    color=density_color,
                    alpha=density_alpha,
                    markersize=8,
                    markeredgewidth=0.5,
                )

        # Synchronize density y-limits across columns
        if show_density and density_type == "histogram":
            density_axes = [fig.axes[i * n_subrows + 1] for i in range(n_cols)]
            max_density_y = max(ax.get_ylim()[1] for ax in density_axes)
            for ax in density_axes:
                ax.set_ylim(0, max_density_y)

        if show_title and title is not None:
            fig.suptitle(title, y=1.01)

        return fig

    # --- Single-class (original) mode ---
    if feature_values_by_class is not None:
        raise ValueError("feature_values_by_class requires fcod_by_class. Use feature_values for single-class density.")

    # Validate density parameters
    if show_density and feature_values is None:
        raise ValueError("feature_values must be provided when show_density=True")

    density_ax = None

    # Create figure with density subplot if needed
    if show_density and density_type == "histogram" and ax is None:
        # Use GridSpec for histogram below main plot
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 1, height_ratios=[1 - density_height, density_height], hspace=0.05)
        ax = fig.add_subplot(gs[0])
        density_ax = fig.add_subplot(gs[1], sharex=ax)
    elif ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if outcomes is None:
        outcomes = _detect_outcome_keys(fcod_result)
        if "Empty" in fcod_result:
            outcomes = outcomes + ["Empty"]
        # Filter outcomes with negligible contribution (avoids ghost legend entries)
        outcomes = [o for o in outcomes if o in fcod_result and np.max(np.abs(fcod_result[o])) > 1e-6]

    if colors is None:
        colors = OUTCOME_COLORS

    if labels is None:
        labels = OUTCOME_LABELS_SHORT

    grid = fcod_result["grid"]

    # Stack the outcome values
    y_stack = np.vstack([fcod_result[outcome] for outcome in outcomes if outcome in fcod_result])

    # Plot stacked area
    ax.stackplot(
        grid,
        y_stack,
        labels=[labels.get(o, o) for o in outcomes if o in fcod_result],
        colors=[colors.get(o, "#333333") for o in outcomes if o in fcod_result],
        alpha=0.8,
    )

    # Add density visualization
    if show_density and feature_values is not None:
        feature_values = np.asarray(feature_values)
        grid_min, grid_max = grid.min(), grid.max()

        if density_type == "rug":
            # Rug plot on x-axis of main plot
            # Filter to values within grid range
            mask = (feature_values >= grid_min) & (feature_values <= grid_max)
            rug_values = feature_values[mask]

            # Subsample if too many points
            max_rug_points = 5000
            if len(rug_values) > max_rug_points:
                rng = np.random.default_rng(42)
                rug_values = rng.choice(rug_values, max_rug_points, replace=False)

            # Draw rug marks at y=0
            ax.plot(
                rug_values,
                np.zeros_like(rug_values),
                "|",
                color=density_color,
                alpha=density_alpha,
                markersize=8,
                markeredgewidth=0.5,
            )

        elif density_type == "histogram" and density_ax is not None:
            # Histogram below main plot
            density_ax.hist(
                feature_values,
                bins=n_density_bins,
                range=(grid_min, grid_max),
                color=density_color,
                alpha=density_alpha,
                edgecolor="white",
                linewidth=0.5,
            )
            density_ax.set_ylabel("Count", fontsize=9)
            density_ax.tick_params(axis="y", labelsize=8)
            # Hide x-axis labels on main plot (shared with density)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.set_xlabel("")

    # Labels and formatting
    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")

    # Set xlabel on density_ax if it exists, otherwise on main ax
    if density_ax is not None:
        density_ax.set_xlabel(xlabel)
    else:
        ax.set_xlabel(xlabel)

    ax.set_ylabel(ylabel)

    if show_title:
        if title is None:
            feature_name = fcod_result.get("feature_name", "Feature")
            title = f"Outcome Distribution: {feature_name}"
        ax.set_title(title)

    ax.legend(loc=legend_loc)
    ax.set_ylim(0, 1)
    ax.set_xlim(grid.min(), grid.max())

    # Return both axes if histogram density was created
    if density_ax is not None:
        return ax, density_ax

    return ax


def plot_stacked_bars_by_class(
    fcod_by_class: dict[int, dict],
    feature_values_by_class: Optional[dict[int, np.ndarray]] = None,
    outcomes: Optional[list[str]] = None,
    class_names: Optional[dict[int, str]] = None,
    colors: Optional[dict[str, str]] = None,
    xlabel: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    n_density_bins: Optional[int] = None,
    density_height: float = 0.12,
    alpha: Optional[float] = None,
) -> plt.Figure:
    """
    Stacked bar FCOD with one row per class and a shared histogram at the bottom.

    Unlike ``plot_stacked_fcod(fcod_by_class=...)``, which places classes in
    side-by-side columns (hard to read when narrow), this function stacks them
    vertically — one full-width panel per class — so each panel can breathe.

    Parameters
    ----------
    fcod_by_class : dict[int, dict]
        Keys are class indices; values are **single-feature** FCOD result dicts
        (i.e. ``fcod_by_class[cls]`` has keys ``"grid"``, ``"SC"``, ``"SI"``, …).
        These come from ``compute_fcod_smoothed`` for a single feature, sliced
        per class.

    feature_values_by_class : dict[int, np.ndarray], optional
        Per-class raw feature values for the bottom histogram panel.
        When ``None`` the histogram panel is still drawn but empty.

    outcomes : list of str, optional
        Outcome keys to stack. Auto-detected from the first FCOD dict when
        ``None``.

    class_names : dict[int, str], optional
        Display name per class label. Defaults to ``{cls: f"Class {cls}"}``.

    colors : dict[str, str], optional
        Outcome color mapping. Defaults to ``OUTCOME_COLORS``.

    xlabel : str, optional
        Shared x-axis label (applied to the bottom histogram panel).

    title : str, optional
        Figure-level suptitle.

    figsize : tuple[float, float], optional
        Figure size. Defaults to ``(12, 3.5 * n_classes + 1.5)``.

    n_density_bins : int, optional
        Number of histogram bins in the bottom panel. When ``None``
        (default), bins are chosen so the histogram bar width matches the
        FCOD bar width of the first class, keeping all panels at the same
        visual x-resolution.

    density_height : float, default=0.12
        Height of the histogram row relative to a single class row.

    alpha : float, optional
        When provided, draws a horizontal dashed line at this level on each
        class panel (useful for marking the conformal significance level).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if not fcod_by_class:
        raise ValueError("fcod_by_class must not be empty")

    classes = list(fcod_by_class.keys())
    n_classes = len(classes)

    if class_names is None:
        class_names = {cls: f"Class {cls}" for cls in classes}

    if colors is None:
        colors = OUTCOME_COLORS

    first_fcod = fcod_by_class[classes[0]]
    if outcomes is None:
        outcomes = _detect_outcome_keys(first_fcod)

    if figsize is None:
        figsize = (12, 3.5 * n_classes + 1.5)

    height_ratios = [1.0] * n_classes + [density_height]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        n_classes + 1,
        1,
        height_ratios=height_ratios,
        hspace=0.08,
    )

    # Class panels
    ax_bottom_class: Optional[plt.Axes] = None
    for row_idx, cls in enumerate(classes):
        fcod_cls = fcod_by_class[cls]
        grid = np.asarray(fcod_cls["grid"])
        bar_width = float(np.mean(np.diff(grid))) if len(grid) > 1 else 1.0

        # Share x-axis with first panel
        if row_idx == 0:
            ax = fig.add_subplot(gs[row_idx, 0])
            ax_first = ax
        else:
            ax = fig.add_subplot(gs[row_idx, 0], sharex=ax_first)

        ax_bottom_class = ax

        # Stack bars (filter outcomes with negligible contribution)
        present_outcomes = [o for o in outcomes if o in fcod_cls and np.max(np.abs(np.asarray(fcod_cls[o]))) > 1e-6]
        bottom = np.zeros(len(grid))
        hatch = CLASS_HATCH_PATTERNS.get(cls)
        for outcome in present_outcomes:
            heights = np.asarray(fcod_cls[outcome])
            label = OUTCOME_LABELS_SHORT.get(outcome, outcome)
            ax.bar(
                grid,
                heights,
                width=bar_width,
                bottom=bottom,
                color=colors.get(outcome, "#333333"),
                label=label,
                hatch=hatch,
                edgecolor="white" if hatch else "none",
                alpha=0.85,
            )
            bottom = bottom + heights

        # Alpha reference line
        if alpha is not None:
            ax.axhline(alpha, color="#333333", linestyle="--", linewidth=0.8, alpha=0.6)

        ax.set_ylabel("Proportion", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xlim(grid.min(), grid.max())
        ax.set_title(class_names.get(cls, f"Class {cls}"), fontsize=10, loc="left", pad=4)
        ax.tick_params(axis="x", labelbottom=False)
        ax.grid(True, axis="y", alpha=0.25)

        ax.legend(loc="upper right", fontsize=8, ncol=len(present_outcomes))

    # Bottom histogram panel
    ax_hist = fig.add_subplot(gs[n_classes, 0], sharex=ax_first)

    class_palette = plt.cm.tab10.colors
    if feature_values_by_class is not None:
        # Determine shared x range from grid
        all_grids = [np.asarray(fcod_by_class[c]["grid"]) for c in classes]
        x_min = min(g.min() for g in all_grids)
        x_max = max(g.max() for g in all_grids)

        # Align histogram bin edges with FCOD bar edges so all panels use the
        # same x unit. FCOD bars are centered on grid points (matplotlib
        # align="center"), so bar edges are at grid ± bar_width/2. Build
        # explicit bin edges matching those boundaries.
        if n_density_bins is None:
            ref_grid = all_grids[0]
            ref_bar_width = float(np.mean(np.diff(ref_grid))) if len(ref_grid) > 1 else 1.0
            hist_edges = np.concatenate(
                [
                    ref_grid - ref_bar_width / 2,
                    [ref_grid[-1] + ref_bar_width / 2],
                ]
            )
            hist_bins = hist_edges
        else:
            hist_bins = n_density_bins

        for cls_idx, cls in enumerate(classes):
            fv = np.asarray(feature_values_by_class[cls])
            hist_lo = hist_edges[0] if n_density_bins is None else x_min
            hist_hi = hist_edges[-1] if n_density_bins is None else x_max
            mask = (fv >= hist_lo) & (fv <= hist_hi)
            ax_hist.hist(
                fv[mask],
                bins=hist_bins,
                color=class_palette[cls_idx % len(class_palette)],
                alpha=0.5,
                edgecolor="white",
                linewidth=0.4,
                label=class_names.get(cls, f"Class {cls}"),
            )
        ax_hist.legend(fontsize=7, ncol=n_classes)

    ax_hist.set_ylabel("Count", fontsize=9)
    ax_hist.tick_params(axis="y", labelsize=8)
    if xlabel is not None:
        ax_hist.set_xlabel(xlabel, fontsize=10)
    ax_hist.grid(True, axis="y", alpha=0.25)

    # Hide x-tick labels on class panels (shared axis)
    if ax_bottom_class is not None:
        plt.setp(ax_bottom_class.get_xticklabels(), visible=False)

    if title is not None:
        fig.suptitle(title, y=1.01, fontsize=12)

    return fig


def plot_model_comparison_fcod(
    fcod_results: dict[str, dict],
    outcome: str = "SC",
    ax: Optional[plt.Axes] = None,
    show_ci: bool = True,
    ci_alpha: float = 0.15,
    colors: Optional[dict[str, str]] = None,
    linestyles: Optional[dict[str, str]] = None,
    linewidth: float = 2.0,
    xlabel: Optional[str] = None,
    ylabel: str = "Proportion",
    title: Optional[str] = None,
    legend_loc: str = "best",
    figsize: tuple[float, float] = (8, 5),
) -> plt.Axes:
    """
    Compare FCODs from multiple models for a single outcome.

    Parameters
    ----------
    fcod_results : dict of dict
        Dictionary mapping model names to their FCOD results.
        Example: {"Logistic": fcod_lr, "XGBoost": fcod_xgb}

    outcome : str, default="SC"
        Which outcome to compare across models.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on.

    show_ci : bool, default=True
        Whether to show confidence intervals.

    ci_alpha : float, default=0.15
        Transparency for CI bands.

    colors : dict, optional
        Custom color mapping for models.

    linestyles : dict, optional
        Custom linestyle mapping for models.

    linewidth : float, default=2.0
        Line width for curves.

    xlabel : str, optional
        X-axis label.

    ylabel : str, default="Proportion"
        Y-axis label.

    title : str, optional
        Plot title.

    legend_loc : str, default="best"
        Legend location.

    figsize : tuple, default=(8, 5)
        Figure size.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot.

    Examples
    --------
    >>> fcod_lr = compute_fcod_with_ci(feature, pred_sets_lr, y_true)
    >>> fcod_xgb = compute_fcod_with_ci(feature, pred_sets_xgb, y_true)
    >>> plot_model_comparison_fcod(
    ...     {"Logistic Regression": fcod_lr, "XGBoost": fcod_xgb},
    ...     outcome="SC"
    ... )
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Default colors for models
    default_colors = plt.cm.tab10.colors
    if colors is None:
        colors = {name: default_colors[i % len(default_colors)] for i, name in enumerate(fcod_results.keys())}

    if linestyles is None:
        linestyles = {name: "-" for name in fcod_results}

    for model_name, fcod in fcod_results.items():
        color = colors.get(model_name, "#333333")
        ls = linestyles.get(model_name, "-")
        grid = fcod["grid"]
        values = fcod[outcome]

        ax.plot(grid, values, color=color, linestyle=ls, linewidth=linewidth, label=model_name)

        if show_ci:
            lower_key = f"{outcome}_lower"
            upper_key = f"{outcome}_upper"
            if lower_key in fcod and upper_key in fcod:
                ax.fill_between(grid, fcod[lower_key], fcod[upper_key], color=color, alpha=ci_alpha)

    # Labels and formatting
    if xlabel is None:
        # Get feature name from first FCOD
        first_fcod = next(iter(fcod_results.values()))
        xlabel = first_fcod.get("feature_name", "Feature Value")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is None:
        outcome_label = OUTCOME_LABELS.get(outcome, outcome)
        title = f"Model Comparison: {outcome_label}"
    ax.set_title(title)

    ax.legend(loc=legend_loc)
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)

    return ax


def plot_multi_feature_fcod(
    fcod_results: dict[str, dict],
    outcomes: Optional[list[str]] = None,
    n_cols: int = 2,
    show_ci: bool = True,
    ci_alpha: float = 0.2,
    figsize_per_plot: tuple[float, float] = (5, 4),
    share_y: bool = False,
) -> plt.Figure:
    """
    Create a grid of FCOD plots for multiple features.

    Parameters
    ----------
    fcod_results : dict of dict
        Dictionary mapping feature names to their FCOD results.

    outcomes : list of str, optional
        Which outcomes to show. Default: ["SC", "SI", "TS0", "TS1"].

    n_cols : int, default=2
        Number of columns in the grid.

    show_ci : bool, default=True
        Whether to show confidence intervals.

    ci_alpha : float, default=0.2
        Transparency for CI bands.

    figsize_per_plot : tuple, default=(5, 4)
        Size of each subplot.

    share_y : bool, default=False
        Whether to share y-axis across all subplots.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing all subplots.

    Examples
    --------
    >>> fcods = compute_multi_feature_fcod(X, feature_names, pred_sets, y_true)
    >>> fig = plot_multi_feature_fcod(fcods)
    >>> plt.tight_layout()
    >>> plt.show()
    """
    n_features = len(fcod_results)
    n_rows = int(np.ceil(n_features / n_cols))

    figsize = (figsize_per_plot[0] * n_cols, figsize_per_plot[1] * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharey=share_y)

    # Flatten axes for easy iteration
    if n_features == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (feature_name, fcod) in enumerate(fcod_results.items()):
        ax = axes[i]
        plot_fcod(
            fcod,
            outcomes=outcomes,
            ax=ax,
            show_ci=show_ci,
            ci_alpha=ci_alpha,
            xlabel=feature_name,
            title=feature_name,
            legend_loc="upper right" if i == 0 else None,  # Legend only on first
        )

        # Only show legend on first plot to avoid clutter
        if i > 0:
            ax.get_legend().remove() if ax.get_legend() else None

    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig


def plot_interaction_fcod(
    interaction_result: dict,
    ax: Optional[plt.Axes] = None,
    cmap: str = "RdYlGn",
    vmin: float = 0,
    vmax: float = 1,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    colorbar_label: str = "Proportion",
    figsize: tuple[float, float] = (7, 6),
) -> plt.Axes:
    """
    Plot 2D interaction FCOD as a heatmap.

    Parameters
    ----------
    interaction_result : dict
        Result from compute_interaction_fcod.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on.

    cmap : str, default="RdYlGn"
        Colormap for the heatmap.

    vmin : float, default=0
        Minimum value for colormap.

    vmax : float, default=1
        Maximum value for colormap.

    xlabel : str, optional
        X-axis label (Feature 1).

    ylabel : str, optional
        Y-axis label (Feature 2).

    title : str, optional
        Plot title.

    colorbar_label : str, default="Proportion"
        Label for the colorbar.

    figsize : tuple, default=(7, 6)
        Figure size.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    grid1 = interaction_result["grid1"]
    grid2 = interaction_result["grid2"]
    values = interaction_result["values"]
    outcome = interaction_result.get("outcome", "")

    # Create meshgrid for pcolormesh
    X, Y = np.meshgrid(grid1, grid2)

    # Plot heatmap
    im = ax.pcolormesh(X, Y, values.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label)

    # Labels
    if xlabel is None:
        xlabel = "Feature 1"
    if ylabel is None:
        ylabel = "Feature 2"
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is None:
        outcome_label = OUTCOME_LABELS.get(outcome, outcome)
        title = f"Interaction FCOD: {outcome_label}"
    ax.set_title(title)

    return ax


def plot_uncertainty_zones(
    fcod_result: dict,
    ax: Optional[plt.Axes] = None,
    safe_threshold: float = 0.7,
    uncertain_threshold: float = 0.3,
    colors: Optional[dict[str, str]] = None,
    xlabel: Optional[str] = None,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (10, 4),
) -> plt.Axes:
    """
    Visualize decision zones based on outcome FCODs.

    Shows regions where the model is confident (high SC), uncertain
    (high TS0+TS1), or problematic (high SI).

    Parameters
    ----------
    fcod_result : dict
        Result from compute_fcod with CI.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on.

    safe_threshold : float, default=0.7
        SC proportion above which region is considered "safe".

    uncertain_threshold : float, default=0.3
        TS0+TS1 proportion above which region is "uncertain".

    colors : dict, optional
        Colors for zones: {"safe": ..., "uncertain": ..., "problematic": ...}

    xlabel : str, optional
        X-axis label.

    title : str, optional
        Plot title.

    figsize : tuple, default=(10, 4)
        Figure size.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if colors is None:
        colors = {
            "safe": "#2ecc71",
            "uncertain": "#f39c12",
            "problematic": "#e74c3c",
        }

    grid = fcod_result["grid"]
    sc = fcod_result["SC"]
    si = fcod_result["SI"]

    # Compute uncertainty: TS for merged binary, TS0+TS1 for original binary,
    # MC+MU for multiclass
    if "TS" in fcod_result:
        ts = fcod_result["TS"]
        ts_label = "TS"
    elif "TS0" in fcod_result:
        ts = fcod_result["TS0"] + fcod_result["TS1"]
        ts_label = "TS (0+1)"
    else:
        ts = fcod_result.get("MC", np.zeros_like(sc)) + fcod_result.get("MU", np.zeros_like(sc))
        ts_label = "MC + MU"

    # Classify zones
    safe_mask = sc >= safe_threshold
    uncertain_mask = ts >= uncertain_threshold
    problematic_mask = si >= 0.1  # Even small SI is concerning

    # Plot background zones
    ax.fill_between(grid, 0, 1, where=safe_mask, color=colors["safe"], alpha=0.3, label="Safe zone")
    ax.fill_between(
        grid, 0, 1, where=uncertain_mask & ~safe_mask, color=colors["uncertain"], alpha=0.3, label="Uncertain zone"
    )
    ax.fill_between(
        grid,
        0,
        1,
        where=problematic_mask & ~safe_mask & ~uncertain_mask,
        color=colors["problematic"],
        alpha=0.3,
        label="Problematic zone",
    )

    # Plot outcome curves on top
    ax.plot(grid, sc, color=OUTCOME_COLORS["SC"], linewidth=2, label="SC")
    ax.plot(grid, si, color=OUTCOME_COLORS["SI"], linewidth=2, label="SI")
    ax.plot(grid, ts, color="#3498db", linewidth=2, linestyle="--", label=ts_label)

    # Labels
    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Proportion")

    if title is None:
        feature_name = fcod_result.get("feature_name", "Feature")
        title = f"Decision Zones: {feature_name}"
    ax.set_title(title)

    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", ncol=2)
    ax.grid(True, alpha=0.3)

    return ax


def _plot_fcod_class_column(
    ax_main: plt.Axes,
    ax_density: Optional[plt.Axes],
    ax_std: Optional[plt.Axes],
    fcod_result: dict,
    feature_values: Optional[np.ndarray],
    colors: dict[str, str],
    outcomes: list[str],
    n_density_bins: int,
    std_ylim: Optional[tuple[float, float]],
    show_legend: bool,
    column_title: Optional[str],
    xlim: Optional[tuple[float, float]] = None,
    show_ylabel: bool = True,
    hatch: str | None = None,
) -> None:
    """
    Render one column (one class, one feature) into pre-created axes.

    Parameters
    ----------
    ax_main : plt.Axes
        Main stacked area axes.
    ax_density : plt.Axes or None
        Density histogram axes (below main), or None if not shown.
    ax_std : plt.Axes or None
        Std deviation axes, or None if not shown.
    fcod_result : dict
        Result from compute_fcod or similar, with 'grid' and outcome arrays.
    feature_values : np.ndarray or None
        Raw feature values for the density histogram.
    colors : dict
        Color mapping for each outcome key.
    outcomes : list of str
        Outcome keys to include in the stacked area.
    n_density_bins : int
        Number of histogram bins.
    std_ylim : tuple or None
        Fixed y-limits for the std axes.
    show_legend : bool
        Whether to show a legend on ax_main.
    column_title : str or None
        Title to set on ax_main.
    xlim : tuple or None
        Shared x-limits to apply to all axes. If None, uses grid min/max.
    show_ylabel : bool
        Whether to show y-axis labels and ticks. Set False for non-first columns.
    hatch : str or None, optional
        Hatch pattern applied to all stackplot poly collections (e.g. "///").
        When None, solid fill is used.
    """
    grid = fcod_result["grid"]
    present_outcomes = [o for o in outcomes if o in fcod_result]

    _xlim = xlim if xlim is not None else (grid.min(), grid.max())

    y_stack = np.vstack([fcod_result[o] for o in present_outcomes])
    poly_collections = ax_main.stackplot(
        grid,
        y_stack,
        labels=[OUTCOME_LABELS_SHORT.get(o, o) for o in present_outcomes],
        colors=[colors.get(o, "#333333") for o in present_outcomes],
        alpha=0.8,
    )
    if hatch is not None:
        for pc in poly_collections:
            pc.set_hatch(hatch)
            pc.set_edgecolor("white")
    ax_main.set_ylim(0, 1)
    ax_main.set_xlim(*_xlim)
    if not show_ylabel:
        ax_main.tick_params(axis="y", labelleft=False)

    if column_title is not None:
        ax_main.set_title(column_title)

    if show_legend:
        ax_main.legend(loc="upper right", fontsize=8)

    # Hide x-tick labels on main (not the bottom-most axes)
    if ax_density is not None or ax_std is not None:
        plt.setp(ax_main.get_xticklabels(), visible=False)

    if ax_density is not None and feature_values is not None:
        feature_values = np.asarray(feature_values)
        ax_density.hist(
            feature_values,
            bins=n_density_bins,
            range=_xlim,
            color="#888888",
            alpha=0.5,
            edgecolor="white",
            linewidth=0.5,
        )
        if show_ylabel:
            ax_density.set_ylabel("Count", fontsize=8)
        ax_density.tick_params(axis="y", labelsize=7)
        if not show_ylabel:
            ax_density.tick_params(axis="y", labelleft=False)
        ax_density.set_xlim(*_xlim)
        # Hide x-tick labels if std is below
        if ax_std is not None:
            plt.setp(ax_density.get_xticklabels(), visible=False)

    if ax_std is not None:
        for outcome in present_outcomes:
            std_key = f"{outcome}_std"
            if std_key in fcod_result:
                ax_std.plot(
                    grid,
                    fcod_result[std_key],
                    color=colors.get(outcome, "#333333"),
                    label=OUTCOME_LABELS_SHORT.get(outcome, outcome),
                )
        if show_ylabel:
            ax_std.set_ylabel("Std (%)", fontsize=8)
        ax_std.tick_params(axis="y", labelsize=7)
        if not show_ylabel:
            ax_std.tick_params(axis="y", labelleft=False)
        ax_std.set_xlim(*_xlim)
        if std_ylim is not None:
            ax_std.set_ylim(*std_ylim)


def plot_stacked_fcod_paired(
    fcod_by_class: dict[int, dict],
    feature_values_by_class: Optional[dict[int, np.ndarray]] = None,
    class_names: Optional[dict[int, str]] = None,
    figsize: tuple[float, float] = (12, 6),
    n_density_bins: int = 30,
    density_height: float = 0.12,
    std_height: float = 0.15,
    std_ylim: Optional[tuple[float, float]] = None,
    colors_by_class: Optional[dict[int, dict[str, str]]] = None,
    show_density: bool = True,
    show_std: bool = True,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Paired side-by-side stacked FCOD plots for two classes (single feature).

    Parameters
    ----------
    fcod_by_class : dict[int, dict]
        Mapping from class index to FCOD result dict.
        Example: {0: fcod_class0, 1: fcod_class1}
    feature_values_by_class : dict[int, np.ndarray], optional
        Mapping from class index to raw feature values.
        Required if show_density=True.
    class_names : dict[int, str], optional
        Custom display names per class. Default: {cls: f"Class {cls}"}.
    figsize : tuple, default=(12, 6)
        Overall figure size.
    n_density_bins : int, default=30
        Number of histogram bins for density subplots.
    density_height : float, default=0.12
        Relative height of density subplot vs main.
    std_height : float, default=0.15
        Relative height of std subplot vs main.
    std_ylim : tuple, optional
        Fixed (ymin, ymax) for all std axes.
    colors_by_class : dict[int, dict[str, str]], optional
        Color mapping per class. Default: OUTCOME_COLORS_BY_CLASS.
    show_density : bool, default=True
        Whether to show density histograms.
    show_std : bool, default=True
        Whether to show std deviation subplots.
    title : str, optional
        Overall figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing all subplots.

    Raises
    ------
    ValueError
        If show_density=True and feature_values_by_class is None.
    """
    warnings.warn(
        "plot_stacked_fcod_paired is deprecated. Use plot_stacked_fcod(fcod_by_class=...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if show_density and feature_values_by_class is None:
        raise ValueError("feature_values_by_class must be provided when show_density=True")

    if colors_by_class is None:
        colors_by_class = OUTCOME_COLORS_BY_CLASS

    if class_names is None:
        class_names = {cls: f"Class {cls}" for cls in fcod_by_class}

    classes = list(fcod_by_class.keys())

    # Determine if std data is available
    first_fcod = next(iter(fcod_by_class.values()))
    outcomes = _detect_outcome_keys(first_fcod)
    has_std = any(f"{o}_std" in first_fcod for o in outcomes)

    if show_std and not has_std:
        warnings.warn(
            "show_std=True but no '_std' keys found in fcod_result. Skipping std panel.",
            UserWarning,
            stacklevel=2,
        )
        show_std = False

    height_ratios = [1.0]
    if show_density:
        height_ratios.append(density_height)
    if show_std:
        height_ratios.append(std_height)

    n_subrows = len(height_ratios)
    n_cols = len(classes)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(n_subrows, n_cols, height_ratios=height_ratios, hspace=0.08, wspace=0.15)

    # Build axes per class column
    for col_idx, cls in enumerate(classes):
        fcod_result = fcod_by_class[cls]
        colors = colors_by_class.get(cls, OUTCOME_COLORS)
        fv = feature_values_by_class[cls] if feature_values_by_class is not None else None

        ax_main = fig.add_subplot(gs[0, col_idx])

        row_offset = 1
        ax_density = None
        ax_std = None

        if show_density:
            ax_density = fig.add_subplot(gs[row_offset, col_idx], sharex=ax_main)
            row_offset += 1

        if show_std:
            ax_std = fig.add_subplot(gs[row_offset, col_idx], sharex=ax_main)

        _plot_fcod_class_column(
            ax_main=ax_main,
            ax_density=ax_density,
            ax_std=ax_std,
            fcod_result=fcod_result,
            feature_values=fv,
            colors=colors,
            outcomes=outcomes,
            n_density_bins=n_density_bins,
            std_ylim=std_ylim,
            show_legend=(col_idx == 0),
            column_title=class_names.get(cls, f"Class {cls}"),
        )

    if title is not None:
        fig.suptitle(title, y=1.01)

    return fig


def plot_stacked_fcod_by_class(
    fcod_by_class: dict[int, dict[str, dict]],
    feature_values_by_class: Optional[dict[int, dict[str, np.ndarray]]] = None,
    class_names: Optional[dict[int, str]] = None,
    figsize_per_plot: tuple[float, float] = (6, 4),
    n_density_bins: int = 30,
    density_height: float = 0.12,
    std_height: float = 0.15,
    std_ylim: Optional[tuple[float, float]] = None,
    colors_by_class: Optional[dict[int, dict[str, str]]] = None,
    show_density: bool = True,
    show_std: bool = True,
) -> plt.Figure:
    """
    Multi-feature grid of paired stacked FCOD plots by class.

    Parameters
    ----------
    fcod_by_class : dict[int, dict[str, dict]]
        Nested mapping: class index → feature name → FCOD result dict.
        Example: {0: {"feat_a": fcod_a0, "feat_b": fcod_b0}, 1: {...}}
    feature_values_by_class : dict[int, dict[str, np.ndarray]], optional
        Nested mapping: class index → feature name → raw feature values.
        Required if show_density=True.
    class_names : dict[int, str], optional
        Custom display names per class. Default: {cls: f"Class {cls}"}.
    figsize_per_plot : tuple, default=(6, 4)
        Size per individual subplot cell (width per column, height per row).
    n_density_bins : int, default=30
        Number of histogram bins for density subplots.
    density_height : float, default=0.12
        Relative height of density subplot vs main.
    std_height : float, default=0.15
        Relative height of std subplot vs main.
    std_ylim : tuple, optional
        Fixed (ymin, ymax) for all std axes across all features.
    colors_by_class : dict[int, dict[str, str]], optional
        Color mapping per class. Default: OUTCOME_COLORS_BY_CLASS.
    show_density : bool, default=True
        Whether to show density histograms.
    show_std : bool, default=True
        Whether to show std deviation subplots.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing all subplots.

    Raises
    ------
    ValueError
        If ``show_density=True`` and ``feature_values_by_class`` is ``None``.
    """
    warnings.warn(
        "plot_stacked_fcod_by_class is deprecated. "
        "Call plot_stacked_fcod(fcod_by_class=...) in a loop over features instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if show_density and feature_values_by_class is None:
        raise ValueError("feature_values_by_class must be provided when show_density=True")

    if colors_by_class is None:
        colors_by_class = {cls: OUTCOME_COLORS for cls in fcod_by_class}

    if class_names is None:
        class_names = {cls: f"Class {cls}" for cls in fcod_by_class}

    classes = list(fcod_by_class.keys())
    features = list(next(iter(fcod_by_class.values())).keys())
    n_features = len(features)
    n_cols = len(classes)

    # Determine if std data is available
    first_fcod = next(iter(next(iter(fcod_by_class.values())).values()))
    outcomes = _detect_outcome_keys(first_fcod)
    has_std = any(f"{o}_std" in first_fcod for o in outcomes)

    if show_std and not has_std:
        warnings.warn(
            "show_std=True but no '_std' keys found in fcod results. Skipping std panel.",
            UserWarning,
            stacklevel=2,
        )
        show_std = False

    height_ratios_per_feature = [1.0]
    if show_density:
        height_ratios_per_feature.append(density_height)
    if show_std:
        height_ratios_per_feature.append(std_height)

    n_subrows = len(height_ratios_per_feature)
    total_rows = n_features * n_subrows
    all_height_ratios = height_ratios_per_feature * n_features

    fig_width = figsize_per_plot[0] * n_cols
    fig_height = figsize_per_plot[1] * n_features * sum(height_ratios_per_feature)
    fig = plt.figure(figsize=(fig_width, fig_height))

    gs = fig.add_gridspec(
        total_rows,
        n_cols,
        height_ratios=all_height_ratios,
        hspace=0.08,
        wspace=0.15,
    )

    for feat_idx, feature in enumerate(features):
        row_base = feat_idx * n_subrows

        for col_idx, cls in enumerate(classes):
            fcod_result = fcod_by_class[cls][feature]
            colors = colors_by_class.get(cls, OUTCOME_COLORS)
            fv = None
            if feature_values_by_class is not None:
                fv = feature_values_by_class[cls].get(feature)

            ax_main = fig.add_subplot(gs[row_base, col_idx])

            offset = 1
            ax_density = None
            ax_std = None

            if show_density:
                ax_density = fig.add_subplot(gs[row_base + offset, col_idx], sharex=ax_main)
                offset += 1

            if show_std:
                ax_std = fig.add_subplot(gs[row_base + offset, col_idx], sharex=ax_main)

            # Column header only on the first feature row
            col_title = class_names.get(cls, f"Class {cls}") if feat_idx == 0 else None

            _plot_fcod_class_column(
                ax_main=ax_main,
                ax_density=ax_density,
                ax_std=ax_std,
                fcod_result=fcod_result,
                feature_values=fv,
                colors=colors,
                outcomes=outcomes,
                n_density_bins=n_density_bins,
                std_ylim=std_ylim,
                show_legend=(feat_idx == 0),
                column_title=col_title,
                hatch=CLASS_HATCH_PATTERNS.get(cls),
            )

            # Feature name on the left column's main y-axis
            if col_idx == 0:
                ax_main.set_ylabel(feature, fontsize=9)

    return fig
