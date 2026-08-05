"""
Outcome distribution plots for conformal prediction analysis.

This module provides functions to visualize how conformal prediction outcomes
(SC, SI, TS0, TS1, Empty) are distributed across feature values.

**Available Functions:**

- `plot_outcome_distribution_by_bins`: Stacked bar chart showing outcome
  distribution by bins of a numeric feature.
- `plot_outcome_distribution_by_category`: Stacked bar chart showing outcome
  distribution by categorical variable.
"""

import warnings
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..outcomes import categorize_outcomes_vectorized

# Default colors for outcomes (consistent with FCOD plots)
DEFAULT_OUTCOME_COLORS = {
    "SC": "#2ca02c",  # Green - correct and confident
    "SI": "#d62728",  # Red - wrong but confident
    "TS0": "#f7dc6f",  # Light yellow - uncertain covered, true=0
    "TS1": "#f39c12",  # Yellow-orange - uncertain covered, true=1
    "TS": "#f1c40f",  # Bright yellow - merged uncertain (TS0+TS1)
    "Empty": "#7f7f7f",  # Gray - empty set
}


def plot_outcome_distribution_by_bins(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    n_bins: int = 10,
    bin_method: Literal["quantile", "uniform"] = "quantile",
    bin_edges: Optional[np.ndarray] = None,
    show_counts: bool = True,
    normalize: bool = True,
    title: str = None,
    feature_name: str = "Feature",
    figsize: tuple = (12, 6),
    colors: dict = None,
    ax: plt.Axes = None,
) -> tuple:
    """
    Plot stacked bar chart showing outcome distribution by feature bins.

    This visualization shows how conformal prediction outcomes (SC, SI, TS0, TS1)
    are distributed across different values of a numeric feature. Each bar represents
    a bin of feature values, with colors indicating the proportion of each outcome.

    Parameters
    ----------
    feature_values : array-like of shape (n_samples,)
        Numeric feature values used to create bins.

    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    n_bins : int, default=10
        Number of bins to create. Ignored if bin_edges is provided.

    bin_method : {"quantile", "uniform"}, default="quantile"
        Method for creating bins:

        - "quantile": Create bins with approximately equal sample sizes
        - "uniform": Create bins with equal width

    bin_edges : array-like, optional
        Custom bin edges. If provided, n_bins and bin_method are ignored.
        Must have length n_bins + 1.

    show_counts : bool, default=True
        If True, annotate bars with sample count per bin.

    normalize : bool, default=True
        If True, bars sum to 1 within each bin (proportions).
        If False, show raw counts.

    title : str, optional
        Plot title. If None, uses a default based on feature_name.

    feature_name : str, default="Feature"
        Name of the feature for axis labels.

    figsize : tuple, default=(12, 6)
        Figure size.

    colors : dict, optional
        Custom colors for outcomes. Keys are outcome names
        ("SC", "SI", "TS0", "TS1", "Empty"), values are color strings.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.

    ax : matplotlib.axes.Axes
        The axes object.

    bin_stats : pandas.DataFrame
        DataFrame with outcome counts/proportions per bin.

    See Also
    --------
    plot_outcome_distribution_by_category : For categorical features.
    conformalpy.outcomes.categorize_outcomes : Compute outcomes from prediction sets.

    Examples
    --------
    >>> from conformalpy.plots import plot_outcome_distribution_by_bins
    >>> # Using quantile-based bins (default)
    >>> fig, ax, stats = plot_outcome_distribution_by_bins(
    ...     X_test["fico_score"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     feature_name="FICO Score",
    ...     n_bins=8
    ... )

    >>> # Using custom bin edges (e.g., industry-standard credit tiers)
    >>> credit_tiers = [300, 580, 670, 740, 800, 850]
    >>> fig, ax, stats = plot_outcome_distribution_by_bins(
    ...     X_test["fico_score"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     bin_edges=credit_tiers,
    ...     feature_name="FICO Score"
    ... )

    Notes
    -----
    **Interpreting the plot:**

    - **High SC (green)** regions indicate where the model is both confident
      and correct - good candidates for automation.
    - **High SI (red)** regions indicate problematic areas where the model
      is overconfident - may need recalibration or additional features.
    - **High TS (blue/purple)** regions indicate uncertainty - good candidates
      for manual review or additional data collection.
    - The balance between TS0 and TS1 shows class distribution within uncertain
      predictions.

    For FICO scores in credit scoring:
    - Expect higher SC at score extremes (very high/low scores are predictable)
    - Expect higher TS in mid-range scores (borderline cases)
    - SI should ideally be low across all bins
    """
    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)

    if len(feature_values) != len(prediction_sets):
        raise ValueError(
            f"Length mismatch: feature_values has {len(feature_values)} elements, "
            f"prediction_sets has {len(prediction_sets)} elements"
        )
    if len(feature_values) != len(y_true):
        raise ValueError(
            f"Length mismatch: feature_values has {len(feature_values)} elements, y_true has {len(y_true)} elements"
        )

    # Categorize outcomes
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

    # Create bins
    if bin_edges is not None:
        edges = np.asarray(bin_edges)
    elif bin_method == "quantile":
        # Quantile-based bins for equal sample sizes
        percentiles = np.linspace(0, 100, n_bins + 1)
        edges = np.percentile(feature_values, percentiles)
        # Handle duplicate edges from tied values
        edges = np.unique(edges)
    else:  # uniform
        edges = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)

    # Assign samples to bins
    bin_indices = np.digitize(feature_values, edges[1:-1])

    # Create DataFrame for aggregation
    df = pd.DataFrame(
        {
            "bin": bin_indices,
            "outcome": outcomes,
            "feature": feature_values,
        }
    )

    # Create bin labels
    bin_labels = []
    for i in range(len(edges) - 1):
        if i == 0:
            label = f"<{edges[1]:.0f}"
        elif i == len(edges) - 2:
            label = f">{edges[-2]:.0f}"
        else:
            label = f"{edges[i]:.0f}-{edges[i + 1]:.0f}"
        bin_labels.append(label)

    # Aggregate counts per bin and outcome
    outcome_order = ["SC", "SI", "TS0", "TS1", "Empty"]
    counts = df.groupby(["bin", "outcome"]).size().unstack(fill_value=0)

    # Ensure all outcomes are present
    for outcome in outcome_order:
        if outcome not in counts.columns:
            counts[outcome] = 0
    counts = counts[outcome_order]

    # Create bin stats DataFrame
    bin_stats = counts.copy()
    bin_stats["total"] = bin_stats.sum(axis=1)

    # Add bin labels and centers
    bin_stats["bin_label"] = [bin_labels[i] if i < len(bin_labels) else "Unknown" for i in bin_stats.index]
    bin_stats["bin_center"] = [(edges[i] + edges[min(i + 1, len(edges) - 1)]) / 2 for i in bin_stats.index]

    if normalize:
        plot_data = counts.div(counts.sum(axis=1), axis=0).fillna(0)
    else:
        plot_data = counts

    # Set up colors
    if colors is None:
        colors = DEFAULT_OUTCOME_COLORS

    # Create plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    x = np.arange(len(plot_data))
    width = 0.8

    # Create stacked bars
    bottom = np.zeros(len(plot_data))
    for outcome in outcome_order:
        if outcome in plot_data.columns:
            values = plot_data[outcome].values
            ax.bar(x, values, width, bottom=bottom, label=outcome, color=colors.get(outcome, "#333333"))
            bottom += values

    # Add count annotations
    if show_counts:
        totals = counts.sum(axis=1).values
        for i, total in enumerate(totals):
            y_pos = bottom[i] if normalize else total
            ax.text(i, y_pos + 0.02, f"n={int(total)}", ha="center", va="bottom", fontsize=8)

    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels([bin_labels[i] if i < len(bin_labels) else "" for i in plot_data.index], rotation=45, ha="right")
    ax.set_xlabel(feature_name)

    if normalize:
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1.15 if show_counts else 1.05)
    else:
        ax.set_ylabel("Count")
        ax.set_ylim(0, bottom.max() * 1.15 if show_counts else bottom.max() * 1.05)

    if title is None:
        title = f"Outcome Distribution by {feature_name}"
    ax.set_title(title)

    ax.legend(loc="upper right", title="Outcome")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    return fig, ax, bin_stats


def plot_outcome_distribution_by_category(
    categories: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    top_n: int = None,
    min_count: int = None,
    other_label: str = "Other",
    sort_by: Literal["count", "sc_rate", "si_rate", "alpha"] = "count",
    ascending: bool = False,
    category_order: list[str] | None = None,
    normalize: bool = True,
    show_counts: bool = True,
    count_rotation: int = 0,
    show_title: bool = True,
    title: str = None,
    category_name: str = "Category",
    figsize: tuple = (12, 6),
    colors: dict = None,
    rotate_xticks: int = 45,
    legend_loc: str = "upper right",
    legend_bbox_to_anchor: tuple = None,
    show_legend: bool = True,
    ax: plt.Axes = None,
) -> tuple:
    """
    Plot stacked bar chart showing outcome distribution by categorical variable.

    This visualization shows how conformal prediction outcomes (SC, SI, TS0, TS1)
    are distributed across different categories. Each bar represents a category,
    with colors indicating the proportion of each outcome.

    Parameters
    ----------
    categories : array-like of shape (n_samples,)
        Categorical variable values.

    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    top_n : int, optional
        Only show top N categories by count. Other categories are collapsed
        into a single "Other" category.

    min_count : int, optional
        Only show categories with at least this many samples. Others are
        collapsed into "Other".

    other_label : str, default="Other"
        Label for collapsed categories. Set to None to exclude them entirely.

    sort_by : {"count", "sc_rate", "si_rate", "alpha"}, default="count"
        How to sort categories:

        - "count": By sample count
        - "sc_rate": By SC proportion (highest first if ascending=False)
        - "si_rate": By SI proportion
        - "alpha": Alphabetically

    ascending : bool, default=False
        Sort order. False means descending (highest first).

    category_order : list of str, optional
        Explicit ordering of bars. When provided, listed categories appear in
        the given order regardless of ``sort_by``; categories present in the
        data but not in the list are appended afterwards in the order produced
        by ``sort_by``. Use this for ordinal categorical variables (e.g.
        ``emp_length``). A ``UserWarning`` is emitted when none of the listed
        categories are found in the data (likely a typo).

    normalize : bool, default=True
        If True, bars sum to 1 within each category (proportions).
        If False, show raw counts.

    show_counts : bool, default=True
        If True, annotate bars with sample count per category.

    count_rotation : int, default=0
        Rotation angle (degrees) for the ``n=<count>`` annotations on top of
        each bar. Useful when there are many categories and horizontal labels
        overlap. When non-zero, the y-axis upper limit is automatically
        enlarged to accommodate the rotated text.

    show_title : bool, default=True
        If False, no title is drawn (the ``title`` argument is ignored).

    title : str, optional
        Plot title. If None, uses a default based on category_name.

    category_name : str, default="Category"
        Name of the categorical variable for axis labels.

    figsize : tuple, default=(12, 6)
        Figure size.

    colors : dict, optional
        Custom colors for outcomes.

    rotate_xticks : int, default=45
        Rotation angle for x-axis labels.

    legend_loc : str, default="upper right"
        Matplotlib ``loc`` string for the legend (e.g. ``"upper left"``,
        ``"lower center"``).

    legend_bbox_to_anchor : tuple, optional
        If set, passed to ``ax.legend(bbox_to_anchor=...)`` — typically used
        with ``legend_loc="upper left"`` and ``(1.02, 1.0)`` to place the
        legend outside the axes on the right.

    show_legend : bool, default=True
        If False, the outcome legend is omitted entirely.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.

    ax : matplotlib.axes.Axes
        The axes object.

    category_stats : pandas.DataFrame
        DataFrame with outcome counts/proportions per category.

    See Also
    --------
    plot_outcome_distribution_by_bins : For numeric features.
    conformalpy.outcomes.categorize_outcomes : Compute outcomes from prediction sets.

    Examples
    --------
    >>> from conformalpy.plots import plot_outcome_distribution_by_category
    >>> fig, ax, stats = plot_outcome_distribution_by_category(
    ...     X_test["home_ownership"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     category_name="Home Ownership",
    ...     top_n=5
    ... )

    >>> # Sort by SC rate to find best-performing categories
    >>> fig, ax, stats = plot_outcome_distribution_by_category(
    ...     X_test["purpose"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     sort_by="sc_rate",
    ...     ascending=False,
    ...     top_n=10
    ... )

    Notes
    -----
    **Interpreting the plot:**

    Categories with high SC rates indicate segments where the model performs
    well and predictions can be trusted. Categories with high SI rates may
    need additional features or specialized models.

    For P2P lending categorical variables:

    - **Home ownership**: Own/mortgage often has higher SC (more financial stability)
    - **Loan purpose**: Debt consolidation may show different patterns than
      small business loans
    - **Employment length**: Longer employment often correlates with higher SC
    """
    categories = np.asarray(categories)
    y_true = np.asarray(y_true)

    if len(categories) != len(prediction_sets):
        raise ValueError(
            f"Length mismatch: categories has {len(categories)} elements, "
            f"prediction_sets has {len(prediction_sets)} elements"
        )
    if len(categories) != len(y_true):
        raise ValueError(
            f"Length mismatch: categories has {len(categories)} elements, y_true has {len(y_true)} elements"
        )

    # Categorize outcomes
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

    # Create DataFrame
    df = pd.DataFrame(
        {
            "category": categories,
            "outcome": outcomes,
        }
    )

    # Collapse rare categories
    if top_n is not None or min_count is not None:
        value_counts = df["category"].value_counts()

        if top_n is not None:
            keep_categories = set(value_counts.nlargest(top_n).index)
        else:
            keep_categories = set(value_counts.index)

        if min_count is not None:
            keep_categories = keep_categories & set(value_counts[value_counts >= min_count].index)

        if other_label is not None:
            df.loc[~df["category"].isin(keep_categories), "category"] = other_label
        else:
            df = df[df["category"].isin(keep_categories)]

    # Aggregate counts per category and outcome
    outcome_order = ["SC", "SI", "TS0", "TS1", "Empty"]
    counts = df.groupby(["category", "outcome"]).size().unstack(fill_value=0)

    # Ensure all outcomes are present
    for outcome in outcome_order:
        if outcome not in counts.columns:
            counts[outcome] = 0
    counts = counts[outcome_order]

    # Create category stats DataFrame
    category_stats = counts.copy()
    category_stats["total"] = category_stats.sum(axis=1)

    # Compute rates
    for outcome in outcome_order:
        category_stats[f"{outcome}_rate"] = (category_stats[outcome] / category_stats["total"]).fillna(0)

    # Sort categories
    if sort_by == "count":
        sort_col = "total"
    elif sort_by == "sc_rate":
        sort_col = "SC_rate"
    elif sort_by == "si_rate":
        sort_col = "SI_rate"
    elif sort_by == "alpha":
        sort_col = None
        category_stats = category_stats.sort_index(ascending=ascending)
    else:
        raise ValueError(f"Unknown sort_by value: {sort_by}")

    if sort_col is not None:
        category_stats = category_stats.sort_values(sort_col, ascending=ascending)

    # Apply explicit category order (overrides sort_by for listed categories)
    if category_order is not None:
        listed = [c for c in category_order if c in category_stats.index]
        remaining = [c for c in category_stats.index if c not in category_order]
        if not listed and category_order:
            warnings.warn(
                "category_order contains no categories present in the data; "
                "falling back to sort_by order.",
                UserWarning,
                stacklevel=2,
            )
        else:
            category_stats = category_stats.reindex(listed + remaining)

    # Move "Other" to the end if present
    if other_label is not None and other_label in category_stats.index:
        other_row = category_stats.loc[[other_label]]
        category_stats = category_stats.drop(other_label)
        category_stats = pd.concat([category_stats, other_row])

    # Prepare plot data
    counts_sorted = category_stats[outcome_order]

    if normalize:
        plot_data = counts_sorted.div(counts_sorted.sum(axis=1), axis=0).fillna(0)
    else:
        plot_data = counts_sorted

    # Set up colors
    if colors is None:
        colors = DEFAULT_OUTCOME_COLORS

    # Create plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    x = np.arange(len(plot_data))
    width = 0.8

    # Create stacked bars
    bottom = np.zeros(len(plot_data))
    for outcome in outcome_order:
        if outcome in plot_data.columns:
            values = plot_data[outcome].values
            ax.bar(x, values, width, bottom=bottom, label=outcome, color=colors.get(outcome, "#333333"))
            bottom += values

    # Add count annotations
    if show_counts:
        totals = counts_sorted.sum(axis=1).values
        for i, total in enumerate(totals):
            y_pos = bottom[i] if normalize else total
            ax.text(i, y_pos + 0.02, f"n={int(total)}", ha="center", va="bottom",
                    fontsize=8, rotation=count_rotation)

    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels(plot_data.index, rotation=rotate_xticks, ha="right")
    ax.set_xlabel(category_name)

    _count_headroom = 1.30 if (show_counts and count_rotation) else (1.15 if show_counts else 1.05)
    if normalize:
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, _count_headroom)
    else:
        ax.set_ylabel("Count")
        ax.set_ylim(0, bottom.max() * _count_headroom)

    if show_title:
        if title is None:
            title = f"Outcome Distribution by {category_name}"
        ax.set_title(title)

    if show_legend:
        _legend_kwargs = {"loc": legend_loc, "title": "Outcome"}
        if legend_bbox_to_anchor is not None:
            _legend_kwargs["bbox_to_anchor"] = legend_bbox_to_anchor
        ax.legend(**_legend_kwargs)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    return fig, ax, category_stats
