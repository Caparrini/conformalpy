"""Rare category handling helpers for conformal prediction visualizations.

This module provides shared functions for collapsing rare categories in
prediction-set profile plots to eliminate code duplication.
"""

from __future__ import annotations

from typing import Literal, List
import pandas as pd


def collapse_rare_categories(
    counts: pd.Series,
    *,
    top_n: int | None = None,
    min_count: int | None = None,
    other_label: str = "Other",
    sort_by: Literal["count", "name"] = "count",
    ascending: bool = False,
) -> List[str]:
    """Collapse rare categories in a value count series.

    Parameters
    ----------
    counts : pd.Series
        Value counts series where index is the category and values are counts.
    top_n : int, optional
        Keep only the top N categories by count. If None, no top-N filtering.
    min_count : int, optional
        Keep only categories with count >= min_count. If None, no minimum count filtering.
    other_label : str, default="Other"
        Label to use for the collapsed "other" category.
    sort_by : {"count", "name"}, default="count"
        How to sort the categories before applying top_n filter.
    ascending : bool, default=False
        Sort order. If False (default), sort descending (highest first).

    Returns
    -------
    categories : list[str]
        List of category labels to keep, with "Other" appended if any categories
        were collapsed.
    """
    if len(counts) == 0:
        return []

    # Make a copy to avoid modifying the original
    counts_copy = counts.copy()

    # Apply minimum count filter first
    if min_count is not None:
        counts_copy = counts_copy[counts_copy >= min_count]

    # Apply sorting
    if sort_by == "count":
        counts_copy = counts_copy.sort_values(ascending=ascending)
    elif sort_by == "name":
        counts_copy = counts_copy.sort_index(ascending=ascending)
    else:
        raise ValueError(f"sort_by must be 'count' or 'name', got {sort_by}")

    # Apply top_n filter
    if top_n is not None:
        counts_copy = counts_copy.head(top_n)

    # Determine if we need an "Other" category
    original_len = len(counts)
    kept_len = len(counts_copy)
    needs_other = kept_len < original_len

    # Get the kept categories
    categories = list(counts_copy.index)

    # Add "Other" if needed
    if needs_other:
        categories.append(other_label)

    return categories