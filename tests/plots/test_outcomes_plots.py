"""
Tests for outcome distribution plotting functions.
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # Non-interactive backend for testing

from conformalpy.plots.outcomes import (
    plot_outcome_distribution_by_bins,
    plot_outcome_distribution_by_category,
)


def test_plot_outcome_distribution_by_bins():
    """plot_outcome_distribution_by_bins runs without error and returns expected objects."""
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    feature_values = np.random.uniform(0, 100, n_samples)
    # Create mock prediction sets (list of sets or lists)
    prediction_sets = [{0} if i % 3 == 0 else {0, 1} if i % 3 == 1 else {1} for i in range(n_samples)]
    y_true = np.random.randint(0, 2, n_samples)

    # Call the function
    result = plot_outcome_distribution_by_bins(
        feature_values=feature_values,
        prediction_sets=prediction_sets,
        y_true=y_true,
        feature_name="Test Feature",
        n_bins=5,
        show_counts=True,
        normalize=True,
    )

    # Check return type: should be a tuple of (fig, ax, bin_stats) when normalize=True and show_counts=True
    assert isinstance(result, tuple)
    assert len(result) == 3  # fig, ax, bin_stats
    fig, ax, bin_stats = result
    assert hasattr(fig, 'axes')  # Figure-like
    assert hasattr(ax, 'plot')   # Axes-like
    assert hasattr(bin_stats, 'head')  # DataFrame-like


def test_plot_outcome_distribution_by_category():
    """plot_outcome_distribution_by_category runs without error and returns expected objects."""
    # Create synthetic data
    np.random.seed(42)
    n_samples = 100
    # Categorical feature with 3 categories
    categories = ['A', 'B', 'C']
    feature_values = np.random.choice(categories, n_samples)
    # Create mock prediction sets
    prediction_sets = [{0} if i % 3 == 0 else {0, 1} if i % 3 == 1 else {1} for i in range(n_samples)]
    y_true = np.random.randint(0, 2, n_samples)

    # Call the function
    result = plot_outcome_distribution_by_category(
        categories=feature_values,
        prediction_sets=prediction_sets,
        y_true=y_true,
        category_name="Test Category",
        show_counts=True,
        normalize=True,
    )

    # Check return type: should be a tuple of (fig, ax, category_stats)
    assert isinstance(result, tuple)
    assert len(result) == 3  # fig, ax, category_stats
    fig, ax, category_stats = result
    assert hasattr(fig, 'axes')  # Figure-like
    assert hasattr(ax, 'plot')   # Axes-like
    assert hasattr(category_stats, 'head')  # DataFrame-like