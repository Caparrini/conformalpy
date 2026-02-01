# File: conformalpy/plots/regression.py
"""
Visualization functions for conformal regression.

This module provides plots for visualizing prediction intervals:
- plot_prediction_intervals: intervals with true values
- plot_interval_widths: histogram of interval widths
- plot_coverage_by_alpha: coverage vs alpha trade-off
- plot_residuals_vs_intervals: residuals compared to interval bounds
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Union


def plot_prediction_intervals(
    y_true,
    intervals,
    *,
    y_pred: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    sort_by: str = 'y_true',
    max_samples: Optional[int] = 100,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot prediction intervals with true values.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    y_pred : array-like of shape (n_samples,), optional
        Point predictions. If None, uses interval midpoints.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    sort_by : {'y_true', 'y_pred', 'width', 'none'}, default='y_true'
        How to sort samples for display.
    max_samples : int, optional, default=100
        Maximum samples to display. If None, shows all.
    title : str, optional
        Plot title. If None, auto-generates with coverage.
    figsize : tuple, default=(12, 6)
        Figure size if creating new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    y_true = np.asarray(y_true)
    intervals = np.asarray(intervals)

    if y_pred is None:
        y_pred = (intervals[:, 0] + intervals[:, 1]) / 2
    else:
        y_pred = np.asarray(y_pred)

    # Compute coverage
    covered = (y_true >= intervals[:, 0]) & (y_true <= intervals[:, 1])
    coverage = np.mean(covered)

    # Sort samples
    if sort_by == 'y_true':
        sort_idx = np.argsort(y_true)
    elif sort_by == 'y_pred':
        sort_idx = np.argsort(y_pred)
    elif sort_by == 'width':
        widths = intervals[:, 1] - intervals[:, 0]
        sort_idx = np.argsort(widths)
    else:
        sort_idx = np.arange(len(y_true))

    # Limit samples
    if max_samples is not None and len(sort_idx) > max_samples:
        # Take evenly spaced samples
        step = len(sort_idx) // max_samples
        sort_idx = sort_idx[::step][:max_samples]

    # Apply sorting
    y_true_sorted = y_true[sort_idx]
    intervals_sorted = intervals[sort_idx]
    covered_sorted = covered[sort_idx]

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    n_show = len(sort_idx)
    x_pos = np.arange(n_show)

    # Plot intervals as shaded region
    ax.fill_between(
        x_pos,
        intervals_sorted[:, 0],
        intervals_sorted[:, 1],
        alpha=0.3,
        color='blue',
        label='Prediction interval'
    )

    # Plot true values
    ax.scatter(
        x_pos[covered_sorted],
        y_true_sorted[covered_sorted],
        color='green',
        s=20,
        label='Covered',
        zorder=5
    )
    ax.scatter(
        x_pos[~covered_sorted],
        y_true_sorted[~covered_sorted],
        color='red',
        s=20,
        label='Not covered',
        zorder=5
    )

    # Labels
    ax.set_xlabel(f'Sample (sorted by {sort_by})')
    ax.set_ylabel('Value')
    ax.legend()

    # Title
    if title is None:
        title = f'Prediction Intervals (Coverage: {coverage:.1%})'
    ax.set_title(title)

    return fig, ax


def plot_interval_widths(
    intervals,
    *,
    ax: Optional[plt.Axes] = None,
    bins: int = 30,
    title: Optional[str] = None,
    show_stats: bool = True,
    figsize: Tuple[int, int] = (8, 5),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot histogram of interval widths.

    Parameters
    ----------
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    bins : int, default=30
        Number of histogram bins.
    title : str, optional
        Plot title.
    show_stats : bool, default=True
        Whether to show mean/median statistics.
    figsize : tuple, default=(8, 5)
        Figure size if creating new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    intervals = np.asarray(intervals)
    widths = intervals[:, 1] - intervals[:, 0]

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Plot histogram
    ax.hist(widths, bins=bins, edgecolor='black', alpha=0.7)

    # Add statistics
    if show_stats:
        mean_width = np.mean(widths)
        median_width = np.median(widths)
        ax.axvline(mean_width, color='red', linestyle='--', label=f'Mean: {mean_width:.2f}')
        ax.axvline(median_width, color='orange', linestyle=':', label=f'Median: {median_width:.2f}')
        ax.legend()

    # Labels
    ax.set_xlabel('Interval Width')
    ax.set_ylabel('Count')

    if title is None:
        title = 'Distribution of Interval Widths'
    ax.set_title(title)

    return fig, ax


def plot_coverage_by_alpha(
    alphas: List[float],
    coverages: List[float],
    *,
    widths: Optional[List[float]] = None,
    ax: Optional[plt.Axes] = None,
    show_target: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 5),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot coverage vs alpha with optional interval widths.

    Parameters
    ----------
    alphas : list of float
        Miscoverage levels tested.
    coverages : list of float
        Empirical coverage for each alpha.
    widths : list of float, optional
        Average interval widths for each alpha.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    show_target : bool, default=True
        Whether to show 1-alpha target line.
    title : str, optional
        Plot title.
    figsize : tuple, default=(8, 5)
        Figure size if creating new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    alphas = np.asarray(alphas)
    coverages = np.asarray(coverages)

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Plot empirical coverage
    ax.plot(alphas, coverages, 'bo-', linewidth=2, markersize=8, label='Empirical coverage')

    # Plot target line
    if show_target:
        targets = 1 - alphas
        ax.plot(alphas, targets, 'r--', linewidth=2, label='Target (1-α)')

    ax.set_xlabel('Alpha (α)')
    ax.set_ylabel('Coverage')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # Add widths on secondary axis if provided
    if widths is not None:
        widths = np.asarray(widths)
        ax2 = ax.twinx()
        ax2.plot(alphas, widths, 'g^-', linewidth=2, markersize=8, label='Avg width')
        ax2.set_ylabel('Average Interval Width', color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.legend(loc='lower right')

    if title is None:
        title = 'Coverage vs Alpha'
    ax.set_title(title)

    return fig, ax


def plot_residuals_vs_intervals(
    y_true,
    y_pred,
    intervals,
    *,
    ax: Optional[plt.Axes] = None,
    highlight_uncovered: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot residuals compared to interval bounds.

    Shows how residuals compare to the interval half-widths,
    highlighting points that fall outside their intervals.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    y_pred : array-like of shape (n_samples,)
        Point predictions.
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    highlight_uncovered : bool, default=True
        Whether to highlight points outside intervals.
    title : str, optional
        Plot title.
    figsize : tuple, default=(8, 6)
        Figure size if creating new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    intervals = np.asarray(intervals)

    residuals = y_true - y_pred
    half_widths = (intervals[:, 1] - intervals[:, 0]) / 2
    covered = (y_true >= intervals[:, 0]) & (y_true <= intervals[:, 1])

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    if highlight_uncovered:
        ax.scatter(
            half_widths[covered],
            np.abs(residuals[covered]),
            color='green',
            alpha=0.5,
            label='Covered'
        )
        ax.scatter(
            half_widths[~covered],
            np.abs(residuals[~covered]),
            color='red',
            alpha=0.7,
            label='Not covered'
        )
    else:
        ax.scatter(half_widths, np.abs(residuals), alpha=0.5)

    # Add diagonal line (residual = half_width means on boundary)
    max_val = max(half_widths.max(), np.abs(residuals).max())
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Boundary')

    ax.set_xlabel('Interval Half-Width')
    ax.set_ylabel('|Residual|')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if title is None:
        coverage = np.mean(covered)
        title = f'Residuals vs Interval Width (Coverage: {coverage:.1%})'
    ax.set_title(title)

    return fig, ax
