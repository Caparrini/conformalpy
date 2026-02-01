# File: conformalpy/evaluation/regression_metrics.py
"""
Evaluation metrics for conformal regression.

This module provides metrics for evaluating conformal prediction intervals:
- interval_coverage_score: proportion of true values within intervals
- average_interval_width: mean width of prediction intervals
- winkler_score: penalized interval scoring rule
- regression_summary: combined summary statistics
"""

import numpy as np
from typing import Dict


def _validate_intervals(y_true, intervals):
    """
    Validate inputs for regression metrics.

    Parameters
    ----------
    y_true : array-like
        True target values.
    intervals : array-like
        Prediction intervals of shape (n_samples, 2).

    Returns
    -------
    y_true : np.ndarray
        Validated y values.
    intervals : np.ndarray
        Validated intervals array.

    Raises
    ------
    ValueError
        If shapes are incompatible.
    """
    y_true = np.asarray(y_true)
    intervals = np.asarray(intervals)

    if intervals.ndim != 2 or intervals.shape[1] != 2:
        raise ValueError(
            f"intervals must have shape (n_samples, 2), got {intervals.shape}"
        )

    if len(y_true) != len(intervals):
        raise ValueError(
            f"y_true and intervals must have same length, "
            f"got {len(y_true)} and {len(intervals)}"
        )

    return y_true, intervals


def interval_coverage_score(y_true, intervals) -> float:
    """
    Compute the proportion of true values within prediction intervals.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals. Column 0 is lower bound, column 1 is upper bound.

    Returns
    -------
    coverage : float
        Proportion of samples where y_true is within [lower, upper].

    Examples
    --------
    >>> y_true = [1.0, 2.0, 3.0]
    >>> intervals = [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]]
    >>> interval_coverage_score(y_true, intervals)
    1.0
    """
    y_true, intervals = _validate_intervals(y_true, intervals)

    lower = intervals[:, 0]
    upper = intervals[:, 1]

    covered = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(covered))


def average_interval_width(intervals) -> float:
    """
    Compute the mean width of prediction intervals.

    Parameters
    ----------
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals. Column 0 is lower bound, column 1 is upper bound.

    Returns
    -------
    width : float
        Mean interval width (upper - lower).

    Examples
    --------
    >>> intervals = [[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]]
    >>> average_interval_width(intervals)
    2.0
    """
    intervals = np.asarray(intervals)

    if intervals.ndim != 2 or intervals.shape[1] != 2:
        raise ValueError(
            f"intervals must have shape (n_samples, 2), got {intervals.shape}"
        )

    widths = intervals[:, 1] - intervals[:, 0]
    return float(np.mean(widths))


# Alias for sklearn-style naming consistency
interval_width_score = average_interval_width


def winkler_score(y_true, intervals, *, alpha: float) -> float:
    """
    Compute the Winkler interval score.

    The Winkler score penalizes both interval width and coverage failures.
    It equals the interval width when the true value is covered, and adds
    a penalty proportional to how far outside the interval the true value is.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals. Column 0 is lower bound, column 1 is upper bound.
    alpha : float
        The nominal miscoverage level. Used to scale the penalty for
        uncovered observations. Lower alpha means higher penalty.

    Returns
    -------
    score : float
        Mean Winkler score (lower is better).

    Notes
    -----
    The Winkler score for a single observation is:

    .. math::

        W_i = (u_i - l_i) + \\frac{2}{\\alpha}(l_i - y_i)\\mathbf{1}_{y_i < l_i}
              + \\frac{2}{\\alpha}(y_i - u_i)\\mathbf{1}_{y_i > u_i}

    where :math:`l_i` and :math:`u_i` are the lower and upper bounds.

    References
    ----------
    .. [1] Winkler, R. L. (1972). A decision-theoretic approach to
           interval estimation. Journal of the American Statistical
           Association, 67(337), 187-191.

    Examples
    --------
    >>> y_true = [1.5, 3.0]
    >>> intervals = [[1.0, 2.0], [1.0, 2.0]]  # second is above
    >>> winkler_score(y_true, intervals, alpha=0.1)
    11.0
    """
    y_true, intervals = _validate_intervals(y_true, intervals)

    lower = intervals[:, 0]
    upper = intervals[:, 1]
    widths = upper - lower

    # Compute penalties for values outside intervals
    penalty_below = (2 / alpha) * (lower - y_true) * (y_true < lower)
    penalty_above = (2 / alpha) * (y_true - upper) * (y_true > upper)

    scores = widths + penalty_below + penalty_above
    return float(np.mean(scores))


def regression_summary(
    y_true,
    intervals,
    *,
    alpha: float = 0.1,
) -> Dict[str, float]:
    """
    Compute summary statistics for conformal regression.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals.
    alpha : float, default=0.1
        Nominal miscoverage level (used for Winkler score).

    Returns
    -------
    summary : dict
        Dictionary with keys:
        - 'coverage': proportion of true values within intervals
        - 'avg_width': mean interval width
        - 'winkler': Winkler interval score
        - 'n_samples': number of samples

    Examples
    --------
    >>> y_true = [1.0, 2.0, 3.0]
    >>> intervals = [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]]
    >>> summary = regression_summary(y_true, intervals, alpha=0.1)
    >>> print(f"Coverage: {summary['coverage']:.1%}")
    Coverage: 100.0%
    """
    y_true, intervals = _validate_intervals(y_true, intervals)

    return {
        "coverage": interval_coverage_score(y_true, intervals),
        "avg_width": average_interval_width(intervals),
        "winkler": winkler_score(y_true, intervals, alpha=alpha),
        "n_samples": len(y_true),
    }
