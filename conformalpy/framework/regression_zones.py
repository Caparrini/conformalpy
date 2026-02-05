# File: conformalpy/framework/regression_zones.py
"""
Operational framework for conformal regression.

This module provides zone classification for regression prediction intervals,
enabling operational decisions based on interval characteristics.

Zones:
- **Narrow**: High confidence predictions (small intervals)
- **Medium**: Moderate confidence predictions
- **Wide**: Low confidence predictions (large intervals)
"""

import numpy as np
from typing import Dict, Optional, Literal


def classify_regression_zones(
    intervals,
    *,
    mode: Literal['absolute', 'relative', 'percentile'] = 'percentile',
    narrow_threshold: float = 33,
    wide_threshold: float = 67,
) -> np.ndarray:
    """
    Classify prediction intervals into confidence zones.

    Parameters
    ----------
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    mode : {'absolute', 'relative', 'percentile'}, default='percentile'
        How to compute thresholds:
        - 'absolute': Use raw interval widths
        - 'relative': Use width / abs(midpoint) (relative width)
        - 'percentile': Use percentiles of width distribution
    narrow_threshold : float
        Threshold for narrow zone. Interpretation depends on mode:
        - absolute: maximum width for narrow zone
        - relative: maximum relative width for narrow zone
        - percentile: percentile below which intervals are narrow (0-100)
    wide_threshold : float
        Threshold for wide zone. Interpretation depends on mode:
        - absolute: minimum width for wide zone
        - relative: minimum relative width for wide zone
        - percentile: percentile above which intervals are wide (0-100)

    Returns
    -------
    zones : np.ndarray of shape (n_samples,)
        Zone labels: 'narrow', 'medium', or 'wide'.

    Examples
    --------
    >>> intervals = np.array([[0, 2], [0, 5], [0, 10]])
    >>> classify_regression_zones(intervals, mode='absolute',
    ...                           narrow_threshold=3, wide_threshold=7)
    array(['narrow', 'medium', 'wide'], dtype='<U6')
    """
    intervals = np.asarray(intervals)
    widths = intervals[:, 1] - intervals[:, 0]

    if mode == 'relative':
        midpoints = (intervals[:, 0] + intervals[:, 1]) / 2
        # Avoid division by zero
        abs_midpoints = np.maximum(np.abs(midpoints), 1e-10)
        metric = widths / abs_midpoints
    elif mode == 'percentile':
        metric = widths
        # Convert percentile thresholds to absolute values
        narrow_threshold = np.percentile(widths, narrow_threshold)
        wide_threshold = np.percentile(widths, wide_threshold)
    else:  # absolute
        metric = widths

    # Classify into zones
    zones = np.empty(len(intervals), dtype='<U6')
    zones[:] = 'medium'
    zones[metric <= narrow_threshold] = 'narrow'
    zones[metric > wide_threshold] = 'wide'

    return zones


def regression_zone_summary(
    intervals,
    y_true,
    *,
    mode: Literal['absolute', 'relative', 'percentile'] = 'percentile',
    narrow_threshold: float = 33,
    wide_threshold: float = 67,
) -> Dict:
    """
    Compute summary statistics by zone.

    Parameters
    ----------
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    y_true : array-like of shape (n_samples,)
        True target values.
    mode : {'absolute', 'relative', 'percentile'}, default='percentile'
        Zone classification mode.
    narrow_threshold : float
        Threshold for narrow zone.
    wide_threshold : float
        Threshold for wide zone.

    Returns
    -------
    summary : dict
        Dictionary with keys:
        - 'proportions': dict of zone proportions
        - 'coverage_by_zone': dict of coverage per zone
        - 'avg_width_by_zone': dict of average width per zone
        - 'overall_coverage': overall coverage
        - 'overall_avg_width': overall average width
        - 'n_samples': number of samples

    Examples
    --------
    >>> intervals = np.array([[0, 2], [0, 5], [0, 10]])
    >>> y_true = np.array([1, 2, 15])
    >>> summary = regression_zone_summary(intervals, y_true)
    >>> print(f"Narrow zone proportion: {summary['proportions'].get('narrow', 0):.1%}")
    """
    intervals = np.asarray(intervals)
    y_true = np.asarray(y_true)
    widths = intervals[:, 1] - intervals[:, 0]

    # Classify zones
    zones = classify_regression_zones(
        intervals,
        mode=mode,
        narrow_threshold=narrow_threshold,
        wide_threshold=wide_threshold
    )

    # Compute coverage
    covered = (y_true >= intervals[:, 0]) & (y_true <= intervals[:, 1])

    # Statistics by zone
    proportions = {}
    coverage_by_zone = {}
    avg_width_by_zone = {}

    for zone in ['narrow', 'medium', 'wide']:
        mask = zones == zone
        count = np.sum(mask)

        if count > 0:
            proportions[zone] = count / len(zones)
            coverage_by_zone[zone] = np.mean(covered[mask])
            avg_width_by_zone[zone] = np.mean(widths[mask])
        else:
            proportions[zone] = 0.0

    return {
        'proportions': proportions,
        'coverage_by_zone': coverage_by_zone,
        'avg_width_by_zone': avg_width_by_zone,
        'overall_coverage': float(np.mean(covered)),
        'overall_avg_width': float(np.mean(widths)),
        'n_samples': len(y_true),
    }


def interval_confidence_score(
    intervals,
    *,
    method: Literal['inverse_width', 'normalized'] = 'normalized',
) -> np.ndarray:
    """
    Compute confidence scores for prediction intervals.

    Narrower intervals indicate higher confidence. This function
    converts interval widths to confidence scores in [0, 1].

    Parameters
    ----------
    intervals : array-like of shape (n_samples, 2)
        Prediction intervals [lower, upper].
    method : {'inverse_width', 'normalized'}, default='normalized'
        Scoring method:
        - 'inverse_width': 1 / (1 + width)
        - 'normalized': 1 - (width - min) / (max - min)

    Returns
    -------
    scores : np.ndarray of shape (n_samples,)
        Confidence scores in [0, 1]. Higher = more confident.

    Examples
    --------
    >>> intervals = np.array([[0, 1], [0, 5], [0, 10]])
    >>> interval_confidence_score(intervals)
    array([1. , 0.55555556, 0. ])
    """
    intervals = np.asarray(intervals)
    widths = intervals[:, 1] - intervals[:, 0]

    if method == 'inverse_width':
        scores = 1 / (1 + widths)
    else:  # normalized
        min_width = np.min(widths)
        max_width = np.max(widths)

        if max_width == min_width:
            # All same width
            scores = np.ones(len(widths))
        else:
            # Normalize: 0 width -> 1, max width -> 0
            scores = 1 - (widths - min_width) / (max_width - min_width)

    return scores
