"""
Feature-Conditioned Outcome Distribution (FCOD) computation.

This module computes Feature-Conditioned Outcome Distributions (FCODs) for
conformal prediction outcomes. FCODs show how the conditional empirical
distribution of each outcome varies with feature values.

For binary classification, outcomes are: SC, SI, TS0, TS1, Empty.
For multiclass classification, outcomes are: SC, SI, MC, MU, Empty.

Unlike traditional Partial Dependence Plots (Friedman, 2001) that marginalize
over other features, FCODs directly compute outcome proportions conditioned
on observed feature values.

The implementation uses a smoothing approach (kernel density or local
averaging) to create continuous curves from discrete data points.
"""

from typing import Literal, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..outcomes import outcome_indicators


def merge_uncertain_outcomes(fcod_result: dict) -> dict:
    """Merge TS0 and TS1 into a single TS outcome.

    At decision time the true class is unknown, so splitting by true label
    (TS0 vs TS1) adds no operational value. This function collapses them
    into a single ``TS`` entry.

    Parameters
    ----------
    fcod_result : dict
        FCOD result dict, e.g. from `compute_fcod`.

    Returns
    -------
    dict
        New dict with ``TS = TS0 + TS1`` and ``TS0``/``TS1`` removed.
        If ``TS0``/``TS1`` are not present (multiclass result or already
        merged), returns a shallow copy unchanged.

    Notes
    -----
    CI keys (``TS0_lower``, ``TS0_upper``, ``TS1_lower``, ``TS1_upper``)
    are also merged when present.
    """
    if "TS0" not in fcod_result or "TS1" not in fcod_result:
        return dict(fcod_result)

    result = {k: v for k, v in fcod_result.items() if k not in {"TS0", "TS1"}}
    result["TS"] = fcod_result["TS0"] + fcod_result["TS1"]

    # Merge CI bounds if present
    ci_pairs = [("TS0_lower", "TS1_lower", "TS_lower"), ("TS0_upper", "TS1_upper", "TS_upper")]
    for k0, k1, merged_key in ci_pairs:
        if k0 in fcod_result and k1 in fcod_result:
            result[merged_key] = fcod_result[k0] + fcod_result[k1]
            result = {k: v for k, v in result.items() if k not in {k0, k1}}

    return result


def compute_fcod(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    n_grid: int = 50,
    grid: Optional[np.ndarray] = None,
    method: Literal["binned", "kernel"] = "binned",
    bandwidth: Optional[float] = None,
    min_samples_per_bin: int = 10,
    percentile_range: Optional[tuple] = None,
    n_classes: int | None = None,
) -> dict:
    """
    Compute Feature-Conditioned Outcome Distribution on a single feature.

    For each point on a grid of feature values, compute the proportion
    of samples in each outcome category (SC, SI, TS0, TS1, Empty).

    Parameters
    ----------
    feature_values : ndarray of shape (n_samples,)
        Values of the feature to analyze.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    n_grid : int, default=50
        Number of points in the grid (if grid is not provided).

    grid : ndarray, optional
        Explicit grid points to use. If None, creates an evenly
        spaced grid from min to max of feature_values (or within
        percentile_range if specified).

    method : {"binned", "kernel"}, default="binned"
        Method for computing outcome proportions:
        - "binned": Use binned statistics (faster, good for large datasets)
        - "kernel": Use Gaussian kernel smoothing (smoother curves)

    bandwidth : float, optional
        Bandwidth for kernel smoothing. If None, estimated automatically.
        Only used when method="kernel".

    min_samples_per_bin : int, default=10
        Minimum samples per bin for reliable estimates.
        Only used when method="binned".

    percentile_range : tuple of (float, float), optional
        Percentile range for grid trimming, e.g., (5, 95) to use the
        5th to 95th percentile of feature values. This helps reduce
        noise at feature extremes where data is sparse. If None,
        uses the full range (min to max). Ignored if grid is provided.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected. Determines which
        outcome keys appear in the result (binary: TS0/TS1, multiclass: MC/MU).

    Returns
    -------
    result : dict
        Dictionary with:
            - grid: Array of feature values (n_grid,)
            - Outcome arrays (n_grid,) — keys depend on n_classes:
              binary → SC, SI, TS0, TS1, Empty;
              multiclass → SC, SI, MC, MU, Empty
            - n_samples: Array of sample counts per grid point (n_grid,)
            - feature_name: None (can be set by caller)
            - method: Method used

    Examples
    --------
    >>> import numpy as np
    >>> feature = np.random.randn(1000)
    >>> pred_sets = [{0} if f > 0 else {0, 1} for f in feature]
    >>> y_true = np.random.randint(0, 2, 1000)
    >>> fcod = compute_fcod(feature, pred_sets, y_true)
    >>> fcod['grid'].shape
    (50,)
    >>> fcod['SC'].shape
    (50,)

    Notes
    -----
    The FCOD shows how outcome proportions change across the feature range.
    High SC proportion indicates the model is confident and correct.
    High TS0/TS1 (binary) or MC (multiclass) proportion indicates uncertainty.
    High SI proportion indicates confident but incorrect predictions.
    """
    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)
    n_samples = len(feature_values)

    if len(prediction_sets) != n_samples or len(y_true) != n_samples:
        raise ValueError(
            f"Length mismatch: feature_values has {n_samples}, "
            f"prediction_sets has {len(prediction_sets)}, y_true has {len(y_true)}"
        )

    # Create grid if not provided
    if grid is None:
        if percentile_range is not None:
            # Use percentile-based range to avoid sparse extremes
            low_pct, high_pct = percentile_range
            grid_min = np.percentile(feature_values, low_pct)
            grid_max = np.percentile(feature_values, high_pct)
        else:
            grid_min = feature_values.min()
            grid_max = feature_values.max()
        grid = np.linspace(grid_min, grid_max, n_grid)
    else:
        grid = np.asarray(grid)

    # Get outcome indicators
    indicators = outcome_indicators(prediction_sets, y_true, n_classes=n_classes)

    if method == "binned":
        result = _compute_fcod_binned(feature_values, indicators, grid, min_samples_per_bin)
    elif method == "kernel":
        result = _compute_fcod_kernel(feature_values, indicators, grid, bandwidth)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'binned' or 'kernel'.")

    result["grid"] = grid
    result["feature_name"] = None
    result["method"] = method

    return result


def _compute_fcod_binned(
    feature_values: np.ndarray,
    indicators: dict,
    grid: np.ndarray,
    min_samples_per_bin: int,
) -> dict:
    """
    Compute FCOD using binned statistics with single-pass optimization.

    Uses np.digitize + np.add.at for efficient O(n) accumulation instead of
    calling binned_statistic multiple times.
    """
    n_grid = len(grid)

    # Create bin edges centered on grid points
    bin_width = (grid[-1] - grid[0]) / (n_grid - 1) if n_grid > 1 else 1.0
    bin_edges = np.concatenate([[grid[0] - bin_width / 2], (grid[:-1] + grid[1:]) / 2, [grid[-1] + bin_width / 2]])

    # Assign samples to bins ONCE (this is the expensive operation)
    bin_indices = np.digitize(feature_values, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_grid - 1)

    # Compute sample counts per bin using np.add.at
    counts = np.zeros(n_grid, dtype=np.float64)
    np.add.at(counts, bin_indices, 1)

    result = {"n_samples": counts}

    # Compute sum and mean for each outcome in single pass
    for outcome in indicators:
        indicator = indicators[outcome].astype(np.float64)
        sums = np.zeros(n_grid, dtype=np.float64)
        np.add.at(sums, bin_indices, indicator)

        # Compute mean (proportion), handle empty bins
        with np.errstate(divide="ignore", invalid="ignore"):
            means = np.where(counts > 0, sums / counts, 0.0)
        result[outcome] = means

    return result


def _compute_fcod_kernel(
    feature_values: np.ndarray,
    indicators: dict,
    grid: np.ndarray,
    bandwidth: Optional[float],
) -> dict:
    """Compute FCOD using kernel smoothing."""
    n_grid = len(grid)

    # Estimate bandwidth if not provided (Silverman's rule)
    if bandwidth is None:
        std = np.std(feature_values)
        iqr = np.percentile(feature_values, 75) - np.percentile(feature_values, 25)
        bandwidth = 0.9 * min(std, iqr / 1.34) * (len(feature_values) ** (-0.2))
        bandwidth = max(bandwidth, (grid[-1] - grid[0]) / n_grid)  # at least one bin

    result = {}

    # Vectorized: compute all weights at once (n_samples x n_grid)
    # Using broadcasting: feature_values[:, np.newaxis] - grid[np.newaxis, :]
    diffs = (feature_values[:, np.newaxis] - grid[np.newaxis, :]) / bandwidth
    W = np.exp(-0.5 * diffs**2)  # Shape: (n_samples, n_grid)
    weights_sum = W.sum(axis=0)  # Shape: (n_grid,)

    # Normalize weights (avoid division by zero)
    W_norm = np.divide(W, weights_sum[np.newaxis, :], out=np.zeros_like(W), where=weights_sum[np.newaxis, :] > 0)

    # Compute estimates for all outcomes using matrix multiply
    for outcome in indicators:
        indicator = indicators[outcome].astype(float)
        # Matrix multiply: (1, n_samples) @ (n_samples, n_grid) = (1, n_grid)
        result[outcome] = indicator @ W_norm

    # Effective sample count (sum of weights)
    max_weight = np.max(weights_sum) if np.max(weights_sum) > 0 else 1.0
    result["n_samples"] = weights_sum / max_weight * len(feature_values) / n_grid

    return result


def compute_fcod_smoothed(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    n_grid: int = 100,
    grid: Optional[np.ndarray] = None,
    sigma: float = 2.0,
    percentile_range: Optional[tuple] = None,
    n_classes: int | None = None,
) -> dict:
    """
    Compute FCOD with Gaussian smoothing for publication-quality curves.

    This method first bins the data finely, then applies Gaussian smoothing
    to create smooth curves suitable for publication.

    Parameters
    ----------
    feature_values : ndarray of shape (n_samples,)
        Values of the feature to analyze.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    n_grid : int, default=100
        Number of points in the output grid.

    grid : ndarray, optional
        Explicit grid points to use. If None, creates an evenly
        spaced grid from min to max of feature_values (or within
        percentile_range if specified).

    sigma : float, default=2.0
        Standard deviation for Gaussian smoothing (in grid units).

    percentile_range : tuple of (float, float), optional
        Percentile range for grid trimming, e.g., (5, 95) to use the
        5th to 95th percentile of feature values. This helps reduce
        noise at feature extremes where data is sparse. If None,
        uses the full range (min to max). Ignored if grid is provided.

    Returns
    -------
    result : dict
        Same structure as compute_fcod.

    Notes
    -----
    This is the recommended method for creating figures for papers.
    The smoothing removes noise while preserving the overall trend.

    After smoothing, the outcome proportions are renormalized to ensure
    they sum to 1.0 at every grid point. This is essential for stacked
    area plots to display correctly (reaching 1.0 at the top).

    **Empty bins.** Grid points with no calibration mass after smoothing
    (typically the extremes of the feature range when ``percentile_range``
    is narrow) cannot have a meaningful outcome distribution. To keep
    the result a valid probability vector at every grid point, such
    bins are filled with the **uniform distribution** ``1 / k`` over the
    ``k`` outcomes. This is a placeholder, *not* an estimate of the true
    conditional outcome distribution at that location, and should be
    interpreted with care: it usually indicates insufficient data
    rather than a genuinely flat distribution. Inspect ``result["n_samples"]``
    to identify regions with low support.
    """
    feature_values = np.asarray(feature_values)

    # Use provided grid or determine n_grid
    if grid is not None:
        n_grid = len(grid)

    # First compute binned FCOD with more bins
    n_fine = max(n_grid * 2, 200)
    raw_fcod = compute_fcod(
        feature_values,
        prediction_sets,
        y_true,
        n_grid=n_fine,
        method="binned",
        percentile_range=percentile_range,
        n_classes=n_classes,
    )

    # Detect outcome keys from the raw result
    _meta_keys = {"grid", "n_samples", "feature_name", "method"}
    outcomes = [k for k in raw_fcod if k not in _meta_keys]

    # Apply Gaussian smoothing
    result = {"grid": raw_fcod["grid"]}

    for outcome in outcomes:
        # Handle NaN before smoothing
        values = np.nan_to_num(raw_fcod[outcome], nan=0.0)
        smoothed = gaussian_filter1d(values, sigma=sigma)
        result[outcome] = smoothed

    # Normalize so proportions sum to 1 at each grid point
    # Smoothing each outcome independently breaks this constraint
    total = np.zeros_like(result[outcomes[0]])
    for outcome in outcomes:
        total += result[outcome]
    # Handle edge cases where total is 0 (no data at extremes)
    # In these cases, set uniform distribution across outcomes
    zero_mask = total == 0
    total = np.where(total > 0, total, 1.0)
    for outcome in outcomes:
        result[outcome] = result[outcome] / total
        # For bins with no data, set uniform proportion
        result[outcome] = np.where(zero_mask, 1.0 / len(outcomes), result[outcome])

    result["n_samples"] = raw_fcod["n_samples"]
    result["feature_name"] = None
    result["method"] = "smoothed"

    # Resample to requested grid size or interpolate to provided grid
    if grid is not None:
        # Interpolate to the provided grid
        from scipy.interpolate import interp1d

        raw_grid = result["grid"]
        for outcome in outcomes:
            f = interp1d(raw_grid, result[outcome], kind="linear", bounds_error=False, fill_value="extrapolate")
            # Clip to [0, 1] to ensure valid proportions
            result[outcome] = np.clip(f(grid), 0, 1)
        # Re-normalize after interpolation and clipping
        total = np.zeros_like(result[outcomes[0]])
        for outcome in outcomes:
            total += result[outcome]
        # Handle edge cases where total is 0 (no data at extremes)
        zero_mask = total == 0
        total = np.where(total > 0, total, 1.0)
        for outcome in outcomes:
            result[outcome] = result[outcome] / total
            # For bins with no data, set uniform proportion
            result[outcome] = np.where(zero_mask, 1.0 / len(outcomes), result[outcome])
        f_n = interp1d(raw_grid, result["n_samples"], kind="linear", bounds_error=False, fill_value="extrapolate")
        result["n_samples"] = np.maximum(f_n(grid), 0)
        result["grid"] = grid
    elif n_grid != n_fine:
        from scipy.interpolate import interp1d

        raw_grid = result["grid"]
        uniform_grid = np.linspace(raw_grid[0], raw_grid[-1], n_grid)
        for outcome in outcomes:
            f = interp1d(
                raw_grid,
                result[outcome],
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )
            result[outcome] = np.clip(f(uniform_grid), 0, 1)
        total = np.zeros_like(result[outcomes[0]])
        for outcome in outcomes:
            total += result[outcome]
        zero_mask = total == 0
        total = np.where(total > 0, total, 1.0)
        for outcome in outcomes:
            result[outcome] = result[outcome] / total
            result[outcome] = np.where(zero_mask, 1.0 / len(outcomes), result[outcome])
        f_n = interp1d(
            raw_grid,
            result["n_samples"],
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )
        result["n_samples"] = np.maximum(f_n(uniform_grid), 0)
        result["grid"] = uniform_grid

    return result


def compute_multi_feature_fcod(
    X: np.ndarray,
    feature_names: list,
    prediction_sets: list,
    y_true: np.ndarray,
    n_grid: int = 50,
    method: Literal["binned", "kernel", "smoothed"] = "smoothed",
    n_classes: int | None = None,
    **kwargs,
) -> dict:
    """
    Compute FCODs for multiple features.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Feature matrix.

    feature_names : list of str
        Names of features (must match columns of X).

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    n_grid : int, default=50
        Number of points in the grid per feature.

    method : {"binned", "kernel", "smoothed"}, default="smoothed"
        Method for computing FCODs.

    **kwargs
        Additional arguments passed to the FCOD computation function.

    Returns
    -------
    fcods : dict
        Dictionary mapping feature names to their FCOD results.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.randn(1000, 3)
    >>> feature_names = ['FICO', 'DTI', 'Amount']
    >>> pred_sets = [{0} if X[i, 0] > 0 else {0, 1} for i in range(1000)]
    >>> y_true = np.random.randint(0, 2, 1000)
    >>> fcods = compute_multi_feature_fcod(X, feature_names, pred_sets, y_true)
    >>> 'FICO' in fcods
    True
    """
    X = np.asarray(X)

    if X.shape[1] != len(feature_names):
        raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} feature names provided")

    fcods = {}
    compute_func = compute_fcod_smoothed if method == "smoothed" else compute_fcod

    for i, name in enumerate(feature_names):
        fcod = compute_func(X[:, i], prediction_sets, y_true, n_grid=n_grid, n_classes=n_classes, **kwargs)
        fcod["feature_name"] = name
        fcods[name] = fcod

    return fcods


def compute_interaction_fcod(
    feature1_values: np.ndarray,
    feature2_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    outcome: str = "SC",
    n_grid1: int = 20,
    n_grid2: int = 20,
    n_classes: int | None = None,
) -> dict:
    """
    Compute 2D interaction FCOD for a specific outcome.

    Shows how the proportion of an outcome varies with two features
    simultaneously.

    Parameters
    ----------
    feature1_values : ndarray of shape (n_samples,)
        Values of the first feature.

    feature2_values : ndarray of shape (n_samples,)
        Values of the second feature.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    outcome : str, default="SC"
        Which outcome to compute ("SC", "SI", "TS0", "TS1", "Empty").

    n_grid1 : int, default=20
        Number of grid points for first feature.

    n_grid2 : int, default=20
        Number of grid points for second feature.

    Returns
    -------
    result : dict
        Dictionary with:
            - grid1: Array of feature1 grid values (n_grid1,)
            - grid2: Array of feature2 grid values (n_grid2,)
            - values: 2D array of outcome proportions (n_grid1, n_grid2)
            - counts: 2D array of sample counts (n_grid1, n_grid2)

    Notes
    -----
    Interaction FCODs are useful for identifying regions where the model
    behavior depends on feature combinations, not just individual features.
    """
    feature1_values = np.asarray(feature1_values)
    feature2_values = np.asarray(feature2_values)
    y_true = np.asarray(y_true)

    # Create grids
    grid1 = np.linspace(feature1_values.min(), feature1_values.max(), n_grid1)
    grid2 = np.linspace(feature2_values.min(), feature2_values.max(), n_grid2)

    # Get outcome indicator
    indicators = outcome_indicators(prediction_sets, y_true, n_classes=n_classes)
    if outcome not in indicators:
        raise ValueError(f"Unknown outcome '{outcome}'")
    indicator = indicators[outcome].astype(float)

    # Compute 2D binned statistic
    values = np.zeros((n_grid1, n_grid2))
    counts = np.zeros((n_grid1, n_grid2))

    # Bin edges
    edges1 = np.concatenate(
        [
            [grid1[0] - (grid1[1] - grid1[0]) / 2],
            (grid1[:-1] + grid1[1:]) / 2,
            [grid1[-1] + (grid1[-1] - grid1[-2]) / 2],
        ]
    )
    edges2 = np.concatenate(
        [
            [grid2[0] - (grid2[1] - grid2[0]) / 2],
            (grid2[:-1] + grid2[1:]) / 2,
            [grid2[-1] + (grid2[-1] - grid2[-2]) / 2],
        ]
    )

    # Assign samples to bins
    bin1 = np.digitize(feature1_values, edges1) - 1
    bin2 = np.digitize(feature2_values, edges2) - 1

    # Clip to valid range
    bin1 = np.clip(bin1, 0, n_grid1 - 1)
    bin2 = np.clip(bin2, 0, n_grid2 - 1)

    # Compute statistics using vectorized accumulation
    np.add.at(counts, (bin1, bin2), 1)
    np.add.at(values, (bin1, bin2), indicator)

    # Convert to proportions
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(counts > 0, values / counts, np.nan)

    return {
        "grid1": grid1,
        "grid2": grid2,
        "values": values,
        "counts": counts,
        "outcome": outcome,
    }
