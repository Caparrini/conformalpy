"""
Confidence intervals for Feature-Conditioned Outcome Distributions.

This module provides bootstrap-based confidence intervals for FCOD curves,
allowing assessment of uncertainty in the estimated outcome proportions.
"""

from typing import Literal, Optional

import numpy as np
from joblib import Parallel, delayed

from .fcod import compute_fcod, compute_fcod_smoothed


def bootstrap_fcod_ci(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
    n_grid: int = 50,
    method: Literal["binned", "kernel", "smoothed"] = "smoothed",
    random_state: Optional[int] = None,
    **kwargs,
) -> dict:
    """
    Compute bootstrap confidence intervals for outcome FCODs.

    Resamples the data with replacement and computes FCODs for each
    bootstrap sample, then extracts percentile-based confidence intervals.

    Parameters
    ----------
    feature_values : ndarray of shape (n_samples,)
        Values of the feature to analyze.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    n_bootstrap : int, default=200
        Number of bootstrap samples.

    confidence_level : float, default=0.95
        Confidence level for the intervals (e.g., 0.95 for 95% CI).

    n_grid : int, default=50
        Number of points in the grid.

    method : {"binned", "kernel", "smoothed"}, default="smoothed"
        Method for computing FCODs.

    random_state : int, optional
        Random seed for reproducibility.

    **kwargs
        Additional arguments passed to the FCOD computation function.

    Returns
    -------
    result : dict
        Dictionary with:
            - grid: Array of feature values (n_grid,)
            - For each outcome (SC, SI, TS0, TS1, Empty):
                - {outcome}: Point estimate (mean) (n_grid,)
                - {outcome}_lower: Lower CI bound (n_grid,)
                - {outcome}_upper: Upper CI bound (n_grid,)
                - {outcome}_std: Standard deviation (n_grid,)
            - n_bootstrap: Number of bootstrap samples used
            - confidence_level: Confidence level used

    Examples
    --------
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> feature = np.random.randn(500)
    >>> pred_sets = [{0} if f > 0 else {0, 1} for f in feature]
    >>> y_true = np.random.randint(0, 2, 500)
    >>> result = bootstrap_fcod_ci(feature, pred_sets, y_true, n_bootstrap=100)
    >>> result['SC'].shape
    (50,)
    >>> result['SC_lower'].shape
    (50,)

    Notes
    -----
    Bootstrap confidence intervals are computationally expensive but provide
    reliable uncertainty estimates. For large datasets, consider:
    - Reducing n_bootstrap (100 is often sufficient)
    - Using method="binned" instead of "smoothed"
    - Subsampling the data before bootstrapping
    """
    rng = np.random.default_rng(random_state)
    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)
    n_samples = len(feature_values)

    # Choose computation function
    if method == "smoothed":
        compute_func = compute_fcod_smoothed
    else:
        compute_func = compute_fcod

    # First compute on full data to get the grid
    full_fcod = compute_func(feature_values, prediction_sets, y_true, n_grid=n_grid, **kwargs)
    grid = full_fcod["grid"]

    # Detect outcome keys dynamically from the full FCOD result
    _meta_keys = {"grid", "n_samples", "feature_name", "method"}
    outcomes = [k for k in full_fcod if k not in _meta_keys]

    # Pre-convert prediction_sets to array for faster indexing
    prediction_sets_arr = np.array(prediction_sets, dtype=object)
    # Strip 'grid' from kwargs so it doesn't conflict with the explicit grid= below
    _boot_kwargs = {k: v for k, v in kwargs.items() if k != "grid"}

    def _single_bootstrap(seed):
        """Compute FCOD for a single bootstrap sample."""
        boot_rng = np.random.default_rng(seed)
        indices = boot_rng.choice(n_samples, size=n_samples, replace=True)

        boot_feature = feature_values[indices]
        boot_sets = list(prediction_sets_arr[indices])
        boot_y = y_true[indices]

        boot_fcod = compute_func(boot_feature, boot_sets, boot_y, n_grid=n_grid, grid=grid, **_boot_kwargs)
        return {outcome: boot_fcod[outcome] for outcome in outcomes}

    # Generate seeds for reproducibility
    seeds = rng.integers(0, 2**31, size=n_bootstrap)

    # Parallel bootstrap execution
    bootstrap_fcods = Parallel(n_jobs=-1, prefer="threads")(delayed(_single_bootstrap)(seed) for seed in seeds)

    # Reorganize results by outcome
    bootstrap_results = {outcome: [] for outcome in outcomes}
    for boot_fcod in bootstrap_fcods:
        for outcome in outcomes:
            bootstrap_results[outcome].append(boot_fcod[outcome])

    # Compute confidence intervals
    alpha = 1 - confidence_level
    lower_percentile = alpha / 2 * 100
    upper_percentile = (1 - alpha / 2) * 100

    result = {
        "grid": grid,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "feature_name": full_fcod.get("feature_name"),
        "method": method,
    }

    for outcome in outcomes:
        samples = np.array(bootstrap_results[outcome])

        # Point estimate (mean of bootstrap samples)
        result[outcome] = np.mean(samples, axis=0)

        # Confidence interval bounds
        result[f"{outcome}_lower"] = np.percentile(samples, lower_percentile, axis=0)
        result[f"{outcome}_upper"] = np.percentile(samples, upper_percentile, axis=0)

        # Standard deviation
        result[f"{outcome}_std"] = np.std(samples, axis=0)

    return result


def pointwise_binomial_ci(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    confidence_level: float = 0.95,
    n_grid: int = 50,
    method: str = "wilson",
) -> dict:
    """
    Compute pointwise binomial confidence intervals for outcome proportions.

    Uses analytical binomial confidence intervals, which are faster than
    bootstrap but may be less accurate for smoothed curves.

    Parameters
    ----------
    feature_values : ndarray of shape (n_samples,)
        Values of the feature to analyze.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    confidence_level : float, default=0.95
        Confidence level for the intervals.

    n_grid : int, default=50
        Number of points in the grid.

    method : str, default="wilson"
        Method for binomial CI: "wilson" or "normal".

    Returns
    -------
    result : dict
        Same structure as bootstrap_fcod_ci.

    Notes
    -----
    Wilson score intervals are generally preferred over normal approximation
    for proportions, especially when proportions are close to 0 or 1.

    This is faster than bootstrap but assumes independence within bins,
    which may not hold perfectly for smoothed curves.
    """
    from scipy.stats import norm

    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)

    # Compute binned FCOD (not smoothed, to get valid counts)
    fcod = compute_fcod(feature_values, prediction_sets, y_true, n_grid=n_grid, method="binned")

    grid = fcod["grid"]
    n_samples_per_bin = fcod["n_samples"]

    # Detect outcome keys dynamically
    _meta_keys = {"grid", "n_samples", "feature_name", "method"}
    outcomes = [k for k in fcod if k not in _meta_keys]

    z = norm.ppf(1 - (1 - confidence_level) / 2)

    result = {
        "grid": grid,
        "n_samples_per_bin": n_samples_per_bin,
        "confidence_level": confidence_level,
        "method": f"binomial_{method}",
    }

    for outcome in outcomes:
        p = fcod[outcome]  # Proportion
        n = n_samples_per_bin

        if method == "wilson":
            # Wilson score interval
            denominator = 1 + z**2 / n
            center = (p + z**2 / (2 * n)) / denominator
            margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator

            lower = np.maximum(0, center - margin)
            upper = np.minimum(1, center + margin)
        else:  # normal
            # Normal approximation
            se = np.sqrt(p * (1 - p) / np.maximum(n, 1))
            lower = np.maximum(0, p - z * se)
            upper = np.minimum(1, p + z * se)

        # Handle empty bins
        lower = np.where(n > 0, lower, np.nan)
        upper = np.where(n > 0, upper, np.nan)

        result[outcome] = p
        result[f"{outcome}_lower"] = lower
        result[f"{outcome}_upper"] = upper
        result[f"{outcome}_std"] = (upper - lower) / (2 * z)  # Approximate std

    return result


def compute_fcod_with_ci(
    feature_values: np.ndarray,
    prediction_sets: list,
    y_true: np.ndarray,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
    n_grid: int = 50,
    method: Literal["bootstrap", "binomial"] = "bootstrap",
    random_state: Optional[int] = None,
    **kwargs,
) -> dict:
    """
    Convenience function to compute FCOD with confidence intervals.

    Parameters
    ----------
    feature_values : ndarray of shape (n_samples,)
        Values of the feature to analyze.

    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : ndarray of shape (n_samples,)
        True binary labels (0 or 1).

    n_bootstrap : int, default=200
        Number of bootstrap samples (only for method="bootstrap").

    confidence_level : float, default=0.95
        Confidence level for the intervals.

    n_grid : int, default=50
        Number of points in the grid.

    method : {"bootstrap", "binomial"}, default="bootstrap"
        Method for computing confidence intervals:
        - "bootstrap": Bootstrap resampling (slower, more accurate)
        - "binomial": Analytical binomial CI (faster, approximate)

    random_state : int, optional
        Random seed for reproducibility.

    **kwargs
        Additional arguments passed to the underlying function.

    Returns
    -------
    result : dict
        FCOD values with confidence intervals.

    See Also
    --------
    bootstrap_fcod_ci : Bootstrap-based confidence intervals.
    pointwise_binomial_ci : Analytical binomial confidence intervals.
    """
    if method == "bootstrap":
        return bootstrap_fcod_ci(
            feature_values,
            prediction_sets,
            y_true,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            n_grid=n_grid,
            random_state=random_state,
            **kwargs,
        )
    elif method == "binomial":
        return pointwise_binomial_ci(
            feature_values,
            prediction_sets,
            y_true,
            confidence_level=confidence_level,
            n_grid=n_grid,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'bootstrap' or 'binomial'.")


def multi_feature_fcod_with_ci(
    X: np.ndarray,
    feature_names: list,
    prediction_sets: list,
    y_true: np.ndarray,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
    n_grid: int = 50,
    method: Literal["bootstrap", "binomial"] = "bootstrap",
    random_state: Optional[int] = None,
    **kwargs,
) -> dict:
    """
    Compute FCODs with confidence intervals for multiple features.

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

    n_bootstrap : int, default=200
        Number of bootstrap samples.

    confidence_level : float, default=0.95
        Confidence level for the intervals.

    n_grid : int, default=50
        Number of points in the grid per feature.

    method : {"bootstrap", "binomial"}, default="bootstrap"
        Method for computing confidence intervals.

    random_state : int, optional
        Random seed for reproducibility.

    **kwargs
        Additional arguments passed to compute_fcod_with_ci.

    Returns
    -------
    fcods : dict
        Dictionary mapping feature names to their FCOD results with CI.
    """
    X = np.asarray(X)
    rng = np.random.default_rng(random_state)

    if X.shape[1] != len(feature_names):
        raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} feature names provided")

    fcods = {}
    for i, name in enumerate(feature_names):
        # Use different random state for each feature for reproducibility
        feat_random_state = rng.integers(0, 2**31) if random_state is not None else None

        fcod = compute_fcod_with_ci(
            X[:, i],
            prediction_sets,
            y_true,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            n_grid=n_grid,
            method=method,
            random_state=feat_random_state,
            **kwargs,
        )
        fcod["feature_name"] = name
        fcods[name] = fcod

    return fcods
