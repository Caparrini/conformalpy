"""Alpha sweep helpers for conformal prediction visualizations.

This module provides shared functions for sweeping over alpha values and
building outcome dataframes to eliminate code duplication in plots/classification.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from conformalpy.plots._outcomes_taxonomy import classify_prediction_set


def sweep_alpha_build_outcomes(
    calibration_scores,
    probs_test,
    y_test,
    alphas,
    *,
    mondrian=False,
    y_calib=None,
    cutoff_confidence=None,
) -> pd.DataFrame:
    """Sweep over alpha values and build outcome counts for each true class.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_calib,)
        Nonconformity scores from the calibration set.
    probs_test : array-like of shape (n_test, n_classes)
        Predicted probabilities for the test set.
    y_test : array-like of shape (n_test,)
        True labels for the test set.
    alphas : array-like
        List of alpha values to evaluate.
    mondrian : bool, default=False
        If True, compute per-class quantiles (Mondrian conformal prediction).
    y_calib : array-like, optional
        Calibration labels. Required if mondrian=True.
    cutoff_confidence : float, optional
        If provided, draws a vertical line at this confidence level in plots.
        (Not used in computation; kept for API compatibility with plotting functions.)

    Returns
    -------
    df : pd.DataFrame
        Long-format DataFrame with columns:
        - alpha : float
        - true_class : int
        - outcome : str (one of the canonical outcome keys)
        - count : int
        - fraction : float (count divided by total number of test samples)
    """
    # Convert to numpy arrays
    calibration_scores = np.asarray(calibration_scores)
    probs_test = np.asarray(probs_test)
    y_test = np.asarray(y_test)
    
    # Number of test samples and classes
    n_samples = len(y_test)
    n_classes = probs_test.shape[1]
    
    # Prepare nonconformity scores: 1 - probs_test
    nonconform = 1.0 - probs_test
    
    # List to collect metrics for each alpha
    metrics_rows = []
    
    for alpha in alphas:
        if not mondrian:
            # Global quantile
            qhat = np.quantile(calibration_scores, 1 - alpha)
            keep_mask = nonconform <= qhat
        else:
            # Mondrian: per-class quantiles
            if y_calib is None:
                raise ValueError("y_calib is required for mondrian=True")
            y_calib = np.asarray(y_calib)
            qhats = np.full(n_classes, 1.0, dtype=float)
            for c in np.unique(y_calib):
                qhats[c] = np.quantile(calibration_scores[y_calib == c], 1 - alpha)
            keep_mask = nonconform <= qhats[None, :]
        
        # Build prediction sets for each test sample
        prediction_sets = [np.flatnonzero(row).tolist() for row in keep_mask]
        
        # Classify each prediction set
        outcomes = [
            classify_prediction_set(pset, y_test[i], n_classes)
            for i, pset in enumerate(prediction_sets)
        ]
        
        # Create a DataFrame for this alpha
        df_alpha = pd.DataFrame({
            "true_class": y_test,
            "outcome": outcomes,
        })
        
        # Group by true_class and outcome to get counts
        grouped = df_alpha.groupby(["true_class", "outcome"]).size().reset_index(name="count")
        grouped["alpha"] = alpha
        # Calculate fraction relative to the number of samples for each true_class
        # so that for each (alpha, true_class) group, the fractions sum to 1.0
        true_class_counts = df_alpha.groupby("true_class").size()
        grouped["true_class_count"] = grouped["true_class"].map(true_class_counts)
        grouped["fraction"] = grouped["count"] / grouped["true_class_count"]
        # Drop the helper column
        grouped = grouped.drop(columns=["true_class_count"])
        
        # Reorder columns
        grouped = grouped[["alpha", "true_class", "outcome", "count", "fraction"]]
        metrics_rows.append(grouped)
    
    # Combine all alphas
    if metrics_rows:
        result = pd.concat(metrics_rows, ignore_index=True)
    else:
        # Return empty DataFrame with expected columns
        result = pd.DataFrame(columns=["alpha", "true_class", "outcome", "count", "fraction"])
    
    return result