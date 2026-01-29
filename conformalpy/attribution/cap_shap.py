# conformalpy/attribution/cap_shap.py
"""
CAP Values via SHAP decomposition.

This module provides functions for computing CAP Values using SHAP-based
decomposition of the continuous CAP score into coverage (p_true) and
efficiency (p_other) components.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def compute_cap_values_decomposed(
    X,
    p_true,
    p_other,
    lam=0.5,
    n_estimators=100,
    max_depth=4,
    random_state=42,
    verbose=True,
):
    """
    Compute CAP Values using SHAP decomposition of p_true and p_other.

    This function trains separate surrogate models for the coverage proxy
    (p_true) and inefficiency proxy (p_other), computes SHAP values for each,
    and combines them using the CAP formula:

    .. math::

        \\phi_j(r) = \\phi_j(p_{\\text{true}}) - \\lambda \\cdot \\phi_j(p_{\\text{other}})

    This decomposition reveals the trade-off between coverage and efficiency
    at the feature level: a feature may increase coverage but also increase
    set size, or it may improve both simultaneously.

    Parameters
    ----------
    X : pandas.DataFrame or numpy.ndarray of shape (n_samples, n_features)
        Input features used to train the surrogate models.

    p_true : array-like of shape (n_samples,)
        P-values of the true class for each sample. Higher values indicate
        greater likelihood of coverage.

    p_other : array-like of shape (n_samples,)
        Maximum p-values of incorrect classes for each sample. Higher values
        indicate larger prediction sets (lower efficiency).

    lam : float, default=0.5
        Trade-off parameter between coverage and efficiency.
        CAP = p_true - lam * p_other.

    n_estimators : int, default=100
        Number of trees in the gradient boosting surrogate models.

    max_depth : int, default=4
        Maximum depth of trees in the surrogate models.

    random_state : int, default=42
        Random state for reproducibility.

    verbose : bool, default=True
        If True, prints R² scores of the surrogate models.

    Returns
    -------
    result : dict
        Dictionary containing:
        - 'cap_values': ndarray of shape (n_samples, n_features)
            Combined CAP values: φ(p_true) - λ·φ(p_other)
        - 'shap_p_true': ndarray of shape (n_samples, n_features)
            SHAP values for p_true surrogate
        - 'shap_p_other': ndarray of shape (n_samples, n_features)
            SHAP values for p_other surrogate
        - 'r2_p_true': float
            R² score of p_true surrogate model
        - 'r2_p_other': float
            R² score of p_other surrogate model
        - 'feature_names': list
            Feature names (from X.columns if DataFrame, else indices)

    Raises
    ------
    ImportError
        If shap package is not installed.

    ValueError
        If X, p_true, and p_other have incompatible shapes.

    Examples
    --------
    >>> from conformalpy.attribution import continuous_cap_score
    >>> from conformalpy.attribution.cap_shap import compute_cap_values_decomposed
    >>> # Assume p_values from conformal classifier
    >>> r, p_true, p_other = continuous_cap_score(p_values, y_true)
    >>> result = compute_cap_values_decomposed(X_test, p_true, p_other)
    >>> print(f"R² p_true: {result['r2_p_true']:.3f}")
    >>> print(f"R² p_other: {result['r2_p_other']:.3f}")

    Notes
    -----
    **Quality requirements:**

    For reliable SHAP-based attribution, the surrogate models should achieve
    R² > 0.7. If R² is low, consider:

    1. Increasing model complexity (more estimators, deeper trees)
    2. Using more features
    3. Reporting the limitation in analysis

    **Trade-off interpretation:**

    The decomposition reveals four types of feature behavior:

    - **Ideal**: φ(p_true) > 0, φ(p_other) < 0 → ↑coverage, ↑efficiency
    - **Dilema**: φ(p_true) > 0, φ(p_other) > 0 → ↑coverage, ↓efficiency
    - **Risky**: φ(p_true) < 0, φ(p_other) < 0 → ↓coverage, ↑efficiency
    - **Bad**: φ(p_true) < 0, φ(p_other) > 0 → ↓coverage, ↓efficiency

    See Also
    --------
    continuous_cap_score : Compute continuous CAP score from p-values.
    compute_cap_local_linear : Linear surrogate for local CAP attribution.
    """
    try:
        import shap
    except ImportError:
        raise ImportError(
            "shap package is required for compute_cap_values_decomposed. "
            "Install it with: pip install shap"
        )

    # Convert inputs
    p_true = np.asarray(p_true)
    p_other = np.asarray(p_other)

    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
        X_arr = X.values
    else:
        X_arr = np.asarray(X)
        feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]

    # Validate shapes
    if X_arr.shape[0] != len(p_true):
        raise ValueError(
            f"X has {X_arr.shape[0]} samples but p_true has {len(p_true)}"
        )
    if X_arr.shape[0] != len(p_other):
        raise ValueError(
            f"X has {X_arr.shape[0]} samples but p_other has {len(p_other)}"
        )

    # Train surrogate for p_true (coverage proxy)
    model_p_true = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model_p_true.fit(X_arr, p_true)
    r2_p_true = model_p_true.score(X_arr, p_true)

    # Train surrogate for p_other (inefficiency proxy)
    model_p_other = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model_p_other.fit(X_arr, p_other)
    r2_p_other = model_p_other.score(X_arr, p_other)

    if verbose:
        print(f"Surrogate R² - p_true: {r2_p_true:.3f}, p_other: {r2_p_other:.3f}")
        if r2_p_true < 0.7:
            print(f"  Warning: p_true R² < 0.7, SHAP values may be unreliable")
        if r2_p_other < 0.7:
            print(f"  Warning: p_other R² < 0.7, SHAP values may be unreliable")

    # Compute SHAP values
    explainer_p_true = shap.TreeExplainer(model_p_true)
    explainer_p_other = shap.TreeExplainer(model_p_other)

    shap_p_true = explainer_p_true.shap_values(X_arr)
    shap_p_other = explainer_p_other.shap_values(X_arr)

    # Combine using CAP formula: φ(r) = φ(p_true) - λ·φ(p_other)
    cap_values = shap_p_true - lam * shap_p_other

    return {
        "cap_values": cap_values,
        "shap_p_true": shap_p_true,
        "shap_p_other": shap_p_other,
        "r2_p_true": r2_p_true,
        "r2_p_other": r2_p_other,
        "feature_names": feature_names,
    }


def classify_feature_tradeoff(mean_phi_true, mean_phi_other):
    """
    Classify a feature's behavior based on its mean SHAP contributions.

    Parameters
    ----------
    mean_phi_true : float
        Mean SHAP value for p_true (positive = increases coverage).

    mean_phi_other : float
        Mean SHAP value for p_other (positive = increases set size).

    Returns
    -------
    str
        One of:
        - 'Ideal': ↑coverage, ↑efficiency (best case)
        - 'Dilema': ↑coverage, ↓efficiency (trade-off)
        - 'Risky': ↓coverage, ↑efficiency (trade-off)
        - 'Bad': ↓coverage, ↓efficiency (worst case)
    """
    if mean_phi_true > 0 and mean_phi_other < 0:
        return "Ideal"
    elif mean_phi_true > 0 and mean_phi_other > 0:
        return "Dilema"
    elif mean_phi_true < 0 and mean_phi_other < 0:
        return "Risky"
    else:
        return "Bad"


def summarize_feature_tradeoffs(result):
    """
    Create a summary DataFrame of feature trade-offs from CAP decomposition.

    Parameters
    ----------
    result : dict
        Output from compute_cap_values_decomposed().

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns:
        - feature: Feature name
        - mean_phi_true: Mean SHAP for coverage
        - mean_phi_other: Mean SHAP for inefficiency
        - mean_cap: Mean combined CAP value
        - abs_mean_cap: Absolute mean CAP (importance)
        - behavior: Trade-off classification
    """
    feature_names = result["feature_names"]
    shap_p_true = result["shap_p_true"]
    shap_p_other = result["shap_p_other"]
    cap_values = result["cap_values"]

    summary = pd.DataFrame({
        "feature": feature_names,
        "mean_phi_true": shap_p_true.mean(axis=0),
        "mean_phi_other": shap_p_other.mean(axis=0),
        "mean_cap": cap_values.mean(axis=0),
        "abs_mean_cap": np.abs(cap_values).mean(axis=0),
    })

    summary["behavior"] = summary.apply(
        lambda row: classify_feature_tradeoff(row["mean_phi_true"], row["mean_phi_other"]),
        axis=1,
    )

    # Sort by absolute importance
    summary = summary.sort_values("abs_mean_cap", ascending=False).reset_index(drop=True)

    return summary
