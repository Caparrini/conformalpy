# File: conformalpy/nonconformity/regression.py
"""
Nonconformity score functions for conformal regression.

This module provides various nonconformity measures for regression:
- absolute_residual: |y - y_pred| (standard, symmetric intervals)
- signed_residual: y - y_pred (for asymmetric intervals)
- normalized_residual: |y - y_pred| / sigma (adaptive intervals)
- gamma_residual: |y - y_pred| / |y_pred| (proportional error)
- compute_conformal_quantile: utility for quantile computation

References
----------
.. [1] Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L.
       (2018). Distribution-Free Predictive Inference for Regression.
       Journal of the American Statistical Association, 113(523), 1094--1111.

.. [2] Vovk, V., Gammerman, A., & Shafer, G. (2005).
       Algorithmic Learning in a Random World. Springer.
"""

import numpy as np


def absolute_residual(y_true, y_pred) -> np.ndarray:
    """
    Compute absolute residual nonconformity scores.

    This is the standard nonconformity score for split conformal regression,
    producing symmetric prediction intervals.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.

    Returns
    -------
    scores : np.ndarray of shape (n_samples,)
        Absolute residual scores |y - y_pred|.

    Examples
    --------
    >>> y_true = [1.0, 2.0, 3.0]
    >>> y_pred = [1.5, 1.5, 4.0]
    >>> absolute_residual(y_true, y_pred)
    array([0.5, 0.5, 1. ])
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.abs(y_true - y_pred)


def signed_residual(y_true, y_pred) -> np.ndarray:
    """
    Compute signed residual nonconformity scores.

    Signed residuals can be used to construct asymmetric prediction intervals
    when the error distribution is skewed.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.

    Returns
    -------
    scores : np.ndarray of shape (n_samples,)
        Signed residual scores (y - y_pred).

    Notes
    -----
    For asymmetric intervals, use separate quantiles for upper and lower bounds:
    - Lower bound: y_pred + quantile(scores, alpha/2)
    - Upper bound: y_pred + quantile(scores, 1 - alpha/2)

    Examples
    --------
    >>> y_true = [1.0, 2.0, 3.0]
    >>> y_pred = [1.5, 1.5, 4.0]
    >>> signed_residual(y_true, y_pred)
    array([-0.5,  0.5, -1. ])
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return y_true - y_pred


def normalized_residual(
    y_true,
    y_pred,
    sigma,
    *,
    sigma_min: float = 1e-6,
) -> np.ndarray:
    """
    Compute normalized residual nonconformity scores.

    Scales absolute residuals by a local uncertainty estimate (sigma),
    producing adaptive intervals that are narrower where sigma is small.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.
    sigma : array-like of shape (n_samples,)
        Local uncertainty estimates (scale parameter).
    sigma_min : float, default=1e-6
        Minimum value for sigma to avoid division by zero.

    Returns
    -------
    scores : np.ndarray of shape (n_samples,)
        Normalized residual scores |y - y_pred| / sigma.

    Examples
    --------
    >>> y_true = [1.0, 2.0, 3.0]
    >>> y_pred = [1.5, 1.5, 4.0]
    >>> sigma = [0.5, 1.0, 2.0]
    >>> normalized_residual(y_true, y_pred, sigma)
    array([1. , 0.5, 0.5])
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sigma = np.asarray(sigma)

    # Clip sigma to minimum value
    sigma = np.maximum(sigma, sigma_min)

    return np.abs(y_true - y_pred) / sigma


def gamma_residual(
    y_true,
    y_pred,
    *,
    pred_min: float = 1e-6,
) -> np.ndarray:
    """
    Compute gamma (proportional) residual nonconformity scores.

    Scales absolute residuals by the predicted value, useful when
    errors are proportional to the magnitude of predictions (e.g.,
    financial data, counts).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True target values.
    y_pred : array-like of shape (n_samples,)
        Predicted values.
    pred_min : float, default=1e-6
        Minimum absolute value for predictions to avoid division by zero.

    Returns
    -------
    scores : np.ndarray of shape (n_samples,)
        Gamma residual scores |y - y_pred| / |y_pred|.

    Notes
    -----
    This produces prediction intervals of the form:
    [y_pred * (1 - q), y_pred * (1 + q)]

    Useful for positive-valued targets where relative error matters
    more than absolute error.

    Examples
    --------
    >>> y_true = [11.0, 22.0, 30.0]
    >>> y_pred = [10.0, 20.0, 25.0]
    >>> gamma_residual(y_true, y_pred)
    array([0.1, 0.1, 0.2])
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Clip predictions to minimum absolute value
    abs_pred = np.maximum(np.abs(y_pred), pred_min)

    return np.abs(y_true - y_pred) / abs_pred


def compute_conformal_quantile(scores, alpha: float) -> float:
    """
    Compute the conformal quantile with finite-sample correction.

    Parameters
    ----------
    scores : array-like of shape (n_samples,)
        Nonconformity scores from calibration data.
    alpha : float
        Miscoverage level (e.g., 0.1 for 90% coverage).

    Returns
    -------
    qhat : float
        The calibrated quantile threshold.

    Notes
    -----
    Uses the finite-sample correction:

    .. math::

        \\hat{q} = \\text{Quantile}\\left(s_1, ..., s_n; \\frac{\\lceil (n+1)(1-\\alpha) \\rceil}{n}\\right)

    This ensures the coverage guarantee P(Y ∈ C(X)) ≥ 1 - α.

    Examples
    --------
    >>> scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    >>> compute_conformal_quantile(scores, alpha=0.2)
    5.0
    """
    scores = np.asarray(scores)
    n = len(scores)

    # Finite-sample corrected quantile level
    quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
    quantile_level = min(quantile_level, 1.0)

    return float(np.quantile(scores, quantile_level))
