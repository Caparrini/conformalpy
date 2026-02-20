# File: conformalpy/regressor/normalized_conformal.py
"""
Normalized Conformal Prediction for regression.

Normalized CP scales residuals by a local uncertainty estimate,
producing adaptive intervals without requiring quantile regression.
"""

from typing import Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class NormalizedConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Normalized Conformal Regressor with adaptive intervals.

    Scales residuals by a local uncertainty estimate (sigma) to produce
    adaptive prediction intervals that are narrower where the model is
    confident and wider where it is uncertain.

    Parameters
    ----------
    model : object
        A fitted regression model for point predictions.
        Must have a `predict` method.
    sigma_model : object
        A fitted model that predicts local scale/uncertainty.
        Must have a `predict` method returning positive values.
        Typically trained to predict absolute residuals or MAD.
    alpha : float, default=0.1
        Miscoverage level. The prediction intervals will contain the true
        value with probability at least 1 - alpha. Must be in (0, 1).
    sigma_min : float, default=1e-6
        Minimum value for sigma to avoid division by zero.

    Attributes
    ----------
    qhat_ : float
        The calibrated quantile threshold for normalized scores.
        Set after calling `calibrate()`.
    calibration_scores_ : np.ndarray
        The normalized nonconformity scores from calibration data.
        Set after calling `calibrate()`.
    n_calib_ : int
        Number of calibration samples used.
        Set after calling `calibrate()`.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import NormalizedConformalRegressor
    >>>
    >>> # Train main model
    >>> model = RandomForestRegressor().fit(X_train, y_train)
    >>>
    >>> # Train sigma model on absolute residuals
    >>> train_preds = model.predict(X_train)
    >>> abs_residuals = np.abs(y_train - train_preds)
    >>> sigma_model = RandomForestRegressor().fit(X_train, abs_residuals)
    >>>
    >>> # Create and calibrate
    >>> ncr = NormalizedConformalRegressor(
    ...     model=model, sigma_model=sigma_model, alpha=0.1
    ... )
    >>> ncr.calibrate(X_calib, y_calib)
    >>>
    >>> # Get adaptive intervals
    >>> intervals = ncr.predict_interval(X_test)

    Notes
    -----
    The normalized nonconformity score is:

    .. math::

        R_i = \\frac{|Y_i - \\hat{\\mu}(X_i)|}{\\hat{\\sigma}(X_i)}

    The calibrated quantile is:

    .. math::

        \\hat{q} = \\text{Quantile}(R_1, ..., R_n; \\frac{\\lceil (n+1)(1-\\alpha) \\rceil}{n})

    Prediction intervals are:

    .. math::

        C(X) = [\\hat{\\mu}(X) - \\hat{q} \\cdot \\hat{\\sigma}(X),
                \\hat{\\mu}(X) + \\hat{q} \\cdot \\hat{\\sigma}(X)]

    References
    ----------
    .. [1] Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018).
           Distribution-free predictive inference for regression.
           Journal of the American Statistical Association, 113(523), 1094--1111.

    .. [2] Papadopoulos, H. & Haralambous, H. (2011).
           Reliable prediction intervals with regression neural networks.
           Neural Networks, 24(8), 842--851.
    """

    def __init__(
        self,
        model,
        sigma_model,
        alpha: float = 0.1,
        sigma_min: float = 1e-6,
    ):
        self.model = model
        self.sigma_model = sigma_model
        self.alpha = alpha
        self.sigma_min = sigma_min
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        # Check alpha is in valid range
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        # Check models have predict method
        if not hasattr(self.model, "predict"):
            raise ValueError("model must have a predict method")
        if not hasattr(self.sigma_model, "predict"):
            raise ValueError("sigma_model must have a predict method")

    def calibrate(self, X, y) -> np.ndarray:
        """
        Calibrate on held-out data.

        Computes normalized nonconformity scores and the quantile threshold.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values for calibration.

        Returns
        -------
        scores : np.ndarray of shape (n_samples,)
            Normalized nonconformity scores for each calibration sample.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Get predictions
        predictions = self.model.predict(X)
        sigmas = self.sigma_model.predict(X)

        # Ensure sigmas are positive
        sigmas = np.maximum(sigmas, self.sigma_min)

        # Compute normalized nonconformity scores
        residuals = np.abs(y - predictions)
        scores = residuals / sigmas

        # Store calibration information
        self.calibration_scores_ = scores
        self.n_calib_ = len(y)

        # Compute quantile threshold
        n = self.n_calib_
        quantile_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        quantile_level = min(quantile_level, 1.0)

        self.qhat_ = np.quantile(scores, quantile_level)

        return scores

    def fit(self, X, y) -> "NormalizedConformalRegressor":
        """
        Alias for calibrate() for sklearn API compatibility.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values for calibration.

        Returns
        -------
        self : NormalizedConformalRegressor
            Returns self for method chaining.
        """
        self.calibrate(X, y)
        return self

    def _compute_qhat_for_alpha(self, alpha: float) -> float:
        """
        Compute qhat for a given alpha value using stored calibration scores.

        Parameters
        ----------
        alpha : float
            Significance level for the quantile computation.

        Returns
        -------
        float
            The quantile threshold for normalized scores at the given alpha.
        """
        n = self.n_calib_
        quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
        quantile_level = min(quantile_level, 1.0)
        return float(np.quantile(self.calibration_scores_, quantile_level))

    def predict_interval(
        self,
        X,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Predict adaptive intervals for new samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.
        alpha : float, list of float, or None, default=None
            Significance level(s) for prediction. If None, uses self.alpha from init.
            If scalar, returns (n_samples, 2).
            If array-like, returns (n_samples, 2, n_alphas).

        Returns
        -------
        intervals : np.ndarray
            If alpha is None or scalar: shape (n_samples, 2).
            If alpha is array: shape (n_samples, 2, n_alphas).
            Column 0 is lower bound, column 1 is upper bound.

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() or fit() before predict_interval()")

        X = np.asarray(X)

        # Get predictions and local scales
        predictions = self.model.predict(X)
        sigmas = self.sigma_model.predict(X)
        n_samples = len(predictions)

        # Ensure sigmas are positive
        sigmas = np.maximum(sigmas, self.sigma_min)

        # Handle alpha parameter
        if alpha is None:
            alpha_values = np.array([self.alpha])
            is_scalar_alpha = True
        elif np.isscalar(alpha):
            alpha_values = np.array([alpha])
            is_scalar_alpha = True
        else:
            alpha_values = np.atleast_1d(alpha)
            is_scalar_alpha = False

        n_alphas = len(alpha_values)

        if is_scalar_alpha:
            qhat = self._compute_qhat_for_alpha(float(alpha_values[0]))
            margin = qhat * sigmas
            lower = predictions - margin
            upper = predictions + margin
            return np.column_stack([lower, upper])
        else:
            # Multiple alphas: return (n_samples, 2, n_alphas)
            result = np.zeros((n_samples, 2, n_alphas))
            for a_idx, a in enumerate(alpha_values):
                qhat = self._compute_qhat_for_alpha(a)
                margin = qhat * sigmas
                result[:, 0, a_idx] = predictions - margin
                result[:, 1, a_idx] = predictions + margin
            return result

    def predict(self, X) -> np.ndarray:
        """
        Return point predictions from the base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,)
            Point predictions from the base model.
        """
        X = np.asarray(X)
        return self.model.predict(X)

    def score(self, X, y) -> float:
        """
        Compute coverage score on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True target values.

        Returns
        -------
        coverage : float
            Proportion of samples where true value falls within
            the prediction interval.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)

        covered = (y >= intervals[:, 0]) & (y <= intervals[:, 1])
        return float(np.mean(covered))

    def get_qhat(self) -> float:
        """
        Get the calibrated quantile threshold.

        Returns
        -------
        qhat : float
            The calibrated threshold for normalized scores.

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() first")
        return self.qhat_
