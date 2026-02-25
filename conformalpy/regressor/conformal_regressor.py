# File: conformalpy/regressor/conformal_regressor.py
"""
Conformal Regressor implementation using split conformal prediction.

This module provides the ConformalRegressor class that wraps any sklearn-compatible
regression model and provides prediction intervals with coverage guarantees.
"""

import warnings
from typing import Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from conformalpy.logging import get_logger


class ConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Conformal regressor using split (inductive) conformal prediction.

    Wraps a fitted regression model and provides prediction intervals
    with finite-sample coverage guarantees.

    Parameters
    ----------
    model : object
        A fitted regression model with a `predict` method.
    alpha : float, default=0.1
        Miscoverage level. The prediction intervals will contain the true
        value with probability at least 1 - alpha. Must be in (0, 1).

    Attributes
    ----------
    qhat_ : float
        The calibrated quantile threshold for interval construction.
        Set after calling `calibrate()`.
    calibration_scores_ : np.ndarray
        The nonconformity scores from calibration data.
        Set after calling `calibrate()`.
    n_calib_ : int
        Number of calibration samples used.
        Set after calling `calibrate()`.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import ConformalRegressor
    >>>
    >>> # Train base model
    >>> model = RandomForestRegressor().fit(X_train, y_train)
    >>>
    >>> # Create and calibrate conformal regressor
    >>> cr = ConformalRegressor(model=model, alpha=0.1)
    >>> cr.calibrate(X_calib, y_calib)
    >>>
    >>> # Get prediction intervals
    >>> intervals = cr.predict_interval(X_test)
    >>> # intervals[:, 0] = lower bounds
    >>> # intervals[:, 1] = upper bounds

    Notes
    -----
    The split conformal method uses absolute residuals as nonconformity scores:

    .. math::

        s_i = |y_i - \\hat{y}_i|

    The quantile threshold is computed as:

    .. math::

        \\hat{q} = \\text{Quantile}\\left(s_1, ..., s_n; \\frac{\\lceil (n+1)(1-\\alpha) \\rceil}{n}\\right)

    Prediction intervals are then:

    .. math::

        C(x) = [\\hat{y}(x) - \\hat{q}, \\hat{y}(x) + \\hat{q}]

    References
    ----------
    .. [1] Vovk, V., Gammerman, A., & Shafer, G. (2005).
           Algorithmic Learning in a Random World. Springer.
    .. [2] Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018).
           Distribution-free predictive inference for regression.
           Journal of the American Statistical Association, 113(523), 1094-1111.
    """

    def __init__(
        self,
        model,
        alpha: float = 0.1,
        verbose: int = 0,
        callbacks: Optional[list] = None,
    ):
        """
        Initialize the conformal regressor.

        Parameters
        ----------
        model : object
            A fitted regression model with a `predict` method.
        alpha : float, default=0.1
            Miscoverage level. The prediction intervals will contain the true
            value with probability at least 1 - alpha. Must be in (0, 1).
        verbose : int, default=0
            Verbosity level:
            - 0: Silent (default)
            - 1: Key events (calibration start/end, prediction start/end)
            - 2: Statistics (qhat, score distributions, interval widths)
            - 3+: Debug (detailed information)
        callbacks : list, optional
            List of callback objects for experiment tracking integration.
            Callbacks can implement `on_calibrate_end(estimator, scores)` and
            `on_predict_interval_end(intervals, y_true)` methods.
        """
        self.model = model
        self.alpha = alpha
        self.verbose = verbose
        self.callbacks = callbacks if callbacks is not None else []
        self._logger = None
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        # Check alpha is in valid range
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        # Check model has predict method
        if not hasattr(self.model, "predict"):
            raise ValueError("model must have a predict method for regression")

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger("conformalpy.ConformalRegressor", self.verbose)
        return self._logger

    def _log(self, level: int, message: str) -> None:
        """Log a message if verbose level is sufficient."""
        if self.verbose >= level:
            logger = self._get_logger()
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def _notify_callbacks(self, event: str, **kwargs) -> None:
        """Notify all callbacks of an event."""
        method_name = f"on_{event}"
        for callback in self.callbacks:
            if hasattr(callback, method_name):
                getattr(callback, method_name)(**kwargs)

    def calibrate(self, X, y) -> np.ndarray:
        """
        Calibrate the conformal regressor on held-out data.

        Computes nonconformity scores (absolute residuals) and the
        quantile threshold for constructing prediction intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values for calibration.

        Returns
        -------
        scores : np.ndarray of shape (n_samples,)
            Nonconformity scores (absolute residuals) for each calibration sample.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if len(y) == 0:
            raise ValueError("Calibration set is empty. At least one sample is required.")

        if len(y) < 10:
            warnings.warn(
                f"Calibration set has only {len(y)} samples. Coverage guarantee may be very conservative.",
                stacklevel=2,
            )

        # Log calibration start
        self._log(1, f"Calibrating on {len(y)} samples, alpha={self.alpha}")

        # Compute predictions on calibration set
        predictions = self.model.predict(X)

        # Compute nonconformity scores (absolute residuals)
        scores = np.abs(y - predictions)

        # Store calibration information
        self.calibration_scores_ = scores
        self.n_calib_ = len(y)

        # Compute quantile threshold
        # Use ceil((n+1)(1-alpha))/n quantile for finite-sample guarantee
        n = self.n_calib_
        quantile_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        quantile_level = min(quantile_level, 1.0)  # Cap at 1.0

        self.qhat_ = np.quantile(scores, quantile_level)

        # Log calibration statistics
        if self.verbose >= 2:
            self._log(2, f"qhat={self.qhat_:.4f}, score_mean={np.mean(scores):.4f}, score_std={np.std(scores):.4f}")

        # Notify callbacks
        self._notify_callbacks("calibrate_end", estimator=self, scores=scores)

        return scores

    def fit(self, X, y) -> "ConformalRegressor":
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
        self : ConformalRegressor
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
            The quantile threshold for the given alpha.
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
        Predict intervals for new samples.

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
        predictions = self.model.predict(X)
        n_samples = len(predictions)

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

        # Build intervals for all alphas
        if is_scalar_alpha:
            qhat = self._compute_qhat_for_alpha(float(alpha_values[0]))
            lower = predictions - qhat
            upper = predictions + qhat
            intervals = np.column_stack([lower, upper])

            # Log prediction statistics
            if self.verbose >= 1:
                self._log(1, f"Predicted intervals for {n_samples} samples")
            if self.verbose >= 2:
                widths = upper - lower
                self._log(2, f"interval_width={np.mean(widths):.4f} (±{np.std(widths):.4f})")

            # Notify callbacks
            self._notify_callbacks("predict_interval_end", intervals=intervals, y_true=None)

            return intervals
        else:
            # Multiple alphas: return (n_samples, 2, n_alphas)
            result = np.zeros((n_samples, 2, n_alphas))
            for a_idx, a in enumerate(alpha_values):
                qhat = self._compute_qhat_for_alpha(a)
                result[:, 0, a_idx] = predictions - qhat
                result[:, 1, a_idx] = predictions + qhat

            # Log for multi-alpha case
            if self.verbose >= 1:
                self._log(1, f"Predicted intervals for {n_samples} samples at {n_alphas} alpha levels")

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
            The calibrated threshold for interval construction.

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() first")
        return self.qhat_
