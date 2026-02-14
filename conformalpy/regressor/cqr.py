# File: conformalpy/regressor/cqr.py
"""
Conformalized Quantile Regression (CQR) implementation.

CQR produces adaptive prediction intervals that are narrower where the
model is confident and wider where it is uncertain, while maintaining
the coverage guarantee.
"""

from typing import Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from conformalpy.logging import get_logger


class CQR(BaseEstimator, RegressorMixin):
    """
    Conformalized Quantile Regression.

    CQR wraps two quantile regression models (lower and upper quantiles)
    and produces adaptive prediction intervals with coverage guarantees.

    Unlike split conformal prediction which produces fixed-width intervals,
    CQR intervals adapt to the local uncertainty estimated by the quantile
    regression models.

    Parameters
    ----------
    model_lower : object
        A fitted quantile regression model for the lower quantile.
        Must have a `predict` method.
    model_upper : object
        A fitted quantile regression model for the upper quantile.
        Must have a `predict` method.
    alpha : float, default=0.1
        Miscoverage level. The prediction intervals will contain the true
        value with probability at least 1 - alpha. Must be in (0, 1).

    Attributes
    ----------
    qhat_ : float
        The calibrated conformity adjustment. Can be positive or negative.
        Set after calling `calibrate()`.
    calibration_scores_ : np.ndarray
        The nonconformity scores from calibration data.
        Set after calling `calibrate()`.
    n_calib_ : int
        Number of calibration samples used.
        Set after calling `calibrate()`.

    Examples
    --------
    >>> from sklearn.ensemble import GradientBoostingRegressor
    >>> from conformalpy.regressor import CQR
    >>>
    >>> # Train quantile regression models
    >>> model_lo = GradientBoostingRegressor(loss='quantile', alpha=0.05)
    >>> model_hi = GradientBoostingRegressor(loss='quantile', alpha=0.95)
    >>> model_lo.fit(X_train, y_train)
    >>> model_hi.fit(X_train, y_train)
    >>>
    >>> # Create and calibrate CQR
    >>> cqr = CQR(model_lower=model_lo, model_upper=model_hi, alpha=0.1)
    >>> cqr.calibrate(X_calib, y_calib)
    >>>
    >>> # Get adaptive prediction intervals
    >>> intervals = cqr.predict_interval(X_test)

    Notes
    -----
    CQR uses the following nonconformity score:

    .. math::

        E_i = \\max(\\hat{q}_{\\alpha/2}(X_i) - Y_i, Y_i - \\hat{q}_{1-\\alpha/2}(X_i))

    The conformity adjustment is:

    .. math::

        \\hat{Q} = \\text{Quantile}(E_1, ..., E_n; \\frac{\\lceil (n+1)(1-\\alpha) \\rceil}{n})

    Prediction intervals are:

    .. math::

        C(X) = [\\hat{q}_{\\alpha/2}(X) - \\hat{Q}, \\hat{q}_{1-\\alpha/2}(X) + \\hat{Q}]

    References
    ----------
    .. [1] Romano, Y., Patterson, E., & Candes, E. (2019).
           Conformalized quantile regression.
           Advances in Neural Information Processing Systems, 32.
    """

    def __init__(
        self,
        model_lower,
        model_upper,
        alpha: float = 0.1,
        verbose: int = 0,
        callbacks: Optional[list] = None,
    ):
        """
        Initialize CQR.

        Parameters
        ----------
        model_lower : object
            A fitted quantile regression model for the lower quantile.
            Must have a `predict` method.
        model_upper : object
            A fitted quantile regression model for the upper quantile.
            Must have a `predict` method.
        alpha : float, default=0.1
            Miscoverage level. The prediction intervals will contain the true
            value with probability at least 1 - alpha. Must be in (0, 1).
        verbose : int, default=0
            Verbosity level:
            - 0: Silent (default)
            - 1: Key events (calibration start/end)
            - 2: Statistics (qhat, score distributions)
            - 3+: Debug information
        callbacks : list, optional
            List of callback objects for experiment tracking integration.
        """
        self.model_lower = model_lower
        self.model_upper = model_upper
        self.alpha = alpha
        self.verbose = verbose
        self.callbacks = callbacks if callbacks is not None else []
        self._logger = None
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        # Check alpha is in valid range
        if not (0 < self.alpha < 1):
            raise ValueError(
                f"alpha must be in (0, 1), got {self.alpha}"
            )

        # Check models have predict method
        if not hasattr(self.model_lower, "predict"):
            raise ValueError(
                "model_lower must have a predict method"
            )
        if not hasattr(self.model_upper, "predict"):
            raise ValueError(
                "model_upper must have a predict method"
            )

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger("conformalpy.CQR", self.verbose)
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
        Calibrate CQR on held-out data.

        Computes nonconformity scores and the conformity adjustment
        for constructing prediction intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values for calibration.

        Returns
        -------
        scores : np.ndarray of shape (n_samples,)
            Nonconformity scores for each calibration sample.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Log calibration start
        self._log(1, f"Calibrating CQR on {len(y)} samples, alpha={self.alpha}")

        # Get quantile predictions on calibration set
        pred_lower = self.model_lower.predict(X)
        pred_upper = self.model_upper.predict(X)

        # Compute nonconformity scores: max(lower - y, y - upper)
        # This measures how much the true value exceeds the predicted interval
        scores = np.maximum(pred_lower - y, y - pred_upper)

        # Store calibration information
        self.calibration_scores_ = scores
        self.n_calib_ = len(y)

        # Compute quantile adjustment
        # Use ceil((n+1)(1-alpha))/n quantile for finite-sample guarantee
        n = self.n_calib_
        quantile_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        quantile_level = min(quantile_level, 1.0)  # Cap at 1.0

        self.qhat_ = np.quantile(scores, quantile_level)

        # Log calibration statistics
        if self.verbose >= 2:
            self._log(2, f"qhat={self.qhat_:.4f}, "
                     f"score_mean={np.mean(scores):.4f}, score_std={np.std(scores):.4f}")

        # Notify callbacks
        self._notify_callbacks("calibrate_end", estimator=self, scores=scores)

        return scores

    def fit(self, X, y) -> "CQR":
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
        self : CQR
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
            The conformity adjustment for the given alpha.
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
            raise ValueError(
                "Must call calibrate() or fit() before predict_interval()"
            )

        X = np.asarray(X)

        # Get quantile predictions
        pred_lower = self.model_lower.predict(X)
        pred_upper = self.model_upper.predict(X)
        n_samples = len(pred_lower)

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
            lower = pred_lower - qhat
            upper = pred_upper + qhat
            return np.column_stack([lower, upper])
        else:
            # Multiple alphas: return (n_samples, 2, n_alphas)
            result = np.zeros((n_samples, 2, n_alphas))
            for a_idx, a in enumerate(alpha_values):
                qhat = self._compute_qhat_for_alpha(a)
                result[:, 0, a_idx] = pred_lower - qhat
                result[:, 1, a_idx] = pred_upper + qhat
            return result

    def predict(self, X) -> np.ndarray:
        """
        Return point predictions (midpoint of quantile predictions).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,)
            Point predictions (midpoint of lower and upper quantiles).
        """
        X = np.asarray(X)
        pred_lower = self.model_lower.predict(X)
        pred_upper = self.model_upper.predict(X)
        return (pred_lower + pred_upper) / 2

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
        Get the calibrated conformity adjustment.

        Returns
        -------
        qhat : float
            The calibrated adjustment for interval construction.
            Can be positive (intervals expand) or negative (intervals shrink).

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() first")
        return self.qhat_
