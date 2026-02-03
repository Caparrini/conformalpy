# File: conformalpy/timeseries/adaptive_conformal_regressor.py
"""
Adaptive Conformal Inference (ACI) for regression.

ACI dynamically adjusts the significance level (alpha) based on observed
coverage, allowing conformal prediction to adapt to distribution shift
in non-exchangeable data like time series.

Reference:
    Gibbs, I., & Candès, E. (2021).
    "Adaptive Conformal Inference Under Distribution Shift."
    Advances in Neural Information Processing Systems (NeurIPS).
"""
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class AdaptiveConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Adaptive Conformal Inference (ACI) for regression.

    Maintains a conformal regressor and dynamically adjusts alpha to track
    a target coverage level. This enables conformal prediction intervals
    for non-exchangeable data like time series or streaming data with
    distribution shift.

    The update rule is:
        alpha_{t+1} = alpha_t + gamma * (error_t - alpha_target)

    where error_t = 1 if true value not in interval, 0 otherwise.

    Parameters
    ----------
    model : estimator
        Fitted regressor with predict() method.
    target_coverage : float, default=0.9
        Desired coverage level (1 - alpha_target).
    gamma : float, default=0.01
        Learning rate for alpha adjustment. Larger values adapt faster
        but may oscillate. Typical range: 0.001 to 0.1.
    alpha_min : float, default=0.001
        Minimum alpha (maximum coverage). Prevents alpha from reaching 0.
    alpha_max : float, default=0.5
        Maximum alpha (minimum coverage). Prevents very wide intervals.

    Attributes
    ----------
    alpha_ : float
        Current adaptive alpha value.
    alpha_history_ : list of float
        History of alpha values after each update.
    coverage_history_ : list of float
        History of cumulative coverage after each update.
    error_history_ : list of int
        History of coverage errors (1 if not covered, 0 if covered).
    n_updates_ : int
        Number of updates performed.
    qhat_ : float
        Current calibrated quantile threshold (interval half-width).
    residuals_ : ndarray
        Absolute residuals from calibration.

    Examples
    --------
    >>> from sklearn.ensemble import GradientBoostingRegressor
    >>> from conformalpy.timeseries import AdaptiveConformalRegressor
    >>>
    >>> # Train base model
    >>> model = GradientBoostingRegressor()
    >>> model.fit(X_train, y_train)
    >>>
    >>> # Create ACI regressor
    >>> aci = AdaptiveConformalRegressor(
    ...     model=model,
    ...     target_coverage=0.9,
    ...     gamma=0.01,
    ... )
    >>>
    >>> # Calibrate on initial data
    >>> aci.calibrate(X_calib, y_calib)
    >>>
    >>> # Online prediction and update
    >>> for X_new, y_new in streaming_data:
    ...     intervals = aci.predict_interval(X_new)
    ...     aci.update(X_new, y_new)

    Notes
    -----
    ACI provides asymptotic coverage guarantees even under distribution shift,
    as long as the shift is not too rapid relative to the learning rate gamma.

    See Also
    --------
    AdaptiveConformalClassifier : ACI for classification tasks.
    ConformalRegressor : Standard split conformal for exchangeable data.
    """

    def __init__(
        self,
        model: Any = None,
        target_coverage: float = 0.9,
        gamma: float = 0.01,
        alpha_min: float = 0.001,
        alpha_max: float = 0.5,
    ):
        self.model = model
        self.target_coverage = target_coverage
        self.gamma = gamma
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

        # Initialize state
        self._alpha_target = 1 - target_coverage
        self.alpha_ = self._alpha_target
        self.alpha_history_ = []
        self.coverage_history_ = []
        self.error_history_ = []
        self.n_updates_ = 0

        # Calibration state
        self.residuals_ = None
        self.qhat_ = None

    def _validate_params(self) -> None:
        """Validate parameters."""
        if self.model is None:
            raise ValueError("model must be provided.")

        if not hasattr(self.model, "predict"):
            raise ValueError("model must implement predict().")

        if not 0 < self.target_coverage < 1:
            raise ValueError("target_coverage must be in (0, 1).")

        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1).")

        if not 0 < self.alpha_min < self.alpha_max < 1:
            raise ValueError("Must have 0 < alpha_min < alpha_max < 1.")

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "AdaptiveConformalRegressor":
        """
        Calibrate the regressor using initial calibration data.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration targets.

        Returns
        -------
        self : AdaptiveConformalRegressor
            Returns self for method chaining.
        """
        self._validate_params()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)

        # Compute residuals
        predictions = self.model.predict(X_calib)
        self.residuals_ = np.abs(y_calib - predictions)

        # Compute initial qhat
        self._update_qhat()

        # Initialize alpha to target
        self.alpha_ = self._alpha_target
        self.alpha_history_ = [self.alpha_]
        self.coverage_history_ = []
        self.error_history_ = []
        self.n_updates_ = 0

        return self

    def _update_qhat(self) -> None:
        """Update qhat based on current alpha and residuals."""
        if self.residuals_ is None:
            raise RuntimeError("Must calibrate before computing qhat.")

        n = len(self.residuals_)
        quantile_level = np.ceil((n + 1) * (1 - self.alpha_)) / n
        quantile_level = min(quantile_level, 1.0)
        self.qhat_ = float(np.quantile(self.residuals_, quantile_level))

    def predict_interval(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """
        Predict confidence intervals using current (or specified) alpha.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, optional
            Override current alpha. If None, uses adaptive self.alpha_.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Prediction intervals [lower, upper].
        """
        if self.residuals_ is None:
            raise ValueError("Must calibrate before calling predict_interval().")

        X = np.asarray(X)

        # Ensure 2D
        if X.ndim == 1:
            X = X.reshape(1, -1)

        # Use specified alpha or current adaptive alpha
        if alpha is not None:
            n = len(self.residuals_)
            quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
            quantile_level = min(quantile_level, 1.0)
            qhat = float(np.quantile(self.residuals_, quantile_level))
        else:
            qhat = self.qhat_

        # Get point predictions
        predictions = self.model.predict(X)

        # Build intervals
        lower = predictions - qhat
        upper = predictions + qhat

        return np.column_stack([lower, upper])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Get point predictions from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Point predictions.
        """
        if self.residuals_ is None:
            raise ValueError("Must calibrate before calling predict().")

        return self.model.predict(X)

    def update(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
    ) -> "AdaptiveConformalRegressor":
        """
        Update alpha based on new observations.

        This is the core ACI update step. After observing the true values,
        alpha is adjusted based on whether the prediction intervals covered
        the true values.

        Parameters
        ----------
        X_new : array-like of shape (n_samples, n_features)
            New observation features.
        y_new : array-like of shape (n_samples,)
            True values for the new observations.

        Returns
        -------
        self : AdaptiveConformalRegressor
            Returns self for method chaining.
        """
        if self.residuals_ is None:
            raise ValueError("Must calibrate before calling update().")

        X_new = np.asarray(X_new)
        y_new = np.asarray(y_new)

        # Ensure 2D/1D
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
        if y_new.ndim == 0:
            y_new = np.array([y_new])

        # Get intervals using current alpha
        intervals = self.predict_interval(X_new)

        # Compute errors (1 if not covered, 0 if covered)
        for i in range(len(y_new)):
            covered = (intervals[i, 0] <= y_new[i] <= intervals[i, 1])
            error = 0 if covered else 1
            self.error_history_.append(error)

            # ACI update rule: alpha_{t+1} = alpha_t + gamma * (error_t - alpha_target)
            self.alpha_ = self.alpha_ + self.gamma * (error - self._alpha_target)

            # Clip alpha to valid range
            self.alpha_ = np.clip(self.alpha_, self.alpha_min, self.alpha_max)

            # Update qhat based on new alpha
            self._update_qhat()

            # Record history
            self.alpha_history_.append(self.alpha_)
            self.n_updates_ += 1

            # Update cumulative coverage
            cumulative_coverage = 1 - np.mean(self.error_history_)
            self.coverage_history_.append(cumulative_coverage)

        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute empirical coverage on test data using current alpha.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True values.

        Returns
        -------
        float
            Empirical coverage.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)
        covered = (y >= intervals[:, 0]) & (y <= intervals[:, 1])
        return float(np.mean(covered))

    def reset(self) -> "AdaptiveConformalRegressor":
        """
        Reset the adaptive state to initial values.

        Keeps the calibration residuals but resets alpha to target and
        clears all history.

        Returns
        -------
        self : AdaptiveConformalRegressor
        """
        self.alpha_ = self._alpha_target
        self.alpha_history_ = [self.alpha_]
        self.coverage_history_ = []
        self.error_history_ = []
        self.n_updates_ = 0
        self._update_qhat()
        return self

    @property
    def current_coverage(self) -> float:
        """Current cumulative coverage."""
        if not self.error_history_:
            return self.target_coverage
        return 1 - np.mean(self.error_history_)

    @property
    def alpha_history(self) -> list[float]:
        """History of alpha values."""
        return self.alpha_history_

    @property
    def coverage_history(self) -> list[float]:
        """History of cumulative coverage."""
        return self.coverage_history_
