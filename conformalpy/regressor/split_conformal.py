# File: conformalpy/regressor/split_conformal.py
"""
Split Conformal Regressor with automatic data splitting.

SplitConformalRegressor is a meta-estimator that handles the complete
split conformal workflow: splitting data, fitting the base estimator,
and calibrating the conformal predictor.
"""
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import train_test_split

from conformalpy.regressor.conformal_regressor import ConformalRegressor
from conformalpy.logging import get_logger


class SplitConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Split conformal regressor with automatic data splitting.

    A meta-estimator that accepts an unfitted base estimator, automatically
    splits the data into training and calibration sets, fits the base
    estimator on the training set, and calibrates using split conformal
    prediction on the calibration set.

    This is a convenience wrapper around ``ConformalRegressor`` that handles
    the complete workflow when you have a single dataset and want to perform
    split conformal prediction.

    Parameters
    ----------
    base_estimator : estimator
        Base regressor that implements ``fit()`` and ``predict()``.
        Can be a simple estimator or a sklearn Pipeline.
        Will be cloned before fitting.
    alpha : float, default=0.1
        Miscoverage level. Prediction intervals will contain the true
        value with probability at least 1 - alpha. Must be in (0, 1).
    calibration_size : float, default=0.2
        Proportion of data to use for calibration. Must be in (0, 1).
    random_state : int, optional
        Random seed for data splitting.
    verbose : int, default=0
        Verbosity level:
        - 0: Silent (default)
        - 1: Key events (fit start/end, split sizes)
        - 2: Statistics (qhat, score distributions, interval widths)
        - 3+: Debug (detailed information)

    Attributes
    ----------
    model_ : estimator
        The fitted base estimator.
    conformal_ : ConformalRegressor
        The calibrated conformal regressor wrapper.
    qhat_ : float
        Calibrated quantile threshold (interval half-width).
    n_train_ : int
        Number of training samples used.
    n_calib_ : int
        Number of calibration samples used.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import SplitConformalRegressor
    >>>
    >>> # Basic usage with simple estimator
    >>> scr = SplitConformalRegressor(
    ...     base_estimator=RandomForestRegressor(n_estimators=100),
    ...     alpha=0.1,
    ...     calibration_size=0.2,
    ... )
    >>> scr.fit(X, y)
    >>> intervals = scr.predict_interval(X_test)
    >>> # intervals[:, 0] = lower bounds
    >>> # intervals[:, 1] = upper bounds
    >>>
    >>> # Works with sklearn Pipeline
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> pipe = Pipeline([
    ...     ('scaler', StandardScaler()),
    ...     ('reg', RandomForestRegressor()),
    ... ])
    >>> scr = SplitConformalRegressor(base_estimator=pipe, alpha=0.1)
    >>> scr.fit(X, y)

    See Also
    --------
    ConformalRegressor : Conformal regressor for pre-fitted models.
    CQR : Conformalized Quantile Regression with adaptive intervals.
    JackknifePlusRegressor : Jackknife+ conformal prediction.

    Notes
    -----
    Use ``SplitConformalRegressor`` when:

    - You have a single dataset and want end-to-end conformal prediction
    - You want automatic train/calibration splitting
    - You're building a sklearn Pipeline

    Use ``ConformalRegressor`` when:

    - You have already fitted your model
    - You want explicit control over train/calibration splits
    - You're integrating with an existing training workflow
    """

    def __init__(
        self,
        base_estimator: Any = None,
        alpha: float = 0.1,
        calibration_size: float = 0.2,
        random_state: Optional[int] = None,
        verbose: int = 0,
    ):
        """
        Initialize the split conformal regressor.

        Parameters
        ----------
        base_estimator : estimator
            Base regressor that implements ``fit()`` and ``predict()``.
            Can be a simple estimator or a sklearn Pipeline.
        alpha : float, default=0.1
            Miscoverage level. Must be in (0, 1).
        calibration_size : float, default=0.2
            Proportion of data to use for calibration. Must be in (0, 1).
        random_state : int, optional
            Random seed for data splitting.
        verbose : int, default=0
            Verbosity level.
        """
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.calibration_size = calibration_size
        self.random_state = random_state
        self.verbose = verbose
        self._logger = None

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger(
                "conformalpy.SplitConformalRegressor", self.verbose
            )
        return self._logger

    def _log(self, level: int, message: str) -> None:
        """Log a message if verbose level is sufficient."""
        if self.verbose >= level:
            logger = self._get_logger()
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")

        if not hasattr(self.base_estimator, "fit"):
            raise ValueError("base_estimator must have a fit() method.")

        if not hasattr(self.base_estimator, "predict"):
            raise ValueError("base_estimator must have a predict() method.")

        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        if not (0 < self.calibration_size < 1):
            raise ValueError(
                f"calibration_size must be in (0, 1), got {self.calibration_size}"
            )

    def fit(self, X, y) -> "SplitConformalRegressor":
        """
        Fit the split conformal regressor.

        Splits the data, fits the base estimator on the training set,
        and calibrates on the calibration set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training target values.

        Returns
        -------
        self : SplitConformalRegressor
            Returns self for method chaining.
        """
        self._validate_params()

        X = np.asarray(X)
        y = np.asarray(y)

        # Split data into training and calibration sets
        X_train, X_calib, y_train, y_calib = train_test_split(
            X,
            y,
            test_size=self.calibration_size,
            random_state=self.random_state,
        )

        self.n_train_ = len(y_train)
        self.n_calib_ = len(y_calib)

        self._log(
            1,
            f"Split data: {self.n_train_} train, {self.n_calib_} calibration samples",
        )

        # Clone and fit base estimator on training data
        self._log(1, "Fitting base estimator on training data")
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X_train, y_train)

        # Create and calibrate conformal regressor
        self._log(1, "Calibrating conformal predictor")
        self.conformal_ = ConformalRegressor(
            model=self.model_,
            alpha=self.alpha,
            verbose=self.verbose,
        )
        self.conformal_.calibrate(X_calib, y_calib)

        # Copy attributes for convenience
        self.qhat_ = self.conformal_.qhat_
        self.calibration_scores_ = self.conformal_.calibration_scores_

        self._log(1, "Fit complete")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Return point predictions from the base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Point predictions from the base model.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict().")

        return self.model_.predict(X)

    def predict_interval(
        self,
        X: np.ndarray,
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
            Significance level(s) for prediction. If None, uses self.alpha.
            If scalar, returns (n_samples, 2).
            If array-like, returns (n_samples, 2, n_alphas).

        Returns
        -------
        intervals : ndarray
            If alpha is None or scalar: shape (n_samples, 2).
            If alpha is array: shape (n_samples, 2, n_alphas).
            Column 0 is lower bound, column 1 is upper bound.
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling predict_interval().")

        return self.conformal_.predict_interval(X, alpha=alpha)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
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
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling score().")

        return self.conformal_.score(X, y)

    def get_qhat(self) -> float:
        """
        Get the calibrated quantile threshold.

        Returns
        -------
        qhat : float
            The calibrated threshold for interval construction.
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit first.")

        return self.conformal_.get_qhat()
