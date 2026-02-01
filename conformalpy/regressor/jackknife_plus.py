# File: conformalpy/regressor/jackknife_plus.py
"""
Jackknife+ conformal regression.

Jackknife+ uses leave-one-out (LOO) cross-validation to compute
residuals, providing valid prediction intervals without a separate
calibration set. For large datasets, CV mode is available as a
faster alternative.

Reference:
    Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).
    "Predictive inference with the jackknife+."
    The Annals of Statistics, 49(1), 486-507.
"""
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, LeaveOneOut


class JackknifePlusRegressor(BaseEstimator, RegressorMixin):
    """
    Jackknife+ conformal regressor.

    Uses leave-one-out (LOO) or K-fold cross-validation to compute
    residuals on held-out predictions, then calibrates the interval width.
    This allows using all data for both training and calibration.

    Parameters
    ----------
    base_estimator : estimator
        Base regressor that implements fit() and predict().
        Will be cloned for each LOO/CV iteration.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    cv : int or None, default=None
        Cross-validation strategy:
        - None: Use leave-one-out (most accurate, slowest)
        - int: Use K-fold CV (faster for large datasets)
    random_state : int, optional
        Random seed for cross-validation splits (only used when cv is int).

    Attributes
    ----------
    model_ : estimator
        Final model fitted on all training data.
    qhat_ : float
        Calibrated quantile threshold for interval width.
    residuals_ : ndarray
        Absolute residuals from LOO/CV predictions.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import JackknifePlusRegressor
    >>>
    >>> jp = JackknifePlusRegressor(
    ...     base_estimator=RandomForestRegressor(n_estimators=100),
    ...     alpha=0.1,
    ... )
    >>> jp.fit(X_train, y_train)
    >>> intervals = jp.predict_interval(X_test)

    Notes
    -----
    Jackknife+ provides finite-sample coverage guarantees:

    .. math::

        P(Y_{n+1} \\in [\\hat{Y}_{n+1} - q, \\hat{Y}_{n+1} + q]) \\geq 1 - \\alpha

    For large datasets (n > 1000), consider using ``cv=5`` or ``cv=10``
    for faster computation with similar statistical properties.

    The computational complexity is:
    - LOO (cv=None): O(n) model fits
    - K-fold CV: O(K) model fits
    """

    def __init__(
        self,
        base_estimator: Any = None,
        alpha: float = 0.1,
        cv: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        """
        Fit the Jackknife+ regressor using LOO or CV.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        self : JackknifePlusRegressor
            Returns self for method chaining.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Validate inputs
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")

        n = len(y)

        # Determine CV strategy
        if self.cv is None:
            # Leave-one-out (true Jackknife+)
            cv_splitter = LeaveOneOut()
        else:
            # K-fold CV (faster approximation)
            cv_splitter = KFold(
                n_splits=self.cv,
                shuffle=True,
                random_state=self.random_state,
            )

        # Compute residuals on held-out predictions
        residuals = np.zeros(n)

        for train_idx, val_idx in cv_splitter.split(X):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]

            # Clone and fit estimator on this fold
            estimator = clone(self.base_estimator)
            estimator.fit(X_train_fold, y_train_fold)

            # Get predictions on validation samples
            preds = estimator.predict(X_val_fold)

            # Store absolute residuals
            residuals[val_idx] = np.abs(y_val_fold - preds)

        self.residuals_ = residuals

        # Compute quantile threshold (Jackknife+ adjustment)
        # For n training samples, use the (1-alpha)(1 + 1/n) quantile
        quantile_level = min(1.0, (1 - self.alpha) * (1 + 1 / n))
        self.qhat_ = float(np.quantile(residuals, quantile_level))

        # Refit model on full training data
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X, y)

        return self

    def predict_interval(self, X) -> np.ndarray:
        """
        Predict confidence intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Prediction intervals [lower, upper].
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict_interval().")

        X = np.asarray(X)

        # Get point predictions from final model
        predictions = self.model_.predict(X)

        # Build intervals: [pred - qhat, pred + qhat]
        lower = predictions - self.qhat_
        upper = predictions + self.qhat_

        return np.column_stack([lower, upper])

    def predict(self, X) -> np.ndarray:
        """
        Get point predictions from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Point predictions.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict().")

        return self.model_.predict(X)

    def score(self, X, y) -> float:
        """
        Compute empirical coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True targets.

        Returns
        -------
        float
            Empirical coverage (proportion of true values within intervals).
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)
        covered = (y >= intervals[:, 0]) & (y <= intervals[:, 1])
        return float(np.mean(covered))
