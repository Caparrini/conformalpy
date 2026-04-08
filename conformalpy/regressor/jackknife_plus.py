# File: conformalpy/regressor/jackknife_plus.py
"""
Jackknife+ conformal regression.

Implements the jackknife+ procedure of Barber, Candès, Ramdas, and Tibshirani
(2021). For each test point, the prediction interval is built from the
empirical distribution of ``{μ̂_{-i}(X_test) ± R_i}_{i=1..n}``, where
``μ̂_{-i}`` is the model fit with sample ``i`` (or its fold) held out and
``R_i`` is the held-out absolute residual. This requires retaining the
per-fold estimators rather than relying on a single model refit on all data.

For ``cv=None`` this is true jackknife+; for ``cv=K`` it is CV+ for
regression. Both share the same construction at predict time.

Reference:
    Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).
    "Predictive inference with the jackknife+."
    The Annals of Statistics, 49(1), 486-507.
"""

from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, LeaveOneOut


class JackknifePlusRegressor(BaseEstimator, RegressorMixin):
    """
    Jackknife+ / CV+ conformal regressor.

    Implements the proper jackknife+ procedure of Barber et al. (2021).
    Per-fold estimators are retained and used at prediction time to
    build intervals from ``{μ̂_{-i}(X_test) ± R_i}``.

    Parameters
    ----------
    base_estimator : estimator
        Base regressor implementing ``fit()`` and ``predict()``.
        Cloned for each LOO/CV iteration.
    alpha : float, default=0.1
        Significance level. The jackknife+ theorem (Barber et al. 2021,
        Theorem 1) guarantees ``P(Y ∈ C(X)) ≥ 1 − 2α``. Empirical coverage
        is typically much closer to ``1 − α``.
    cv : int or None, default=None
        Cross-validation strategy:
        - ``None``: Leave-one-out (true jackknife+; ``n`` model fits).
        - ``int``: K-fold CV (CV+ for regression; ``cv`` model fits).
    random_state : int, optional
        Random seed for K-fold shuffling. Ignored when ``cv is None``.

    Attributes
    ----------
    estimators_ : list of estimators
        Per-fold fitted models. Length is ``n`` for LOO mode, or ``cv``
        for K-fold mode.
    fold_assignment_ : ndarray of shape (n_samples,)
        Index into ``estimators_`` of the held-out estimator for each
        training sample.
    residuals_ : ndarray of shape (n_samples,)
        Absolute held-out residuals ``R_i = |y_i − μ̂_{-i}(x_i)|``.
    model_ : estimator
        Base estimator refit on the full training data. Used by
        ``predict()`` for point predictions; not used to build intervals.
    qhat_ : float
        Backwards-compatible scalar threshold computed from ``residuals_``
        using the split-conformal formula
        ``⌈(n+1)(1−α)⌉/n`` quantile (with ``method='higher'``). Reported
        for inspection only; not used by ``predict_interval()``.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import JackknifePlusRegressor
    >>>
    >>> jp = JackknifePlusRegressor(
    ...     base_estimator=RandomForestRegressor(n_estimators=100),
    ...     alpha=0.1,
    ...     cv=10,
    ... )
    >>> jp.fit(X_train, y_train)
    >>> intervals = jp.predict_interval(X_test)

    Notes
    -----
    Computational complexity:
    - LOO (``cv=None``): ``O(n)`` model fits during ``fit()``;
      ``O(n)`` calls to ``base_estimator.predict`` per test batch.
    - K-fold: ``O(K)`` model fits and predictions.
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
        Fit the jackknife+ regressor using LOO or K-fold CV.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        self : JackknifePlusRegressor
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")

        n = len(y)

        if self.cv is None:
            cv_splitter = LeaveOneOut()
        else:
            if self.cv < 2:
                raise ValueError("cv must be >= 2.")
            cv_splitter = KFold(
                n_splits=self.cv,
                shuffle=True,
                random_state=self.random_state,
            )

        estimators: list = []
        fold_assignment = np.full(n, -1, dtype=np.int64)
        residuals = np.zeros(n, dtype=float)

        for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X)):
            estimator = clone(self.base_estimator)
            estimator.fit(X[train_idx], y[train_idx])
            preds = estimator.predict(X[val_idx])
            residuals[val_idx] = np.abs(y[val_idx] - preds)
            fold_assignment[val_idx] = fold_idx
            estimators.append(estimator)

        if np.any(fold_assignment < 0):
            raise RuntimeError("Internal error: not all samples were assigned to a fold.")

        self.estimators_ = estimators
        self.fold_assignment_ = fold_assignment
        self.residuals_ = residuals

        # Backwards-compatible scalar threshold (not used by predict_interval).
        quantile_level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat_ = float(np.quantile(residuals, quantile_level, method="higher"))

        # Refit on full data for point predictions / sklearn compatibility.
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X, y)

        return self

    def predict_interval(self, X, alpha: Optional[float] = None) -> np.ndarray:
        """
        Predict jackknife+ intervals.

        For each test point ``x``, the interval is

        .. math::

            \\left[
                q^{-}_{\\alpha,n}\\!\\left(\\{\\hat{\\mu}_{-i}(x) - R_i\\}\\right),\\
                q^{+}_{\\alpha,n}\\!\\left(\\{\\hat{\\mu}_{-i}(x) + R_i\\}\\right)
            \\right]

        where ``q^{-}`` is the ``⌊α(n+1)⌋``-th smallest value and ``q^{+}``
        is the ``⌈(1−α)(n+1)⌉``-th smallest value.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        alpha : float, optional
            Significance level. If ``None``, uses ``self.alpha``.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            ``[lower, upper]`` per test sample.
        """
        if not hasattr(self, "estimators_"):
            raise ValueError("Model must be fit before calling predict_interval().")

        if alpha is None:
            alpha = self.alpha

        X = np.asarray(X)
        n = len(self.residuals_)

        # Per-fold predictions on the test set: (n_folds, n_test).
        fold_preds = np.asarray([est.predict(X) for est in self.estimators_])
        # Broadcast to per-cal-sample LOO predictions on the test set: (n, n_test).
        cal_preds_at_test = fold_preds[self.fold_assignment_]

        residuals_col = self.residuals_[:, None]
        nu_minus = cal_preds_at_test - residuals_col
        nu_plus = cal_preds_at_test + residuals_col

        k_minus = max(int(np.floor(alpha * (n + 1))), 1)
        k_plus = min(int(np.ceil((1 - alpha) * (n + 1))), n)

        sorted_minus = np.sort(nu_minus, axis=0)
        sorted_plus = np.sort(nu_plus, axis=0)
        lower = sorted_minus[k_minus - 1, :]
        upper = sorted_plus[k_plus - 1, :]

        return np.column_stack([lower, upper])

    def predict(self, X) -> np.ndarray:
        """
        Point predictions from the model refit on the full training set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict().")
        return self.model_.predict(X)

    def score(self, X, y) -> float:
        """
        Empirical coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        float
            Proportion of test targets within the predicted intervals.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)
        covered = (y >= intervals[:, 0]) & (y <= intervals[:, 1])
        return float(np.mean(covered))
