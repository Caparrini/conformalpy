# File: conformalpy/classifier/cv_plus.py
"""
CV+ (Cross-Validation+) conformal prediction for classification.

CV+ for classification is Vovk's cross-conformal predictor: per-fold
estimators are retained and used at test time to compute label p-values
against held-out nonconformity scores. A label is included in the
prediction set iff its p-value exceeds ``alpha``.

This module re-exports the same algorithm as
``conformalpy.classifier.JackknifePlusClassifier`` (which supports both
LOO and K-fold modes via its ``cv`` parameter); ``CVPlusClassifier`` is
the K-fold-only entry point and is kept for naming parity with
``CVPlusClassifier`` in the regression literature.

References:
    Vovk, V. (2015). "Cross-conformal predictors." Annals of Mathematics and
    Artificial Intelligence, 74(1-2), 9-28.

    Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).
    "Predictive inference with the jackknife+."
    The Annals of Statistics, 49(1), 486-507.
"""

from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from conformalpy.classifier.jackknife_plus import JackknifePlusClassifier
from conformalpy.logging import get_logger


class CVPlusClassifier(BaseEstimator, ClassifierMixin):
    """
    CV+ (cross-conformal) conformal classifier.

    Wraps :class:`JackknifePlusClassifier` with K-fold cross-validation.
    Per-fold estimators are retained, and prediction sets are built at
    test time from cross-conformal p-values rather than from a single
    quantile threshold applied to a refit-on-full-data model.

    Parameters
    ----------
    base_estimator : estimator
        Base classifier implementing ``fit()`` and ``predict_proba()``.
    alpha : float, default=0.1
        Significance level. Labels with p-value strictly greater than
        ``alpha`` are included in the prediction set.
    n_splits : int, default=5
        Number of cross-validation folds. Must be ``>= 2``.
    nonconformity_function : callable
        Function with signature ``(y_true, y_prob) -> scores``.
    random_state : int, optional
        Random seed for K-fold shuffling.
    verbose : int, default=0
        Verbosity level.

    Attributes
    ----------
    estimators_ : list of estimators
        Per-fold fitted models.
    fold_assignment_ : ndarray of shape (n_samples,)
        Index into ``estimators_`` of the held-out estimator for each
        training sample.
    calibration_scores_ : ndarray of shape (n_samples,)
        Nonconformity scores from held-out predictions.
    classes_ : ndarray
        Unique class labels (sorted).
    n_classes_ : int
        Number of classes.
    model_ : estimator
        Base estimator refit on the full training data.
    qhat_ : float
        Backwards-compatible scalar threshold (not used by ``predict()``).

    Notes
    -----
    The cross-conformal coverage guarantee for classification is
    ``P(Y ∈ C(X)) ≥ 1 − 2α`` (Vovk 2015, analogous to Barber et al. 2021
    for the regression jackknife+). Empirical coverage is typically much
    closer to ``1 − α``.
    """

    def __init__(
        self,
        base_estimator: Any = None,
        alpha: float = 0.1,
        n_splits: int = 5,
        nonconformity_function: Optional[Callable] = None,
        random_state: Optional[int] = None,
        verbose: int = 0,
    ):
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.n_splits = n_splits
        self.nonconformity_function = nonconformity_function
        self.random_state = random_state
        self.verbose = verbose

    def _log(self, level: int, message: str) -> None:
        if self.verbose >= level:
            logger = get_logger("conformalpy.CVPlusClassifier", self.verbose)
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def fit(self, X, y):
        """
        Fit the CV+ classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : CVPlusClassifier
        """
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")
        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2.")

        self._log(1, f"Fitting CV+ with {self.n_splits} folds, alpha={self.alpha}")

        self._impl_ = JackknifePlusClassifier(
            base_estimator=self.base_estimator,
            alpha=self.alpha,
            nonconformity_function=self.nonconformity_function,
            cv=self.n_splits,
            random_state=self.random_state,
        )
        self._impl_.fit(X, y)

        # Mirror attributes for backwards compatibility / introspection.
        self.estimators_ = self._impl_.estimators_
        self.fold_assignment_ = self._impl_.fold_assignment_
        self.calibration_scores_ = self._impl_.calibration_scores_
        self.classes_ = self._impl_.classes_
        self.n_classes_ = self._impl_.n_classes_
        self.model_ = self._impl_.model_
        self.qhat_ = self._impl_.qhat_

        if self.verbose >= 2:
            self._log(
                2,
                f"qhat={self.qhat_:.4f}, "
                f"score_mean={float(np.mean(self.calibration_scores_)):.4f}, "
                f"score_std={float(np.std(self.calibration_scores_)):.4f}",
            )

        return self

    def predict(
        self,
        X,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Cross-conformal prediction sets. See
        :meth:`JackknifePlusClassifier.predict`.
        """
        if not hasattr(self, "_impl_"):
            raise ValueError("Model must be fit before calling predict().")
        return self._impl_.predict(X, alpha=alpha)

    def score(self, X, y) -> float:
        """Empirical coverage on test data."""
        if not hasattr(self, "_impl_"):
            raise ValueError("Model must be fit before calling score().")
        return self._impl_.score(X, y)

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities from the model refit on the full training set."""
        if not hasattr(self, "_impl_"):
            raise ValueError("Model must be fit before calling predict_proba().")
        return self._impl_.predict_proba(X)

    def predict_top_k(self, X, k: int) -> list[list[int]]:
        """
        Top-K prediction sets (no coverage guarantee). See
        :meth:`JackknifePlusClassifier.predict_top_k`.
        """
        if not hasattr(self, "_impl_"):
            raise ValueError("Model must be fit before calling predict_top_k().")
        return self._impl_.predict_top_k(X, k)
