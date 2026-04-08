# File: conformalpy/classifier/jackknife_plus.py
"""
Cross-conformal classification (jackknife+ / CV+ classifier).

Implements Vovk's cross-conformal predictor for classification, the
classification analogue of Barber et al.'s jackknife+/CV+ for regression.
For each test point and each candidate label ``y``, a p-value is computed by
comparing the held-out nonconformity scores against the score that ``y``
would receive under the per-fold predictor that excluded each calibration
sample. A label is included in the prediction set iff its p-value exceeds
``alpha``.

Per-fold estimators are retained and used at prediction time, rather than
relying on a single model refit on all data.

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
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import KFold, LeaveOneOut


class JackknifePlusClassifier(BaseEstimator, ClassifierMixin):
    """
    Cross-conformal classifier (jackknife+ / CV+ for classification).

    Uses leave-one-out (``cv=None``) or K-fold cross-validation to compute
    held-out nonconformity scores, retains the per-fold estimators, and
    builds prediction sets at test time using Vovk's cross-conformal
    p-values.

    Parameters
    ----------
    base_estimator : estimator
        Base classifier implementing ``fit()`` and ``predict_proba()``.
    alpha : float, default=0.1
        Significance level. Labels with p-value strictly greater than
        ``alpha`` are included in the prediction set.
    nonconformity_function : callable
        Function with signature ``(y_true, y_prob) -> scores``.
    cv : int or None, default=None
        Cross-validation strategy:
        - ``None``: Leave-one-out (``n`` model fits).
        - ``int``: K-fold CV (``cv`` model fits).
    random_state : int, optional
        Random seed for K-fold shuffling. Ignored when ``cv is None``.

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
        Base estimator refit on the full training data. Used by
        ``predict_proba()`` and ``predict_top_k()``; not used to build
        prediction sets.
    qhat_ : float
        Backwards-compatible scalar threshold computed from
        ``calibration_scores_`` using the split-conformal formula
        ``⌈(n+1)(1−α)⌉/n`` quantile (with ``method='higher'``). Reported
        for inspection only; not used by ``predict()``.

    See Also
    --------
    ConformalClassifier : Split conformal classifier (requires calibration set).
    CVPlusClassifier : Same algorithm; alternate name kept for parity with
        the regression API.
    """

    def __init__(
        self,
        base_estimator: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
        cv: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        """
        Fit the cross-conformal classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self : JackknifePlusClassifier
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")
        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")

        n = len(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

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
        calibration_scores = np.zeros(n, dtype=float)

        for fold_idx, (train_idx, val_idx) in enumerate(cv_splitter.split(X)):
            estimator = clone(self.base_estimator)
            estimator.fit(X[train_idx], y[train_idx])
            probs = estimator.predict_proba(X[val_idx])
            calibration_scores[val_idx] = self.nonconformity_function(y[val_idx], probs)
            fold_assignment[val_idx] = fold_idx
            estimators.append(estimator)

        if np.any(fold_assignment < 0):
            raise RuntimeError("Internal error: not all samples were assigned to a fold.")

        self.estimators_ = estimators
        self.fold_assignment_ = fold_assignment
        self.calibration_scores_ = calibration_scores

        # Backwards-compatible scalar threshold (not used by predict).
        quantile_level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat_ = float(np.quantile(calibration_scores, quantile_level, method="higher"))

        # Refit on full training data for predict_proba / top-k.
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X, y)

        return self

    def _compute_pvalues(self, X) -> np.ndarray:
        """
        Cross-conformal p-values for every (test sample, candidate class).

        Returns
        -------
        pvalues : ndarray of shape (n_test, n_classes)
            ``p(y | x_test) = (1 + #{i : s_i ≥ s^*_i(y)}) / (n + 1)``,
            where ``s^*_i(y)`` is the nonconformity score that label ``y``
            would receive at ``x_test`` under the per-fold estimator that
            excluded sample ``i``.
        """
        X = np.asarray(X)
        n_test = X.shape[0]
        n_classes = self.n_classes_
        n_cal = len(self.calibration_scores_)

        # Per-fold predict_proba on the test set: (n_folds, n_test, n_classes).
        fold_probs = np.asarray([est.predict_proba(X) for est in self.estimators_])

        # Hypothetical scores for each (cal sample i, test point t, class y):
        # use the per-fold predictor that held i out, evaluated at t.
        # Shape (n_cal, n_test, n_classes).
        cal_probs_at_test = fold_probs[self.fold_assignment_]

        # Compute s^*_i(y) for every class. Vectorise over classes by
        # constructing a (n_test * n_classes,) y_dummy and reshaping.
        # The nonconformity function takes (y_true, y_prob) and returns
        # one score per row, so flatten (cal, test) into rows.
        n_total_rows = n_cal * n_test

        # We need s^*_i(y) for each class y in self.classes_. Build it
        # one class at a time to keep memory bounded by (n_cal, n_test).
        pvalues = np.zeros((n_test, n_classes), dtype=float)
        cal_scores = self.calibration_scores_[:, None]  # (n_cal, 1)

        for y_idx, y_label in enumerate(self.classes_):
            y_dummy = np.full(n_total_rows, y_label)
            probs_flat = cal_probs_at_test.reshape(n_total_rows, n_classes)
            scores_flat = self.nonconformity_function(y_dummy, probs_flat)
            scores = scores_flat.reshape(n_cal, n_test)  # s^*_i(y)
            # p(y | t) = (1 + sum_i [s_i >= s^*_i(y)]) / (n_cal + 1)
            counts = np.sum(cal_scores >= scores, axis=0)  # (n_test,)
            pvalues[:, y_idx] = (1.0 + counts) / (n_cal + 1.0)

        return pvalues

    def predict(
        self,
        X,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Cross-conformal prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        alpha : float, list of float, or None
            Significance level(s). If ``None``, uses ``self.alpha``.
            If a scalar, returns ``list[list[int]]``.
            If array-like, returns a boolean array of shape
            ``(n_samples, n_classes, n_alphas)``.

        Returns
        -------
        list of list of int or ndarray
        """
        if not hasattr(self, "estimators_"):
            raise ValueError("Model must be fit before calling predict().")

        pvalues = self._compute_pvalues(X)  # (n_test, n_classes)
        n_test = pvalues.shape[0]

        if alpha is None:
            alpha_values = np.array([self.alpha])
            is_scalar_alpha = True
        elif np.isscalar(alpha):
            alpha_values = np.array([float(alpha)])
            is_scalar_alpha = True
        else:
            alpha_values = np.atleast_1d(np.asarray(alpha, dtype=float))
            is_scalar_alpha = False

        # in_set[t, y, a] iff p(y | t) > alpha_a
        in_set = pvalues[:, :, None] > alpha_values[None, None, :]

        if is_scalar_alpha:
            mask = in_set[:, :, 0]
            return [np.where(mask[i])[0].tolist() for i in range(n_test)]
        return in_set

    def score(self, X, y) -> float:
        """
        Empirical coverage on test data.
        """
        prediction_sets = self.predict(X)
        y = np.asarray(y)
        # prediction_sets stores indices into self.classes_; map y to indices.
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        covered = np.array([class_to_idx.get(y[i], -1) in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def predict_proba(self, X) -> np.ndarray:
        """
        Class probabilities from the model refit on the full training set.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict_proba().")
        return self.model_.predict_proba(X)

    def predict_top_k(self, X, k: int) -> list[list[int]]:
        """
        Top-K prediction sets (no coverage guarantee).

        Returns the ``k`` most likely classes per sample, ordered by
        decreasing probability under the model refit on the full training
        data. This bypasses the cross-conformal machinery; coverage
        guarantees do not apply.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict_top_k().")
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")

        X = np.asarray(X)
        probas = self.model_.predict_proba(X)
        n_samples, n_classes = probas.shape
        if k > n_classes:
            raise ValueError(f"k={k} exceeds number of classes ({n_classes}). k must be between 1 and {n_classes}.")

        nonconformity_scores = 1.0 - probas
        if k == n_classes:
            top_k_indices = np.argsort(nonconformity_scores, axis=1)
        else:
            partitioned_indices = np.argpartition(nonconformity_scores, k, axis=1)[:, :k]
            top_k_indices = np.zeros_like(partitioned_indices)
            for i in range(n_samples):
                idx = partitioned_indices[i]
                scores = nonconformity_scores[i, idx]
                sorted_order = np.argsort(scores)
                top_k_indices[i] = idx[sorted_order]

        return [top_k_indices[i].tolist() for i in range(n_samples)]
