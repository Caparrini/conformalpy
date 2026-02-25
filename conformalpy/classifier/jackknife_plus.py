# File: conformalpy/classifier/jackknife_plus.py
"""
Jackknife+ conformal classification.

Jackknife+ uses leave-one-out (LOO) cross-validation to compute
nonconformity scores, providing valid prediction sets without a separate
calibration set. For large datasets, CV mode is available as a
faster alternative.

Reference:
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
    Jackknife+ conformal classifier.

    Uses leave-one-out (LOO) or K-fold cross-validation to compute
    nonconformity scores on held-out predictions, then calibrates the
    threshold. This allows using all data for both training and calibration.

    Parameters
    ----------
    base_estimator : estimator
        Base classifier that implements fit() and predict_proba().
        Will be cloned for each LOO/CV iteration.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    nonconformity_function : callable
        Function to compute nonconformity scores.
        Signature: func(y_true, y_prob) -> scores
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
        Calibrated quantile threshold.
    calibration_scores_ : ndarray
        Nonconformity scores from LOO/CV predictions.
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import JackknifePlusClassifier
    >>> from conformalpy.nonconformity.classification import lac_nonconformity
    >>>
    >>> jp = JackknifePlusClassifier(
    ...     base_estimator=RandomForestClassifier(n_estimators=100),
    ...     alpha=0.1,
    ...     nonconformity_function=lac_nonconformity,
    ... )
    >>> jp.fit(X_train, y_train)
    >>> pred_sets = jp.predict(X_test)

    Notes
    -----
    Jackknife+ provides finite-sample coverage guarantees:

    .. math::

        P(Y_{n+1} \\in C(X_{n+1})) \\geq 1 - \\alpha

    For large datasets (n > 1000), consider using ``cv=5`` or ``cv=10``
    for faster computation with similar statistical properties.

    The computational complexity is:
    - LOO (cv=None): O(n) model fits
    - K-fold CV: O(K) model fits

    See Also
    --------
    ConformalClassifier : Split conformal classifier (requires calibration set).
    CVPlusClassifier : CV+ classifier (similar to Jackknife+ with K-fold).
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
        Fit the Jackknife+ classifier using LOO or CV.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        self : JackknifePlusClassifier
            Returns self for method chaining.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Validate inputs
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")

        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")

        n = len(y)

        # Store class information
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        # Determine CV strategy
        if self.cv is None:
            # Leave-one-out (true Jackknife+)
            cv_splitter = LeaveOneOut()
        else:
            # K-fold CV (faster approximation)
            if self.cv < 2:
                raise ValueError("cv must be >= 2.")
            cv_splitter = KFold(
                n_splits=self.cv,
                shuffle=True,
                random_state=self.random_state,
            )

        # Compute nonconformity scores on held-out predictions
        calibration_scores = np.zeros(n)

        for train_idx, val_idx in cv_splitter.split(X):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]

            # Clone and fit estimator on this fold
            estimator = clone(self.base_estimator)
            estimator.fit(X_train_fold, y_train_fold)

            # Get predictions on validation samples
            probs = estimator.predict_proba(X_val_fold)

            # Compute nonconformity scores for held-out samples
            scores = self.nonconformity_function(y_val_fold, probs)
            calibration_scores[val_idx] = scores

        self.calibration_scores_ = calibration_scores

        # Compute quantile threshold (Jackknife+ adjustment)
        # For n training samples, use the (1-alpha)(1 + 1/n) quantile
        quantile_level = min(1.0, (1 - self.alpha) * (1 + 1 / n))
        self.qhat_ = float(np.quantile(calibration_scores, quantile_level))

        # Refit model on full training data
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X, y)

        return self

    def predict(
        self,
        X,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Predict conformal prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        alpha : float, list of float, or None, default=None
            Significance level(s). If None, uses self.alpha from init.
            If scalar, returns list[list[int]].
            If array-like, returns (n_samples, n_classes, n_alphas) bool array.

        Returns
        -------
        list of list of int or ndarray
            If alpha is None or scalar: list of prediction sets per sample.
            If alpha is array: boolean array of shape (n_samples, n_classes, n_alphas).
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict().")

        X = np.asarray(X)

        # Get predicted probabilities
        probas = self.model_.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all classes
        if self.nonconformity_function is not None:
            nonconformity_scores = np.zeros((n_samples, n_classes))
            for y in range(n_classes):
                y_dummy = np.full(n_samples, y)
                nonconformity_scores[:, y] = self.nonconformity_function(
                    y_dummy, probas
                )
        else:
            nonconformity_scores = 1.0 - probas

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

        # Build result array for all alphas
        result = np.zeros((n_samples, n_classes, n_alphas), dtype=bool)

        for a_idx, a in enumerate(alpha_values):
            # Compute qhat for this alpha
            qhat = self._compute_qhat_for_alpha(a)

            # Determine which classes are in each prediction set
            result[:, :, a_idx] = nonconformity_scores <= qhat

        if is_scalar_alpha:
            # Return list[list[int]] format for backward compatibility
            in_set = result[:, :, 0]
            return [np.where(in_set[i])[0].tolist() for i in range(n_samples)]
        else:
            # Return (n_samples, n_classes, n_alphas) bool array
            return result

    def _compute_qhat_for_alpha(self, alpha: float) -> float:
        """
        Compute qhat for a given alpha value.

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        float
            The quantile threshold.
        """
        if self.calibration_scores_ is None:
            raise RuntimeError("Must call fit() before computing qhat.")

        n = len(self.calibration_scores_)
        quantile_level = min(1.0, (1 - alpha) * (1 + 1 / n))
        return float(np.quantile(self.calibration_scores_, quantile_level))

    def score(self, X, y) -> float:
        """
        Compute empirical coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Empirical coverage (proportion of true labels in prediction sets).
        """
        prediction_sets = self.predict(X)
        y = np.asarray(y)
        covered = np.array([y[i] in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def predict_proba(self, X) -> np.ndarray:
        """
        Get class probabilities from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict_proba().")

        return self.model_.predict_proba(X)

    def predict_top_k(self, X, k: int) -> list[list[int]]:
        """
        Predict top-K prediction sets for the given input data.

        Unlike threshold-based conformal prediction, this returns exactly K classes
        for each sample (the K classes with highest probability).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        k : int
            Number of classes to include in each prediction set.
            Must be between 1 and ``n_classes_``.

        Returns
        -------
        list of list of int
            List of prediction sets, each containing exactly k class labels
            sorted by decreasing probability.

        See Also
        --------
        predict : Threshold-based prediction sets with coverage guarantees.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict_top_k().")

        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")

        X = np.asarray(X)

        # Get predicted probabilities
        probas = self.model_.predict_proba(X)
        n_samples, n_classes = probas.shape

        if k > n_classes:
            raise ValueError(f"k={k} exceeds number of classes ({n_classes}). k must be between 1 and {n_classes}.")

        # Compute nonconformity scores
        if self.nonconformity_function is not None:
            nonconformity_scores = np.zeros((n_samples, n_classes))
            for y in range(n_classes):
                y_dummy = np.full(n_samples, y)
                nonconformity_scores[:, y] = self.nonconformity_function(
                    y_dummy, probas
                )
        else:
            nonconformity_scores = 1.0 - probas

        # For each sample, get indices of k smallest nonconformity scores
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
