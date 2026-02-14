# File: conformalpy/classifier/cv_plus.py
"""
CV+ (Cross-Validation+) conformal prediction for classification.

CV+ uses cross-validation to compute nonconformity scores, allowing
all data to be used for both training and calibration. This typically
results in tighter prediction sets compared to split conformal.

Reference:
    Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).
    "Predictive inference with the jackknife+."
    The Annals of Statistics, 49(1), 486-507.
"""
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import KFold

from conformalpy.logging import get_logger


class CVPlusClassifier(BaseEstimator, ClassifierMixin):
    """
    CV+ (Cross-Validation+) conformal classifier.

    Uses K-fold cross-validation to compute nonconformity scores on
    out-of-fold predictions, then calibrates the threshold. This allows
    using all data for both training and calibration.

    Parameters
    ----------
    base_estimator : estimator
        Base classifier that implements fit() and predict_proba().
        Will be cloned for each CV fold.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    n_splits : int, default=5
        Number of cross-validation folds.
    nonconformity_function : callable, optional
        Function to compute nonconformity scores.
        Signature: func(y_true, y_prob) -> scores
    random_state : int, optional
        Random seed for cross-validation splits.

    Attributes
    ----------
    model_ : estimator
        Final model fitted on all training data.
    qhat_ : float
        Calibrated quantile threshold.
    calibration_scores_ : ndarray
        Nonconformity scores from cross-validation.
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import CVPlusClassifier
    >>> from conformalpy.nonconformity.classification import lac_nonconformity
    >>>
    >>> cvp = CVPlusClassifier(
    ...     base_estimator=RandomForestClassifier(n_estimators=100),
    ...     alpha=0.1,
    ...     n_splits=5,
    ...     nonconformity_function=lac_nonconformity,
    ... )
    >>> cvp.fit(X_train, y_train)
    >>> pred_sets = cvp.predict(X_test)

    Notes
    -----
    CV+ provides finite-sample coverage guarantees when the data
    are exchangeable. The coverage guarantee is:

    .. math::

        P(Y_{n+1} \\in C(X_{n+1})) \\geq 1 - \\alpha

    The key advantage over split conformal is that all training data
    is used for both training and calibration, typically resulting in:
    - Better model (trained on more data)
    - Tighter prediction sets (more calibration samples)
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
        """
        Initialize the CV+ classifier.

        Parameters
        ----------
        base_estimator : estimator
            Base classifier that implements fit() and predict_proba().
            Will be cloned for each CV fold.
        alpha : float, default=0.1
            Significance level. Target coverage is 1 - alpha.
        n_splits : int, default=5
            Number of cross-validation folds.
        nonconformity_function : callable, optional
            Function to compute nonconformity scores.
            Signature: func(y_true, y_prob) -> scores
        random_state : int, optional
            Random seed for cross-validation splits.
        verbose : int, default=0
            Verbosity level:
            - 0: Silent (default)
            - 1: Key events (fit start/end, fold progress)
            - 2: Statistics (qhat, score distributions)
            - 3+: Debug (per-fold details)
        """
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.n_splits = n_splits
        self.nonconformity_function = nonconformity_function
        self.random_state = random_state
        self.verbose = verbose
        self._logger = None

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger("conformalpy.CVPlusClassifier", self.verbose)
        return self._logger

    def _log(self, level: int, message: str) -> None:
        """Log a message if verbose level is sufficient."""
        if self.verbose >= level:
            logger = self._get_logger()
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def fit(self, X, y):
        """
        Fit the CV+ classifier using cross-validation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        self : CVPlusClassifier
            Returns self for method chaining.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        # Validate inputs
        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")

        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2.")

        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided.")

        # Store class information
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        # Log fit start
        self._log(1, f"Fitting CV+ with {self.n_splits} folds on {len(y)} samples, alpha={self.alpha}")

        # Cross-validation to compute calibration scores
        kfold = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        calibration_scores = np.zeros(len(y))

        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]

            self._log(3, f"Fold {fold_idx + 1}/{self.n_splits}: "
                     f"train={len(train_idx)}, val={len(val_idx)}")

            # Clone and fit estimator on this fold
            estimator = clone(self.base_estimator)
            estimator.fit(X_train_fold, y_train_fold)

            # Get predictions on validation fold
            probs = estimator.predict_proba(X_val_fold)

            # Compute nonconformity scores for validation samples
            scores = self.nonconformity_function(y_val_fold, probs)
            calibration_scores[val_idx] = scores

        self.calibration_scores_ = calibration_scores

        # Compute quantile threshold (CV+ adjustment)
        # For CV+, we use the (1-alpha)(1 + 1/n) quantile
        n = len(y)
        quantile_level = min(1.0, (1 - self.alpha) * (1 + 1 / n))
        self.qhat_ = float(np.quantile(calibration_scores, quantile_level))

        # Log calibration statistics
        if self.verbose >= 2:
            self._log(2, f"qhat={self.qhat_:.4f}, "
                     f"score_mean={np.mean(calibration_scores):.4f}, "
                     f"score_std={np.std(calibration_scores):.4f}")

        # Refit model on full training data
        self._log(1, "Refitting model on full training data")
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X, y)

        self._log(1, "CV+ fitting complete")

        return self

    def predict(self, X) -> list[list[int]]:
        """
        Predict conformal prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        list of list of int
            Prediction sets for each sample.
        """
        if not hasattr(self, "model_"):
            raise ValueError("Model must be fit before calling predict().")

        X = np.asarray(X)

        # Get predicted probabilities
        probas = self.model_.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all classes
        # For LAC: score = 1 - probability
        nonconformity_scores = 1.0 - probas

        # Determine which classes are in each prediction set
        in_set = nonconformity_scores <= self.qhat_

        # Convert boolean matrix to list of lists
        prediction_sets = [
            np.where(in_set[i])[0].tolist() for i in range(n_samples)
        ]

        return prediction_sets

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
        for each sample (the K classes with highest probability / lowest nonconformity
        score). This is useful when you need fixed-size prediction sets.

        Note: Top-K sets do not provide the same coverage guarantees as standard
        conformal prediction. Use this when fixed set size is more important than
        coverage guarantees.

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
            sorted by decreasing probability (increasing nonconformity).

        Examples
        --------
        >>> # Get top-3 classes for each sample
        >>> top3_sets = cvp.predict_top_k(X_test, k=3)
        >>> print(top3_sets[0])  # e.g., [2, 1, 0] - class 2 most likely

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
            raise ValueError(
                f"k={k} exceeds number of classes ({n_classes}). "
                f"k must be between 1 and {n_classes}."
            )

        # Compute nonconformity scores (lower = more conforming = higher probability)
        nonconformity_scores = 1.0 - probas  # Shape: (n_samples, n_classes)

        # For each sample, get indices of k smallest nonconformity scores
        if k == n_classes:
            # Special case: return all classes sorted by probability
            top_k_indices = np.argsort(nonconformity_scores, axis=1)
        else:
            # Get the k smallest indices (not sorted)
            partitioned_indices = np.argpartition(nonconformity_scores, k, axis=1)[:, :k]
            # Sort these k indices by their nonconformity scores
            top_k_indices = np.zeros_like(partitioned_indices)
            for i in range(n_samples):
                idx = partitioned_indices[i]
                scores = nonconformity_scores[i, idx]
                sorted_order = np.argsort(scores)
                top_k_indices[i] = idx[sorted_order]

        return [top_k_indices[i].tolist() for i in range(n_samples)]
