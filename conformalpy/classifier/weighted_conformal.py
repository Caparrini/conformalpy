"""
Weighted Conformal Prediction for handling covariate shift.

This module implements Weighted Conformal Prediction, which provides valid
coverage guarantees when the test distribution differs from the calibration
distribution.

Reference:
    Tibshirani et al. (2019). "Conformal Prediction Under Covariate Shift."
    NeurIPS.
"""
from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


def weighted_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    quantile: float,
) -> float:
    """
    Compute weighted quantile of scores.

    The weighted quantile q_tau is defined as:
        q_tau = inf{t : sum_{i: s_i <= t} w_i >= tau * sum_i w_i}

    Parameters
    ----------
    scores : ndarray of shape (n_samples,)
        Nonconformity scores.
    weights : ndarray of shape (n_samples,)
        Sample weights. Must be non-negative.
    quantile : float
        Quantile level, between 0 and 1.

    Returns
    -------
    float
        The weighted quantile value.
    """
    if len(scores) == 0:
        return np.inf

    # Normalize weights to sum to 1
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)

    # Sort scores and weights together
    sorted_indices = np.argsort(scores)
    sorted_scores = scores[sorted_indices]
    sorted_weights = weights[sorted_indices]

    # Compute cumulative weights
    cumsum_weights = np.cumsum(sorted_weights)

    # Find smallest score where cumulative weight >= quantile
    idx = np.searchsorted(cumsum_weights, quantile, side="left")

    if idx >= len(sorted_scores):
        return sorted_scores[-1]

    return float(sorted_scores[idx])


class WeightedConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Weighted Conformal Classifier for handling covariate shift.

    This classifier provides valid coverage guarantees when the test
    distribution P_test differs from the calibration distribution P_cal.
    It uses importance weights w_i = P_test(x_i) / P_cal(x_i) to reweight
    the calibration scores.

    This is particularly useful when:
    - Deploying to a different population than the training data
    - Adapting to temporal distribution shifts
    - Handling domain adaptation scenarios

    Parameters
    ----------
    model : Any
        A fitted classification model with a `predict_proba` method.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    nonconformity_function : Callable, optional
        Function to compute nonconformity scores.
        Signature: func(y_true, y_prob) -> scores.
        If None, uses LAC (1 - P(y_true)).
    random_state : int, optional
        Random state for reproducibility.

    Attributes
    ----------
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.
    qhat_ : float
        The weighted calibration quantile threshold.
    calibration_scores_ : ndarray
        Nonconformity scores from calibration.
    calibration_weights_ : ndarray
        Normalized weights used during calibration.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import WeightedConformalClassifier
    >>> from conformalpy.nonconformity import lac_nonconformity
    >>>
    >>> # Train a classifier
    >>> rf = RandomForestClassifier(n_estimators=100, random_state=42)
    >>> rf.fit(X_train, y_train)
    >>>
    >>> # Create weighted conformal classifier
    >>> wcc = WeightedConformalClassifier(
    ...     model=rf,
    ...     alpha=0.1,
    ...     nonconformity_function=lac_nonconformity,
    ... )
    >>>
    >>> # Estimate importance weights (e.g., using density ratio estimation)
    >>> # weights[i] = P_test(x_i) / P_cal(x_i)
    >>> weights = estimate_importance_weights(X_calib, X_test)
    >>>
    >>> # Calibrate with weights
    >>> wcc.calibrate(X_calib, y_calib, weights=weights)
    >>>
    >>> # Predict
    >>> pred_sets = wcc.predict(X_test)

    References
    ----------
    Tibshirani et al. (2019). "Conformal Prediction Under Covariate Shift."
    NeurIPS.

    See Also
    --------
    ConformalClassifier : Standard conformal classifier without weighting.
    """

    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
        random_state: Optional[int] = None,
    ):
        self.model = model
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function
        self.random_state = random_state

        # Internal state (set during calibration)
        self._calibration_scores = None
        self._calibration_weights = None
        self._qhat = None
        self._y_calib = None

    def _validate_model(self):
        """Validate that the model has required methods and is fitted."""
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The model must implement a 'predict_proba' method.")

        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise NotFittedError(
                "The model must be fitted before using WeightedConformalClassifier."
            ) from None

    def fit(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        *,
        weights: Optional[np.ndarray] = None,
    ):
        """
        Fit (calibrate) the weighted conformal classifier.

        This is an alias for `calibrate()` to follow scikit-learn conventions.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.
        weights : array-like of shape (n_samples,), optional
            Importance weights for each calibration sample.
            If None, uniform weights are used (standard CP).

        Returns
        -------
        self
        """
        self.calibrate(X_calib, y_calib, weights=weights)
        return self

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        *,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Calibrate the weighted conformal classifier.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.
        weights : array-like of shape (n_samples,), optional
            Importance weights w_i = P_test(x_i) / P_cal(x_i).
            Should estimate the density ratio between test and calibration
            distributions. If None, uses uniform weights (standard CP).

        Returns
        -------
        ndarray
            Nonconformity scores for calibration set.

        Notes
        -----
        The weights should satisfy:
        - Non-negative: w_i >= 0
        - Ideally sum close to n (but will be normalized)
        - Represent P_test(x) / P_cal(x) for covariate shift handling

        Methods for estimating weights include:
        - Kernel density estimation
        - Logistic regression (classify cal vs test)
        - Domain adaptation techniques
        """
        if self.model is None:
            raise ValueError("Model must be set before calibration.")

        self._validate_model()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)
        n_samples = len(y_calib)

        # Handle weights
        if weights is None:
            weights = np.ones(n_samples)
        else:
            weights = np.asarray(weights, dtype=np.float64)
            if len(weights) != n_samples:
                raise ValueError(
                    f"Length of weights ({len(weights)}) must match "
                    f"number of calibration samples ({n_samples})."
                )
            if np.any(weights < 0):
                raise ValueError("Weights must be non-negative.")

        # Store calibration labels
        self._y_calib = y_calib.copy()

        # Store class information
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Compute nonconformity scores
        probs = self.model.predict_proba(X_calib)

        if self.nonconformity_function is not None:
            self._calibration_scores = self.nonconformity_function(y_calib, probs)
        else:
            # Default: LAC score (1 - probability of true class)
            self._calibration_scores = 1.0 - probs[
                np.arange(n_samples), y_calib
            ]

        # Normalize and store weights
        self._calibration_weights = weights / np.sum(weights)
        self.calibration_weights_ = self._calibration_weights.copy()
        self.calibration_scores_ = self._calibration_scores.copy()

        # Compute weighted quantile with finite-sample correction
        # Reference: Tibshirani et al. (2019), Theorem 1
        # The key insight: include the test point with weight 1 in the computation
        # q_hat is the smallest t such that:
        # sum_{i: s_i <= t} w_i / (sum_i w_i + 1) >= 1 - alpha

        # Normalize weights to sum to 1, then scale by n/(n+1) to reserve
        # weight 1/(n+1) for the (hypothetical) test point at infinity
        sum_weights = np.sum(weights)
        effective_level = (1 - self.alpha) * (sum_weights + 1) / sum_weights

        # Clip to valid quantile range
        effective_level = min(effective_level, 1.0)

        self._qhat = weighted_quantile(
            self._calibration_scores,
            weights,  # Use unnormalized weights
            effective_level,
        )

        self.qhat_ = self._qhat

        return self._calibration_scores

    def _compute_qhat_for_alpha(self, alpha: float) -> float:
        """
        Compute weighted qhat for a given alpha value.

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        float
            Weighted quantile threshold.
        """
        if self._calibration_scores is None:
            raise RuntimeError("Must call calibrate() before computing qhat.")

        n = len(self._calibration_scores)
        weights = self._calibration_weights * n  # Unnormalize for computation
        sum_weights = np.sum(weights)

        # Same formula as in calibrate
        effective_level = (1 - alpha) * (sum_weights + 1) / sum_weights
        effective_level = min(effective_level, 1.0)

        return weighted_quantile(
            self._calibration_scores,
            weights,
            effective_level,
        )

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Predict conformal prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, list of float, or None, default=None
            Significance level(s). If None, uses self.alpha.
            If scalar, returns list[list[int]].
            If array-like, returns (n_samples, n_classes, n_alphas) bool array.

        Returns
        -------
        list of list of int or ndarray
            Prediction sets for each sample.
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict().")

        X = np.asarray(X)
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all classes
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
        result = np.zeros((n_samples, n_classes, n_alphas), dtype=bool)

        for a_idx, a in enumerate(alpha_values):
            qhat = self._compute_qhat_for_alpha(a)
            result[:, :, a_idx] = nonconformity_scores <= qhat

        if is_scalar_alpha:
            in_set = result[:, :, 0]
            return [np.where(in_set[i])[0].tolist() for i in range(n_samples)]
        else:
            return result

    def predict_top_k(
        self,
        X: np.ndarray,
        k: int,
    ) -> list[list[int]]:
        """
        Predict top-K prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        k : int
            Number of classes to include.

        Returns
        -------
        list of list of int
            Prediction sets with exactly k classes each.
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict_top_k().")

        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")

        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        if k > n_classes:
            raise ValueError(
                f"k={k} exceeds number of classes ({n_classes})."
            )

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

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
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
            Empirical coverage.
        """
        prediction_sets = self.predict(X)
        y = np.asarray(y)
        covered = np.array([y[i] in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def get_params(self, deep: bool = True) -> dict:
        """Get parameters for this estimator."""
        return {
            "model": self.model,
            "alpha": self.alpha,
            "nonconformity_function": self.nonconformity_function,
            "random_state": self.random_state,
        }

    def set_params(self, **params):
        """Set parameters for this estimator."""
        for key, value in params.items():
            setattr(self, key, value)
        return self
