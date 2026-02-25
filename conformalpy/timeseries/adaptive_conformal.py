# File: conformalpy/timeseries/adaptive_conformal.py
"""
Adaptive Conformal Inference (ACI) for classification.

ACI dynamically adjusts the significance level (alpha) based on observed
coverage, allowing conformal prediction to adapt to distribution shift
in non-exchangeable data like time series.

Reference:
    Gibbs, I., & Candès, E. (2021).
    "Adaptive Conformal Inference Under Distribution Shift."
    Advances in Neural Information Processing Systems (NeurIPS).
"""

import functools
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    hinge_nonconformity,
    inverse_probability_nonconformity,
    lac_nonconformity,
    prob_complement_nonconformity,
    raps_nonconformity,
    saps_nonconformity,
)

# Set of LAC-equivalent functions (simple 1 - prob formula)
_LAC_FUNCTIONS = {
    lac_nonconformity,
    inverse_probability_nonconformity,
    prob_complement_nonconformity,
}

_KNOWN_FUNCTIONS = {
    hinge_nonconformity: "hinge",
    aps_nonconformity: "aps",
    raps_nonconformity: "raps",
    saps_nonconformity: "saps",
}


class AdaptiveConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Adaptive Conformal Inference (ACI) for classification.

    Maintains a conformal classifier and dynamically adjusts alpha to track
    a target coverage level. This enables conformal prediction for
    non-exchangeable data like time series or streaming data with
    distribution shift.

    The update rule is:
        alpha_{t+1} = alpha_t + gamma * (error_t - alpha_target)

    where error_t = 1 if true label not in prediction set, 0 otherwise.

    Parameters
    ----------
    model : estimator
        Fitted classifier with predict_proba() method.
    nonconformity_function : callable
        Function to compute nonconformity scores.
        Signature: func(y_true, y_prob) -> scores
    target_coverage : float, default=0.9
        Desired coverage level (1 - alpha_target).
    gamma : float, default=0.01
        Learning rate for alpha adjustment. Larger values adapt faster
        but may oscillate. Typical range: 0.001 to 0.1.
    alpha_min : float, default=0.001
        Minimum alpha (maximum coverage). Prevents alpha from reaching 0.
    alpha_max : float, default=0.5
        Maximum alpha (minimum coverage). Prevents very small sets.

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
        Current calibrated quantile threshold.
    calibration_scores_ : ndarray
        Nonconformity scores from calibration.

    Examples
    --------
    >>> from sklearn.linear_model import LogisticRegression
    >>> from conformalpy.timeseries import AdaptiveConformalClassifier
    >>> from conformalpy.nonconformity.classification import lac_nonconformity
    >>>
    >>> # Train base model
    >>> model = LogisticRegression()
    >>> model.fit(X_train, y_train)
    >>>
    >>> # Create ACI classifier
    >>> aci = AdaptiveConformalClassifier(
    ...     model=model,
    ...     nonconformity_function=lac_nonconformity,
    ...     target_coverage=0.9,
    ...     gamma=0.01,
    ... )
    >>>
    >>> # Calibrate on initial data
    >>> aci.calibrate(X_calib, y_calib)
    >>>
    >>> # Online prediction and update
    >>> for X_new, y_new in streaming_data:
    ...     pred_set = aci.predict(X_new)
    ...     aci.update(X_new, y_new)

    Notes
    -----
    ACI provides asymptotic coverage guarantees even under distribution shift,
    as long as the shift is not too rapid relative to the learning rate gamma.

    The coverage guarantee is:
        lim_{T->inf} (1/T) * sum_{t=1}^{T} 1{Y_t in C_t(X_t)} >= 1 - alpha

    See Also
    --------
    AdaptiveConformalRegressor : ACI for regression tasks.
    ConformalClassifier : Standard split conformal for exchangeable data.
    """

    def __init__(
        self,
        model: Any = None,
        nonconformity_function: Optional[Callable] = None,
        target_coverage: float = 0.9,
        gamma: float = 0.01,
        alpha_min: float = 0.001,
        alpha_max: float = 0.5,
    ):
        self.model = model
        self.nonconformity_function = nonconformity_function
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
        self.calibration_scores_ = None
        self.qhat_ = None

    def _detect_score_type(self) -> str:
        """
        Detect the type of the nonconformity function for dispatch.

        Returns
        -------
        str
            One of "lac", "hinge", "aps", "raps", "saps", or "generic".
        """
        func = self.nonconformity_function

        if func in _LAC_FUNCTIONS:
            return "lac"
        if func in _KNOWN_FUNCTIONS:
            return _KNOWN_FUNCTIONS[func]

        # Check functools.partial wrapper
        if isinstance(func, functools.partial):
            inner = func.func
            if inner in _LAC_FUNCTIONS:
                return "lac"
            if inner in _KNOWN_FUNCTIONS:
                return _KNOWN_FUNCTIONS[inner]

        # Check __wrapped__ attribute
        wrapped = getattr(func, "__wrapped__", None)
        if wrapped is not None:
            if wrapped in _LAC_FUNCTIONS:
                return "lac"
            if wrapped in _KNOWN_FUNCTIONS:
                return _KNOWN_FUNCTIONS[wrapped]

        return "generic"

    def _compute_test_nonconformity_scores(self, probas: np.ndarray) -> np.ndarray:
        """
        Compute nonconformity scores for all (sample, class) pairs at test time.

        Parameters
        ----------
        probas : np.ndarray of shape (n_samples, n_classes)
            Predicted class probabilities.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Nonconformity scores for each (sample, class) pair.
        """
        n_samples, n_classes = probas.shape
        score_type = self._detect_score_type()

        if score_type == "lac":
            return 1.0 - probas

        if score_type == "hinge":
            scores = np.zeros((n_samples, n_classes))
            for y in range(n_classes):
                prob_y = probas[:, y]
                probas_masked = probas.copy()
                probas_masked[:, y] = -np.inf
                max_other = np.max(probas_masked, axis=1)
                scores[:, y] = max_other - prob_y
            return scores

        # For APS/RAPS/SAPS and generic: call the function per class
        scores = np.zeros((n_samples, n_classes))
        for y in range(n_classes):
            y_labels = np.full(n_samples, y)
            scores[:, y] = self.nonconformity_function(y_labels, probas)
        return scores

    def _validate_params(self) -> None:
        """Validate parameters."""
        if self.model is None:
            raise ValueError("model must be provided.")

        if self.nonconformity_function is None:
            raise ValueError("nonconformity_function must be provided.")

        if not hasattr(self.model, "predict_proba"):
            raise ValueError("model must implement predict_proba().")

        if not 0 < self.target_coverage < 1:
            raise ValueError("target_coverage must be in (0, 1).")

        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1).")

        if not 0 < self.alpha_min < self.alpha_max < 1:
            raise ValueError("Must have 0 < alpha_min < alpha_max < 1.")

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "AdaptiveConformalClassifier":
        """
        Calibrate the classifier using initial calibration data.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.

        Returns
        -------
        self : AdaptiveConformalClassifier
            Returns self for method chaining.
        """
        self._validate_params()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)

        # Store class information
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Compute calibration scores
        probs = self.model.predict_proba(X_calib)
        self.calibration_scores_ = self.nonconformity_function(y_calib, probs)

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
        """Update qhat based on current alpha and calibration scores."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Must calibrate before computing qhat.")

        n = len(self.calibration_scores_)
        quantile_level = np.ceil((n + 1) * (1 - self.alpha_)) / n
        quantile_level = min(quantile_level, 1.0)
        self.qhat_ = float(np.quantile(self.calibration_scores_, quantile_level))

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> list[list[int]]:
        """
        Predict conformal prediction sets using current (or specified) alpha.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, optional
            Override current alpha. If None, uses adaptive self.alpha_.

        Returns
        -------
        prediction_sets : list of list of int
            Prediction sets for each sample.
        """
        if self.calibration_scores_ is None:
            raise ValueError("Must calibrate before calling predict().")

        X = np.asarray(X)

        # Use specified alpha or current adaptive alpha
        if alpha is not None:
            # Temporarily compute qhat for this alpha
            n = len(self.calibration_scores_)
            quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
            quantile_level = min(quantile_level, 1.0)
            qhat = float(np.quantile(self.calibration_scores_, quantile_level))
        else:
            qhat = self.qhat_

        # Get predictions
        probas = self.model.predict_proba(X)
        n_samples = probas.shape[0]

        # Compute nonconformity scores for all classes using proper dispatch
        nonconformity_scores = self._compute_test_nonconformity_scores(probas)

        # Build prediction sets
        in_set = nonconformity_scores <= qhat
        prediction_sets = [np.where(in_set[i])[0].tolist() for i in range(n_samples)]

        return prediction_sets

    def update(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
    ) -> "AdaptiveConformalClassifier":
        """
        Update alpha based on new observations.

        This is the core ACI update step. After observing the true labels,
        alpha is adjusted based on whether the prediction sets covered
        the true labels.

        Parameters
        ----------
        X_new : array-like of shape (n_samples, n_features)
            New observation features.
        y_new : array-like of shape (n_samples,)
            True labels for the new observations.

        Returns
        -------
        self : AdaptiveConformalClassifier
            Returns self for method chaining.
        """
        if self.calibration_scores_ is None:
            raise ValueError("Must calibrate before calling update().")

        X_new = np.asarray(X_new)
        y_new = np.asarray(y_new)

        # Ensure 2D input
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
            y_new = np.array([y_new])

        # Get prediction sets using current alpha
        pred_sets = self.predict(X_new)

        # Compute errors (1 if not covered, 0 if covered)
        for i in range(len(y_new)):
            error = 0 if y_new[i] in pred_sets[i] else 1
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

    def update_and_predict(
        self,
        X: np.ndarray,
        y_prev: Optional[np.ndarray] = None,
    ) -> list[list[int]]:
        """
        Convenience method: update with previous label, then predict.

        This is useful for streaming scenarios where you receive the true
        label for the previous prediction before making a new prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Current observation features to predict.
        y_prev : array-like of shape (n_prev,), optional
            True labels for previous predictions (for update).
            If None, no update is performed.

        Returns
        -------
        prediction_sets : list of list of int
            Prediction sets for current observation.
        """
        # Note: We can't update without X_prev, so this is a simplified version
        # that just predicts. For full update_and_predict, user should call
        # update() and predict() separately.
        return self.predict(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute empirical coverage on test data using current alpha.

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
        pred_sets = self.predict(X)
        y = np.asarray(y)
        covered = np.array([y[i] in pred_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def reset(self) -> "AdaptiveConformalClassifier":
        """
        Reset the adaptive state to initial values.

        Keeps the calibration scores but resets alpha to target and
        clears all history.

        Returns
        -------
        self : AdaptiveConformalClassifier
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
