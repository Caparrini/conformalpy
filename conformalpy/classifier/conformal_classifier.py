import functools
import logging
import warnings
from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from conformalpy.logging import get_logger
from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    hinge_nonconformity,
    inverse_probability_nonconformity,
    lac_nonconformity,
    prob_complement_nonconformity,
    raps_nonconformity,
    saps_nonconformity,
)

_logger = logging.getLogger(__name__)

# Set of LAC-equivalent functions (simple 1 - prob formula)
_LAC_FUNCTIONS = {
    lac_nonconformity,
    inverse_probability_nonconformity,
    prob_complement_nonconformity,
}


class ConformalClassifier(BaseEstimator):
    """
    Split (Inductive) Conformal Classifier.

    Wraps a fitted classifier and uses a held-out calibration set to compute
    nonconformity score thresholds that guarantee finite-sample coverage.

    Parameters
    ----------
    model : Any
        The classification model to use for predictions. Must implement
        `predict_proba()` and be already fitted.
    alpha : float, default=0.1
        Significance level for the conformal prediction. Must be in (0, 1).
        The target coverage is 1 - alpha.
    nonconformity_function : Callable, optional
        Function to compute nonconformity scores. Should have signature
        `func(y_true, y_prob) -> scores`. If None, must be set before
        calling `calibrate()` or `fit()`.
    mondrian : bool, default=False
        Whether to use Mondrian (class-conditional) conformal prediction.
        If True, separate quantiles are computed for each class, providing
        class-conditional coverage guarantees as introduced by
        Vovk et al. [@vovk2005algorithmic] (Section 4.1).
    verbose : int, default=0
        Verbosity level:
        - 0: Silent (default)
        - 1: Key events (calibration start/end, prediction start/end)
        - 2: Statistics (qhat, score distributions, set sizes)
        - 3+: Debug (per-class breakdowns, timing)
    callbacks : list, optional
        List of callback objects for experiment tracking integration.
        Callbacks can implement `on_calibrate_end(estimator, scores)` and
        `on_predict_end(prediction_sets, y_true)` methods.
        See `conformalpy.integrations.mlflow.ConformalMLflowCallback`.

    Notes
    -----
    The calibration step computes a quantile threshold with finite-sample
    correction:

    $$
    \\hat{q} = \\text{Quantile}\\left(s_1, \\dots, s_n;
    \\frac{\\lceil (n+1)(1-\\alpha) \\rceil}{n}\\right)
    $$

    This ensures coverage $P(Y_{n+1} \\in C(X_{n+1})) \\geq 1-\\alpha$
    for exchangeable data (Proposition 2.2 in
    [@vovk2005algorithmic]).

    References
    ----------
    1. Vovk, V., Gammerman, A., & Shafer, G. (2005).
       *Algorithmic Learning in a Random World.* Springer.
    2. Papadopoulos, H., Proedrou, K., Vovk, V., & Gammerman, A. (2002).
       Inductive Confidence Machines for Regression.
       *Machine Learning and Applications*, 345--356.
    """

    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
        mondrian: bool = False,
        verbose: int = 0,
        callbacks: Optional[list] = None,
    ):
        """
        Initialize the conformal classifier.

        Parameters
        ----------
        model : Any
            The classification model to use for predictions. Must implement
            `predict_proba()` and be already fitted.
        alpha : float, default=0.1
            Significance level for the conformal prediction. Must be in (0, 1).
            The target coverage is 1 - alpha.
        nonconformity_function : Callable, optional
            Function to compute nonconformity scores. Should have signature
            `func(y_true, y_prob) -> scores`. If None, must be set before
            calling `calibrate()` or `fit()`.
        mondrian : bool, default=False
            Whether to use Mondrian (class-conditional) conformal prediction.
            If True, separate quantiles are computed for each class.
        verbose : int, default=0
            Verbosity level:
            - 0: Silent (default)
            - 1: Key events (calibration start/end, prediction start/end)
            - 2: Statistics (qhat, score distributions, set sizes)
            - 3+: Debug (per-class breakdowns, timing)
        callbacks : list, optional
            List of callback objects for experiment tracking integration.
            Callbacks can implement `on_calibrate_end(estimator, scores)` and
            `on_predict_end(prediction_sets, y_true)` methods.
            See `conformalpy.integrations.mlflow.ConformalMLflowCallback`.
        """
        self.model = model
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function
        self.mondrian = mondrian
        self.verbose = verbose
        self.callbacks = callbacks if callbacks is not None else []

        # Validate alpha
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        # Internal state (set during calibration)
        self._calibration_scores = None
        self._qhat = None
        self._y_calib = None
        self._logger = None

        # Validate model if provided
        if model is not None:
            self._validate_model()

    def _validate_model(self):
        """Validate that the model has required methods and is fitted."""
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The model must implement a 'predict_proba' method.")

        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise NotFittedError("The model must be fitted before using ConformalClassifier.") from None

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger("conformalpy.ConformalClassifier", self.verbose)
        return self._logger

    def _detect_score_type(self) -> str:
        """
        Detect the type of the nonconformity function for dispatch.

        Handles direct references, functools.partial, and wrapped functions.

        Returns
        -------
        str
            One of "lac", "hinge", "aps", "raps", "saps", or "generic".
        """
        func = self.nonconformity_function

        # Direct identity check (covers the common case)
        if func in _LAC_FUNCTIONS:
            return "lac"

        _KNOWN_FUNCTIONS = {
            hinge_nonconformity: "hinge",
            aps_nonconformity: "aps",
            raps_nonconformity: "raps",
            saps_nonconformity: "saps",
        }
        if func in _KNOWN_FUNCTIONS:
            return _KNOWN_FUNCTIONS[func]

        # Check functools.partial wrapper
        if isinstance(func, functools.partial):
            inner = func.func
            if inner in _LAC_FUNCTIONS:
                return "lac"
            if inner in _KNOWN_FUNCTIONS:
                return _KNOWN_FUNCTIONS[inner]

        # Check __wrapped__ attribute (functools.wraps)
        wrapped = getattr(func, "__wrapped__", None)
        if wrapped is not None:
            if wrapped in _LAC_FUNCTIONS:
                return "lac"
            if wrapped in _KNOWN_FUNCTIONS:
                return _KNOWN_FUNCTIONS[wrapped]

        # Check __name__ attribute (works for def-wrapped functions, not lambdas)
        func_name = getattr(func, "__name__", "")
        _NAME_MAP = {
            "lac_nonconformity": "lac",
            "hinge_nonconformity": "hinge",
            "inverse_probability_nonconformity": "lac",
            "prob_complement_nonconformity": "lac",
            "aps_nonconformity": "aps",
            "raps_nonconformity": "raps",
            "saps_nonconformity": "saps",
        }
        if func_name in _NAME_MAP:
            return _NAME_MAP[func_name]

        return "generic"

    def _log(self, level: int, message: str) -> None:
        """
        Log a message if verbose level is sufficient.

        Parameters
        ----------
        level : int
            Minimum verbose level required to emit this message.
        message : str
            Message to log.
        """
        if self.verbose >= level:
            logger = self._get_logger()
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def _notify_callbacks(self, event: str, **kwargs) -> None:
        """
        Notify all callbacks of an event.

        Parameters
        ----------
        event : str
            Event name (e.g., "calibrate_end", "predict_end").
        **kwargs : dict
            Event-specific arguments to pass to callbacks.
        """
        method_name = f"on_{event}"
        for callback in self.callbacks:
            if hasattr(callback, method_name):
                getattr(callback, method_name)(**kwargs)

    def fit(self, X_calib: np.ndarray, y_calib: np.ndarray):
        """
        Fit (calibrate) the conformal classifier using a calibration set.

        This is an alias for `calibrate()` to follow scikit-learn conventions.
        Enables use with sklearn pipelines, cross-validation, and grid search.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.

        Returns
        -------
        self : ConformalClassifier
            Returns self for method chaining.
        """
        self.calibrate(X_calib, y_calib)
        return self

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
            Empirical coverage (proportion of prediction sets containing true label).
        """
        prediction_sets = self.predict(X)
        y = np.asarray(y)

        # Notify callbacks with y_true for evaluation logging
        self._notify_callbacks("score_end", prediction_sets=prediction_sets, y_true=y)

        covered = np.array([y[i] in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        *,
        groups: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Calibrate the conformal classifier using a calibration set.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.
        groups : array-like of shape (n_samples,), optional
            Group labels for Flexible Mondrian calibration.
            If provided, separate quantiles are computed for each group.
            This enables per-group coverage guarantees.

        Returns
        -------
        np.ndarray
            Nonconformity scores for the calibration set.

        Notes
        -----
        After calibration, the following attributes are set:

        - ``classes_`` : ndarray of unique class labels
        - ``n_classes_`` : int, number of classes
        - ``qhat_`` : float or dict, calibrated quantile threshold(s)
        - ``qhat_per_group_`` : dict (if groups provided), quantile per group
        - ``groups_`` : ndarray (if groups provided), unique group labels
        """
        if self.nonconformity_function is None:
            raise ValueError("Nonconformity function must be set before calibration.")

        if self.model is None:
            raise ValueError("Model must be set before calibration.")

        self._validate_model()

        y_calib = np.asarray(y_calib)
        if len(y_calib) == 0:
            raise ValueError("Calibration set is empty. At least one sample is required.")

        if len(y_calib) < 10:
            warnings.warn(
                f"Calibration set has only {len(y_calib)} samples. Coverage guarantee may be very conservative.",
                stacklevel=2,
            )

        # Log calibration start
        mode = "Mondrian" if self.mondrian else "standard"
        if groups is not None:
            mode = "Flexible Mondrian"
        self._log(1, f"Calibrating on {len(y_calib)} samples, alpha={self.alpha}, mode={mode}")

        # Store calibration labels for p-value computation (needed for Mondrian)
        self._y_calib = np.asarray(y_calib)

        # Store class information (sklearn convention: trailing underscore for fitted attributes)
        if hasattr(self.model, "classes_"):
            self.classes_ = self.model.classes_
        else:
            self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Detect and store the score type for dispatch at prediction time
        self._score_type = self._detect_score_type()

        # Get predictions and compute nonconformity scores
        probs = self.model.predict_proba(X_calib)
        self._calibration_scores = self.nonconformity_function(y_calib, probs)

        if self._calibration_scores is None:
            raise ValueError("Nonconformity function must return nonconformity scores.")
        if len(y_calib) != len(self._calibration_scores):
            raise ValueError("Calibration scores must match the number of calibration labels.")

        # Validate calibration scores for numerical issues
        if np.any(np.isnan(self._calibration_scores)):
            raise ValueError("Calibration scores contain NaN values. Check your model predictions for numerical issues.")
        if np.any(np.isinf(self._calibration_scores)):
            raise ValueError("Calibration scores contain infinite values. Check your model predictions for numerical issues.")
        if np.any(self._calibration_scores < 0):
            raise ValueError("Calibration scores contain negative values. Nonconformity scores must be non-negative.")

        # Check for numerical stability issues
        score_range = np.ptp(self._calibration_scores)  # peak-to-peak (max - min)
        if score_range > 1e6:
            warnings.warn(
                f"Calibration scores have a very large range ({score_range:.2e}). "
                "This may indicate numerical instability in your nonconformity function.",
                stacklevel=2,
            )

        # Check for potential quantile computation issues
        n_scores = len(self._calibration_scores)
        if n_scores < 5:
            warnings.warn(
                f"Very small calibration set (n={n_scores}). Quantile estimates may be unreliable.",
                stacklevel=2,
            )

        # Compute the quantile for the significance level
        # Use finite-sample correction: ceil((n+1)(1-α))/n for coverage guarantee
        if groups is not None:
            # Flexible Mondrian: calibrate per group
            groups = np.asarray(groups)
            self.groups_ = np.unique(groups)
            # Store scores per group for runtime alpha computation
            self._scores_per_group_ = {}
            self.qhat_per_group_ = {}
            for g in self.groups_:
                mask = groups == g
                scores_g = self._calibration_scores[mask]
                self._scores_per_group_[g] = scores_g
                # Finite-sample correction per group
                n_g = len(scores_g)
                quantile_level_g = np.ceil((n_g + 1) * (1 - self.alpha)) / n_g
                quantile_level_g = min(quantile_level_g, 1.0)

                # Validate quantile level
                if not (0 <= quantile_level_g <= 1):
                    raise ValueError(f"Computed quantile level {quantile_level_g} for group {g} is invalid.")

                self.qhat_per_group_[g] = float(np.quantile(scores_g, quantile_level_g))
            # Also compute global qhat as fallback for unseen groups
            n_cal = len(self._calibration_scores)
            quantile_level = np.ceil((n_cal + 1) * (1 - self.alpha)) / n_cal
            quantile_level = min(quantile_level, 1.0)
            self._qhat = float(np.quantile(self._calibration_scores, quantile_level))
        elif self.mondrian:
            # Class-conditional Mondrian: compute quantile per class
            classes = np.unique(y_calib)
            if len(classes) < 2:
                raise ValueError("Mondrian conformal prediction requires at least one sample per class in calibration data. "
                               f"Found classes: {classes}")

            # Check that all classes seen during training are present in calibration
            if hasattr(self.model, 'classes_'):
                model_classes = set(self.model.classes_)
                calib_classes = set(classes)
                missing_classes = model_classes - calib_classes
                if missing_classes:
                    raise ValueError(f"Mondrian conformal prediction requires all classes to be present in calibration data. "
                                   f"Missing classes: {sorted(missing_classes)}")

            # Store scores per class for runtime alpha computation
            self._scores_per_group_ = {y: self._calibration_scores[self._y_calib == y] for y in classes}
            self._qhat = {}
            for y in classes:
                scores_y = self._scores_per_group_[y]
                n_y = len(scores_y)
                if n_y == 0:
                    raise ValueError(
                        f"Class {y} has zero calibration samples. "
                        "Mondrian conformal prediction requires at least one sample per class."
                    )
                if n_y < 10:
                    warnings.warn(
                        f"Class {y} has only {n_y} calibration samples. "
                        "Per-class coverage guarantee may be very conservative.",
                        stacklevel=2,
                    )
                # Finite-sample correction per class
                quantile_level_y = np.ceil((n_y + 1) * (1 - self.alpha)) / n_y
                quantile_level_y = min(quantile_level_y, 1.0)

                # Validate quantile level
                if not (0 <= quantile_level_y <= 1):
                    raise ValueError(f"Computed quantile level {quantile_level_y} for class {y} is invalid.")

                self._qhat[y] = float(np.quantile(scores_y, quantile_level_y))
            # For backward compatibility, also set qhat_per_group_ pointing to classes
            self.qhat_per_group_ = self._qhat
            self.qhat_per_class_ = self._qhat
        else:
            # Standard ICP: finite-sample correction
            n_cal = len(self._calibration_scores)
            quantile_level = np.ceil((n_cal + 1) * (1 - self.alpha)) / n_cal
            quantile_level = min(quantile_level, 1.0)

            # Validate quantile level
            if not (0 <= quantile_level <= 1):
                raise ValueError(f"Computed quantile level {quantile_level} is invalid.")

            self._qhat = float(np.quantile(self._calibration_scores, quantile_level))

        # Store qhat_ as public attribute (sklearn convention)
        self.qhat_ = self._qhat

        # Log calibration statistics
        if self.verbose >= 2:
            score_mean = float(np.mean(self._calibration_scores))
            score_std = float(np.std(self._calibration_scores))
            if isinstance(self._qhat, dict):
                qhat_values = list(self._qhat.values())
                self._log(
                    2, f"qhat_mean={np.mean(qhat_values):.4f}, score_mean={score_mean:.4f}, score_std={score_std:.4f}"
                )
                if self.verbose >= 3:
                    for cls, q in self._qhat.items():
                        n_cls = np.sum(self._y_calib == cls)
                        self._log(3, f"  class {cls}: qhat={q:.4f}, n={n_cls}")
            else:
                self._log(2, f"qhat={self._qhat:.4f}, score_mean={score_mean:.4f}, score_std={score_std:.4f}")

        # Notify callbacks
        self._notify_callbacks("calibrate_end", estimator=self, scores=self._calibration_scores)

        return self._calibration_scores

    def get_qhat(self):
        """
        Get the quantile threshold for the nonconformity scores.

        Returns
        -------
        float or dict
            The quantile threshold. In Mondrian mode, returns a dict
            mapping class labels to per-class thresholds.
        """
        if self._qhat is None:
            raise ValueError("Calibration must be performed before getting qhat.")
        return self._qhat

    def _compute_qhat_for_alpha(
        self,
        alpha: float,
        groups: Optional[np.ndarray] = None,
    ) -> Union[float, dict]:
        """
        Compute or recompute qhat for a given alpha value.

        Parameters
        ----------
        alpha : float
            Significance level for the quantile computation.
        groups : array-like of shape (n_samples,), optional
            Group labels for Flexible Mondrian prediction.

        Returns
        -------
        float or dict
            The quantile threshold. Returns a dict for Mondrian/group-based CP.
        """
        if self._calibration_scores is None:
            raise RuntimeError("Must call calibrate() before computing qhat.")

        n_cal = len(self._calibration_scores)
        # Use the finite-sample correction: ceil((n+1)(1-alpha))/n
        quantile_level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
        quantile_level = min(quantile_level, 1.0)

        # Validate quantile level
        if not (0 <= quantile_level <= 1):
            raise ValueError(f"Computed quantile level {quantile_level} is outside valid range [0, 1]. "
                           f"This may indicate numerical issues with alpha={alpha} and n_cal={n_cal}.")

        if groups is not None and hasattr(self, "_scores_per_group_"):
            # Flexible Mondrian: recompute per-group qhats
            qhat_dict = {}
            for group, scores in self._scores_per_group_.items():
                n_g = len(scores)
                level = np.ceil((n_g + 1) * (1 - alpha)) / n_g
                level = min(level, 1.0)

                # Validate per-group quantile level
                if not (0 <= level <= 1):
                    raise ValueError(f"Computed quantile level {level} for group {group} is outside valid range [0, 1].")

                qhat_dict[group] = float(np.quantile(scores, level))
            return qhat_dict
        elif self.mondrian and hasattr(self, "_scores_per_group_"):
            # Class-conditional Mondrian: recompute per-class qhats
            qhat_dict = {}
            for cls, scores in self._scores_per_group_.items():
                n_c = len(scores)
                level = np.ceil((n_c + 1) * (1 - alpha)) / n_c
                level = min(level, 1.0)

                # Validate per-class quantile level
                if not (0 <= level <= 1):
                    raise ValueError(f"Computed quantile level {level} for class {cls} is outside valid range [0, 1].")

                qhat_dict[cls] = float(np.quantile(scores, level))
            return qhat_dict
        else:
            # Standard ICP: single global qhat
            return float(np.quantile(self._calibration_scores, quantile_level))

    def _compute_test_nonconformity_scores(
        self,
        probas: np.ndarray,
        random_state: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute nonconformity scores for all (sample, class) pairs at test time.

        For LAC-type scores, this is simply 1 - probas.
        For Hinge, uses max_{j!=y} P(j|x) - P(y|x) for each hypothetical y.
        For APS/RAPS/SAPS, we need to compute the score assuming each class
        is the true label, which requires iterating over classes.
        For generic (unknown) functions, calls the function directly per class.

        Parameters
        ----------
        probas : np.ndarray of shape (n_samples, n_classes)
            Predicted class probabilities.
        random_state : int, optional
            Random state for APS/RAPS/SAPS (for reproducibility).

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Nonconformity scores for each (sample, class) pair.
        """
        n_samples, n_classes = probas.shape
        score_type = getattr(self, "_score_type", None)

        # Fallback for objects calibrated before _score_type was added
        if score_type is None:
            score_type = self._detect_score_type()

        # --- LAC fast path ---
        if score_type == "lac":
            return 1.0 - probas

        # --- Hinge fast path ---
        if score_type == "hinge":
            scores = np.zeros((n_samples, n_classes))
            for y in range(n_classes):
                # For each hypothetical true class y:
                # score = max_{j!=y} P(j|x) - P(y|x)
                prob_y = probas[:, y]
                probas_masked = probas.copy()
                probas_masked[:, y] = -np.inf
                max_other = np.max(probas_masked, axis=1)
                scores[:, y] = max_other - prob_y
            return scores

        # For APS/RAPS/SAPS, we need to compute scores for each class
        # This is more expensive but necessary for correct coverage
        scores = np.zeros((n_samples, n_classes))

        if score_type == "aps":
            # APS: cumulative sum of sorted probs up to the assumed class
            rng = np.random.default_rng(random_state)
            u = rng.uniform(size=(n_samples, n_classes))
            for i in range(n_samples):
                sorted_idx = np.argsort(probas[i])[::-1]
                sorted_probs = probas[i, sorted_idx]
                cumsum = np.cumsum(sorted_probs)
                for y in range(n_classes):
                    rank_0idx = np.where(sorted_idx == y)[0][0]
                    cumsum_before = cumsum[rank_0idx - 1] if rank_0idx > 0 else 0.0
                    scores[i, y] = cumsum_before + u[i, y] * sorted_probs[rank_0idx]

        elif score_type == "raps":
            # RAPS: APS + regularization penalty
            k_reg = getattr(self.nonconformity_function, "keywords", {}).get("k_reg", 1)
            lambda_reg = getattr(self.nonconformity_function, "keywords", {}).get("lambda_reg", 0.1)
            rng = np.random.default_rng(random_state)
            u = rng.uniform(size=(n_samples, n_classes))
            for i in range(n_samples):
                sorted_idx = np.argsort(probas[i])[::-1]
                sorted_probs = probas[i, sorted_idx]
                cumsum = np.cumsum(sorted_probs)
                for y in range(n_classes):
                    rank_0idx = np.where(sorted_idx == y)[0][0]
                    rank = rank_0idx + 1  # 1-indexed
                    cumsum_before = cumsum[rank_0idx - 1] if rank_0idx > 0 else 0.0
                    aps_score = cumsum_before + u[i, y] * sorted_probs[rank_0idx]
                    penalty = lambda_reg * max(0, rank - k_reg)
                    scores[i, y] = aps_score + penalty

        elif score_type == "saps":
            # SAPS: uses max probability and rank
            lambda_reg = getattr(self.nonconformity_function, "keywords", {}).get("lambda_reg", 0.01)
            rng = np.random.default_rng(random_state)
            u = rng.uniform(size=(n_samples, n_classes))
            for i in range(n_samples):
                max_prob = np.max(probas[i])
                sorted_idx = np.argsort(probas[i])[::-1]
                for y in range(n_classes):
                    rank = np.where(sorted_idx == y)[0][0] + 1  # 1-indexed
                    if rank == 1:
                        scores[i, y] = u[i, y] * max_prob
                    else:
                        scores[i, y] = max_prob + (rank - 2 + u[i, y]) * lambda_reg

        else:
            # Generic fallback: call the actual nonconformity function per class
            _logger.debug(
                "Using generic per-class computation for nonconformity function %r",
                getattr(self.nonconformity_function, "__name__", repr(self.nonconformity_function)),
            )
            for y in range(n_classes):
                y_labels = np.full(n_samples, y)
                scores[:, y] = self.nonconformity_function(y_labels, probas)

        return scores

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Predict conformal prediction sets for the given input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, list of float, or None, default=None
            Significance level(s) for prediction. If None, uses self.alpha from init.
            If scalar, returns list[list[int]] as before.
            If array-like, returns (n_samples, n_classes, n_alphas) bool array
            where result[i, k, a] = True means class k is in the prediction set
            for sample i at alpha level a.
        groups : array-like of shape (n_samples,), optional
            Group labels for Flexible Mondrian prediction.
            If provided, uses group-specific qhat values.
            For unseen groups, falls back to global qhat.

        Returns
        -------
        list of list of int or np.ndarray
            If alpha is None or scalar: list of prediction sets per sample.
            If alpha is array: boolean array of shape (n_samples, n_classes, n_alphas).
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict().")

        # Get predicted probabilities (shape: [n_samples, n_classes])
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all samples and classes
        # Uses the same nonconformity function as calibration
        nonconformity_scores = self._compute_test_nonconformity_scores(probas)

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

        # Process groups if provided
        if groups is not None:
            groups = np.asarray(groups)
            if not hasattr(self, "_scores_per_group_"):
                raise ValueError("Groups provided at prediction but calibration was done without groups.")

        # Build result array for all alphas
        result = np.zeros((n_samples, n_classes, n_alphas), dtype=bool)

        for a_idx, a in enumerate(alpha_values):
            # Compute qhat for this alpha
            qhat = self._compute_qhat_for_alpha(a, groups if groups is not None else None)

            if groups is not None:
                # Flexible Mondrian: use group-specific qhat
                # Get the global fallback for unseen groups
                global_qhat = self._compute_qhat_for_alpha(a, None)
                for i in range(n_samples):
                    g = groups[i]
                    q = qhat.get(g, global_qhat)
                    result[i, :, a_idx] = nonconformity_scores[i] <= q
            elif self.mondrian:
                # Class-conditional Mondrian: use class-specific qhat
                qhat_array = np.array([qhat.get(y, 1.0) for y in range(n_classes)])
                result[:, :, a_idx] = nonconformity_scores <= qhat_array[np.newaxis, :]
            else:
                # Standard ICP: same threshold for all classes
                result[:, :, a_idx] = nonconformity_scores <= qhat

        if is_scalar_alpha:
            # Return list[list[int]] format for backward compatibility
            in_set = result[:, :, 0]
            prediction_sets = [np.where(in_set[i])[0].tolist() for i in range(n_samples)]

            # Log prediction statistics
            if self.verbose >= 1:
                self._log(1, f"Predicted {n_samples} samples")
            if self.verbose >= 2:
                set_sizes = [len(s) for s in prediction_sets]
                avg_size = float(np.mean(set_sizes))
                singleton_rate = float(np.mean([s == 1 for s in set_sizes]))
                empty_rate = float(np.mean([s == 0 for s in set_sizes]))
                self._log(
                    2, f"avg_set_size={avg_size:.2f}, singleton_rate={singleton_rate:.2%}, empty_rate={empty_rate:.2%}"
                )

            # Notify callbacks (only for scalar alpha)
            self._notify_callbacks("predict_end", prediction_sets=prediction_sets, y_true=None)

            return prediction_sets
        else:
            # Return (n_samples, n_classes, n_alphas) bool array
            # Log for multi-alpha case
            if self.verbose >= 1:
                self._log(1, f"Predicted {n_samples} samples at {n_alphas} alpha levels")

            return result

    def predict_top_k(
        self,
        X: np.ndarray,
        k: int,
    ) -> list[list[int]]:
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
        >>> top3_sets = conf_clf.predict_top_k(X_test, k=3)
        >>> print(top3_sets[0])  # e.g., [2, 1, 0] - class 2 most likely

        See Also
        --------
        predict : Threshold-based prediction sets with coverage guarantees.
        predict_p_values : Get p-values for all classes.
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict_top_k().")

        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")

        # Get predicted probabilities
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        if k > n_classes:
            raise ValueError(f"k={k} exceeds number of classes ({n_classes}). k must be between 1 and {n_classes}.")

        # Compute nonconformity scores (lower = more conforming = higher probability)
        nonconformity_scores = self._compute_test_nonconformity_scores(probas)

        # For each sample, get indices of k smallest nonconformity scores
        # np.argpartition is O(n) vs O(n log n) for full sort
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

    def predict_p_values(self, X: np.ndarray) -> np.ndarray:
        """
        Compute conformal p-values for each class for the given input data.

        P-values indicate how conforming each class label is for each sample.
        Higher p-values mean the class is more plausible given the calibration data.

        The p-value for class y is computed as:
            p_y(x) = (#{i : s_i >= s(x,y)} + 1) / (n_cal + 1)

        where s_i are the calibration nonconformity scores and s(x,y) is the
        nonconformity score for the test point assuming class y.

        Parameters
        ----------
        X : np.ndarray
            Input features of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray
            P-values of shape (n_samples, n_classes).
            Each row contains the p-value for each possible class label.
        """
        if self._calibration_scores is None:
            raise ValueError("Model must be calibrated before calling predict_p_values().")

        # Get predicted probabilities (shape: [n_samples, n_classes])
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for each sample assuming each class
        # Uses the same nonconformity function as calibration
        test_scores = self._compute_test_nonconformity_scores(probas)

        p_values = np.zeros((n_samples, n_classes))

        if self.mondrian:
            # For Mondrian: compare against calibration scores from the same class
            for y in range(n_classes):
                # Get calibration scores for class y
                mask = self._y_calib == y
                cal_scores_y = self._calibration_scores[mask]
                n_cal_y = len(cal_scores_y)

                if n_cal_y == 0:
                    # If no calibration samples for this class, assign p-value of 1
                    p_values[:, y] = 1.0
                else:
                    # For each test sample, count how many calibration scores are >= test score
                    # p_y(x) = (#{s_i >= s(x,y)} + 1) / (n_cal_y + 1)
                    test_scores_y = test_scores[:, y]  # (n_samples,)
                    # Use searchsorted for memory-efficient counting
                    # Sort calibration scores and find insertion points
                    cal_sorted = np.sort(cal_scores_y)
                    # searchsorted with side='left' gives index where test_score would be inserted
                    # count of scores >= test_score = n_cal_y - insertion_index
                    insertion_idx = np.searchsorted(cal_sorted, test_scores_y, side="left")
                    counts = n_cal_y - insertion_idx
                    p_values[:, y] = (counts + 1) / (n_cal_y + 1)
        else:
            # For standard ICP: compare against all calibration scores
            n_cal = len(self._calibration_scores)
            # Sort calibration scores once for efficiency
            cal_sorted = np.sort(self._calibration_scores)
            for y in range(n_classes):
                test_scores_y = test_scores[:, y]  # (n_samples,)
                # Use searchsorted for memory-efficient counting
                insertion_idx = np.searchsorted(cal_sorted, test_scores_y, side="left")
                counts = n_cal - insertion_idx
                p_values[:, y] = (counts + 1) / (n_cal + 1)

        return p_values
