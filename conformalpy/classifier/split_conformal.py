# File: conformalpy/classifier/split_conformal.py
"""
Split Conformal Classifier with automatic data splitting.

SplitConformalClassifier is a meta-estimator that handles the complete
split conformal workflow: splitting data, fitting the base estimator,
and calibrating the conformal predictor.
"""
from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split

from conformalpy.classifier.conformal_classifier import ConformalClassifier
from conformalpy.logging import get_logger


class SplitConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Split conformal classifier with automatic data splitting.

    A meta-estimator that accepts an unfitted base estimator, automatically
    splits the data into training and calibration sets, fits the base
    estimator on the training set, and calibrates using split conformal
    prediction on the calibration set.

    This is a convenience wrapper around ``ConformalClassifier`` that handles
    the complete workflow when you have a single dataset and want to perform
    split conformal prediction.

    Parameters
    ----------
    base_estimator : estimator
        Base classifier that implements ``fit()`` and ``predict_proba()``.
        Can be a simple estimator or a sklearn Pipeline.
        Will be cloned before fitting.
    alpha : float, default=0.1
        Significance level. Target coverage is 1 - alpha.
    calibration_size : float, default=0.2
        Proportion of data to use for calibration. Must be in (0, 1).
    nonconformity_function : callable, optional
        Function to compute nonconformity scores.
        Signature: ``func(y_true, y_prob) -> scores``.
        If None, defaults to LAC (Least Ambiguous Classifier).
    mondrian : bool, default=False
        Whether to use Mondrian (class-conditional) conformal prediction.
        If True, separate quantiles are computed for each class.
    random_state : int, optional
        Random seed for data splitting.
    verbose : int, default=0
        Verbosity level:
        - 0: Silent (default)
        - 1: Key events (fit start/end, split sizes)
        - 2: Statistics (qhat, score distributions)
        - 3+: Debug (detailed information)

    Attributes
    ----------
    model_ : estimator
        The fitted base estimator.
    conformal_ : ConformalClassifier
        The calibrated conformal classifier wrapper.
    qhat_ : float or dict
        Calibrated quantile threshold(s).
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.
    n_train_ : int
        Number of training samples used.
    n_calib_ : int
        Number of calibration samples used.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import SplitConformalClassifier
    >>>
    >>> # Basic usage with simple estimator
    >>> scc = SplitConformalClassifier(
    ...     base_estimator=RandomForestClassifier(n_estimators=100),
    ...     alpha=0.1,
    ...     calibration_size=0.2,
    ... )
    >>> scc.fit(X, y)
    >>> pred_sets = scc.predict(X_test)
    >>>
    >>> # Works with sklearn Pipeline
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> pipe = Pipeline([
    ...     ('scaler', StandardScaler()),
    ...     ('clf', RandomForestClassifier()),
    ... ])
    >>> scc = SplitConformalClassifier(base_estimator=pipe, alpha=0.1)
    >>> scc.fit(X, y)

    See Also
    --------
    ConformalClassifier : Conformal classifier for pre-fitted models.
    CVPlusClassifier : Cross-validation based conformal classifier.

    Notes
    -----
    Use ``SplitConformalClassifier`` when:

    - You have a single dataset and want end-to-end conformal prediction
    - You want automatic train/calibration splitting
    - You're building a sklearn Pipeline

    Use ``ConformalClassifier`` when:

    - You have already fitted your model
    - You want explicit control over train/calibration splits
    - You're integrating with an existing training workflow
    """

    def __init__(
        self,
        base_estimator: Any = None,
        alpha: float = 0.1,
        calibration_size: float = 0.2,
        nonconformity_function: Optional[Callable] = None,
        mondrian: bool = False,
        random_state: Optional[int] = None,
        verbose: int = 0,
    ):
        """
        Initialize the split conformal classifier.

        Parameters
        ----------
        base_estimator : estimator
            Base classifier that implements ``fit()`` and ``predict_proba()``.
            Can be a simple estimator or a sklearn Pipeline.
        alpha : float, default=0.1
            Significance level. Target coverage is 1 - alpha.
        calibration_size : float, default=0.2
            Proportion of data to use for calibration. Must be in (0, 1).
        nonconformity_function : callable, optional
            Function to compute nonconformity scores.
            Signature: ``func(y_true, y_prob) -> scores``.
        mondrian : bool, default=False
            Whether to use Mondrian (class-conditional) conformal prediction.
        random_state : int, optional
            Random seed for data splitting.
        verbose : int, default=0
            Verbosity level.
        """
        self.base_estimator = base_estimator
        self.alpha = alpha
        self.calibration_size = calibration_size
        self.nonconformity_function = nonconformity_function
        self.mondrian = mondrian
        self.random_state = random_state
        self.verbose = verbose
        self._logger = None

    def _get_logger(self):
        """Get or create the logger for this estimator."""
        if self._logger is None:
            self._logger = get_logger(
                "conformalpy.SplitConformalClassifier", self.verbose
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

        if not hasattr(self.base_estimator, "predict_proba"):
            raise ValueError("base_estimator must have a predict_proba() method.")

        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        if not (0 < self.calibration_size < 1):
            raise ValueError(
                f"calibration_size must be in (0, 1), got {self.calibration_size}"
            )

    def _get_nonconformity_function(self) -> Callable:
        """Get the nonconformity function, defaulting to LAC if not provided."""
        if self.nonconformity_function is not None:
            return self.nonconformity_function

        # Default to LAC (Least Ambiguous Classifier)
        from conformalpy.nonconformity.classification import lac_nonconformity

        return lac_nonconformity

    def fit(self, X, y) -> "SplitConformalClassifier":
        """
        Fit the split conformal classifier.

        Splits the data, fits the base estimator on the training set,
        and calibrates on the calibration set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        self : SplitConformalClassifier
            Returns self for method chaining.
        """
        self._validate_params()

        X = np.asarray(X)
        y = np.asarray(y)

        # Store class information
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        # Split data into training and calibration sets
        X_train, X_calib, y_train, y_calib = train_test_split(
            X,
            y,
            test_size=self.calibration_size,
            random_state=self.random_state,
            stratify=y,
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

        # Create and calibrate conformal classifier
        self._log(1, "Calibrating conformal predictor")
        nc_func = self._get_nonconformity_function()

        self.conformal_ = ConformalClassifier(
            model=self.model_,
            alpha=self.alpha,
            nonconformity_function=nc_func,
            mondrian=self.mondrian,
            verbose=self.verbose,
        )
        self.conformal_.calibrate(X_calib, y_calib)

        # Copy attributes for convenience
        self.qhat_ = self.conformal_.qhat_

        self._log(1, "Fit complete")

        return self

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
            Test features.
        alpha : float, list of float, or None, default=None
            Significance level(s) for prediction. If None, uses self.alpha.
            If scalar, returns ``list[list[int]]``.
            If array-like, returns ``(n_samples, n_classes, n_alphas)`` bool array.

        Returns
        -------
        list of list of int or np.ndarray
            If alpha is None or scalar: list of prediction sets per sample.
            If alpha is array: boolean array of shape (n_samples, n_classes, n_alphas).
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling predict().")

        return self.conformal_.predict(X, alpha=alpha)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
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

    def predict_p_values(self, X: np.ndarray) -> np.ndarray:
        """
        Compute conformal p-values for each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            P-values for each class.
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling predict_p_values().")

        return self.conformal_.predict_p_values(X)

    def predict_top_k(self, X: np.ndarray, k: int) -> list[list[int]]:
        """
        Predict top-K prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        k : int
            Number of classes to include in each prediction set.

        Returns
        -------
        list of list of int
            Prediction sets with exactly k classes each.
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling predict_top_k().")

        return self.conformal_.predict_top_k(X, k)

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
            Empirical coverage (proportion of true labels in prediction sets).
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit before calling score().")

        return self.conformal_.score(X, y)

    def get_qhat(self) -> Union[float, dict]:
        """
        Get the calibrated quantile threshold.

        Returns
        -------
        float or dict
            Quantile threshold. Dict if Mondrian mode.
        """
        if not hasattr(self, "conformal_"):
            raise ValueError("Model must be fit first.")

        return self.conformal_.get_qhat()
