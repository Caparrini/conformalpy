from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


class ConformalClassifier(BaseEstimator):
    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
        mondrian: bool = False,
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
        """
        self.model = model
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function
        self.mondrian = mondrian

        # Internal state (set during calibration)
        self._calibration_scores = None
        self._qhat = None
        self._y_calib = None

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
            raise NotFittedError(
                "The model must be fitted before using ConformalClassifier."
            ) from None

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

        # Store calibration labels for p-value computation (needed for Mondrian)
        self._y_calib = np.asarray(y_calib)

        # Store class information (sklearn convention: trailing underscore for fitted attributes)
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Get predictions and compute nonconformity scores
        probs = self.model.predict_proba(X_calib)
        self._calibration_scores = self.nonconformity_function(y_calib, probs)

        if self._calibration_scores is None:
            raise ValueError("Nonconformity function must return nonconformity scores.")
        if len(y_calib) != len(self._calibration_scores):
            raise ValueError("Calibration scores must match the number of calibration labels.")

        # Compute the quantile for the significance level
        if groups is not None:
            # Flexible Mondrian: calibrate per group
            groups = np.asarray(groups)
            self.groups_ = np.unique(groups)
            self.qhat_per_group_ = {}
            for g in self.groups_:
                mask = groups == g
                scores_g = self._calibration_scores[mask]
                self.qhat_per_group_[g] = float(np.quantile(scores_g, 1 - self.alpha))
            # Also compute global qhat as fallback for unseen groups
            self._qhat = float(np.quantile(self._calibration_scores, 1 - self.alpha))
        elif self.mondrian:
            # Class-conditional Mondrian: compute quantile per class
            classes = np.unique(y_calib)
            self._qhat = {
                y: np.quantile(self._calibration_scores[self._y_calib == y], 1 - self.alpha)
                for y in classes
            }
            # For backward compatibility, also set qhat_per_group_ pointing to classes
            self.qhat_per_group_ = self._qhat
            self.qhat_per_class_ = self._qhat
        else:
            self._qhat = np.quantile(self._calibration_scores, 1 - self.alpha)

        # Store qhat_ as public attribute (sklearn convention)
        self.qhat_ = self._qhat

        return self._calibration_scores

    def get_qhat(self):
        """
        Get the quantile threshold for the nonconformity scores.

        Returns
        -------
        float
            The quantile threshold.
        """
        if self._qhat is None:
            raise ValueError("Calibration must be performed before getting qhat.")
        return self._qhat

    def predict(
        self,
        X: np.ndarray,
        *,
        groups: Optional[np.ndarray] = None,
    ) -> list[list[int]]:
        """
        Predict conformal prediction sets for the given input data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        groups : array-like of shape (n_samples,), optional
            Group labels for Flexible Mondrian prediction.
            If provided, uses group-specific qhat values.
            For unseen groups, falls back to global qhat.

        Returns
        -------
        list of list of int
            List of prediction sets, one per input instance.
            Each prediction set contains class labels that conform to the threshold.
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict().")

        # Get predicted probabilities (shape: [n_samples, n_classes])
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        # Compute nonconformity scores for all samples and classes at once
        # For LAC/hinge: nonconformity = 1 - probability
        nonconformity_scores = 1.0 - probas  # Shape: (n_samples, n_classes)

        # Determine which classes are in each prediction set
        if groups is not None:
            # Flexible Mondrian: use group-specific qhat
            groups = np.asarray(groups)
            if not hasattr(self, "qhat_per_group_"):
                raise ValueError(
                    "Groups provided at prediction but calibration was done without groups."
                )
            # Build per-sample qhat array based on group membership
            qhat_per_sample = np.array([
                self.qhat_per_group_.get(g, self._qhat) for g in groups
            ])
            # Compare: in_set[i, y] = True if nonconformity[i, y] <= qhat[i]
            in_set = nonconformity_scores <= qhat_per_sample[:, np.newaxis]
        elif self.mondrian:
            # Class-conditional Mondrian: use class-specific qhat
            qhat_array = np.array([
                self._qhat.get(y, 1.0) for y in range(n_classes)
            ])
            # Compare: in_set[i, y] = True if nonconformity[i, y] <= qhat[y]
            in_set = nonconformity_scores <= qhat_array[np.newaxis, :]
        else:
            # Standard ICP: same threshold for all classes
            in_set = nonconformity_scores <= self._qhat

        # Convert boolean matrix to list of lists
        prediction_sets = [
            np.where(in_set[i])[0].tolist() for i in range(n_samples)
        ]

        return prediction_sets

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
        # For hinge score: s(x, y) = 1 - P(y | x)
        # We compute this for all classes at once
        test_scores = 1.0 - probas  # shape: (n_samples, n_classes)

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
