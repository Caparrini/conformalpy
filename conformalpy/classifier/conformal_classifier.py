from collections.abc import Callable

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


class ConformalClassifier:
    def __init__(self, model, alpha: float = 0.1, nonconformity_function: Callable = None, mondrian: bool = False):
        """
        Initialize the conformal classifier.

        Parameters
        ----------
        model : Any
            The classification model to use for predictions.
        alpha : float, optional
            Significance level for the conformal prediction, by default 0.1.
        nonconformity_function : Callable, optional
            Function to compute nonconformity scores, by default None.
        mondrian : bool, optional
            Whether to use Mondrian conformal prediction, by default False (use ICP).
        """
        self.model = model
        self._alpha = alpha
        self._nonconformity_function = nonconformity_function
        self._calibration_scores = None
        self._qhat = None
        self.mondrian = mondrian

        # Verify that the model has predict_proba method
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The model must implement a 'predict_proba' method.")

        # Check if the model is fitted
        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise NotFittedError("The model must be fitted before using ConformalClassifier.") from None

    @property
    def alpha(self):
        """
        Get the significance level for the conformal prediction.

        Returns
        -------
        float
            The significance level.
        """
        return self._alpha

    @alpha.setter
    def alpha(self, value: float):
        """
        Set the significance level for the conformal prediction.

        Parameters
        ----------
        value : float
            The new significance level.
        """
        if not (0 < value < 1):
            raise ValueError("Alpha must be in the range (0, 1).")
        self._alpha = value

    @property
    def nonconformity_function(self):
        """
        Get the nonconformity function used for scoring.

        Returns
        -------
        Callable
            The nonconformity function.
        """
        return self._nonconformity_function

    @nonconformity_function.setter
    def nonconformity_function(self, func: Callable):
        """
        Set the nonconformity function used for scoring.

        Parameters
        ----------
        func : Callable
            The new nonconformity function.
        """
        if not callable(func):
            raise ValueError("Nonconformity function must be callable.")
        self._nonconformity_function = func

    def calibrate(self, X_calib: np.ndarray, y_calib: np.array) -> np.ndarray:
        """
        Calibrate the conformal classifier using a calibration set.

        Parameters
        ----------
        X_calib : np.ndarray
            Calibration features.
        y_calib : np.ndarray
            Calibration labels.

        Returns
        -------
        np.ndarray
            Nonconformity scores for the calibration set.
        """
        if self._nonconformity_function is None:
            raise ValueError("Nonconformity function must be set before calibration.")

        # Store calibration labels for p-value computation (needed for Mondrian)
        self._y_calib = np.asarray(y_calib)

        # Get predictions and compute nonconformity scores
        probs = self.model.predict_proba(X_calib)
        self._calibration_scores = self._nonconformity_function(y_calib, probs)
        if self._calibration_scores is None:
            raise ValueError("Nonconformity function must return nonconformity scores.")
        if len(y_calib) != len(self._calibration_scores):
            raise ValueError("Calibration scores must match the number of calibration labels.")
        # Compute the quantile for the significance level
        if self.mondrian:
            # For Mondrian conformal prediction, we need to compute the quantile
            # for each class separately
            classes = np.unique(y_calib)
            self._qhat = {y: np.quantile(self._calibration_scores[y_calib == y], 1 - self.alpha) for y in classes}

        else:
            self._qhat = np.quantile(self._calibration_scores, 1 - self._alpha)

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

    def predict(self, X: np.ndarray) -> list[list[int]]:
        """
        Predict conformal prediction sets for the given input data.

        Parameters
        ----------
        X : np.ndarray
            Input features of shape (n_samples, n_features)

        Returns
        -------
        List[List[int]]
            List of prediction sets, one per input instance.
            Each prediction set contains class labels that conform to the threshold.
        """
        if self._qhat is None:
            raise ValueError("Model must be calibrated before calling predict().")

        # Get predicted probabilities (shape: [n_samples, n_classes])
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape

        prediction_sets = []

        for i in range(n_samples):
            current_set = []
            for y in range(n_classes):
                nonconformity = 1.0 - probas[i, y]  # Nonconformity score for label y

                if self.mondrian:
                    qhat_y = self._qhat.get(y, 1.0)  # fallback if class was not seen in calibration
                else:
                    qhat_y = self._qhat

                if nonconformity <= qhat_y:
                    current_set.append(y)

            prediction_sets.append(current_set)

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
