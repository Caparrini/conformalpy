"""
Group-balanced conformal prediction with fairness guarantees.

Provides per-group calibration with a conservative global fallback
for when group labels are unavailable at prediction time.

Reference:
    Romano, Y., Sesia, M., & Candès, E. J. (2020).
    "With Malice Toward None: Assessing Uncertainty via Equalized Coverage."
    Harvard Data Science Review.

    Vovk, V. (2005). "Algorithmic Learning in a Random World." Springer.
    (Mondrian Conformal Prediction)
"""

from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


class GroupBalancedConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Group-balanced conformal prediction with fairness guarantees.

    Calibrates separate quantile thresholds per group. At prediction time:

    - **With group labels**: uses per-group thresholds (exact group-conditional
      coverage).
    - **Without group labels**: uses the most conservative threshold across all
      groups (guarantees coverage for every group simultaneously).

    Parameters
    ----------
    model : estimator
        Fitted classifier with ``predict_proba()`` method.
    alpha : float, default=0.1
        Significance level. Target coverage is ``1 - alpha``.
    nonconformity_function : callable, optional
        Function to compute nonconformity scores with signature
        ``func(y_true, y_prob) -> scores``. If None, uses
        ``1 - P(y_true | x)`` (LAC score).

    Attributes
    ----------
    qhat_per_group_ : dict
        Calibrated quantile threshold per group.
    qhat_global_ : float
        Conservative global threshold (max of per-group thresholds).
    groups_ : ndarray
        Unique group labels from calibration.
    n_groups_ : int
        Number of groups.
    group_sizes_ : dict
        Number of calibration samples per group.
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.

    References
    ----------
    .. [1] Romano, Y., Sesia, M., & Candès, E. J. (2020).
           "With Malice Toward None: Assessing Uncertainty via Equalized Coverage."
    .. [2] Vovk, V. (2005). "Algorithmic Learning in a Random World."

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.classifier import GroupBalancedConformalClassifier
    >>>
    >>> model = RandomForestClassifier().fit(X_train, y_train)
    >>> gbcc = GroupBalancedConformalClassifier(model=model, alpha=0.1)
    >>> gbcc.calibrate(X_calib, y_calib, groups=groups_calib)
    >>>
    >>> # With group labels: per-group coverage
    >>> pred_sets = gbcc.predict(X_test, groups=groups_test)
    >>>
    >>> # Without group labels: conservative (covers all groups)
    >>> pred_sets = gbcc.predict(X_test)

    See Also
    --------
    ConformalClassifier : Standard conformal prediction with optional Mondrian.
    """

    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        nonconformity_function: Optional[Callable] = None,
    ):
        self.model = model
        self.alpha = alpha
        self.nonconformity_function = nonconformity_function

    def fit(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        *,
        groups: np.ndarray,
    ) -> "GroupBalancedConformalClassifier":
        """
        Fit (calibrate) the classifier. Alias for ``calibrate()``.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.
        groups : array-like of shape (n_samples,)
            Group labels.

        Returns
        -------
        self : GroupBalancedConformalClassifier
        """
        return self.calibrate(X_calib, y_calib, groups=groups)

    def _validate_model(self) -> None:
        """Validate that the model has required methods and is fitted."""
        if self.model is None:
            raise ValueError("model must be provided.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("model must implement predict_proba().")
        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise NotFittedError(
                "The model must be fitted before using GroupBalancedConformalClassifier."
            ) from None

    def _default_nonconformity(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
    ) -> np.ndarray:
        """LAC nonconformity score: 1 - P(y_true | x)."""
        y_true = np.asarray(y_true)
        n_samples = len(y_true)
        scores = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            scores[i] = 1.0 - y_prob[i, y_true[i]]
        return scores

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        *,
        groups: np.ndarray,
    ) -> "GroupBalancedConformalClassifier":
        """
        Calibrate per-group quantiles.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.
        groups : array-like of shape (n_samples,)
            Group labels for each calibration sample. Required.

        Returns
        -------
        self : GroupBalancedConformalClassifier
            Returns self for method chaining.

        Raises
        ------
        ValueError
            If any group has fewer than 2 samples.
        """
        self._validate_model()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)
        groups = np.asarray(groups)

        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)
        self.groups_ = np.unique(groups)
        self.n_groups_ = len(self.groups_)

        # Compute nonconformity scores
        probas = self.model.predict_proba(X_calib)
        nc_func = self.nonconformity_function or self._default_nonconformity
        scores = nc_func(y_calib, probas)

        # Validate group sizes and store scores per group
        self.group_sizes_ = {}
        self._calibration_scores_per_group = {}
        self.qhat_per_group_ = {}

        for g in self.groups_:
            mask = groups == g
            n_g = int(mask.sum())
            if n_g < 2:
                raise ValueError(
                    f"Group '{g}' has {n_g} sample(s). At least 2 are required "
                    f"for calibration."
                )
            self.group_sizes_[g] = n_g
            scores_g = scores[mask]
            self._calibration_scores_per_group[g] = scores_g

            # Finite-sample corrected quantile
            level = np.ceil((n_g + 1) * (1 - self.alpha)) / n_g
            level = min(level, 1.0)
            self.qhat_per_group_[g] = float(np.quantile(scores_g, level))

        # Global qhat: max over per-group qhats (most conservative)
        self.qhat_global_ = max(self.qhat_per_group_.values())

        return self

    def _compute_qhat_for_alpha(
        self,
        alpha: float,
    ) -> tuple[dict, float]:
        """
        Recompute per-group and global qhat for a given alpha.

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        qhat_per_group : dict
            Per-group quantile thresholds.
        qhat_global : float
            Conservative global threshold.
        """
        qhat_per_group = {}
        for g, scores_g in self._calibration_scores_per_group.items():
            n_g = len(scores_g)
            level = np.ceil((n_g + 1) * (1 - alpha)) / n_g
            level = min(level, 1.0)
            qhat_per_group[g] = float(np.quantile(scores_g, level))

        qhat_global = max(qhat_per_group.values())
        return qhat_per_group, qhat_global

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[Union[float, list, np.ndarray]] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Union[list[list[int]], np.ndarray]:
        """
        Generate prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, list of float, or None, default=None
            Significance level(s). If None, uses ``self.alpha``.
            If scalar, returns ``list[list[int]]``.
            If array-like, returns ``(n_samples, n_classes, n_alphas)``
            boolean array.
        groups : array-like of shape (n_samples,), optional
            Group labels for each test sample. If None, uses the
            conservative global threshold. If provided, uses per-group
            thresholds.

        Returns
        -------
        list of list of int or ndarray
            Prediction sets.

        Raises
        ------
        ValueError
            If a group in ``groups`` was not seen during calibration.
        """
        check_is_fitted(self, ["qhat_per_group_", "qhat_global_"])

        X = np.asarray(X)
        probas = self.model.predict_proba(X)
        n_samples, n_classes = probas.shape
        nonconformity_scores = 1.0 - probas

        if groups is not None:
            groups = np.asarray(groups)
            unseen = set(np.unique(groups)) - set(self.groups_)
            if unseen:
                raise ValueError(
                    f"Groups {unseen} were not seen during calibration. "
                    f"Known groups: {list(self.groups_)}"
                )

        # Handle alpha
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
            if a != self.alpha:
                qhat_per_group, qhat_global = self._compute_qhat_for_alpha(a)
            else:
                qhat_per_group = self.qhat_per_group_
                qhat_global = self.qhat_global_

            if groups is not None:
                for i in range(n_samples):
                    q = qhat_per_group[groups[i]]
                    result[i, :, a_idx] = nonconformity_scores[i] <= q
            else:
                result[:, :, a_idx] = nonconformity_scores <= qhat_global

        if is_scalar_alpha:
            in_set = result[:, :, 0]
            return [np.where(in_set[i])[0].tolist() for i in range(n_samples)]
        else:
            return result

    def score(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        groups: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute empirical coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.
        groups : array-like of shape (n_samples,), optional
            Group labels for per-group prediction.

        Returns
        -------
        float
            Empirical coverage.
        """
        prediction_sets = self.predict(X, groups=groups)
        y = np.asarray(y)
        covered = np.array([y[i] in prediction_sets[i] for i in range(len(y))])
        return float(np.mean(covered))
