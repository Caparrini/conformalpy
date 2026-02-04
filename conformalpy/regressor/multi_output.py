# File: conformalpy/regressor/multi_output.py
"""
Multi-output Conformal Regressor for joint prediction regions.

This module provides conformal prediction intervals for multi-output
regression problems (predicting multiple targets simultaneously). It
supports three coverage strategies:

- **marginal**: Independent intervals per target (no joint guarantee)
- **bonferroni**: Bonferroni-corrected intervals for conservative joint coverage
- **max_residual**: Joint rectangular regions using the max residual score
"""

from typing import Literal, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class MultiOutputConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Conformal regressor for multi-output (multi-target) regression.

    Produces prediction intervals for multiple targets simultaneously,
    with either marginal (per-target) or joint coverage guarantees.

    Parameters
    ----------
    model : object
        A fitted multi-output regression model with a `predict` method
        that returns shape ``(n_samples, n_targets)``.

    alpha : float, default=0.1
        Miscoverage level. The prediction intervals will contain the true
        values with probability at least ``1 - alpha``. Must be in ``(0, 1)``.

    strategy : {'marginal', 'bonferroni', 'max_residual'}, default='bonferroni'
        Coverage strategy:

        - ``'marginal'``: Each target gets its own interval at level
          ``1 - alpha``. No joint coverage guarantee.
        - ``'bonferroni'``: Each target uses ``alpha / n_targets``,
          giving joint coverage at least ``1 - alpha`` via Bonferroni
          correction. Conservative but simple.
        - ``'max_residual'``: Uses ``max_j |y_j - hat{y}_j| / sigma_j``
          as a single joint nonconformity score. Provides exact joint
          coverage for rectangular prediction regions.

    Attributes
    ----------
    qhat_ : np.ndarray or float
        Calibrated quantile threshold(s). For ``'marginal'`` and
        ``'bonferroni'``, shape ``(n_targets,)``. For ``'max_residual'``,
        a scalar.

    calibration_scores_ : np.ndarray
        Nonconformity scores from calibration data.
        For ``'marginal'``/``'bonferroni'``: shape ``(n_calib, n_targets)``.
        For ``'max_residual'``: shape ``(n_calib,)``.

    n_calib_ : int
        Number of calibration samples used.

    n_targets_ : int
        Number of output targets.

    target_scales_ : np.ndarray of shape (n_targets,)
        Per-target MAD (Median Absolute Deviation) used for normalization
        in the ``'max_residual'`` strategy. For ``'marginal'`` and
        ``'bonferroni'``, all ones (no normalization).

    Examples
    --------
    >>> from sklearn.multioutput import MultiOutputRegressor
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import MultiOutputConformalRegressor
    >>>
    >>> # Train a multi-output model
    >>> model = MultiOutputRegressor(RandomForestRegressor())
    >>> model.fit(X_train, y_train)  # y_train shape: (n_samples, n_targets)
    >>>
    >>> # Create conformal regressor
    >>> cr = MultiOutputConformalRegressor(model=model, alpha=0.1)
    >>> cr.calibrate(X_calib, y_calib)
    >>>
    >>> # Get prediction intervals for all targets
    >>> intervals = cr.predict_interval(X_test)
    >>> # intervals shape: (n_samples, 2, n_targets)
    >>> # intervals[:, 0, :] = lower bounds
    >>> # intervals[:, 1, :] = upper bounds

    Notes
    -----
    **Coverage Guarantees:**

    - **Marginal**: Each target individually satisfies
      ``P(Y_j in C_j(X)) >= 1 - alpha`` but the joint probability
      may be lower.
    - **Bonferroni**: Joint coverage ``P(Y in C(X)) >= 1 - alpha``
      via the union bound. Conservative: the actual joint coverage
      is typically higher than ``1 - alpha``.
    - **Max residual**: Exact joint coverage for rectangular prediction
      regions using ``max_j |r_j| / sigma_j`` as the nonconformity score.

    **When to use which strategy:**

    - ``'marginal'``: When per-target coverage is sufficient, or targets
      are nearly independent.
    - ``'bonferroni'``: When joint coverage is needed and you want a
      simple, guaranteed approach. Best for small ``n_targets``.
    - ``'max_residual'``: When you want tight joint rectangular regions.
      Best when targets have similar scales or are correlated.

    References
    ----------
    .. [1] Lei, J. & Wasserman, L. (2014).
           "Distribution-free prediction bands for non-parametric regression."
           Journal of the Royal Statistical Society: Series B, 76(1), 71-96.
    .. [2] Messoudi, S., Destercke, S., & Rousseau, S. (2021).
           "Copula-based conformal prediction for multi-target regression."
           Pattern Recognition, 120, 108101.

    See Also
    --------
    ConformalRegressor : Single-output conformal regressor.
    CQR : Conformalized Quantile Regression (single-output).
    """

    def __init__(
        self,
        model,
        alpha: float = 0.1,
        strategy: Literal["marginal", "bonferroni", "max_residual"] = "bonferroni",
    ):
        self.model = model
        self.alpha = alpha
        self.strategy = strategy
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        if not (0 < self.alpha < 1):
            raise ValueError(
                f"alpha must be in (0, 1), got {self.alpha}"
            )

        if not hasattr(self.model, "predict"):
            raise ValueError(
                "model must have a predict method for regression"
            )

        valid_strategies = ("marginal", "bonferroni", "max_residual")
        if self.strategy not in valid_strategies:
            raise ValueError(
                f"strategy must be one of {valid_strategies}, got '{self.strategy}'"
            )

    def _compute_quantile(
        self, scores: np.ndarray, alpha: float
    ) -> float:
        """
        Compute conformal quantile with finite-sample correction.

        Parameters
        ----------
        scores : np.ndarray of shape (n_samples,)
            Nonconformity scores.
        alpha : float
            Significance level.

        Returns
        -------
        float
            Calibrated quantile threshold.
        """
        n = len(scores)
        quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
        quantile_level = min(quantile_level, 1.0)
        return float(np.quantile(scores, quantile_level))

    def calibrate(self, X, y) -> np.ndarray:
        """
        Calibrate the conformal regressor on held-out data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.

        y : array-like of shape (n_samples, n_targets)
            True target values for calibration. Must be 2D.

        Returns
        -------
        scores : np.ndarray
            Nonconformity scores for each calibration sample.
            Shape depends on strategy.

        Raises
        ------
        ValueError
            If ``y`` is not 2D or has fewer than 2 targets.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if y.ndim != 2:
            raise ValueError(
                f"y must be 2D with shape (n_samples, n_targets), "
                f"got shape {y.shape}. For single-target regression, "
                f"use ConformalRegressor instead."
            )

        n_samples, n_targets = y.shape
        self.n_targets_ = n_targets
        self.n_calib_ = n_samples

        # Compute predictions
        predictions = self.model.predict(X)
        predictions = np.asarray(predictions)

        if predictions.shape != y.shape:
            raise ValueError(
                f"Model predictions shape {predictions.shape} does not match "
                f"y shape {y.shape}."
            )

        # Compute absolute residuals per target
        residuals = np.abs(y - predictions)  # (n_samples, n_targets)

        if self.strategy == "marginal":
            # Independent per-target calibration
            self.target_scales_ = np.ones(n_targets)
            self.calibration_scores_ = residuals
            self.qhat_ = np.array([
                self._compute_quantile(residuals[:, j], self.alpha)
                for j in range(n_targets)
            ])
            return residuals

        elif self.strategy == "bonferroni":
            # Per-target calibration with Bonferroni-corrected alpha
            alpha_corrected = self.alpha / n_targets
            self.target_scales_ = np.ones(n_targets)
            self.calibration_scores_ = residuals
            self.qhat_ = np.array([
                self._compute_quantile(residuals[:, j], alpha_corrected)
                for j in range(n_targets)
            ])
            return residuals

        else:  # max_residual
            # Normalize residuals by MAD for scale-invariance
            mad = np.median(residuals, axis=0)
            # Prevent division by zero
            mad = np.where(mad < 1e-10, 1.0, mad)
            self.target_scales_ = mad

            normalized_residuals = residuals / mad  # (n_samples, n_targets)
            # Joint score = max over targets
            joint_scores = np.max(normalized_residuals, axis=1)  # (n_samples,)

            self.calibration_scores_ = joint_scores
            self.qhat_ = self._compute_quantile(joint_scores, self.alpha)
            return joint_scores

    def fit(self, X, y) -> "MultiOutputConformalRegressor":
        """
        Alias for calibrate() for sklearn API compatibility.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples, n_targets)
            True target values for calibration.

        Returns
        -------
        self : MultiOutputConformalRegressor
            Returns self for method chaining.
        """
        self.calibrate(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        """
        Return point predictions from the base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples, n_targets)
            Point predictions from the base model.
        """
        X = np.asarray(X)
        return np.asarray(self.model.predict(X))

    def predict_interval(
        self,
        X,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Predict intervals for new multi-output samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples to predict.

        alpha : float, list of float, or None, default=None
            Significance level(s) for prediction. If ``None``, uses
            ``self.alpha`` from init. If scalar, returns
            ``(n_samples, 2, n_targets)``. If array-like, returns
            ``(n_samples, 2, n_targets, n_alphas)``.

        Returns
        -------
        intervals : np.ndarray
            If alpha is None or scalar:
                shape ``(n_samples, 2, n_targets)``
            If alpha is array:
                shape ``(n_samples, 2, n_targets, n_alphas)``

            Dimension 1: ``[lower, upper]`` bounds.

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError(
                "Must call calibrate() or fit() before predict_interval()"
            )

        X = np.asarray(X)
        predictions = np.asarray(self.model.predict(X))  # (n_samples, n_targets)
        n_samples = predictions.shape[0]
        n_targets = self.n_targets_

        # Handle alpha parameter
        if alpha is None:
            alpha_values = [self.alpha]
            is_scalar_alpha = True
        elif np.isscalar(alpha):
            alpha_values = [alpha]
            is_scalar_alpha = True
        else:
            alpha_values = list(np.atleast_1d(alpha))
            is_scalar_alpha = False

        if is_scalar_alpha:
            qhats = self._compute_qhats_for_alpha(alpha_values[0])
            intervals = np.zeros((n_samples, 2, n_targets))
            intervals[:, 0, :] = predictions - qhats  # lower
            intervals[:, 1, :] = predictions + qhats  # upper
            return intervals
        else:
            n_alphas = len(alpha_values)
            intervals = np.zeros((n_samples, 2, n_targets, n_alphas))
            for a_idx, a in enumerate(alpha_values):
                qhats = self._compute_qhats_for_alpha(a)
                intervals[:, 0, :, a_idx] = predictions - qhats
                intervals[:, 1, :, a_idx] = predictions + qhats
            return intervals

    def _compute_qhats_for_alpha(self, alpha: float) -> np.ndarray:
        """
        Compute per-target qhat values for a given alpha.

        Parameters
        ----------
        alpha : float
            Significance level.

        Returns
        -------
        qhats : np.ndarray of shape (n_targets,)
            Quantile thresholds for each target.
        """
        n_targets = self.n_targets_

        if self.strategy == "marginal":
            return np.array([
                self._compute_quantile(
                    self.calibration_scores_[:, j], alpha
                )
                for j in range(n_targets)
            ])

        elif self.strategy == "bonferroni":
            alpha_corrected = alpha / n_targets
            return np.array([
                self._compute_quantile(
                    self.calibration_scores_[:, j], alpha_corrected
                )
                for j in range(n_targets)
            ])

        else:  # max_residual
            q = self._compute_quantile(self.calibration_scores_, alpha)
            # Convert back from normalized to original scale
            return q * self.target_scales_

    def score(self, X, y) -> float:
        """
        Compute joint coverage score on test data.

        For all strategies, this returns the proportion of samples where
        **all** targets fall within their respective intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples, n_targets)
            True target values.

        Returns
        -------
        joint_coverage : float
            Proportion of samples where all targets are covered.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)

        # Check if all targets are covered for each sample
        lower = intervals[:, 0, :]  # (n_samples, n_targets)
        upper = intervals[:, 1, :]  # (n_samples, n_targets)

        covered_per_target = (y >= lower) & (y <= upper)  # (n_samples, n_targets)
        all_covered = np.all(covered_per_target, axis=1)  # (n_samples,)

        return float(np.mean(all_covered))

    def marginal_coverage(self, X, y) -> np.ndarray:
        """
        Compute per-target marginal coverage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples, n_targets)
            True target values.

        Returns
        -------
        coverages : np.ndarray of shape (n_targets,)
            Coverage for each target individually.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)

        lower = intervals[:, 0, :]
        upper = intervals[:, 1, :]

        covered_per_target = (y >= lower) & (y <= upper)
        return np.mean(covered_per_target, axis=0)

    def average_interval_width(self, X) -> np.ndarray:
        """
        Compute average interval width for each target.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features of samples.

        Returns
        -------
        widths : np.ndarray of shape (n_targets,)
            Average interval width for each target.
        """
        intervals = self.predict_interval(X)
        widths = intervals[:, 1, :] - intervals[:, 0, :]  # (n_samples, n_targets)
        return np.mean(widths, axis=0)

    def get_qhat(self) -> Union[np.ndarray, float]:
        """
        Get the calibrated quantile threshold(s).

        Returns
        -------
        qhat : np.ndarray or float
            For ``'marginal'`` and ``'bonferroni'``: array of shape
            ``(n_targets,)``. For ``'max_residual'``: scalar.

        Raises
        ------
        ValueError
            If called before calibration.
        """
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() first")
        return self.qhat_
