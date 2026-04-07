# File: conformalpy/risk_control/risk_controller.py
"""
Conformal Risk Control for classification.

Extends conformal prediction to control arbitrary monotone loss functions,
not just coverage.

Reference:
    Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L.
    (2022). "Conformal Risk Control." ICLR 2024.
"""

from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .losses import miscoverage_loss


class ConformalRiskController(BaseEstimator, ClassifierMixin):
    """
    Conformal Risk Control for classification.

    Controls the expected value of an arbitrary monotone loss function L,
    providing the guarantee E[L(Y, C(X))] ≤ α for a user-specified risk
    level α.

    The key insight is that for monotone losses (where larger prediction
    sets reduce loss), we can find a threshold λ such that the average
    calibration loss plus a slack term is at most α.

    Parameters
    ----------
    model : estimator
        Fitted classifier with predict_proba() method.
    loss_function : callable, default=miscoverage_loss
        Loss function L(y_true, prediction_sets) -> losses.
        Must be monotone non-increasing in set size.
        Signature: func(y_true, prediction_sets, **loss_kwargs) -> ndarray.
    alpha : float, default=0.1
        Risk level (upper bound on expected loss).
    loss_kwargs : dict, optional
        Additional keyword arguments passed to loss_function.
    n_lambda : int, default=100
        Number of λ values to search over.
    lambda_min : float, default=0.0
        Minimum λ value. With the LAC parameterization used here
        (``score = 1 - prob``, include class iff ``score ≤ λ``),
        ``λ = lambda_min`` produces the *smallest* prediction sets.
    lambda_max : float, default=1.0
        Maximum λ value. ``λ = lambda_max`` produces the *largest*
        prediction sets (lowest miscoverage loss).

    Attributes
    ----------
    lambda_ : float
        Calibrated threshold parameter.
    calibration_losses_ : ndarray
        Loss values at each λ for calibration data.
    lambda_grid_ : ndarray
        Grid of λ values searched.
    risk_curve_ : ndarray
        Average risk at each λ value.
    n_calib_ : int
        Number of calibration samples.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from conformalpy.risk_control import ConformalRiskController, fnr_loss
    >>>
    >>> # Train base model
    >>> model = RandomForestClassifier().fit(X_train, y_train)
    >>>
    >>> # Control False Negative Rate at 5%
    >>> crc = ConformalRiskController(
    ...     model=model,
    ...     loss_function=fnr_loss,
    ...     alpha=0.05,
    ... )
    >>> crc.calibrate(X_calib, y_calib)
    >>>
    >>> # Get prediction sets with controlled FNR
    >>> pred_sets = crc.predict(X_test)
    >>>
    >>> # Verify: FNR should be ≤ 5%
    >>> fnr = fnr_loss(y_test, pred_sets).mean()
    >>> print(f"FNR: {fnr:.1%}")

    Notes
    -----
    Monotonicity convention. ``λ`` is a threshold on the LAC nonconformity
    score ``s = 1 − P(y | x)``. A class is included iff ``s ≤ λ``, so:

    - Smaller ``λ`` → fewer classes included → *smaller* sets → *higher* loss.
    - Larger ``λ`` → more classes included → *larger* sets → *lower* loss.

    The miscoverage loss is therefore non-increasing in ``λ``. Following
    Angelopoulos et al. (CRC, 2024), the calibrated threshold is

    .. math::

        \\hat{\\lambda} = \\inf\\Bigl\\{\\lambda \\in \\Lambda :
        \\tfrac{n}{n+1} \\hat R_n(\\lambda) + \\tfrac{B}{n+1} \\le \\alpha\\Bigr\\},

    i.e., the *smallest* ``λ`` whose finite-sample-corrected empirical
    risk does not exceed ``α``. With monotone non-increasing loss, this
    is the smallest valid threshold (smallest sets that still satisfy
    the constraint).

    The guarantee ``E[L_{n+1}(λ̂)] ≤ α`` holds for any exchangeable data.

    See Also
    --------
    ConformalClassifier : Standard conformal prediction for coverage.
    fnr_loss : False Negative Rate loss function.
    fdr_loss : False Discovery Rate loss function.
    """

    def __init__(
        self,
        model: Any = None,
        loss_function: Optional[Callable] = None,
        alpha: float = 0.1,
        loss_kwargs: Optional[dict] = None,
        n_lambda: int = 100,
        lambda_min: float = 0.0,
        lambda_max: float = 1.0,
    ):
        self.model = model
        self.loss_function = loss_function if loss_function is not None else miscoverage_loss
        self.alpha = alpha
        self.loss_kwargs = loss_kwargs if loss_kwargs is not None else {}
        self.n_lambda = n_lambda
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max

        # Will be set during calibration
        self.lambda_ = None
        self.calibration_losses_ = None
        self.lambda_grid_ = None
        self.risk_curve_ = None
        self.n_calib_ = None
        self.classes_ = None
        self.n_classes_ = None

    def _validate_params(self) -> None:
        """Validate parameters."""
        if self.model is None:
            raise ValueError("model must be provided.")

        if not hasattr(self.model, "predict_proba"):
            raise ValueError("model must implement predict_proba().")

        if not callable(self.loss_function):
            raise ValueError("loss_function must be callable.")

        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1).")

        if self.n_lambda < 2:
            raise ValueError("n_lambda must be at least 2.")

        if self.lambda_min >= self.lambda_max:
            raise ValueError("lambda_min must be less than lambda_max.")

    def _get_prediction_sets_at_lambda(
        self,
        probas: np.ndarray,
        lam: float,
    ) -> list[list[int]]:
        """
        Generate prediction sets at a given lambda threshold.

        Classes with nonconformity score ≤ λ are included.
        Nonconformity score = 1 - probability.

        Parameters
        ----------
        probas : ndarray of shape (n_samples, n_classes)
            Predicted probabilities.
        lam : float
            Threshold λ.

        Returns
        -------
        prediction_sets : list of list of int
            Prediction sets for each sample.
        """
        # Nonconformity scores (1 - prob)
        scores = 1.0 - probas
        n_samples = probas.shape[0]

        # Include classes where score ≤ λ
        in_set = scores <= lam

        prediction_sets = [np.where(in_set[i])[0].tolist() for i in range(n_samples)]

        return prediction_sets

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
    ) -> "ConformalRiskController":
        """
        Calibrate the risk controller.

        Finds the threshold λ such that the empirical risk on calibration
        data (with finite-sample correction) is at most α.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples,)
            Calibration labels.

        Returns
        -------
        self : ConformalRiskController
            Returns self for method chaining.
        """
        self._validate_params()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)

        self.n_calib_ = len(y_calib)
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Get probabilities
        probas = self.model.predict_proba(X_calib)

        # Create lambda grid
        self.lambda_grid_ = np.linspace(self.lambda_min, self.lambda_max, self.n_lambda)

        # Compute losses at each lambda
        n = self.n_calib_
        self.calibration_losses_ = np.zeros((n, self.n_lambda))
        self.risk_curve_ = np.zeros(self.n_lambda)

        for j, lam in enumerate(self.lambda_grid_):
            pred_sets = self._get_prediction_sets_at_lambda(probas, lam)
            losses = self.loss_function(y_calib, pred_sets, **self.loss_kwargs)
            self.calibration_losses_[:, j] = losses
            self.risk_curve_[j] = losses.mean()

        # CRC finite-sample correction (Angelopoulos et al. 2024, eq. 6):
        # (n/(n+1)) * R̂(λ) + B/(n+1) ≤ α   ⇔   R̂(λ) ≤ α + (α − B)/n
        # Assuming loss is bounded in [0, 1], B = 1.
        corrected_alpha = self.alpha + (self.alpha - 1) / n

        # CRC selects λ̂ = inf{λ : R̂(λ) ≤ corrected_α}. With the LAC
        # parameterization here, miscoverage loss is non-increasing in
        # λ, so the valid set is an upper interval and its infimum is
        # the *smallest* valid λ — i.e., the smallest set size that
        # still satisfies the risk constraint.
        valid_lambdas = self.lambda_grid_[self.risk_curve_ <= corrected_alpha]

        if len(valid_lambdas) > 0:
            self.lambda_ = float(valid_lambdas[0])
        else:
            # No grid point satisfies the constraint: fall back to the
            # most conservative threshold (largest sets, lowest loss).
            self.lambda_ = float(self.lambda_max)

        return self

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> list[list[int]]:
        """
        Generate prediction sets at calibrated (or specified) risk level.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, optional
            Override risk level. If None, uses calibrated lambda.
            If provided, recalculates lambda for this alpha.

        Returns
        -------
        prediction_sets : list of list of int
            Prediction sets for each sample.
        """
        if self.lambda_ is None:
            raise ValueError("Must call calibrate() before predict().")

        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        # Get probabilities
        probas = self.model.predict_proba(X)

        # Use specified alpha or calibrated lambda
        if alpha is not None:
            # Recalculate lambda for this alpha. Same CRC convention as
            # calibrate(): the smallest valid λ on the grid (largest λ
            # on the grid as fallback when none satisfies the constraint).
            n = self.n_calib_
            corrected_alpha = alpha + (alpha - 1) / n
            valid_lambdas = self.lambda_grid_[self.risk_curve_ <= corrected_alpha]

            if len(valid_lambdas) > 0:
                lam = float(valid_lambdas[0])
            else:
                lam = float(self.lambda_max)
        else:
            lam = self.lambda_

        return self._get_prediction_sets_at_lambda(probas, lam)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        probas : ndarray of shape (n_samples, n_classes)
            Predicted probabilities.
        """
        return self.model.predict_proba(X)

    def score(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """
        Compute 1 - average loss on test data.

        Higher is better (lower loss).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Score in [0, 1].
        """
        pred_sets = self.predict(X)
        losses = self.loss_function(np.asarray(y), pred_sets, **self.loss_kwargs)
        return 1.0 - float(losses.mean())

    def compute_risk(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute the empirical risk (average loss) on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.
        alpha : float, optional
            Override risk level for prediction.

        Returns
        -------
        float
            Empirical risk (average loss).
        """
        pred_sets = self.predict(X, alpha=alpha)
        losses = self.loss_function(np.asarray(y), pred_sets, **self.loss_kwargs)
        return float(losses.mean())

    def compute_coverage(
        self,
        X: np.ndarray,
        y: np.ndarray,
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute marginal coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True labels.
        alpha : float, optional
            Override risk level for prediction.

        Returns
        -------
        float
            Coverage (proportion of true labels in prediction sets).
        """
        pred_sets = self.predict(X, alpha=alpha)
        y = np.asarray(y)
        covered = np.array([y[i] in pred_sets[i] for i in range(len(y))])
        return float(covered.mean())

    def get_risk_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the risk curve (average loss vs lambda).

        Returns
        -------
        lambda_grid : ndarray
            Lambda values.
        risk_curve : ndarray
            Average loss at each lambda.

        Raises
        ------
        ValueError
            If not calibrated.
        """
        if self.lambda_grid_ is None or self.risk_curve_ is None:
            raise ValueError("Must calibrate before getting risk curve.")

        return self.lambda_grid_.copy(), self.risk_curve_.copy()

    @property
    def calibrated_risk(self) -> float:
        """Expected risk at calibrated lambda."""
        if self.lambda_ is None or self.risk_curve_ is None:
            raise ValueError("Must calibrate first.")

        # Find index of calibrated lambda
        idx = np.argmin(np.abs(self.lambda_grid_ - self.lambda_))
        return float(self.risk_curve_[idx])
