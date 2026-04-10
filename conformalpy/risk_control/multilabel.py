"""
Multi-label conformal risk control.

Provides calibration methods that control arbitrary loss functions for
multi-label classification:

- **CRC** (Conformal Risk Control): E[L] <= alpha. Simplest, tightest sets.
  Requires monotone loss.
- **RCPS** (Risk-Controlling Prediction Sets): P(R <= alpha) >= 1 - delta.
  Requires monotone loss.
- **LTT** (Learn Then Test): Hypothesis-testing approach. Works with any
  bounded loss, including non-monotone losses like precision.

References
----------
1. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L.
   (2022). "Conformal Risk Control." ICLR 2024.
2. Bates, S., Angelopoulos, A. N., Lei, L., Malik, J., & Jordan, M. I.
   (2021). "Distribution-Free, Risk-Controlling Prediction Sets." JASA.
3. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T.
   (2022). "Conformal Risk Control." arXiv:2208.02814.
"""

from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
from scipy.stats import binom
from sklearn.base import BaseEstimator, ClassifierMixin

from .multilabel_losses import (
    LOSS_REGISTRY,
    NON_MONOTONE_LOSSES,
)


class MultiLabelConformalClassifier(BaseEstimator, ClassifierMixin):
    """
    Multi-label conformal risk control.

    Controls risk for multi-label classification using one of three methods:

    - **CRC**: Expectation guarantee E[L] <= alpha. Requires monotone loss.
    - **RCPS**: High-probability guarantee P(R <= alpha) >= 1 - delta.
      Requires monotone loss.
    - **LTT**: Hypothesis-testing approach. Works with any bounded loss.

    Parameters
    ----------
    model : estimator
        Fitted multi-label classifier with ``predict_proba()`` returning
        ``(n_samples, n_labels)`` array of per-label probabilities.
    alpha : float, default=0.1
        Target risk level.
    method : {'crc', 'rcps', 'ltt'}, default='crc'
        Calibration method.
    loss : {'recall', 'precision', 'hamming', 'f1'} or callable, default='recall'
        Loss function. ``'precision'``, ``'hamming'``, ``'f1'`` require
        ``method='ltt'``.
    delta : float, default=0.1
        Confidence level for RCPS and LTT.
    n_lambda : int, default=200
        Number of lambda values in the search grid.
    bound : {'hoeffding', 'hb'}, default='hb'
        Upper confidence bound for RCPS. ``'hb'`` = Hoeffding-Bentkus.
    correction : {'bonferroni', 'fixed_sequence'}, default='bonferroni'
        Multiple testing correction for LTT.

    Attributes
    ----------
    lambda_ : float
        Calibrated threshold.
    risk_curve_ : ndarray
        Average risk at each lambda.
    lambda_grid_ : ndarray
        Lambda values searched.
    n_labels_ : int
        Number of labels.
    n_calib_ : int
        Number of calibration samples.

    Examples
    --------
    >>> from conformalpy.risk_control import MultiLabelConformalClassifier
    >>>
    >>> mlcc = MultiLabelConformalClassifier(
    ...     model=multilabel_model,
    ...     alpha=0.1,
    ...     method='crc',
    ...     loss='recall',
    ... )
    >>> mlcc.calibrate(X_calib, y_calib)
    >>> pred = mlcc.predict(X_test)
    >>> print(f"Empirical recall: {1 - mlcc.compute_risk(X_test, y_test):.3f}")

    See Also
    --------
    ConformalRiskController : Single-label risk control.
    """

    def __init__(
        self,
        model: Any = None,
        alpha: float = 0.1,
        method: str = "crc",
        loss: Union[str, Callable] = "recall",
        delta: float = 0.1,
        n_lambda: int = 200,
        bound: str = "hb",
        correction: str = "bonferroni",
    ):
        self.model = model
        self.alpha = alpha
        self.method = method
        self.loss = loss
        self.delta = delta
        self.n_lambda = n_lambda
        self.bound = bound
        self.correction = correction

    def _validate_params(self) -> None:
        """Validate parameters before calibration."""
        if self.model is None:
            raise ValueError("model must be provided.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("model must implement predict_proba().")
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}.")
        if self.method not in ("crc", "rcps", "ltt"):
            raise ValueError(f"method must be 'crc', 'rcps', or 'ltt', got '{self.method}'.")

        # Resolve loss function
        if isinstance(self.loss, str):
            if self.loss not in LOSS_REGISTRY:
                raise ValueError(f"Unknown loss '{self.loss}'. Choose from {list(LOSS_REGISTRY.keys())}.")
            loss_name = self.loss
        else:
            loss_name = None  # Custom callable, assume user knows monotonicity

        # Check monotonicity requirement
        if loss_name is not None and loss_name in NON_MONOTONE_LOSSES and self.method in ("crc", "rcps"):
            raise ValueError(
                f"Loss '{loss_name}' is non-monotone and cannot be used "
                f"with method='{self.method}'. Use method='ltt' instead."
            )

    def _get_loss_function(self) -> Callable:
        """Resolve the loss function."""
        if isinstance(self.loss, str):
            return LOSS_REGISTRY[self.loss]
        return self.loss

    def _get_prediction_sets_at_lambda(
        self,
        probas: np.ndarray,
        lam: float,
    ) -> np.ndarray:
        """
        Generate multi-label prediction sets at a given lambda.

        Label k is included if ``prob_k >= 1 - lam``.

        Parameters
        ----------
        probas : ndarray of shape (n_samples, n_labels)
            Per-label probabilities.
        lam : float
            Threshold parameter.

        Returns
        -------
        ndarray of shape (n_samples, n_labels)
            Binary prediction sets.
        """
        return (probas >= (1.0 - lam)).astype(np.float64)

    def fit(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
    ) -> "MultiLabelConformalClassifier":
        """
        Fit (calibrate) the classifier. Alias for ``calibrate()``.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples, n_labels)
            Binary multi-hot calibration labels.

        Returns
        -------
        self : MultiLabelConformalClassifier
        """
        return self.calibrate(X_calib, y_calib)

    def calibrate(
        self,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
    ) -> "MultiLabelConformalClassifier":
        """
        Calibrate the multi-label risk controller.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.
        y_calib : array-like of shape (n_samples, n_labels)
            Binary multi-hot calibration labels.

        Returns
        -------
        self : MultiLabelConformalClassifier
            Returns self for method chaining.

        Raises
        ------
        ValueError
            If y_calib is not 2D or not binary.
        """
        self._validate_params()

        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)

        if y_calib.ndim != 2:
            raise ValueError(f"y_calib must be 2D (n_samples, n_labels), got shape {y_calib.shape}.")
        unique_vals = np.unique(y_calib)
        if not np.all(np.isin(unique_vals, [0, 1])):
            raise ValueError(f"y_calib must be binary (0/1), got unique values {unique_vals}.")

        self.n_calib_ = len(y_calib)
        self.n_labels_ = y_calib.shape[1]

        # Get per-label probabilities
        probas = self.model.predict_proba(X_calib)

        # Create lambda grid (0 to 1)
        self.lambda_grid_ = np.linspace(0, 1, self.n_lambda)

        # Compute losses at each lambda
        loss_func = self._get_loss_function()
        losses_matrix = np.zeros((self.n_calib_, self.n_lambda))

        for j, lam in enumerate(self.lambda_grid_):
            pred_sets = self._get_prediction_sets_at_lambda(probas, lam)
            losses_matrix[:, j] = loss_func(y_calib, pred_sets)

        self.risk_curve_ = losses_matrix.mean(axis=0)

        # Select lambda_hat using chosen method
        if self.method == "crc":
            self.lambda_ = self._calibrate_crc(losses_matrix)
        elif self.method == "rcps":
            self.lambda_ = self._calibrate_rcps(losses_matrix)
        elif self.method == "ltt":
            self.lambda_ = self._calibrate_ltt(losses_matrix)

        # Store for runtime alpha
        self._losses_matrix = losses_matrix
        self._probas_calib = probas
        self._y_calib = y_calib

        return self

    def _calibrate_crc(self, losses_matrix: np.ndarray) -> float:
        """
            CRC calibration (Angelopoulos et al. 2024).

            Solves

            $$
        \\hat{\\lambda} = \\inf\\Bigl\\{\\lambda \\in \\Lambda :
        \\tfrac{n}{n+1}\\hat R_n(\\lambda) + \\tfrac{B}{n+1} \\le \\alpha\\Bigr\\},
        $$

            with ``B = 1`` for losses bounded in ``[0, 1]``. With the
            parameterization here (label ``k`` included iff ``p_k ≥ 1 − λ``),
            the loss is non-increasing in ``λ``, so the valid set is an
            upper interval and the infimum is the *smallest* valid grid
            value (smallest sets that still satisfy the constraint).

            Parameters
            ----------
            losses_matrix : ndarray of shape (n_samples, n_lambda)

            Returns
            -------
            float
                Calibrated lambda.
        """
        n = self.n_calib_
        # Finite-sample correction
        corrected_alpha = self.alpha + (self.alpha - 1) / n

        valid_mask = self.risk_curve_ <= corrected_alpha
        valid_lambdas = self.lambda_grid_[valid_mask]

        if len(valid_lambdas) > 0:
            # CRC convention: smallest valid λ on the grid.
            return float(valid_lambdas[0])
        else:
            # No grid point satisfies the constraint: fall back to the
            # most conservative value (largest λ → largest sets →
            # smallest loss).
            return float(self.lambda_grid_[-1])

    def _calibrate_rcps(self, losses_matrix: np.ndarray) -> float:
        """
        RCPS calibration with upper confidence bounds.

        Find smallest lambda such that for all lambda' >= lambda,
        the UCB of R(lambda') < alpha.

        Parameters
        ----------
        losses_matrix : ndarray of shape (n_samples, n_lambda)

        Returns
        -------
        float
            Calibrated lambda.
        """
        n = self.n_calib_

        # Compute UCBs for each lambda
        ucbs = np.zeros(self.n_lambda)
        for j in range(self.n_lambda):
            r_hat = self.risk_curve_[j]
            if self.bound == "hoeffding":
                ucbs[j] = self._hoeffding_ucb(r_hat, n, self.delta)
            elif self.bound == "hb":
                ucbs[j] = self._hb_ucb(r_hat, n, self.delta)
            else:
                raise ValueError(f"Unknown bound '{self.bound}'.")

        # Find largest lambda where UCB <= alpha
        # We iterate from the end (largest lambda, smallest risk)
        valid_mask = ucbs <= self.alpha
        valid_lambdas = self.lambda_grid_[valid_mask]

        if len(valid_lambdas) > 0:
            return float(valid_lambdas[-1])
        else:
            return float(self.lambda_grid_[-1])

    def _calibrate_ltt(self, losses_matrix: np.ndarray) -> float:
        """
        LTT (Learn Then Test) calibration via hypothesis testing.

        For each lambda_j, test H_j: R(lambda_j) > alpha.
        Find the largest lambda that rejects. Uses Hoeffding-Bentkus
        p-values with a multiple testing correction (Bonferroni or
        fixed sequence).

        Parameters
        ----------
        losses_matrix : ndarray of shape (n_samples, n_lambda)

        Returns
        -------
        float
            Calibrated lambda.

        References
        ----------
        1. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., &
           Schuster, T. (2024). Conformal Risk Control. ICLR.

        2. Bates, S., Angelopoulos, A., Lei, L., Malik, J., &
           Jordan, M. (2021). Distribution-Free, Risk-Controlling
           Prediction Sets. J. ACM, 68(6), 43:1--43:34.
        """
        n = self.n_calib_
        m = self.n_lambda

        # Compute p-values using Hoeffding-Bentkus
        p_values = self._compute_p_values_hb(self.risk_curve_, n)

        # Apply multiple testing correction
        if self.correction == "bonferroni":
            # Bonferroni: reject if p_j < delta / m
            threshold = self.delta / m
            rejected = p_values < threshold
        elif self.correction == "fixed_sequence":
            # Fixed sequence: test from largest lambda to smallest
            # Stop at first non-rejection
            rejected = np.zeros(m, dtype=bool)
            for j in range(m - 1, -1, -1):
                if p_values[j] < self.delta:
                    rejected[j] = True
                else:
                    break
        else:
            raise ValueError(f"Unknown correction '{self.correction}'.")

        # Find largest lambda that IS rejected (risk controlled)
        # Actually: we want the largest lambda where the null hypothesis
        # H_j: R(lambda_j) > alpha is rejected, meaning risk is controlled
        rejected_lambdas = self.lambda_grid_[rejected]

        if len(rejected_lambdas) > 0:
            return float(rejected_lambdas[-1])
        else:
            # No rejection: use the most conservative (largest) lambda
            return float(self.lambda_grid_[-1])

    def _hoeffding_ucb(self, r_hat: float, n: int, delta: float) -> float:
        """Hoeffding upper confidence bound."""
        return r_hat + np.sqrt(np.log(1.0 / delta) / (2 * n))

    def _hb_ucb(self, r_hat: float, n: int, delta: float) -> float:
        """Hoeffding-Bentkus upper confidence bound (min of Hoeffding, Bentkus)."""
        hoeffding = self._hoeffding_ucb(r_hat, n, delta)

        # Bentkus bound: find smallest t such that P(Bin(n, t) <= n*r_hat) <= delta * e
        # We search over a grid
        bentkus = 1.0  # worst case
        k = int(np.floor(n * r_hat))
        for t_candidate in np.linspace(r_hat, 1.0, 200):
            prob = binom.cdf(k, n, t_candidate)
            if prob <= delta * np.e:
                bentkus = t_candidate
                break

        return min(hoeffding, bentkus)

    def _compute_p_values_hb(
        self,
        r_hat_array: np.ndarray,
        n: int,
    ) -> np.ndarray:
        """
        Compute HB p-values for each lambda.

        For testing H_j: E[L(lambda_j)] > alpha.
        p_j = P(Bin(n, alpha) >= n * r_hat_j) (under the null).

        Parameters
        ----------
        r_hat_array : ndarray of shape (n_lambda,)
            Empirical risks.
        n : int
            Number of calibration samples.

        Returns
        -------
        ndarray of shape (n_lambda,)
            P-values.
        """
        p_values = np.ones(len(r_hat_array))
        for j, r_hat in enumerate(r_hat_array):
            if r_hat <= self.alpha:
                # Under the null R > alpha, the probability of seeing
                # r_hat <= alpha is the p-value
                k = int(np.ceil(n * r_hat))
                p_values[j] = binom.cdf(k, n, self.alpha)
            else:
                # Observed risk exceeds alpha, cannot reject null
                p_values[j] = 1.0
        return p_values

    def predict(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate multi-label prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        alpha : float, optional
            Override risk level.

        Returns
        -------
        ndarray of shape (n_samples, n_labels)
            Binary prediction array.
        """
        if self.lambda_ is None:
            raise ValueError("Must call calibrate() before predict().")

        X = np.asarray(X)
        probas = self.model.predict_proba(X)

        if alpha is not None and alpha != self.alpha:
            lam = self._recalibrate_for_alpha(alpha)
        else:
            lam = self.lambda_

        return self._get_prediction_sets_at_lambda(probas, lam)

    def _recalibrate_for_alpha(self, alpha: float) -> float:
        """Recalculate lambda for a different alpha using stored data."""
        n = self.n_calib_

        if self.method == "crc":
            corrected_alpha = alpha + (alpha - 1) / n
            valid_mask = self.risk_curve_ <= corrected_alpha
            valid_lambdas = self.lambda_grid_[valid_mask]
            if len(valid_lambdas) > 0:
                # CRC inf: smallest valid λ on the grid.
                return float(valid_lambdas[0])
            return float(self.lambda_grid_[-1])
        elif self.method == "rcps":
            ucbs = np.zeros(self.n_lambda)
            for j in range(self.n_lambda):
                r_hat = self.risk_curve_[j]
                if self.bound == "hb":
                    ucbs[j] = self._hb_ucb(r_hat, n, self.delta)
                else:
                    ucbs[j] = self._hoeffding_ucb(r_hat, n, self.delta)
            valid_mask = ucbs <= alpha
            valid_lambdas = self.lambda_grid_[valid_mask]
            if len(valid_lambdas) > 0:
                return float(valid_lambdas[-1])
            return float(self.lambda_grid_[-1])
        else:
            # LTT: re-run with new alpha
            p_values = self._compute_p_values_hb(self.risk_curve_, n)
            m = self.n_lambda
            if self.correction == "bonferroni":
                threshold = self.delta / m
                rejected = p_values < threshold
            else:
                rejected = np.zeros(m, dtype=bool)
                for j in range(m - 1, -1, -1):
                    if p_values[j] < self.delta:
                        rejected[j] = True
                    else:
                        break
            rejected_lambdas = self.lambda_grid_[rejected]
            if len(rejected_lambdas) > 0:
                return float(rejected_lambdas[-1])
            return float(self.lambda_grid_[-1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get per-label probabilities from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        ndarray of shape (n_samples, n_labels)
            Per-label probabilities.
        """
        return self.model.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute 1 - average loss on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples, n_labels)
            True binary labels.

        Returns
        -------
        float
            Score in [0, 1].
        """
        pred = self.predict(X)
        loss_func = self._get_loss_function()
        losses = loss_func(np.asarray(y), pred)
        return 1.0 - float(losses.mean())

    def compute_risk(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute empirical risk (average loss) on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples, n_labels)
            True binary labels.
        alpha : float, optional
            Override risk level.

        Returns
        -------
        float
            Empirical risk.
        """
        pred = self.predict(X, alpha=alpha)
        loss_func = self._get_loss_function()
        losses = loss_func(np.asarray(y), pred)
        return float(losses.mean())

    def get_risk_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the risk curve (average loss vs lambda).

        Returns
        -------
        lambda_grid : ndarray
            Lambda values.
        risk_curve : ndarray
            Average loss at each lambda.
        """
        if self.lambda_grid_ is None or self.risk_curve_ is None:
            raise ValueError("Must calibrate before getting risk curve.")
        return self.lambda_grid_.copy(), self.risk_curve_.copy()
