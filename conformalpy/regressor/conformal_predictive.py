"""
Conformal Predictive Distributions for regression.

This module provides Conformal Predictive Distributions (CPD), which output
full predictive distributions (CDFs) instead of just prediction intervals.

Reference:
    Vovk, V., Shen, J., Manokhin, V., & Xie, M. (2017). "Nonparametric
    Predictive Distributions Based on Conformal Prediction." Machine Learning.
"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


@dataclass
class PredictiveDistribution:
    """
    A conformal predictive distribution for a single test point.

    This represents a step-function CDF that can be evaluated at any y value.
    The CDF is computed from calibration residuals and the test point prediction.

    Attributes
    ----------
    point_prediction : float
        The base model's point prediction for this test point.
    calibration_residuals : ndarray
        Sorted residuals from calibration data.
    n_cal : int
        Number of calibration points.
    """

    point_prediction: float
    calibration_residuals: np.ndarray
    n_cal: int

    def cdf(self, y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Evaluate the CDF at y: P(Y <= y).

        Parameters
        ----------
        y : float or ndarray
            Value(s) at which to evaluate the CDF.

        Returns
        -------
        float or ndarray
            CDF value(s) in [0, 1].
        """
        y = np.asarray(y)
        scalar_input = y.ndim == 0
        y = np.atleast_1d(y)

        # Compute residual for this y: |y - prediction|
        # For the CDF, we use signed residuals: y - prediction
        signed_residuals = y - self.point_prediction

        # Count how many calibration residuals are >= this value
        # CDF(y) = P(Y <= y) = P(residual <= signed_residual)
        # = (#{r_i <= signed_residual} + 1) / (n + 1)

        # The calibration residuals are signed: r_i = y_i - pred_i
        # so we need to store them correctly
        cdf_values = np.zeros(len(y))

        for i, sr in enumerate(signed_residuals):
            # Count calibration residuals <= this signed residual
            count = np.sum(self.calibration_residuals <= sr)
            cdf_values[i] = (count + 1) / (self.n_cal + 1)

        if scalar_input:
            return float(cdf_values[0])
        return cdf_values

    def pdf_approx(self, y: np.ndarray, bandwidth: Optional[float] = None) -> np.ndarray:
        """
        Approximate PDF using kernel density smoothing.

        The conformal predictive distribution is a step function, so the
        true PDF is a sum of delta functions. This method provides a
        smoothed approximation using kernel density estimation.

        Parameters
        ----------
        y : ndarray
            Values at which to evaluate the approximate PDF.
        bandwidth : float, optional
            Kernel bandwidth. If None, uses Scott's rule.

        Returns
        -------
        ndarray
            Approximate PDF values.
        """
        y = np.asarray(y)

        # Compute support points (y values that cause jumps in CDF)
        # These are at prediction + calibration_residuals
        support_points = self.point_prediction + self.calibration_residuals

        # Use kernel density estimation
        if bandwidth is None:
            bandwidth = 1.06 * np.std(support_points) * (self.n_cal**-0.2)

        # Gaussian kernel
        pdf_values = np.zeros(len(y))
        for point in support_points:
            pdf_values += np.exp(-0.5 * ((y - point) / bandwidth) ** 2)
        pdf_values /= self.n_cal * bandwidth * np.sqrt(2 * np.pi)

        return pdf_values

    def quantile(self, tau: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Compute the tau-th quantile of the predictive distribution.

        Parameters
        ----------
        tau : float or ndarray
            Quantile level(s) in [0, 1].

        Returns
        -------
        float or ndarray
            Quantile value(s).
        """
        tau = np.asarray(tau)
        scalar_input = tau.ndim == 0
        tau = np.atleast_1d(tau)

        if np.any(tau < 0) or np.any(tau > 1):
            raise ValueError("tau must be in [0, 1]")

        # Compute quantile from the step-function CDF
        # The CDF jumps at y = prediction + r_i for each calibration residual
        # The quantile at level tau is the smallest y such that CDF(y) >= tau

        # Support points where CDF jumps
        support_points = self.point_prediction + self.calibration_residuals
        sorted_support = np.sort(support_points)

        # CDF value just after each jump
        cdf_at_jumps = np.arange(1, self.n_cal + 1) / (self.n_cal + 1)

        quantiles = np.zeros(len(tau))
        for i, t in enumerate(tau):
            if t <= 1 / (self.n_cal + 1):
                # Below minimum - extrapolate linearly
                quantiles[i] = sorted_support[0] - (1 / (self.n_cal + 1) - t) * (sorted_support[-1] - sorted_support[0])
            elif t >= self.n_cal / (self.n_cal + 1):
                # Above maximum - extrapolate linearly
                quantiles[i] = sorted_support[-1] + (t - self.n_cal / (self.n_cal + 1)) * (
                    sorted_support[-1] - sorted_support[0]
                )
            else:
                # Find the smallest support point with CDF >= tau
                idx = np.searchsorted(cdf_at_jumps, t, side="left")
                quantiles[i] = sorted_support[idx]

        if scalar_input:
            return float(quantiles[0])
        return quantiles

    def interval(self, alpha: float = 0.1) -> tuple[float, float]:
        """
        Compute (1-alpha) prediction interval.

        Parameters
        ----------
        alpha : float, default=0.1
            Miscoverage level.

        Returns
        -------
        tuple[float, float]
            (lower, upper) bounds of the interval.
        """
        lower = self.quantile(alpha / 2)
        upper = self.quantile(1 - alpha / 2)
        return (lower, upper)

    def mean(self) -> float:
        """
        Compute the mean of the predictive distribution.

        Returns
        -------
        float
            Mean value (equal to point prediction for symmetric residuals).
        """
        # Mean is point prediction + mean of calibration residuals
        return self.point_prediction + np.mean(self.calibration_residuals)

    def std(self) -> float:
        """
        Compute the standard deviation of the predictive distribution.

        Returns
        -------
        float
            Standard deviation.
        """
        return np.std(self.calibration_residuals)


class ConformalPredictiveDistribution(BaseEstimator, RegressorMixin):
    """
    Conformal Predictive Distribution for regression.

    Unlike standard conformal regression which produces intervals, CPD outputs
    a full predictive distribution (CDF) for each test point. This provides
    complete uncertainty quantification.

    Parameters
    ----------
    model : object
        A fitted regression model with a `predict` method.
    alpha : float, default=0.1
        Default miscoverage level for prediction intervals.

    Attributes
    ----------
    qhat_ : float
        Symmetric split-conformal threshold computed from
        ``|calibration_residuals_|`` for the default ``alpha``. This is
        the half-width of the symmetric interval
        ``[ŷ − qhat_, ŷ + qhat_]``; it is provided as a convenience for
        downstream code that expects the standard split-conformal API.
        It is *not* used by ``predict_distribution()`` /
        ``predict_interval()``, which build asymmetric intervals from
        the full step-function CDF of the *signed* residuals.
    calibration_residuals_ : ndarray
        Signed residuals from calibration: ``r_i = y_i − ŷ(x_i)``.
        Stored signed (not absolute) so that the predictive CDF can
        capture asymmetric error distributions.
    n_calib_ : int
        Number of calibration samples.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from conformalpy.regressor import ConformalPredictiveDistribution
    >>>
    >>> # Train base model
    >>> model = RandomForestRegressor().fit(X_train, y_train)
    >>>
    >>> # Create CPD
    >>> cpd = ConformalPredictiveDistribution(model=model, alpha=0.1)
    >>> cpd.calibrate(X_calib, y_calib)
    >>>
    >>> # Get predictive distribution for a test point
    >>> dist = cpd.predict_distribution(X_test[0:1])[0]
    >>>
    >>> # Evaluate CDF at specific value
    >>> prob = dist.cdf(100.0)  # P(Y <= 100)
    >>>
    >>> # Get quantiles
    >>> median = dist.quantile(0.5)
    >>> q95 = dist.quantile(0.95)
    >>>
    >>> # Get prediction interval
    >>> lower, upper = dist.interval(alpha=0.1)

    Notes
    -----
    The conformal predictive distribution at test point x is defined by:

    .. math::

        F(y | x) = \\frac{|\\{i : r_i \\leq y - \\hat{y}(x)\\}| + 1}{n + 1}

    where :math:`r_i = y_i - \\hat{y}(x_i)` are the calibration residuals.

    This gives a step-function CDF that can be evaluated at any y.

    References
    ----------
    .. [1] Vovk, V., Shen, J., Manokhin, V., & Xie, M. (2017).
           "Nonparametric Predictive Distributions Based on Conformal Prediction."
           Machine Learning, 106(9), 1557--1576.

    .. [2] Vovk, V., Gammerman, A., & Shafer, G. (2005).
           *Algorithmic Learning in a Random World.* Springer, Chapter 6.
    """

    def __init__(self, model, alpha: float = 0.1):
        self.model = model
        self.alpha = alpha
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate initialization parameters."""
        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        if not hasattr(self.model, "predict"):
            raise ValueError("model must have a predict method")

    def calibrate(self, X, y) -> np.ndarray:
        """
        Calibrate the conformal predictive distribution.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values.

        Returns
        -------
        residuals : ndarray
            Signed residuals from calibration.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        predictions = self.model.predict(X)

        # Store signed residuals (not absolute) for full distribution
        self.calibration_residuals_ = y - predictions
        self.n_calib_ = len(y)

        # Also compute qhat for standard interval compatibility
        abs_residuals = np.abs(self.calibration_residuals_)
        n = self.n_calib_
        quantile_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        quantile_level = min(quantile_level, 1.0)
        self.qhat_ = np.quantile(abs_residuals, quantile_level)

        return self.calibration_residuals_

    def fit(self, X, y) -> "ConformalPredictiveDistribution":
        """
        Alias for calibrate() for sklearn API compatibility.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration features.
        y : array-like of shape (n_samples,)
            True target values.

        Returns
        -------
        self
        """
        self.calibrate(X, y)
        return self

    def predict_distribution(self, X: np.ndarray) -> list[PredictiveDistribution]:
        """
        Compute predictive distributions for test samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        list of PredictiveDistribution
            Predictive distribution objects for each test sample.
        """
        if not hasattr(self, "calibration_residuals_"):
            raise ValueError("Must call calibrate() first")

        X = np.asarray(X)
        predictions = self.model.predict(X)

        distributions = []
        for pred in predictions:
            dist = PredictiveDistribution(
                point_prediction=float(pred),
                calibration_residuals=self.calibration_residuals_.copy(),
                n_cal=self.n_calib_,
            )
            distributions.append(dist)

        return distributions

    def predict_cdf(self, X: np.ndarray, y_values: np.ndarray) -> np.ndarray:
        """
        Evaluate CDF at specified y values for all test samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y_values : array-like of shape (n_values,)
            Y values at which to evaluate the CDF.

        Returns
        -------
        ndarray of shape (n_samples, n_values)
            CDF values for each sample and y value.
        """
        if not hasattr(self, "calibration_residuals_"):
            raise ValueError("Must call calibrate() first")

        X = np.asarray(X)
        y_values = np.asarray(y_values)
        predictions = self.model.predict(X)

        n_samples = len(predictions)
        n_values = len(y_values)

        cdf_matrix = np.zeros((n_samples, n_values))

        for i, pred in enumerate(predictions):
            # Signed residuals for each y value
            signed_residuals = y_values - pred

            for j, sr in enumerate(signed_residuals):
                count = np.sum(self.calibration_residuals_ <= sr)
                cdf_matrix[i, j] = (count + 1) / (self.n_calib_ + 1)

        return cdf_matrix

    def predict_quantile(
        self,
        X: np.ndarray,
        tau: Union[float, np.ndarray],
    ) -> np.ndarray:
        """
        Compute quantiles of the predictive distributions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        tau : float or array-like of shape (n_quantiles,)
            Quantile level(s) in [0, 1].

        Returns
        -------
        ndarray
            If tau is scalar: shape (n_samples,).
            If tau is array: shape (n_samples, n_quantiles).
        """
        if not hasattr(self, "calibration_residuals_"):
            raise ValueError("Must call calibrate() first")

        X = np.asarray(X)
        tau = np.asarray(tau)
        is_scalar_tau = tau.ndim == 0
        tau = np.atleast_1d(tau)

        predictions = self.model.predict(X)
        n_samples = len(predictions)
        n_quantiles = len(tau)

        # Sort calibration residuals
        sorted_residuals = np.sort(self.calibration_residuals_)

        # CDF at each calibration residual: i / (n + 1) for i = 1, ..., n
        cdf_at_residuals = np.arange(1, self.n_calib_ + 1) / (self.n_calib_ + 1)

        quantiles = np.zeros((n_samples, n_quantiles))

        for i, pred in enumerate(predictions):
            for j, t in enumerate(tau):
                if t < 1 / (self.n_calib_ + 1):
                    # Extrapolate below
                    idx = 0
                    residual = sorted_residuals[0]
                elif t > self.n_calib_ / (self.n_calib_ + 1):
                    # Extrapolate above
                    idx = self.n_calib_ - 1
                    residual = sorted_residuals[-1]
                else:
                    # Find smallest residual with CDF >= tau
                    idx = np.searchsorted(cdf_at_residuals, t, side="left")
                    residual = sorted_residuals[idx]

                quantiles[i, j] = pred + residual

        if is_scalar_tau:
            return quantiles[:, 0]
        return quantiles

    def predict_interval(
        self,
        X: np.ndarray,
        *,
        alpha: Optional[Union[float, list[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Compute prediction intervals from the predictive distribution.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        alpha : float, list of float, or None, default=None
            Miscoverage level(s). If None, uses self.alpha.

        Returns
        -------
        ndarray
            If alpha is scalar: shape (n_samples, 2).
            If alpha is array: shape (n_samples, 2, n_alphas).
        """
        if alpha is None:
            alpha_values = np.array([self.alpha])
            is_scalar_alpha = True
        elif np.isscalar(alpha):
            alpha_values = np.array([alpha])
            is_scalar_alpha = True
        else:
            alpha_values = np.atleast_1d(alpha)
            is_scalar_alpha = False

        X = np.asarray(X)
        n_samples = len(X) if X.ndim > 1 else 1
        n_alphas = len(alpha_values)

        if is_scalar_alpha:
            a = alpha_values[0]
            lower = self.predict_quantile(X, a / 2)
            upper = self.predict_quantile(X, 1 - a / 2)
            return np.column_stack([lower, upper])
        else:
            result = np.zeros((n_samples, 2, n_alphas))
            for i, a in enumerate(alpha_values):
                lower = self.predict_quantile(X, a / 2)
                upper = self.predict_quantile(X, 1 - a / 2)
                result[:, 0, i] = lower
                result[:, 1, i] = upper
            return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Return point predictions from the base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Point predictions.
        """
        X = np.asarray(X)
        return self.model.predict(X)

    def score(self, X, y) -> float:
        """
        Compute coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.
        y : array-like of shape (n_samples,)
            True target values.

        Returns
        -------
        float
            Proportion of samples covered by the default (1-alpha) interval.
        """
        intervals = self.predict_interval(X)
        y = np.asarray(y)
        covered = (y >= intervals[:, 0]) & (y <= intervals[:, 1])
        return float(np.mean(covered))

    def get_qhat(self) -> float:
        """Get the calibrated quantile threshold."""
        if not hasattr(self, "qhat_"):
            raise ValueError("Must call calibrate() first")
        return self.qhat_
