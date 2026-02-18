# File: conformalpy/diagnostics/exchangeability.py
"""
Exchangeability testing using conformal martingales.

This module implements martingale-based tests for the exchangeability
assumption that underlies conformal prediction. If the assumption holds,
p-values from conformal prediction are uniformly distributed on [0, 1].
Martingale tests detect deviations from this uniformity.

**Key idea**: Under exchangeability, a martingale has expected value 1.
If it grows large (exceeds threshold ``c``), the probability of this
happening under exchangeability is at most ``1/c`` (Ville's inequality).

References
----------
- Vovk, V., Nouretdinov, I., & Gammerman, A. (2003).
  "Testing Exchangeability On-Line." Proceedings of the 20th ICML.
- Vovk, V. (2021).
  "Testing Randomness Online." Statistical Science, 36(4), 595-611.
- Fedorova, V., Gammerman, A., Nouretdinov, I., & Vovk, V. (2012).
  "Plug-in martingales for testing exchangeability on-line."
  Proceedings of the 29th ICML.
"""

from typing import Literal, Optional, Union

import numpy as np
from sklearn.base import BaseEstimator


def compute_conformal_p_values(
    calibration_scores: np.ndarray,
    test_scores: np.ndarray,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Compute conformal p-values for test samples given calibration scores.

    The conformal p-value for a test sample with nonconformity score ``s``
    is the proportion of calibration scores that are at least as large:

    .. math::

        p_i = \\frac{|\\{j : s_j \\geq s_i\\}| + u_i}{n + 1}

    where ``u_i ~ Uniform(0, 1)`` provides randomization for exact
    uniformity under exchangeability.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_calib,)
        Nonconformity scores from the calibration set.

    test_scores : array-like of shape (n_test,)
        Nonconformity scores for test samples.

    random_state : int or None, default=None
        Controls randomization. Pass an int for reproducible p-values.

    Returns
    -------
    p_values : np.ndarray of shape (n_test,)
        Conformal p-values in (0, 1]. Under exchangeability, these
        are uniformly distributed.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.diagnostics import compute_conformal_p_values
    >>> calib_scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    >>> test_scores = np.array([0.2, 0.8])
    >>> p_values = compute_conformal_p_values(calib_scores, test_scores, random_state=42)
    """
    calibration_scores = np.asarray(calibration_scores)
    test_scores = np.asarray(test_scores)
    n_calib = len(calibration_scores)

    rng = np.random.default_rng(random_state)
    u = rng.uniform(size=len(test_scores))

    p_values = np.zeros(len(test_scores))
    for i, s in enumerate(test_scores):
        # Count how many calibration scores are >= s
        n_greater_or_equal = np.sum(calibration_scores >= s)
        p_values[i] = (n_greater_or_equal + u[i]) / (n_calib + 1)

    return p_values


class PowerMartingale:
    """
    Power martingale for testing exchangeability.

    The power martingale with parameter ``epsilon`` is defined as:

    .. math::

        M_n = \\prod_{i=1}^{n} \\epsilon \\cdot p_i^{\\epsilon - 1}

    where ``p_i`` are conformal p-values. Under exchangeability
    (p-values uniform), ``E[M_n] = 1`` for all ``n``.

    Parameters
    ----------
    epsilon : float, default=0.92
        Power parameter in (0, 1). Controls sensitivity:

        - Values near 1.0: Sensitive to small p-values (good for
          detecting poor predictions)
        - Values near 0.0: More uniform sensitivity
        - Default 0.92 is recommended by Vovk (2021)

    Attributes
    ----------
    martingale_values_ : list of float
        Running martingale values after each ``update()`` call.
    current_value_ : float
        Current martingale value.

    Examples
    --------
    >>> from conformalpy.diagnostics import PowerMartingale
    >>> pm = PowerMartingale(epsilon=0.92)
    >>> pm.update(np.array([0.5, 0.3, 0.8, 0.1]))
    >>> pm.current_value_  # If exchangeability holds, stays near 1

    See Also
    --------
    SimpleJumper : Adaptive martingale (recommended for general use).
    ExchangeabilityTest : High-level test interface.

    References
    ----------
    Vovk, V. (2021).
           "Testing Randomness Online." Statistical Science, 36(4), 595-611.
    """

    def __init__(self, epsilon: float = 0.92):
        if not (0 < epsilon < 1):
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")
        self.epsilon = epsilon
        self.martingale_values_ = [1.0]
        self.current_value_ = 1.0

    def update(self, p_values: np.ndarray) -> np.ndarray:
        """
        Update the martingale with new p-values.

        Parameters
        ----------
        p_values : array-like of shape (n_samples,)
            Conformal p-values in (0, 1].

        Returns
        -------
        values : np.ndarray of shape (n_samples,)
            Martingale values after processing each p-value.
        """
        p_values = np.asarray(p_values, dtype=float)
        # Clip p-values to avoid numerical issues
        p_values = np.clip(p_values, 1e-15, 1.0)

        values = np.zeros(len(p_values))
        current = self.current_value_

        for i, p in enumerate(p_values):
            # Power betting function: epsilon * p^(epsilon - 1)
            bet = self.epsilon * p ** (self.epsilon - 1)
            current *= bet
            values[i] = current
            self.martingale_values_.append(current)

        self.current_value_ = current
        return values

    def reset(self) -> None:
        """Reset the martingale to its initial state."""
        self.martingale_values_ = [1.0]
        self.current_value_ = 1.0

    def exceeds_threshold(self, threshold: float = 100.0) -> bool:
        """
        Check if the martingale has exceeded a threshold.

        Under exchangeability, ``P(M_n >= c) <= 1/c`` for all ``n``
        (Ville's inequality). So exceeding ``c=100`` gives a p-value
        of 0.01.

        Parameters
        ----------
        threshold : float, default=100.0
            Threshold value. Common choices:

            - 20: Significance level ~0.05
            - 100: Significance level ~0.01
            - 1000: Significance level ~0.001

        Returns
        -------
        bool
            True if the martingale ever exceeded the threshold.
        """
        return max(self.martingale_values_) >= threshold


class SimpleJumper:
    """
    Simple Jumper martingale for adaptive exchangeability testing.

    The Simple Jumper maintains a mixture of power martingales over a
    discrete grid of epsilon values. At each step, it selects the
    epsilon that maximizes the martingale value, providing adaptive
    sensitivity without fixing epsilon in advance.

    This is more robust than a fixed-epsilon power martingale because
    it adapts to the pattern of p-values.

    Parameters
    ----------
    epsilon_grid : array-like or None, default=None
        Grid of epsilon values to consider. If None, uses a default
        grid: ``[0.01, 0.05, 0.1, 0.2, ..., 0.9, 0.92, 0.95, 0.99]``.

    Attributes
    ----------
    martingale_values_ : list of float
        Running martingale values (max over grid) after each update.
    current_value_ : float
        Current martingale value.
    grid_values_ : np.ndarray
        Current martingale value for each epsilon in the grid.

    Examples
    --------
    >>> from conformalpy.diagnostics import SimpleJumper
    >>> sj = SimpleJumper()
    >>> sj.update(np.array([0.5, 0.3, 0.8, 0.1]))
    >>> sj.current_value_  # Adaptive martingale value

    See Also
    --------
    PowerMartingale : Fixed-epsilon martingale.
    ExchangeabilityTest : High-level test interface.

    References
    ----------
    Vovk, V., Nouretdinov, I., & Gammerman, A. (2003).
    "Testing Exchangeability On-Line." Proceedings of the 20th ICML.
    """

    def __init__(
        self,
        epsilon_grid: Optional[Union[list[float], np.ndarray]] = None,
    ):
        if epsilon_grid is None:
            self.epsilon_grid = np.array(
                [
                    0.01,
                    0.05,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    0.92,
                    0.95,
                    0.99,
                ]
            )
        else:
            self.epsilon_grid = np.asarray(epsilon_grid)
            if not np.all((self.epsilon_grid > 0) & (self.epsilon_grid < 1)):
                raise ValueError("All epsilon values must be in (0, 1)")

        n_grid = len(self.epsilon_grid)
        self.grid_values_ = np.ones(n_grid)
        self.martingale_values_ = [1.0]
        self.current_value_ = 1.0

    def update(self, p_values: np.ndarray) -> np.ndarray:
        """
        Update the adaptive martingale with new p-values.

        For each p-value, updates all power martingales in the grid
        and takes the maximum as the combined martingale value.

        Parameters
        ----------
        p_values : array-like of shape (n_samples,)
            Conformal p-values in (0, 1].

        Returns
        -------
        values : np.ndarray of shape (n_samples,)
            Martingale values (max over grid) after each p-value.
        """
        p_values = np.asarray(p_values, dtype=float)
        p_values = np.clip(p_values, 1e-15, 1.0)

        values = np.zeros(len(p_values))

        for i, p in enumerate(p_values):
            # Update all martingales in the grid
            for j, eps in enumerate(self.epsilon_grid):
                bet = eps * p ** (eps - 1)
                self.grid_values_[j] *= bet

            # Take the max across the grid
            max_val = np.max(self.grid_values_)
            values[i] = max_val
            self.martingale_values_.append(max_val)

        self.current_value_ = values[-1] if len(values) > 0 else self.current_value_
        return values

    def reset(self) -> None:
        """Reset the martingale to its initial state."""
        self.grid_values_ = np.ones(len(self.epsilon_grid))
        self.martingale_values_ = [1.0]
        self.current_value_ = 1.0

    def exceeds_threshold(self, threshold: float = 100.0) -> bool:
        """
        Check if the martingale has exceeded a threshold.

        Parameters
        ----------
        threshold : float, default=100.0
            Threshold value. ``P(exceed) <= 1/threshold`` under
            exchangeability.

        Returns
        -------
        bool
            True if the martingale ever exceeded the threshold.
        """
        return max(self.martingale_values_) >= threshold

    def best_epsilon(self) -> float:
        """
        Return the epsilon value with the highest current martingale.

        Returns
        -------
        float
            The epsilon value currently producing the largest martingale.
        """
        best_idx = np.argmax(self.grid_values_)
        return float(self.epsilon_grid[best_idx])


class ExchangeabilityTest(BaseEstimator):
    """
    Test the exchangeability assumption using conformal martingales.

    This class provides a high-level interface for testing whether the
    exchangeability assumption (required by conformal prediction) holds
    for a given dataset. It combines p-value computation with martingale
    testing.

    Parameters
    ----------
    method : {'power', 'simple_jumper'}, default='simple_jumper'
        Martingale method:

        - ``'power'``: Fixed-epsilon power martingale
        - ``'simple_jumper'``: Adaptive grid-based martingale (recommended)

    epsilon : float, default=0.92
        Power parameter for the ``'power'`` method. Ignored for
        ``'simple_jumper'``.

    threshold : float, default=100.0
        Rejection threshold. The probability of exceeding this under
        exchangeability is at most ``1/threshold``:

        - 20: ~5% significance
        - 100: ~1% significance
        - 1000: ~0.1% significance

    Attributes
    ----------
    martingale_ : PowerMartingale or SimpleJumper
        The underlying martingale object.
    p_values_ : np.ndarray
        Computed p-values from the last ``test()`` call.
    rejected_ : bool
        Whether exchangeability was rejected.
    max_martingale_ : float
        Maximum martingale value observed.

    Examples
    --------
    >>> from conformalpy.diagnostics import ExchangeabilityTest
    >>> from conformalpy.regressor import ConformalRegressor
    >>> from sklearn.ensemble import RandomForestRegressor
    >>>
    >>> # Train and calibrate
    >>> model = RandomForestRegressor().fit(X_train, y_train)
    >>> cr = ConformalRegressor(model=model, alpha=0.1)
    >>> cr.calibrate(X_calib, y_calib)
    >>>
    >>> # Test exchangeability on test data
    >>> et = ExchangeabilityTest(method='simple_jumper', threshold=100)
    >>> result = et.test(cr.calibration_scores_, test_scores)
    >>> print(f"Exchangeability rejected: {result['rejected']}")
    >>> print(f"Max martingale: {result['max_martingale']:.2f}")

    Notes
    -----
    **Interpretation:**

    - If the martingale stays near 1: No evidence against exchangeability
    - If the martingale grows large: Evidence of distribution shift or
      non-exchangeability
    - The significance level is exactly ``1/threshold`` (Ville's inequality)

    **When to use:**

    - Before deploying a conformal predictor to new data
    - Monitoring production conformal predictions for data drift
    - Validating that calibration and test data come from the same distribution
    - Detecting covariate shift or concept drift

    References
    ----------
    Vovk, V., Nouretdinov, I., & Gammerman, A. (2003).
    "Testing Exchangeability On-Line." Proceedings of the 20th ICML.

    See Also
    --------
    PowerMartingale : Fixed-epsilon power martingale.
    SimpleJumper : Adaptive grid-based martingale.
    compute_conformal_p_values : Compute p-values from nonconformity scores.
    """

    def __init__(
        self,
        method: Literal["power", "simple_jumper"] = "simple_jumper",
        epsilon: float = 0.92,
        threshold: float = 100.0,
    ):
        self.method = method
        self.epsilon = epsilon
        self.threshold = threshold

    def _create_martingale(self) -> Union[PowerMartingale, SimpleJumper]:
        """Create the appropriate martingale instance."""
        if self.method == "power":
            return PowerMartingale(epsilon=self.epsilon)
        elif self.method == "simple_jumper":
            return SimpleJumper()
        else:
            raise ValueError(f"method must be 'power' or 'simple_jumper', got '{self.method}'")

    def test(
        self,
        calibration_scores: np.ndarray,
        test_scores: np.ndarray,
        *,
        random_state: Optional[int] = None,
    ) -> dict:
        """
        Test exchangeability between calibration and test scores.

        Computes conformal p-values for the test scores and runs
        the martingale test.

        Parameters
        ----------
        calibration_scores : array-like of shape (n_calib,)
            Nonconformity scores from calibration data.

        test_scores : array-like of shape (n_test,)
            Nonconformity scores from test data.

        random_state : int or None, default=None
            Controls randomization for p-value computation.

        Returns
        -------
        result : dict
            Dictionary with keys:

            - ``'rejected'`` (bool): Whether exchangeability is rejected
            - ``'max_martingale'`` (float): Maximum martingale value
            - ``'p_values'`` (ndarray): Computed conformal p-values
            - ``'martingale_values'`` (ndarray): Running martingale values
            - ``'threshold'`` (float): Rejection threshold used
            - ``'significance'`` (float): Significance level (1/threshold)
        """
        calibration_scores = np.asarray(calibration_scores)
        test_scores = np.asarray(test_scores)

        # Compute p-values
        p_values = compute_conformal_p_values(calibration_scores, test_scores, random_state=random_state)

        # Run martingale
        martingale = self._create_martingale()
        martingale.update(p_values)

        # Store results
        self.martingale_ = martingale
        self.p_values_ = p_values
        self.max_martingale_ = float(max(martingale.martingale_values_))
        self.rejected_ = self.max_martingale_ >= self.threshold

        return {
            "rejected": self.rejected_,
            "max_martingale": self.max_martingale_,
            "p_values": p_values,
            "martingale_values": np.array(martingale.martingale_values_[1:]),
            "threshold": self.threshold,
            "significance": 1.0 / self.threshold,
        }

    def test_from_p_values(self, p_values: np.ndarray) -> dict:
        """
        Test exchangeability directly from p-values.

        Use this when you already have conformal p-values (e.g., from
        a conformal predictor's ``calibrate()`` output).

        Parameters
        ----------
        p_values : array-like of shape (n_samples,)
            Conformal p-values in (0, 1].

        Returns
        -------
        result : dict
            Same format as ``test()``.
        """
        p_values = np.asarray(p_values)

        martingale = self._create_martingale()
        martingale.update(p_values)

        self.martingale_ = martingale
        self.p_values_ = p_values
        self.max_martingale_ = float(max(martingale.martingale_values_))
        self.rejected_ = self.max_martingale_ >= self.threshold

        return {
            "rejected": self.rejected_,
            "max_martingale": self.max_martingale_,
            "p_values": p_values,
            "martingale_values": np.array(martingale.martingale_values_[1:]),
            "threshold": self.threshold,
            "significance": 1.0 / self.threshold,
        }
