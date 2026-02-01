# File: tests/nonconformity/test_regression_scores.py
"""
Tests for regression nonconformity score functions.

These functions compute nonconformity scores for conformal regression:
- absolute_residual: |y - y_pred| (standard)
- signed_residual: y - y_pred (for asymmetric intervals)
- normalized_residual: |y - y_pred| / sigma
- gamma_residual: |y - y_pred| / y_pred (for proportional errors)
"""
import numpy as np
import pytest


# =============================================================================
# Test: absolute_residual
# =============================================================================


class TestAbsoluteResidual:
    """Tests for absolute_residual score function."""

    def test_basic_computation(self):
        """Should compute |y - y_pred|."""
        from conformalpy.nonconformity.regression import absolute_residual

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.5, 4.0])

        scores = absolute_residual(y_true, y_pred)

        expected = np.array([0.5, 0.5, 1.0])
        np.testing.assert_array_almost_equal(scores, expected)

    def test_all_positive(self):
        """Scores should always be non-negative."""
        from conformalpy.nonconformity.regression import absolute_residual

        y_true = np.array([-1.0, 0.0, 1.0])
        y_pred = np.array([1.0, -1.0, 0.0])

        scores = absolute_residual(y_true, y_pred)

        assert np.all(scores >= 0)

    def test_perfect_predictions(self):
        """Perfect predictions should give zero scores."""
        from conformalpy.nonconformity.regression import absolute_residual

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])

        scores = absolute_residual(y_true, y_pred)

        np.testing.assert_array_almost_equal(scores, np.zeros(3))

    def test_accepts_lists(self):
        """Should accept lists and convert to arrays."""
        from conformalpy.nonconformity.regression import absolute_residual

        y_true = [1.0, 2.0]
        y_pred = [1.5, 2.5]

        scores = absolute_residual(y_true, y_pred)

        assert isinstance(scores, np.ndarray)


# =============================================================================
# Test: signed_residual
# =============================================================================


class TestSignedResidual:
    """Tests for signed_residual score function."""

    def test_basic_computation(self):
        """Should compute y - y_pred."""
        from conformalpy.nonconformity.regression import signed_residual

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.5, 4.0])

        scores = signed_residual(y_true, y_pred)

        expected = np.array([-0.5, 0.5, -1.0])
        np.testing.assert_array_almost_equal(scores, expected)

    def test_can_be_negative(self):
        """Signed residuals can be negative."""
        from conformalpy.nonconformity.regression import signed_residual

        y_true = np.array([1.0])
        y_pred = np.array([2.0])

        scores = signed_residual(y_true, y_pred)

        assert scores[0] < 0

    def test_can_be_positive(self):
        """Signed residuals can be positive."""
        from conformalpy.nonconformity.regression import signed_residual

        y_true = np.array([2.0])
        y_pred = np.array([1.0])

        scores = signed_residual(y_true, y_pred)

        assert scores[0] > 0


# =============================================================================
# Test: normalized_residual
# =============================================================================


class TestNormalizedResidual:
    """Tests for normalized_residual score function."""

    def test_basic_computation(self):
        """Should compute |y - y_pred| / sigma."""
        from conformalpy.nonconformity.regression import normalized_residual

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.5, 4.0])
        sigma = np.array([0.5, 1.0, 2.0])

        scores = normalized_residual(y_true, y_pred, sigma)

        expected = np.array([1.0, 0.5, 0.5])  # [0.5/0.5, 0.5/1.0, 1.0/2.0]
        np.testing.assert_array_almost_equal(scores, expected)

    def test_handles_small_sigma(self):
        """Should handle small sigma values with minimum clipping."""
        from conformalpy.nonconformity.regression import normalized_residual

        y_true = np.array([1.0])
        y_pred = np.array([1.5])
        sigma = np.array([0.0])  # Zero sigma

        # Should not raise error, clips to minimum
        scores = normalized_residual(y_true, y_pred, sigma, sigma_min=0.1)

        assert np.isfinite(scores[0])

    def test_all_positive(self):
        """Normalized scores should always be non-negative."""
        from conformalpy.nonconformity.regression import normalized_residual

        y_true = np.array([-1.0, 0.0, 1.0])
        y_pred = np.array([1.0, -1.0, 0.0])
        sigma = np.array([1.0, 1.0, 1.0])

        scores = normalized_residual(y_true, y_pred, sigma)

        assert np.all(scores >= 0)


# =============================================================================
# Test: gamma_residual (proportional error)
# =============================================================================


class TestGammaResidual:
    """Tests for gamma_residual score function."""

    def test_basic_computation(self):
        """Should compute |y - y_pred| / |y_pred|."""
        from conformalpy.nonconformity.regression import gamma_residual

        y_true = np.array([11.0, 22.0, 30.0])
        y_pred = np.array([10.0, 20.0, 25.0])

        scores = gamma_residual(y_true, y_pred)

        expected = np.array([0.1, 0.1, 0.2])  # [1/10, 2/20, 5/25]
        np.testing.assert_array_almost_equal(scores, expected)

    def test_handles_small_predictions(self):
        """Should handle small predictions with minimum clipping."""
        from conformalpy.nonconformity.regression import gamma_residual

        y_true = np.array([1.0])
        y_pred = np.array([0.0])  # Zero prediction

        # Should not raise error, clips to minimum
        scores = gamma_residual(y_true, y_pred, pred_min=0.1)

        assert np.isfinite(scores[0])

    def test_proportional_error(self):
        """Same percentage error should give same score."""
        from conformalpy.nonconformity.regression import gamma_residual

        y_true = np.array([11.0, 110.0])  # Both 10% over
        y_pred = np.array([10.0, 100.0])

        scores = gamma_residual(y_true, y_pred)

        np.testing.assert_array_almost_equal(scores[0], scores[1])


# =============================================================================
# Test: Utility functions
# =============================================================================


class TestQuantileFromScores:
    """Tests for quantile computation utility."""

    def test_basic_quantile(self):
        """Should compute correct quantile for coverage."""
        from conformalpy.nonconformity.regression import compute_conformal_quantile

        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        alpha = 0.2  # Want 80% coverage

        qhat = compute_conformal_quantile(scores, alpha)

        # With n=5, quantile level = ceil(6*0.8)/5 = ceil(4.8)/5 = 5/5 = 1.0
        assert qhat == 5.0

    def test_finite_sample_correction(self):
        """Should apply finite sample correction."""
        from conformalpy.nonconformity.regression import compute_conformal_quantile

        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        alpha = 0.1

        qhat = compute_conformal_quantile(scores, alpha)

        # Should be >= the 90th percentile
        assert qhat >= np.percentile(scores, 90)
