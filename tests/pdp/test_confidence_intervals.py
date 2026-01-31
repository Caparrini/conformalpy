"""Tests for confidence interval computation functions."""

import numpy as np
import pytest

from conformalpy.pdp import (
    bootstrap_pdp_ci,
    pointwise_binomial_ci,
    compute_pdp_with_ci,
    multi_feature_pdp_with_ci,
)


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)
    n = 300

    feature = np.random.randn(n)
    prediction_sets = []
    for f in feature:
        if f > 0.3:
            prediction_sets.append({0})
        elif f < -0.3:
            prediction_sets.append({1})
        else:
            prediction_sets.append({0, 1})

    y_true = (feature > 0).astype(int)

    return feature, prediction_sets, y_true


class TestBootstrapPdpCi:
    """Tests for bootstrap confidence intervals."""

    def test_output_structure(self, sample_data):
        """Test that output has all expected keys."""
        feature, pred_sets, y_true = sample_data

        result = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=20,  # Small for speed
            n_grid=15
        )

        # Check point estimates
        assert "grid" in result
        assert "SC" in result
        assert "SI" in result
        assert "TS0" in result
        assert "TS1" in result
        assert "Empty" in result

        # Check CI bounds
        assert "SC_lower" in result
        assert "SC_upper" in result
        assert "SI_lower" in result
        assert "SI_upper" in result

        # Check std
        assert "SC_std" in result

        # Check metadata
        assert result["n_bootstrap"] == 20
        assert result["confidence_level"] == 0.95

    def test_ci_bounds_valid(self, sample_data):
        """Test that CI bounds are valid (lower <= mean <= upper)."""
        feature, pred_sets, y_true = sample_data

        result = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=30,
            n_grid=15
        )

        for outcome in ["SC", "SI", "TS0", "TS1", "Empty"]:
            lower = result[f"{outcome}_lower"]
            mean = result[outcome]
            upper = result[f"{outcome}_upper"]

            # Lower should be <= mean <= upper (with small tolerance)
            assert np.all(lower <= mean + 0.01)
            assert np.all(mean <= upper + 0.01)

    def test_ci_bounds_between_0_and_1(self, sample_data):
        """Test that CI bounds are between 0 and 1."""
        feature, pred_sets, y_true = sample_data

        result = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=20,
            n_grid=15
        )

        for outcome in ["SC", "SI", "TS0", "TS1"]:
            lower = result[f"{outcome}_lower"]
            upper = result[f"{outcome}_upper"]

            assert np.all(lower >= -0.01)  # Small tolerance
            assert np.all(upper <= 1.01)

    def test_wider_ci_with_lower_confidence(self, sample_data):
        """Test that higher confidence level gives wider CI."""
        feature, pred_sets, y_true = sample_data

        result_80 = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=100,
            confidence_level=0.80,
            n_grid=15,
            random_state=42,
            method="binned"  # Use binned to avoid smoothing artifacts
        )

        result_95 = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=100,
            confidence_level=0.95,
            n_grid=15,
            random_state=42,
            method="binned"
        )

        # 95% CI should be wider than 80% CI (or at least not narrower)
        width_80 = result_80["SC_upper"] - result_80["SC_lower"]
        width_95 = result_95["SC_upper"] - result_95["SC_lower"]

        # Use mean width, allowing for some noise
        assert np.mean(width_95) >= np.mean(width_80) - 0.01

    def test_reproducibility_with_seed(self, sample_data):
        """Test that same seed gives same results."""
        feature, pred_sets, y_true = sample_data

        result1 = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=30,
            n_grid=15,
            random_state=123
        )

        result2 = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=30,
            n_grid=15,
            random_state=123
        )

        np.testing.assert_array_equal(result1["SC"], result2["SC"])
        np.testing.assert_array_equal(result1["SC_lower"], result2["SC_lower"])

    def test_bootstrap_proportions_sum_to_one(self, sample_data):
        """Test that bootstrap PDP proportions sum to 1 at each grid point.

        The smoothed PDP used internally must be normalized after smoothing
        to ensure the stacked area plots correctly reach 1.0.
        """
        feature, pred_sets, y_true = sample_data

        result = bootstrap_pdp_ci(
            feature, pred_sets, y_true,
            n_bootstrap=30,
            n_grid=20,
            random_state=42
        )

        total = (
            result["SC"] + result["SI"] + result["TS0"] +
            result["TS1"] + result["Empty"]
        )

        # Should sum to exactly 1 at every grid point
        np.testing.assert_allclose(total, 1.0, rtol=1e-10)


class TestPointwiseBinomialCi:
    """Tests for analytical binomial confidence intervals."""

    def test_output_structure(self, sample_data):
        """Test output structure."""
        feature, pred_sets, y_true = sample_data

        result = pointwise_binomial_ci(
            feature, pred_sets, y_true,
            n_grid=15
        )

        assert "grid" in result
        assert "SC" in result
        assert "SC_lower" in result
        assert "SC_upper" in result

    def test_wilson_method(self, sample_data):
        """Test Wilson score interval."""
        feature, pred_sets, y_true = sample_data

        result = pointwise_binomial_ci(
            feature, pred_sets, y_true,
            method="wilson",
            n_grid=15
        )

        assert "binomial_wilson" in result["method"]

    def test_normal_method(self, sample_data):
        """Test normal approximation."""
        feature, pred_sets, y_true = sample_data

        result = pointwise_binomial_ci(
            feature, pred_sets, y_true,
            method="normal",
            n_grid=15
        )

        assert "binomial_normal" in result["method"]

    def test_ci_within_bounds(self, sample_data):
        """Test that binomial CI is within [0, 1]."""
        feature, pred_sets, y_true = sample_data

        result = pointwise_binomial_ci(
            feature, pred_sets, y_true,
            n_grid=15
        )

        for outcome in ["SC", "SI"]:
            lower = result[f"{outcome}_lower"]
            upper = result[f"{outcome}_upper"]

            # Mask NaN values
            valid = ~np.isnan(lower)
            assert np.all(lower[valid] >= 0)
            assert np.all(upper[valid] <= 1)


class TestComputePdpWithCi:
    """Tests for the convenience wrapper."""

    def test_bootstrap_method(self, sample_data):
        """Test bootstrap method through wrapper."""
        feature, pred_sets, y_true = sample_data

        result = compute_pdp_with_ci(
            feature, pred_sets, y_true,
            method="bootstrap",
            n_bootstrap=20,
            n_grid=15
        )

        assert "SC_lower" in result
        assert "n_bootstrap" in result

    def test_binomial_method(self, sample_data):
        """Test binomial method through wrapper."""
        feature, pred_sets, y_true = sample_data

        result = compute_pdp_with_ci(
            feature, pred_sets, y_true,
            method="binomial",
            n_grid=15
        )

        assert "SC_lower" in result
        assert "binomial" in result["method"]

    def test_invalid_method_raises_error(self, sample_data):
        """Test that invalid method raises error."""
        feature, pred_sets, y_true = sample_data

        with pytest.raises(ValueError, match="Unknown method"):
            compute_pdp_with_ci(
                feature, pred_sets, y_true,
                method="invalid_method"
            )


class TestMultiFeaturePdpWithCi:
    """Tests for multi-feature PDP with CI."""

    def test_multiple_features(self):
        """Test computing PDPs with CI for multiple features."""
        np.random.seed(42)
        n = 150
        X = np.random.randn(n, 2)
        feature_names = ["Feature1", "Feature2"]

        pred_sets = [{0} if X[i, 0] > 0 else {0, 1} for i in range(n)]
        y_true = np.random.randint(0, 2, n)

        result = multi_feature_pdp_with_ci(
            X, feature_names, pred_sets, y_true,
            n_bootstrap=15,
            n_grid=10
        )

        assert "Feature1" in result
        assert "Feature2" in result
        assert "SC_lower" in result["Feature1"]
        assert result["Feature1"]["feature_name"] == "Feature1"

    def test_reproducibility(self):
        """Test reproducibility with random state."""
        np.random.seed(42)
        n = 100
        X = np.random.randn(n, 2)
        feature_names = ["F1", "F2"]
        pred_sets = [{0}] * n
        y_true = np.zeros(n, dtype=int)

        result1 = multi_feature_pdp_with_ci(
            X, feature_names, pred_sets, y_true,
            n_bootstrap=10,
            n_grid=10,
            random_state=99
        )

        result2 = multi_feature_pdp_with_ci(
            X, feature_names, pred_sets, y_true,
            n_bootstrap=10,
            n_grid=10,
            random_state=99
        )

        np.testing.assert_array_equal(result1["F1"]["SC"], result2["F1"]["SC"])
