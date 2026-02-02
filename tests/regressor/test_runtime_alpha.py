# File: tests/regressor/test_runtime_alpha.py
"""
Tests for runtime alpha parameter in regressor predict_interval() methods.

This tests the MAPIE-like feature of specifying alpha at prediction time
without needing to recalibrate.
"""

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from conformalpy.regressor import (
    ConformalRegressor,
    CQR,
    NormalizedConformalRegressor,
)


@pytest.fixture
def regression_data():
    """Create regression data with train/calib/test splits."""
    X, y = make_regression(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        noise=10.0,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    return X_train, X_calib, X_test, y_train, y_calib, y_test


@pytest.fixture
def fitted_conformal_regressor(regression_data):
    """Create a fitted and calibrated ConformalRegressor."""
    X_train, X_calib, X_test, y_train, y_calib, y_test = regression_data
    model = LinearRegression()
    model.fit(X_train, y_train)
    cr = ConformalRegressor(model=model, alpha=0.1)
    cr.calibrate(X_calib, y_calib)
    return cr, X_test, y_test


@pytest.fixture
def fitted_cqr(regression_data):
    """Create a fitted and calibrated CQR."""
    X_train, X_calib, X_test, y_train, y_calib, y_test = regression_data
    model_lower = GradientBoostingRegressor(
        loss="quantile", alpha=0.05, random_state=42, n_estimators=50
    )
    model_upper = GradientBoostingRegressor(
        loss="quantile", alpha=0.95, random_state=42, n_estimators=50
    )
    model_lower.fit(X_train, y_train)
    model_upper.fit(X_train, y_train)
    cqr = CQR(model_lower=model_lower, model_upper=model_upper, alpha=0.1)
    cqr.calibrate(X_calib, y_calib)
    return cqr, X_test, y_test


@pytest.fixture
def fitted_normalized(regression_data):
    """Create a fitted and calibrated NormalizedConformalRegressor."""
    X_train, X_calib, X_test, y_train, y_calib, y_test = regression_data

    # Train main model
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # Train sigma model on absolute residuals
    train_preds = model.predict(X_train)
    abs_residuals = np.abs(y_train - train_preds)
    sigma_model = RandomForestRegressor(n_estimators=50, random_state=42)
    sigma_model.fit(X_train, abs_residuals)

    ncr = NormalizedConformalRegressor(model=model, sigma_model=sigma_model, alpha=0.1)
    ncr.calibrate(X_calib, y_calib)
    return ncr, X_test, y_test


class TestConformalRegressorRuntimeAlpha:
    """Test runtime alpha for ConformalRegressor."""

    def test_default_alpha_returns_2d(self, fitted_conformal_regressor):
        """Default alpha should return (n_samples, 2)."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals = cr.predict_interval(X_test)

        assert isinstance(intervals, np.ndarray)
        assert intervals.shape == (len(X_test), 2)

    def test_scalar_alpha_returns_2d(self, fitted_conformal_regressor):
        """Scalar alpha should return (n_samples, 2)."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals = cr.predict_interval(X_test, alpha=0.05)

        assert intervals.shape == (len(X_test), 2)

    def test_array_alpha_returns_3d(self, fitted_conformal_regressor):
        """Array alpha should return (n_samples, 2, n_alphas)."""
        cr, X_test, _ = fitted_conformal_regressor
        alphas = [0.05, 0.1, 0.2]
        intervals = cr.predict_interval(X_test, alpha=alphas)

        assert intervals.shape == (len(X_test), 2, 3)

    def test_smaller_alpha_wider_intervals(self, fitted_conformal_regressor):
        """Smaller alpha should produce wider intervals."""
        cr, X_test, _ = fitted_conformal_regressor

        intervals_strict = cr.predict_interval(X_test, alpha=0.05)
        intervals_loose = cr.predict_interval(X_test, alpha=0.20)

        widths_strict = intervals_strict[:, 1] - intervals_strict[:, 0]
        widths_loose = intervals_loose[:, 1] - intervals_loose[:, 0]

        # Stricter alpha -> wider intervals
        assert np.all(widths_strict >= widths_loose - 1e-10)

    def test_width_ordering_multiple_alphas(self, fitted_conformal_regressor):
        """Interval width should decrease as alpha increases."""
        cr, X_test, _ = fitted_conformal_regressor
        alphas = [0.05, 0.1, 0.2]
        intervals = cr.predict_interval(X_test, alpha=alphas)

        widths = intervals[:, 1, :] - intervals[:, 0, :]  # (n_samples, n_alphas)

        # Width should decrease as alpha increases
        assert np.all(widths[:, 0] >= widths[:, 1] - 1e-10)
        assert np.all(widths[:, 1] >= widths[:, 2] - 1e-10)

    def test_coverage_ordering(self, fitted_conformal_regressor):
        """Coverage should decrease as alpha increases."""
        cr, X_test, y_test = fitted_conformal_regressor
        alphas = [0.05, 0.1, 0.2]
        intervals = cr.predict_interval(X_test, alpha=alphas)

        coverages = []
        for a_idx in range(len(alphas)):
            covered = (y_test >= intervals[:, 0, a_idx]) & (y_test <= intervals[:, 1, a_idx])
            coverages.append(np.mean(covered))

        # Coverage should generally decrease as alpha increases
        for i in range(len(coverages) - 1):
            assert coverages[i] >= coverages[i + 1] - 0.05


class TestConformalRegressorAlphaConsistency:
    """Test that runtime alpha matches separate calibration."""

    def test_predict_alpha_matches_init_alpha(self, regression_data):
        """predict_interval(alpha=x) should match ConformalRegressor(alpha=x)."""
        X_train, X_calib, X_test, y_train, y_calib, _ = regression_data

        model = LinearRegression()
        model.fit(X_train, y_train)

        for alpha in [0.05, 0.1, 0.15, 0.2]:
            # Method 1: Set alpha at init
            cr1 = ConformalRegressor(model=model, alpha=alpha)
            cr1.calibrate(X_calib, y_calib)
            intervals1 = cr1.predict_interval(X_test)

            # Method 2: Different init alpha, override at predict
            cr2 = ConformalRegressor(model=model, alpha=0.5)
            cr2.calibrate(X_calib, y_calib)
            intervals2 = cr2.predict_interval(X_test, alpha=alpha)

            np.testing.assert_array_almost_equal(intervals1, intervals2)


class TestCQRRuntimeAlpha:
    """Test runtime alpha for CQR."""

    def test_default_alpha_returns_2d(self, fitted_cqr):
        """Default alpha should return (n_samples, 2)."""
        cqr, X_test, _ = fitted_cqr
        intervals = cqr.predict_interval(X_test)

        assert intervals.shape == (len(X_test), 2)

    def test_array_alpha_returns_3d(self, fitted_cqr):
        """Array alpha should return (n_samples, 2, n_alphas)."""
        cqr, X_test, _ = fitted_cqr
        alphas = [0.05, 0.1, 0.2]
        intervals = cqr.predict_interval(X_test, alpha=alphas)

        assert intervals.shape == (len(X_test), 2, 3)

    def test_width_ordering_multiple_alphas(self, fitted_cqr):
        """Interval width should decrease as alpha increases."""
        cqr, X_test, _ = fitted_cqr
        alphas = [0.05, 0.1, 0.2]
        intervals = cqr.predict_interval(X_test, alpha=alphas)

        widths = intervals[:, 1, :] - intervals[:, 0, :]

        # Check average width ordering (per-sample may vary due to adaptive nature)
        avg_widths = widths.mean(axis=0)
        assert avg_widths[0] >= avg_widths[1] - 0.1
        assert avg_widths[1] >= avg_widths[2] - 0.1

    def test_scalar_alpha_override(self, fitted_cqr):
        """Scalar alpha should override init alpha."""
        cqr, X_test, _ = fitted_cqr

        intervals_default = cqr.predict_interval(X_test)
        intervals_override = cqr.predict_interval(X_test, alpha=0.05)

        # Different alphas should generally produce different widths
        width_default = np.mean(intervals_default[:, 1] - intervals_default[:, 0])
        width_override = np.mean(intervals_override[:, 1] - intervals_override[:, 0])

        # Stricter alpha should give wider intervals
        assert width_override >= width_default


class TestNormalizedConformalRuntimeAlpha:
    """Test runtime alpha for NormalizedConformalRegressor."""

    def test_default_alpha_returns_2d(self, fitted_normalized):
        """Default alpha should return (n_samples, 2)."""
        ncr, X_test, _ = fitted_normalized
        intervals = ncr.predict_interval(X_test)

        assert intervals.shape == (len(X_test), 2)

    def test_array_alpha_returns_3d(self, fitted_normalized):
        """Array alpha should return (n_samples, 2, n_alphas)."""
        ncr, X_test, _ = fitted_normalized
        alphas = [0.05, 0.1, 0.2]
        intervals = ncr.predict_interval(X_test, alpha=alphas)

        assert intervals.shape == (len(X_test), 2, 3)

    def test_width_ordering_multiple_alphas(self, fitted_normalized):
        """Interval width should decrease as alpha increases."""
        ncr, X_test, _ = fitted_normalized
        alphas = [0.05, 0.1, 0.2]
        intervals = ncr.predict_interval(X_test, alpha=alphas)

        widths = intervals[:, 1, :] - intervals[:, 0, :]

        # Check average width ordering
        avg_widths = widths.mean(axis=0)
        assert avg_widths[0] >= avg_widths[1] - 0.1
        assert avg_widths[1] >= avg_widths[2] - 0.1

    def test_adaptive_intervals_preserved(self, fitted_normalized):
        """Adaptive nature of intervals should be preserved with runtime alpha."""
        ncr, X_test, _ = fitted_normalized
        alphas = [0.05, 0.1]
        intervals = ncr.predict_interval(X_test, alpha=alphas)

        # Intervals should vary across samples (adaptive)
        widths_strict = intervals[:, 1, 0] - intervals[:, 0, 0]
        widths_loose = intervals[:, 1, 1] - intervals[:, 0, 1]

        # Both should have variation (not all same width)
        assert np.std(widths_strict) > 0
        assert np.std(widths_loose) > 0


class TestEdgeCases:
    """Test edge cases for runtime alpha in regressors."""

    def test_empty_alpha_list(self, fitted_conformal_regressor):
        """Empty alpha list should return shape with 0 alphas."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals = cr.predict_interval(X_test, alpha=[])

        assert intervals.shape == (len(X_test), 2, 0)

    def test_numpy_array_alpha(self, fitted_conformal_regressor):
        """Alpha as numpy array should work."""
        cr, X_test, _ = fitted_conformal_regressor
        alphas = np.array([0.05, 0.1, 0.2])
        intervals = cr.predict_interval(X_test, alpha=alphas)

        assert intervals.shape == (len(X_test), 2, 3)

    def test_single_element_list_alpha(self, fitted_conformal_regressor):
        """Single element list should return 3D array."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals = cr.predict_interval(X_test, alpha=[0.1])

        assert intervals.shape == (len(X_test), 2, 1)

    def test_very_small_alpha(self, fitted_conformal_regressor):
        """Very small alpha should give very wide intervals."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals_small = cr.predict_interval(X_test, alpha=0.01)
        intervals_normal = cr.predict_interval(X_test, alpha=0.1)

        width_small = np.mean(intervals_small[:, 1] - intervals_small[:, 0])
        width_normal = np.mean(intervals_normal[:, 1] - intervals_normal[:, 0])

        assert width_small >= width_normal

    def test_alpha_near_one(self, fitted_conformal_regressor):
        """Alpha close to 1 should give very narrow intervals."""
        cr, X_test, _ = fitted_conformal_regressor
        intervals = cr.predict_interval(X_test, alpha=0.9)

        widths = intervals[:, 1] - intervals[:, 0]
        # All intervals should be narrow
        assert np.mean(widths) < np.mean(
            cr.predict_interval(X_test, alpha=0.1)[:, 1]
            - cr.predict_interval(X_test, alpha=0.1)[:, 0]
        )


class TestBackwardCompatibility:
    """Test that existing code continues to work."""

    def test_no_alpha_same_as_before(self, regression_data):
        """predict_interval() without alpha should work exactly as before."""
        X_train, X_calib, X_test, y_train, y_calib, _ = regression_data

        model = LinearRegression()
        model.fit(X_train, y_train)

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(X_calib, y_calib)

        # Old-style call
        intervals = cr.predict_interval(X_test)

        # Should return 2D array
        assert isinstance(intervals, np.ndarray)
        assert intervals.ndim == 2
        assert intervals.shape == (len(X_test), 2)

        # Lower should be less than upper
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_score_method_unchanged(self, regression_data):
        """score() method should still work."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = regression_data

        model = LinearRegression()
        model.fit(X_train, y_train)

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(X_calib, y_calib)

        coverage = cr.score(X_test, y_test)

        assert isinstance(coverage, float)
        assert 0 <= coverage <= 1
        # Should achieve approximate coverage
        assert coverage >= 0.85

    def test_cqr_backward_compatible(self, fitted_cqr):
        """CQR should work without alpha parameter."""
        cqr, X_test, y_test = fitted_cqr

        intervals = cqr.predict_interval(X_test)
        assert intervals.shape == (len(X_test), 2)

        coverage = cqr.score(X_test, y_test)
        assert 0 <= coverage <= 1

    def test_normalized_backward_compatible(self, fitted_normalized):
        """NormalizedConformalRegressor should work without alpha parameter."""
        ncr, X_test, y_test = fitted_normalized

        intervals = ncr.predict_interval(X_test)
        assert intervals.shape == (len(X_test), 2)

        coverage = ncr.score(X_test, y_test)
        assert 0 <= coverage <= 1
