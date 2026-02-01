# File: tests/regressor/test_conformal_regressor.py
"""
Tests for ConformalRegressor.

These tests verify the core functionality of conformal prediction for regression:
- Coverage guarantees
- Interval validity
- sklearn compatibility
- Different alpha values
"""
import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def regression_data():
    """Generate synthetic regression data."""
    X, y = make_regression(
        n_samples=2000,
        n_features=10,
        noise=10,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
    }


@pytest.fixture
def fitted_model(regression_data):
    """Return a fitted regression model."""
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(regression_data["X_train"], regression_data["y_train"])
    return model


@pytest.fixture
def conformal_regressor(fitted_model):
    """Return a calibrated ConformalRegressor."""
    from conformalpy.regressor import ConformalRegressor

    cr = ConformalRegressor(model=fitted_model, alpha=0.1)
    return cr


# =============================================================================
# Test: Basic Initialization
# =============================================================================


class TestConformalRegressorInit:
    """Tests for ConformalRegressor initialization."""

    def test_init_with_model(self, fitted_model):
        """Should initialize with a fitted model."""
        from conformalpy.regressor import ConformalRegressor

        cr = ConformalRegressor(model=fitted_model, alpha=0.1)

        assert cr.model is fitted_model
        assert cr.alpha == 0.1

    def test_init_default_alpha(self, fitted_model):
        """Default alpha should be 0.1."""
        from conformalpy.regressor import ConformalRegressor

        cr = ConformalRegressor(model=fitted_model)

        assert cr.alpha == 0.1

    def test_init_invalid_alpha_raises(self, fitted_model):
        """Should raise error for invalid alpha."""
        from conformalpy.regressor import ConformalRegressor

        with pytest.raises(ValueError):
            ConformalRegressor(model=fitted_model, alpha=0.0)

        with pytest.raises(ValueError):
            ConformalRegressor(model=fitted_model, alpha=1.0)

        with pytest.raises(ValueError):
            ConformalRegressor(model=fitted_model, alpha=-0.1)

    def test_init_model_must_have_predict(self):
        """Should raise error if model doesn't have predict method."""
        from conformalpy.regressor import ConformalRegressor

        class NoPredict:
            pass

        with pytest.raises(ValueError, match="predict"):
            ConformalRegressor(model=NoPredict(), alpha=0.1)


# =============================================================================
# Test: Calibration
# =============================================================================


class TestCalibration:
    """Tests for calibration functionality."""

    def test_calibrate_sets_qhat(self, conformal_regressor, regression_data):
        """Calibration should set qhat_ attribute."""
        from conformalpy.regressor import ConformalRegressor

        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(cr, "qhat_")
        assert cr.qhat_ > 0

    def test_calibrate_returns_scores(self, conformal_regressor, regression_data):
        """Calibration should return nonconformity scores."""
        cr = conformal_regressor
        scores = cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert scores is not None
        assert len(scores) == len(regression_data["y_calib"])

    def test_calibrate_before_predict_required(self, conformal_regressor, regression_data):
        """Should raise error if predict_interval called before calibrate."""
        from conformalpy.regressor import ConformalRegressor

        cr = conformal_regressor

        with pytest.raises(ValueError, match="calibrat"):
            cr.predict_interval(regression_data["X_test"])

    def test_fit_alias_for_calibrate(self, conformal_regressor, regression_data):
        """fit() should be an alias for calibrate()."""
        cr = conformal_regressor
        cr.fit(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(cr, "qhat_")


# =============================================================================
# Test: Coverage Guarantee
# =============================================================================


class TestCoverageGuarantee:
    """Tests for the coverage guarantee."""

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_guarantee(self, fitted_model, regression_data, alpha):
        """Coverage should be >= 1 - alpha on test data."""
        from conformalpy.regressor import ConformalRegressor

        cr = ConformalRegressor(model=fitted_model, alpha=alpha)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cr.predict_interval(regression_data["X_test"])
        y_test = regression_data["y_test"]

        # Check coverage
        covered = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        coverage = np.mean(covered)

        # Allow small tolerance for finite sample effects
        assert coverage >= 1 - alpha - 0.05, f"Coverage {coverage:.3f} < {1-alpha-0.05:.3f}"

    def test_coverage_with_linear_model(self, regression_data):
        """Coverage should hold for linear models too."""
        from conformalpy.regressor import ConformalRegressor

        model = LinearRegression()
        model.fit(regression_data["X_train"], regression_data["y_train"])

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cr.predict_interval(regression_data["X_test"])
        y_test = regression_data["y_test"]

        covered = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        coverage = np.mean(covered)

        assert coverage >= 0.85  # 1 - 0.1 - tolerance


# =============================================================================
# Test: Interval Validity
# =============================================================================


class TestIntervalValidity:
    """Tests for interval validity."""

    def test_lower_less_than_upper(self, conformal_regressor, regression_data):
        """lower <= upper for all samples."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cr.predict_interval(regression_data["X_test"])

        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_intervals_centered_on_prediction(self, conformal_regressor, regression_data):
        """Intervals should be centered on point predictions (for split conformal)."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cr.predict_interval(regression_data["X_test"])
        predictions = cr.predict(regression_data["X_test"])

        midpoints = (intervals[:, 0] + intervals[:, 1]) / 2

        np.testing.assert_array_almost_equal(predictions, midpoints)

    def test_interval_shape(self, conformal_regressor, regression_data):
        """Intervals should have shape (n_samples, 2)."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cr.predict_interval(regression_data["X_test"])

        assert intervals.shape == (len(regression_data["X_test"]), 2)


# =============================================================================
# Test: Alpha Effects
# =============================================================================


class TestAlphaEffects:
    """Tests for how alpha affects intervals."""

    def test_narrower_intervals_higher_alpha(self, fitted_model, regression_data):
        """alpha=0.2 should produce narrower intervals than alpha=0.05."""
        from conformalpy.regressor import ConformalRegressor

        cr_low = ConformalRegressor(model=fitted_model, alpha=0.05)
        cr_low.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        intervals_low = cr_low.predict_interval(regression_data["X_test"])
        widths_low = intervals_low[:, 1] - intervals_low[:, 0]

        cr_high = ConformalRegressor(model=fitted_model, alpha=0.20)
        cr_high.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        intervals_high = cr_high.predict_interval(regression_data["X_test"])
        widths_high = intervals_high[:, 1] - intervals_high[:, 0]

        assert np.mean(widths_high) < np.mean(widths_low)

    def test_qhat_decreases_with_alpha(self, fitted_model, regression_data):
        """qhat should decrease as alpha increases."""
        from conformalpy.regressor import ConformalRegressor

        qhats = []
        for alpha in [0.05, 0.10, 0.15, 0.20]:
            cr = ConformalRegressor(model=fitted_model, alpha=alpha)
            cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])
            qhats.append(cr.qhat_)

        # qhat should be monotonically decreasing
        for i in range(len(qhats) - 1):
            assert qhats[i] >= qhats[i + 1]


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================


class TestSklearnCompatibility:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, fitted_model):
        """get_params should return initialization parameters."""
        from conformalpy.regressor import ConformalRegressor

        cr = ConformalRegressor(model=fitted_model, alpha=0.15)
        params = cr.get_params()

        assert "model" in params
        assert "alpha" in params
        assert params["alpha"] == 0.15

    def test_set_params(self, fitted_model):
        """set_params should update parameters."""
        from conformalpy.regressor import ConformalRegressor

        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        cr.set_params(alpha=0.2)

        assert cr.alpha == 0.2

    def test_score_returns_coverage(self, conformal_regressor, regression_data):
        """score() should return coverage on test data."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        score = cr.score(regression_data["X_test"], regression_data["y_test"])

        assert 0 <= score <= 1

    def test_predict_returns_point_predictions(self, conformal_regressor, regression_data):
        """predict() should return point predictions from base model."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        predictions = cr.predict(regression_data["X_test"])
        expected = cr.model.predict(regression_data["X_test"])

        np.testing.assert_array_equal(predictions, expected)

    def test_works_in_pipeline(self, regression_data):
        """Should work in sklearn Pipeline (after base model is fitted)."""
        from conformalpy.regressor import ConformalRegressor

        # First fit the base model
        base_model = Ridge()
        base_model.fit(regression_data["X_train"], regression_data["y_train"])

        # Create conformal regressor
        cr = ConformalRegressor(model=base_model, alpha=0.1)
        cr.fit(regression_data["X_calib"], regression_data["y_calib"])

        # Should work
        score = cr.score(regression_data["X_test"], regression_data["y_test"])
        assert score >= 0


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_calibration_sample(self, fitted_model):
        """Should handle single calibration sample (edge case)."""
        from conformalpy.regressor import ConformalRegressor

        X_calib = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
        y_calib = np.array([1.0])

        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        cr.calibrate(X_calib, y_calib)

        assert cr.qhat_ is not None

    def test_single_test_sample(self, conformal_regressor, regression_data):
        """Should handle single test sample."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_single = regression_data["X_test"][:1]
        intervals = cr.predict_interval(X_single)

        assert intervals.shape == (1, 2)

    def test_perfect_model(self):
        """Should handle perfect predictions (zero residuals)."""
        from conformalpy.regressor import ConformalRegressor

        # Create data where model is perfect
        X = np.random.randn(100, 5)
        y = np.sum(X, axis=1)  # y = sum of features

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4)
        X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5)

        # Use a model that can fit perfectly (enough trees)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(X_calib, y_calib)

        intervals = cr.predict_interval(X_test)

        # Intervals should still be valid
        assert np.all(intervals[:, 0] <= intervals[:, 1])


# =============================================================================
# Test: Attributes After Calibration
# =============================================================================


class TestCalibratedAttributes:
    """Tests for attributes set after calibration."""

    def test_qhat_attribute(self, conformal_regressor, regression_data):
        """qhat_ should be set after calibration."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(cr, "qhat_")
        assert isinstance(cr.qhat_, (int, float, np.floating))

    def test_calibration_scores_stored(self, conformal_regressor, regression_data):
        """Calibration scores should be accessible."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # Check if scores are stored (implementation detail)
        assert hasattr(cr, "_calibration_scores") or hasattr(cr, "calibration_scores_")

    def test_n_calib_samples(self, conformal_regressor, regression_data):
        """Should track number of calibration samples."""
        cr = conformal_regressor
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # Implementation may vary, but we should be able to infer n_calib
        assert hasattr(cr, "n_calib_") or hasattr(cr, "_calibration_scores")
