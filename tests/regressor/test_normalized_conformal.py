# File: tests/regressor/test_normalized_conformal.py
"""
Tests for Normalized Conformal Prediction.

Normalized CP scales residuals by a local uncertainty estimate,
producing adaptive intervals without requiring quantile regression.
"""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def regression_data():
    """Generate synthetic regression data with heteroscedastic noise."""
    np.random.seed(42)
    n_samples = 2000

    X = np.random.randn(n_samples, 5)
    # Heteroscedastic noise: variance increases with X[:, 0]
    noise_scale = 0.5 + np.abs(X[:, 0])
    y = np.sum(X, axis=1) + noise_scale * np.random.randn(n_samples)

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
def fitted_sigma_model(regression_data):
    """Return a fitted model for predicting residual scale (MAD)."""
    # First fit the main model
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(regression_data["X_train"], regression_data["y_train"])

    # Compute absolute residuals on training data
    train_preds = model.predict(regression_data["X_train"])
    abs_residuals = np.abs(regression_data["y_train"] - train_preds)

    # Fit a model to predict absolute residuals
    sigma_model = RandomForestRegressor(n_estimators=50, random_state=42)
    sigma_model.fit(regression_data["X_train"], abs_residuals)

    return sigma_model


# =============================================================================
# Test: Basic Initialization
# =============================================================================


class TestNormalizedConformalInit:
    """Tests for NormalizedConformalRegressor initialization."""

    def test_init_with_models(self, fitted_model, fitted_sigma_model):
        """Should initialize with mean and sigma models."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )

        assert ncr.model is fitted_model
        assert ncr.sigma_model is fitted_sigma_model
        assert ncr.alpha == 0.1

    def test_init_default_alpha(self, fitted_model, fitted_sigma_model):
        """Default alpha should be 0.1."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model
        )

        assert ncr.alpha == 0.1

    def test_init_invalid_alpha_raises(self, fitted_model, fitted_sigma_model):
        """Should raise error for invalid alpha."""
        from conformalpy.regressor import NormalizedConformalRegressor

        with pytest.raises(ValueError):
            NormalizedConformalRegressor(
                model=fitted_model,
                sigma_model=fitted_sigma_model,
                alpha=0.0
            )

        with pytest.raises(ValueError):
            NormalizedConformalRegressor(
                model=fitted_model,
                sigma_model=fitted_sigma_model,
                alpha=1.0
            )

    def test_init_model_must_have_predict(self, fitted_sigma_model):
        """Should raise error if model doesn't have predict method."""
        from conformalpy.regressor import NormalizedConformalRegressor

        class NoPredict:
            pass

        with pytest.raises(ValueError, match="predict"):
            NormalizedConformalRegressor(
                model=NoPredict(),
                sigma_model=fitted_sigma_model,
                alpha=0.1
            )


# =============================================================================
# Test: Calibration
# =============================================================================


class TestNormalizedConformalCalibration:
    """Tests for calibration functionality."""

    def test_calibrate_sets_qhat(self, fitted_model, fitted_sigma_model, regression_data):
        """Calibration should set qhat_ attribute."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(ncr, "qhat_")
        assert isinstance(ncr.qhat_, (int, float, np.floating))

    def test_calibrate_returns_scores(self, fitted_model, fitted_sigma_model, regression_data):
        """Calibration should return normalized nonconformity scores."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        scores = ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert scores is not None
        assert len(scores) == len(regression_data["y_calib"])

    def test_calibrate_before_predict_required(self, fitted_model, fitted_sigma_model, regression_data):
        """Should raise error if predict_interval called before calibrate."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )

        with pytest.raises(ValueError, match="calibrat"):
            ncr.predict_interval(regression_data["X_test"])

    def test_fit_alias_for_calibrate(self, fitted_model, fitted_sigma_model, regression_data):
        """fit() should be an alias for calibrate()."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.fit(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(ncr, "qhat_")


# =============================================================================
# Test: Coverage Guarantee
# =============================================================================


class TestNormalizedConformalCoverage:
    """Tests for the coverage guarantee."""

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_guarantee(self, fitted_model, fitted_sigma_model, regression_data, alpha):
        """Coverage should be >= 1 - alpha on test data."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=alpha
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = ncr.predict_interval(regression_data["X_test"])
        y_test = regression_data["y_test"]

        covered = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        coverage = np.mean(covered)

        # Allow small tolerance for finite sample effects
        assert coverage >= 1 - alpha - 0.05, f"Coverage {coverage:.3f} < {1-alpha-0.05:.3f}"


# =============================================================================
# Test: Adaptive Intervals
# =============================================================================


class TestNormalizedConformalAdaptive:
    """Tests for adaptive interval properties."""

    def test_interval_widths_vary(self, fitted_model, fitted_sigma_model, regression_data):
        """Normalized CP interval widths should vary across samples."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = ncr.predict_interval(regression_data["X_test"])
        widths = intervals[:, 1] - intervals[:, 0]

        # Widths should have significant variance
        assert np.std(widths) > 0.1

    def test_lower_less_than_upper(self, fitted_model, fitted_sigma_model, regression_data):
        """lower <= upper for all samples."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = ncr.predict_interval(regression_data["X_test"])

        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_interval_shape(self, fitted_model, fitted_sigma_model, regression_data):
        """Intervals should have shape (n_samples, 2)."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = ncr.predict_interval(regression_data["X_test"])

        assert intervals.shape == (len(regression_data["X_test"]), 2)


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================


class TestNormalizedConformalSklearn:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, fitted_model, fitted_sigma_model):
        """get_params should return initialization parameters."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.15
        )
        params = ncr.get_params()

        assert "model" in params
        assert "sigma_model" in params
        assert "alpha" in params
        assert params["alpha"] == 0.15

    def test_set_params(self, fitted_model, fitted_sigma_model):
        """set_params should update parameters."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.set_params(alpha=0.2)

        assert ncr.alpha == 0.2

    def test_score_returns_coverage(self, fitted_model, fitted_sigma_model, regression_data):
        """score() should return coverage on test data."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        score = ncr.score(regression_data["X_test"], regression_data["y_test"])

        assert 0 <= score <= 1

    def test_predict_returns_point_predictions(self, fitted_model, fitted_sigma_model, regression_data):
        """predict() should return point predictions from base model."""
        from conformalpy.regressor import NormalizedConformalRegressor

        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        predictions = ncr.predict(regression_data["X_test"])
        expected = fitted_model.predict(regression_data["X_test"])

        np.testing.assert_array_equal(predictions, expected)


# =============================================================================
# Test: Comparison with Split Conformal
# =============================================================================


class TestNormalizedVsSplitConformal:
    """Tests comparing Normalized CP to split conformal."""

    def test_normalized_has_varying_widths(self, fitted_model, fitted_sigma_model, regression_data):
        """Normalized CP should have more width variation than split conformal."""
        from conformalpy.regressor import NormalizedConformalRegressor, ConformalRegressor

        # Fit split conformal
        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        split_intervals = cr.predict_interval(regression_data["X_test"])
        split_widths = split_intervals[:, 1] - split_intervals[:, 0]

        # Fit normalized CP
        ncr = NormalizedConformalRegressor(
            model=fitted_model,
            sigma_model=fitted_sigma_model,
            alpha=0.1
        )
        ncr.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        norm_intervals = ncr.predict_interval(regression_data["X_test"])
        norm_widths = norm_intervals[:, 1] - norm_intervals[:, 0]

        # Split conformal has constant width, normalized varies
        assert np.std(split_widths) < 0.01  # Nearly constant
        assert np.std(norm_widths) > np.std(split_widths)  # Normalized varies more
