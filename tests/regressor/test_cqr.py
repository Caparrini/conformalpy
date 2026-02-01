# File: tests/regressor/test_cqr.py
"""
Tests for Conformalized Quantile Regression (CQR).

CQR produces adaptive prediction intervals that are:
- Narrower where the model is confident
- Wider where the model is uncertain

Key differences from split conformal:
- Requires a quantile regression base model
- Intervals are NOT symmetric around point prediction
- Generally more efficient (tighter intervals with same coverage)
"""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split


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
def quantile_forest(regression_data):
    """Return a fitted quantile regression model using RandomForest."""
    # We'll use sklearn's GradientBoostingRegressor with quantile loss
    # or a simple wrapper that provides predict_quantiles
    from sklearn.ensemble import GradientBoostingRegressor

    # Fit models for lower and upper quantiles
    model_lo = GradientBoostingRegressor(
        loss='quantile', alpha=0.05, n_estimators=50, random_state=42
    )
    model_hi = GradientBoostingRegressor(
        loss='quantile', alpha=0.95, n_estimators=50, random_state=42
    )

    model_lo.fit(regression_data["X_train"], regression_data["y_train"])
    model_hi.fit(regression_data["X_train"], regression_data["y_train"])

    return {"lower": model_lo, "upper": model_hi}


# =============================================================================
# Test: Basic Initialization
# =============================================================================


class TestCQRInit:
    """Tests for CQR initialization."""

    def test_init_with_quantile_models(self, quantile_forest):
        """Should initialize with lower and upper quantile models."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )

        assert cqr.model_lower is quantile_forest["lower"]
        assert cqr.model_upper is quantile_forest["upper"]
        assert cqr.alpha == 0.1

    def test_init_default_alpha(self, quantile_forest):
        """Default alpha should be 0.1."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"]
        )

        assert cqr.alpha == 0.1

    def test_init_invalid_alpha_raises(self, quantile_forest):
        """Should raise error for invalid alpha."""
        from conformalpy.regressor import CQR

        with pytest.raises(ValueError):
            CQR(
                model_lower=quantile_forest["lower"],
                model_upper=quantile_forest["upper"],
                alpha=0.0
            )

        with pytest.raises(ValueError):
            CQR(
                model_lower=quantile_forest["lower"],
                model_upper=quantile_forest["upper"],
                alpha=1.0
            )

    def test_init_model_must_have_predict(self):
        """Should raise error if models don't have predict method."""
        from conformalpy.regressor import CQR

        class NoPredict:
            pass

        with pytest.raises(ValueError, match="predict"):
            CQR(model_lower=NoPredict(), model_upper=NoPredict(), alpha=0.1)


# =============================================================================
# Test: Calibration
# =============================================================================


class TestCQRCalibration:
    """Tests for CQR calibration."""

    def test_calibrate_sets_qhat(self, quantile_forest, regression_data):
        """Calibration should set qhat_ attribute."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(cqr, "qhat_")
        assert isinstance(cqr.qhat_, (int, float, np.floating))

    def test_calibrate_returns_scores(self, quantile_forest, regression_data):
        """Calibration should return nonconformity scores."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        scores = cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        assert scores is not None
        assert len(scores) == len(regression_data["y_calib"])

    def test_calibrate_before_predict_required(self, quantile_forest, regression_data):
        """Should raise error if predict_interval called before calibrate."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )

        with pytest.raises(ValueError, match="calibrat"):
            cqr.predict_interval(regression_data["X_test"])

    def test_fit_alias_for_calibrate(self, quantile_forest, regression_data):
        """fit() should be an alias for calibrate()."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.fit(regression_data["X_calib"], regression_data["y_calib"])

        assert hasattr(cqr, "qhat_")


# =============================================================================
# Test: Coverage Guarantee
# =============================================================================


class TestCQRCoverageGuarantee:
    """Tests for the coverage guarantee."""

    @pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
    def test_coverage_guarantee(self, quantile_forest, regression_data, alpha):
        """Coverage should be >= 1 - alpha on test data."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=alpha
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cqr.predict_interval(regression_data["X_test"])
        y_test = regression_data["y_test"]

        covered = (y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])
        coverage = np.mean(covered)

        # Allow small tolerance for finite sample effects
        assert coverage >= 1 - alpha - 0.05, f"Coverage {coverage:.3f} < {1-alpha-0.05:.3f}"


# =============================================================================
# Test: Adaptive Intervals
# =============================================================================


class TestAdaptiveIntervals:
    """Tests for adaptive interval properties."""

    def test_base_quantile_intervals_vary(self, quantile_forest, regression_data):
        """Base quantile intervals should have varying widths (heteroscedastic)."""
        # The quantile regression models capture heteroscedasticity
        pred_lo = quantile_forest["lower"].predict(regression_data["X_test"])
        pred_hi = quantile_forest["upper"].predict(regression_data["X_test"])

        base_widths = pred_hi - pred_lo

        # Base quantile widths should vary (model captures heteroscedasticity)
        assert np.std(base_widths) > 0.1

    def test_interval_widths_vary(self, quantile_forest, regression_data):
        """CQR interval widths should vary across samples."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cqr.predict_interval(regression_data["X_test"])
        widths = intervals[:, 1] - intervals[:, 0]

        # Widths should have significant variance (not constant like split conformal)
        assert np.std(widths) > 0.1

    def test_lower_less_than_upper(self, quantile_forest, regression_data):
        """lower <= upper for all samples."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cqr.predict_interval(regression_data["X_test"])

        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_interval_shape(self, quantile_forest, regression_data):
        """Intervals should have shape (n_samples, 2)."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        intervals = cqr.predict_interval(regression_data["X_test"])

        assert intervals.shape == (len(regression_data["X_test"]), 2)


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================


class TestCQRSklearnCompatibility:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, quantile_forest):
        """get_params should return initialization parameters."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.15
        )
        params = cqr.get_params()

        assert "model_lower" in params
        assert "model_upper" in params
        assert "alpha" in params
        assert params["alpha"] == 0.15

    def test_set_params(self, quantile_forest):
        """set_params should update parameters."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.set_params(alpha=0.2)

        assert cqr.alpha == 0.2

    def test_score_returns_coverage(self, quantile_forest, regression_data):
        """score() should return coverage on test data."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        score = cqr.score(regression_data["X_test"], regression_data["y_test"])

        assert 0 <= score <= 1


# =============================================================================
# Test: Comparison with Split Conformal
# =============================================================================


class TestCQRVsSplitConformal:
    """Tests comparing CQR to split conformal."""

    def test_cqr_has_varying_widths(self, quantile_forest, regression_data):
        """CQR should have more width variation than split conformal."""
        from conformalpy.regressor import CQR, ConformalRegressor
        from sklearn.ensemble import RandomForestRegressor

        # Fit split conformal
        rf = RandomForestRegressor(n_estimators=50, random_state=42)
        rf.fit(regression_data["X_train"], regression_data["y_train"])

        cr = ConformalRegressor(model=rf, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        split_intervals = cr.predict_interval(regression_data["X_test"])
        split_widths = split_intervals[:, 1] - split_intervals[:, 0]

        # Fit CQR
        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])
        cqr_intervals = cqr.predict_interval(regression_data["X_test"])
        cqr_widths = cqr_intervals[:, 1] - cqr_intervals[:, 0]

        # Split conformal has constant width, CQR has varying width
        assert np.std(split_widths) < 0.01  # Nearly constant
        assert np.std(cqr_widths) > np.std(split_widths)  # CQR varies more


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestCQREdgeCases:
    """Tests for edge cases."""

    def test_single_test_sample(self, quantile_forest, regression_data):
        """Should handle single test sample."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_single = regression_data["X_test"][:1]
        intervals = cqr.predict_interval(X_single)

        assert intervals.shape == (1, 2)

    def test_qhat_can_be_negative(self, quantile_forest, regression_data):
        """qhat can be negative if quantile predictions already cover well."""
        from conformalpy.regressor import CQR

        cqr = CQR(
            model_lower=quantile_forest["lower"],
            model_upper=quantile_forest["upper"],
            alpha=0.1
        )
        cqr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # qhat_ can be any real number (positive or negative)
        assert hasattr(cqr, "qhat_")
        assert isinstance(cqr.qhat_, (int, float, np.floating))
