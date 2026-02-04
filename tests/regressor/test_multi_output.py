# File: tests/regressor/test_multi_output.py
"""
Tests for MultiOutputConformalRegressor.

Tests cover all three strategies (marginal, bonferroni, max_residual),
input validation, coverage guarantees, and edge cases.
"""
import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def multi_output_data():
    """Generate multi-output regression data."""
    X, y = make_regression(
        n_samples=1000,
        n_features=10,
        n_targets=3,
        noise=10.0,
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
def fitted_model(multi_output_data):
    """Train and return a multi-output regressor."""
    model = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=50, random_state=42)
    )
    model.fit(multi_output_data["X_train"], multi_output_data["y_train"])
    return model


@pytest.fixture
def two_target_data():
    """Generate 2-target regression data (simpler for some tests)."""
    X, y = make_regression(
        n_samples=800,
        n_features=5,
        n_targets=2,
        noise=5.0,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    model = MultiOutputRegressor(
        LinearRegression()
    )
    model.fit(X_train, y_train)
    return {
        "model": model,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
    }


# =============================================================================
# Test: Basic Functionality
# =============================================================================


class TestMultiOutputBasic:
    """Tests for basic MultiOutputConformalRegressor functionality."""

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_calibrate_returns_scores(self, fitted_model, multi_output_data, strategy):
        """calibrate() should return nonconformity scores."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        scores = cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        assert isinstance(scores, np.ndarray)
        assert len(scores) > 0

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_predict_interval_shape(self, fitted_model, multi_output_data, strategy):
        """predict_interval() should return correct shape."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        intervals = cr.predict_interval(multi_output_data["X_test"])

        n_test = len(multi_output_data["X_test"])
        n_targets = multi_output_data["y_calib"].shape[1]
        assert intervals.shape == (n_test, 2, n_targets)

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_lower_below_upper(self, fitted_model, multi_output_data, strategy):
        """Lower bounds should always be below upper bounds."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        intervals = cr.predict_interval(multi_output_data["X_test"])

        lower = intervals[:, 0, :]
        upper = intervals[:, 1, :]
        assert np.all(lower < upper)

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_predict_shape(self, fitted_model, multi_output_data, strategy):
        """predict() should return correct shape."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        preds = cr.predict(multi_output_data["X_test"])

        n_test = len(multi_output_data["X_test"])
        n_targets = multi_output_data["y_calib"].shape[1]
        assert preds.shape == (n_test, n_targets)

    def test_fit_returns_self(self, fitted_model, multi_output_data):
        """fit() should return self for method chaining."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        result = cr.fit(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        assert result is cr


# =============================================================================
# Test: Coverage Guarantees
# =============================================================================


class TestMultiOutputCoverage:
    """Tests for coverage guarantee behavior."""

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_joint_coverage(self, fitted_model, multi_output_data, strategy):
        """Joint coverage should be reasonable for all strategies."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        joint_cov = cr.score(
            multi_output_data["X_test"], multi_output_data["y_test"]
        )

        # All strategies should achieve reasonable joint coverage
        # (marginal may be lower, bonferroni/max_residual should be >= 0.9)
        if strategy in ("bonferroni", "max_residual"):
            assert joint_cov >= 0.85, (
                f"Joint coverage {joint_cov:.2%} too low for {strategy}"
            )
        else:
            # Marginal doesn't guarantee joint coverage
            assert joint_cov >= 0.70

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_marginal_coverage(self, fitted_model, multi_output_data, strategy):
        """All targets should have reasonable marginal coverage."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        marginal_covs = cr.marginal_coverage(
            multi_output_data["X_test"], multi_output_data["y_test"]
        )

        # Each target should have reasonable coverage
        for j, cov in enumerate(marginal_covs):
            assert cov >= 0.80, (
                f"Target {j} coverage {cov:.2%} too low for {strategy}"
            )

    def test_bonferroni_wider_than_marginal(self, fitted_model, multi_output_data):
        """Bonferroni intervals should be wider than marginal."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr_marginal = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy="marginal"
        )
        cr_marginal.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )

        cr_bonferroni = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy="bonferroni"
        )
        cr_bonferroni.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )

        widths_marginal = cr_marginal.average_interval_width(
            multi_output_data["X_test"]
        )
        widths_bonferroni = cr_bonferroni.average_interval_width(
            multi_output_data["X_test"]
        )

        # Bonferroni should produce wider intervals than marginal
        assert np.all(widths_bonferroni >= widths_marginal)


# =============================================================================
# Test: Attributes and Getters
# =============================================================================


class TestMultiOutputAttributes:
    """Tests for stored attributes."""

    def test_n_calib_stored(self, fitted_model, multi_output_data):
        """n_calib_ should match calibration set size."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        assert cr.n_calib_ == len(multi_output_data["y_calib"])

    def test_n_targets_stored(self, fitted_model, multi_output_data):
        """n_targets_ should match number of targets."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        assert cr.n_targets_ == multi_output_data["y_calib"].shape[1]

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni"])
    def test_qhat_shape_per_target(self, fitted_model, multi_output_data, strategy):
        """For marginal/bonferroni, qhat should be per-target."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        qhat = cr.get_qhat()
        assert isinstance(qhat, np.ndarray)
        assert len(qhat) == multi_output_data["y_calib"].shape[1]

    def test_qhat_scalar_max_residual(self, fitted_model, multi_output_data):
        """For max_residual, qhat should be a scalar."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy="max_residual"
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        qhat = cr.get_qhat()
        assert np.isscalar(qhat)

    def test_target_scales_max_residual(self, fitted_model, multi_output_data):
        """max_residual strategy should compute target scales."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy="max_residual"
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        assert hasattr(cr, "target_scales_")
        assert len(cr.target_scales_) == multi_output_data["y_calib"].shape[1]
        assert np.all(cr.target_scales_ > 0)


# =============================================================================
# Test: Input Validation
# =============================================================================


class TestMultiOutputValidation:
    """Tests for input validation."""

    def test_invalid_alpha(self, fitted_model):
        """Should raise ValueError for invalid alpha."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        with pytest.raises(ValueError, match="alpha must be in"):
            MultiOutputConformalRegressor(model=fitted_model, alpha=0.0)

        with pytest.raises(ValueError, match="alpha must be in"):
            MultiOutputConformalRegressor(model=fitted_model, alpha=1.0)

    def test_invalid_strategy(self, fitted_model):
        """Should raise ValueError for invalid strategy."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        with pytest.raises(ValueError, match="strategy must be one of"):
            MultiOutputConformalRegressor(
                model=fitted_model, alpha=0.1, strategy="invalid"
            )

    def test_no_predict_method(self):
        """Should raise ValueError for model without predict."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        with pytest.raises(ValueError, match="predict"):
            MultiOutputConformalRegressor(model="not_a_model", alpha=0.1)

    def test_1d_y_raises(self, fitted_model, multi_output_data):
        """Should raise ValueError for 1D y."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        with pytest.raises(ValueError, match="2D"):
            cr.calibrate(
                multi_output_data["X_calib"],
                multi_output_data["y_calib"][:, 0],
            )

    def test_predict_before_calibrate(self, fitted_model, multi_output_data):
        """Should raise ValueError if predict_interval before calibrate."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        with pytest.raises(ValueError, match="calibrate"):
            cr.predict_interval(multi_output_data["X_test"])

    def test_get_qhat_before_calibrate(self, fitted_model):
        """Should raise ValueError if get_qhat before calibrate."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        with pytest.raises(ValueError, match="calibrate"):
            cr.get_qhat()


# =============================================================================
# Test: Runtime Alpha
# =============================================================================


class TestMultiOutputRuntimeAlpha:
    """Tests for runtime alpha support."""

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_scalar_runtime_alpha(self, fitted_model, multi_output_data, strategy):
        """Scalar runtime alpha should return (n_samples, 2, n_targets)."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )

        intervals = cr.predict_interval(multi_output_data["X_test"], alpha=0.05)
        n_test = len(multi_output_data["X_test"])
        n_targets = multi_output_data["y_calib"].shape[1]
        assert intervals.shape == (n_test, 2, n_targets)

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_multiple_runtime_alphas(self, fitted_model, multi_output_data, strategy):
        """Multiple runtime alphas should return (n_samples, 2, n_targets, n_alphas)."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )

        alphas = [0.05, 0.1, 0.2]
        intervals = cr.predict_interval(multi_output_data["X_test"], alpha=alphas)
        n_test = len(multi_output_data["X_test"])
        n_targets = multi_output_data["y_calib"].shape[1]
        assert intervals.shape == (n_test, 2, n_targets, 3)

    @pytest.mark.parametrize("strategy", ["marginal", "bonferroni", "max_residual"])
    def test_smaller_alpha_wider_intervals(
        self, fitted_model, multi_output_data, strategy
    ):
        """Smaller alpha should produce wider intervals."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy=strategy
        )
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )

        intervals_05 = cr.predict_interval(multi_output_data["X_test"], alpha=0.05)
        intervals_20 = cr.predict_interval(multi_output_data["X_test"], alpha=0.20)

        widths_05 = intervals_05[:, 1, :] - intervals_05[:, 0, :]
        widths_20 = intervals_20[:, 1, :] - intervals_20[:, 0, :]

        # alpha=0.05 should have wider intervals than alpha=0.20
        assert np.all(np.mean(widths_05, axis=0) >= np.mean(widths_20, axis=0))


# =============================================================================
# Test: Sklearn Compatibility
# =============================================================================


class TestMultiOutputSklearn:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, fitted_model):
        """get_params should return all init parameters."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.15, strategy="max_residual"
        )
        params = cr.get_params()
        assert params["alpha"] == 0.15
        assert params["strategy"] == "max_residual"
        assert params["model"] is fitted_model

    def test_set_params(self, fitted_model):
        """set_params should update parameters."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        cr.set_params(alpha=0.2, strategy="max_residual")
        assert cr.alpha == 0.2
        assert cr.strategy == "max_residual"

    def test_clone(self, fitted_model):
        """sklearn clone should work."""
        from sklearn.base import clone
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=fitted_model, alpha=0.1, strategy="bonferroni"
        )
        cr_cloned = clone(cr)
        assert cr_cloned.alpha == 0.1
        assert cr_cloned.strategy == "bonferroni"


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestMultiOutputEdgeCases:
    """Tests for edge cases."""

    def test_two_targets(self, two_target_data):
        """Should work with exactly 2 targets."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(
            model=two_target_data["model"], alpha=0.1
        )
        cr.calibrate(two_target_data["X_calib"], two_target_data["y_calib"])
        intervals = cr.predict_interval(two_target_data["X_test"])

        assert intervals.shape[2] == 2
        assert cr.n_targets_ == 2

    def test_many_targets(self):
        """Should work with many targets."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        X, y = make_regression(
            n_samples=500, n_features=5, n_targets=10, noise=5.0, random_state=42
        )
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        model = MultiOutputRegressor(LinearRegression())
        model.fit(X_train, y_train)

        cr = MultiOutputConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(X_calib, y_calib)

        intervals = cr.predict_interval(X_calib[:5])
        assert intervals.shape == (5, 2, 10)

    def test_different_target_scales(self):
        """Should handle targets with very different scales."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        np.random.seed(42)
        n = 500
        X = np.random.randn(n, 5)
        # Target 0: small scale, Target 1: large scale
        y = np.column_stack([
            X @ np.array([1, 0, 0, 0, 0]) + np.random.randn(n) * 0.1,
            X @ np.array([0, 1, 0, 0, 0]) * 1000 + np.random.randn(n) * 100,
        ])

        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        model = MultiOutputRegressor(LinearRegression())
        model.fit(X_train, y_train)

        # max_residual with normalization should handle different scales
        cr = MultiOutputConformalRegressor(
            model=model, alpha=0.1, strategy="max_residual"
        )
        cr.calibrate(X_calib, y_calib)

        intervals = cr.predict_interval(X_calib)
        widths = intervals[:, 1, :] - intervals[:, 0, :]
        avg_widths = np.mean(widths, axis=0)

        # Width for target 1 should be much larger than target 0
        assert avg_widths[1] > avg_widths[0] * 10

    def test_average_interval_width(self, fitted_model, multi_output_data):
        """average_interval_width should return positive values."""
        from conformalpy.regressor import MultiOutputConformalRegressor

        cr = MultiOutputConformalRegressor(model=fitted_model, alpha=0.1)
        cr.calibrate(
            multi_output_data["X_calib"], multi_output_data["y_calib"]
        )
        widths = cr.average_interval_width(multi_output_data["X_test"])

        assert len(widths) == multi_output_data["y_calib"].shape[1]
        assert np.all(widths > 0)
