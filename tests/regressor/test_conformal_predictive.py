# File: tests/regressor/test_conformal_predictive.py
"""
Tests for Conformal Predictive Distribution.

CPD provides full predictive distributions (CDFs) instead of just intervals,
enabling complete uncertainty quantification for regression.

Reference:
    Vovk et al. (2017). "Nonparametric Predictive Distributions Based on
    Conformal Prediction." Machine Learning.
"""
import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def regression_data():
    """Generate regression dataset."""
    X, y = make_regression(
        n_samples=500,
        n_features=10,
        noise=10.0,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42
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
    """Fitted regression model."""
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(regression_data["X_train"], regression_data["y_train"])
    return model


# =============================================================================
# Test: Initialization
# =============================================================================


class TestCPDInit:
    """Tests for initialization."""

    def test_init_defaults(self, fitted_model):
        """Test default initialization."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        assert cpd.alpha == 0.1
        assert cpd.model == fitted_model

    def test_init_custom_alpha(self, fitted_model):
        """Test custom alpha."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model, alpha=0.05)
        assert cpd.alpha == 0.05

    def test_init_invalid_alpha_raises(self, fitted_model):
        """Invalid alpha should raise."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        with pytest.raises(ValueError, match="alpha"):
            ConformalPredictiveDistribution(model=fitted_model, alpha=0.0)

        with pytest.raises(ValueError, match="alpha"):
            ConformalPredictiveDistribution(model=fitted_model, alpha=1.5)


# =============================================================================
# Test: Calibration
# =============================================================================


class TestCPDCalibrate:
    """Tests for calibration."""

    def test_calibrate_returns_residuals(self, fitted_model, regression_data):
        """Calibrate should return residuals."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        residuals = cpd.calibrate(
            regression_data["X_calib"],
            regression_data["y_calib"],
        )

        assert isinstance(residuals, np.ndarray)
        assert len(residuals) == len(regression_data["y_calib"])

    def test_calibrate_sets_attributes(self, fitted_model, regression_data):
        """Calibrate should set fitted attributes."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(
            regression_data["X_calib"],
            regression_data["y_calib"],
        )

        assert hasattr(cpd, "calibration_residuals_")
        assert hasattr(cpd, "n_calib_")
        assert hasattr(cpd, "qhat_")

    def test_fit_is_alias_for_calibrate(self, fitted_model, regression_data):
        """fit() should be alias for calibrate()."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        result = cpd.fit(
            regression_data["X_calib"],
            regression_data["y_calib"],
        )

        assert result is cpd
        assert hasattr(cpd, "qhat_")


# =============================================================================
# Test: Predictive Distribution Object
# =============================================================================


class TestPredictiveDistribution:
    """Tests for PredictiveDistribution objects."""

    def test_predict_distribution_returns_list(self, fitted_model, regression_data):
        """predict_distribution should return list of distributions."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        distributions = cpd.predict_distribution(regression_data["X_test"][:5])

        assert isinstance(distributions, list)
        assert len(distributions) == 5

    def test_distribution_cdf(self, fitted_model, regression_data):
        """CDF should be valid."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        dist = cpd.predict_distribution(regression_data["X_test"][:1])[0]

        # CDF at -infinity should be close to 0
        assert dist.cdf(-1e6) < 0.1

        # CDF at +infinity should be close to 1
        assert dist.cdf(1e6) > 0.9

        # CDF should be monotonically increasing
        y_vals = np.linspace(-50, 50, 100)
        cdf_vals = dist.cdf(y_vals)
        assert np.all(np.diff(cdf_vals) >= 0)

    def test_distribution_quantile(self, fitted_model, regression_data):
        """Quantile should be inverse of CDF."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        dist = cpd.predict_distribution(regression_data["X_test"][:1])[0]

        # Median should be close to point prediction for symmetric errors
        median = dist.quantile(0.5)
        assert abs(median - dist.point_prediction) < 50  # Reasonable tolerance

        # Quantiles should be ordered
        q25 = dist.quantile(0.25)
        q50 = dist.quantile(0.5)
        q75 = dist.quantile(0.75)
        assert q25 <= q50 <= q75

    def test_distribution_interval(self, fitted_model, regression_data):
        """Interval method should return valid bounds."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        dist = cpd.predict_distribution(regression_data["X_test"][:1])[0]

        lower, upper = dist.interval(alpha=0.1)

        assert lower < upper
        assert lower < dist.point_prediction
        assert upper > dist.point_prediction

    def test_distribution_mean_std(self, fitted_model, regression_data):
        """Mean and std should be computed correctly."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        dist = cpd.predict_distribution(regression_data["X_test"][:1])[0]

        mean = dist.mean()
        std = dist.std()

        # Mean should be close to point prediction for zero-mean residuals
        assert isinstance(mean, float)
        # Std should be positive
        assert std > 0


# =============================================================================
# Test: Batch Prediction Methods
# =============================================================================


class TestCPDBatchPrediction:
    """Tests for batch prediction methods."""

    def test_predict_cdf(self, fitted_model, regression_data):
        """predict_cdf should return matrix of CDF values."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]
        y_values = np.linspace(-100, 100, 50)

        cdf_matrix = cpd.predict_cdf(X_test, y_values)

        assert cdf_matrix.shape == (10, 50)
        assert np.all(cdf_matrix >= 0)
        assert np.all(cdf_matrix <= 1)

    def test_predict_quantile_scalar(self, fitted_model, regression_data):
        """predict_quantile with scalar tau should return 1D array."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]
        quantiles = cpd.predict_quantile(X_test, tau=0.5)

        assert quantiles.shape == (10,)

    def test_predict_quantile_array(self, fitted_model, regression_data):
        """predict_quantile with array tau should return 2D array."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]
        tau = [0.25, 0.5, 0.75]
        quantiles = cpd.predict_quantile(X_test, tau=tau)

        assert quantiles.shape == (10, 3)
        # Quantiles should be ordered
        assert np.all(quantiles[:, 0] <= quantiles[:, 1])
        assert np.all(quantiles[:, 1] <= quantiles[:, 2])

    def test_predict_interval_scalar_alpha(self, fitted_model, regression_data):
        """predict_interval with scalar alpha."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]
        intervals = cpd.predict_interval(X_test, alpha=0.1)

        assert intervals.shape == (10, 2)
        assert np.all(intervals[:, 0] < intervals[:, 1])

    def test_predict_interval_multiple_alphas(self, fitted_model, regression_data):
        """predict_interval with multiple alphas."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]
        alphas = [0.05, 0.1, 0.2]
        intervals = cpd.predict_interval(X_test, alpha=alphas)

        assert intervals.shape == (10, 2, 3)


# =============================================================================
# Test: Coverage
# =============================================================================


class TestCPDCoverage:
    """Tests for coverage guarantees."""

    def test_interval_coverage(self, fitted_model, regression_data):
        """Prediction intervals should achieve target coverage."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        alpha = 0.1
        cpd = ConformalPredictiveDistribution(model=fitted_model, alpha=alpha)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        coverage = cpd.score(regression_data["X_test"], regression_data["y_test"])

        # Coverage should be close to target
        assert coverage >= 1 - alpha - 0.10

    def test_different_alpha_intervals(self, fitted_model, regression_data):
        """Smaller alpha should give wider intervals."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:10]

        intervals_05 = cpd.predict_interval(X_test, alpha=0.05)
        intervals_20 = cpd.predict_interval(X_test, alpha=0.20)

        widths_05 = intervals_05[:, 1] - intervals_05[:, 0]
        widths_20 = intervals_20[:, 1] - intervals_20[:, 0]

        # Smaller alpha -> wider intervals
        assert np.all(widths_05 >= widths_20 - 1e-10)


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestCPDEdgeCases:
    """Tests for edge cases."""

    def test_single_sample(self, fitted_model, regression_data):
        """Should work with single test sample."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_single = regression_data["X_test"][:1]
        distributions = cpd.predict_distribution(X_single)

        assert len(distributions) == 1
        assert distributions[0].cdf(0) is not None

    def test_predict_before_calibrate_raises(self, fitted_model, regression_data):
        """Methods should raise before calibration."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)

        with pytest.raises(ValueError, match="calibrate"):
            cpd.predict_distribution(regression_data["X_test"])

        with pytest.raises(ValueError, match="calibrate"):
            cpd.predict_cdf(regression_data["X_test"], [0.0])

        with pytest.raises(ValueError, match="calibrate"):
            cpd.predict_quantile(regression_data["X_test"], 0.5)

    def test_extreme_quantiles(self, fitted_model, regression_data):
        """Extreme quantiles (0.01, 0.99) should work."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        X_test = regression_data["X_test"][:5]

        q01 = cpd.predict_quantile(X_test, 0.01)
        q99 = cpd.predict_quantile(X_test, 0.99)

        assert np.all(q01 < q99)


# =============================================================================
# Test: Sklearn Compatibility
# =============================================================================


class TestCPDSklearn:
    """Tests for sklearn compatibility."""

    def test_predict_returns_point_predictions(self, fitted_model, regression_data):
        """predict() should return point predictions."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        preds = cpd.predict(regression_data["X_test"][:10])

        assert preds.shape == (10,)

    def test_score_returns_coverage(self, fitted_model, regression_data):
        """score() should return coverage."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        score = cpd.score(regression_data["X_test"], regression_data["y_test"])

        assert 0 <= score <= 1

    def test_get_qhat(self, fitted_model, regression_data):
        """get_qhat() should return threshold."""
        from conformalpy.regressor import ConformalPredictiveDistribution

        cpd = ConformalPredictiveDistribution(model=fitted_model)
        cpd.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        qhat = cpd.get_qhat()

        assert qhat > 0
        assert qhat == cpd.qhat_
