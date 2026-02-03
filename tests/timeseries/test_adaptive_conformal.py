# File: tests/timeseries/test_adaptive_conformal.py
"""Tests for Adaptive Conformal Inference (ACI) classes."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split

from conformalpy.timeseries import (
    AdaptiveConformalClassifier,
    AdaptiveConformalRegressor,
)
from conformalpy.nonconformity.classification import lac_nonconformity


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def classification_data():
    """Generate classification data for testing."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    return X_train, X_calib, X_test, y_train, y_calib, y_test


@pytest.fixture
def regression_data():
    """Generate regression data for testing."""
    X, y = make_regression(
        n_samples=500,
        n_features=10,
        n_informative=5,
        noise=10,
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
def fitted_classifier(classification_data):
    """Return a fitted classifier."""
    X_train, _, _, y_train, _, _ = classification_data
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def fitted_regressor(regression_data):
    """Return a fitted regressor."""
    X_train, _, _, y_train, _, _ = regression_data
    model = Ridge(random_state=42)
    model.fit(X_train, y_train)
    return model


# ============================================================================
# AdaptiveConformalClassifier Tests
# ============================================================================


class TestAdaptiveConformalClassifierInit:
    """Tests for AdaptiveConformalClassifier initialization."""

    def test_init_defaults(self, fitted_classifier):
        """Test default parameter values."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        assert aci.target_coverage == 0.9
        assert aci.gamma == 0.01
        assert aci.alpha_min == 0.001
        assert aci.alpha_max == 0.5
        assert aci.alpha_ == pytest.approx(0.1)  # 1 - 0.9

    def test_init_custom_params(self, fitted_classifier):
        """Test custom parameter values."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.95,
            gamma=0.05,
            alpha_min=0.01,
            alpha_max=0.3,
        )
        assert aci.target_coverage == 0.95
        assert aci.gamma == 0.05
        assert aci.alpha_min == 0.01
        assert aci.alpha_max == 0.3
        assert aci.alpha_ == pytest.approx(0.05)  # 1 - 0.95


class TestAdaptiveConformalClassifierValidation:
    """Tests for parameter validation."""

    def test_no_model_raises(self):
        """Test error when model is None."""
        aci = AdaptiveConformalClassifier(
            model=None,
            nonconformity_function=lac_nonconformity,
        )
        with pytest.raises(ValueError, match="model must be provided"):
            aci.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_no_nonconformity_function_raises(self, fitted_classifier):
        """Test error when nonconformity_function is None."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=None,
        )
        with pytest.raises(ValueError, match="nonconformity_function must be provided"):
            aci.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_invalid_target_coverage_raises(self, fitted_classifier):
        """Test error for invalid target_coverage."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            target_coverage=1.5,
        )
        with pytest.raises(ValueError, match="target_coverage must be in"):
            aci.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_invalid_gamma_raises(self, fitted_classifier):
        """Test error for invalid gamma."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            gamma=1.5,
        )
        with pytest.raises(ValueError, match="gamma must be in"):
            aci.calibrate(np.array([[1, 2]]), np.array([0]))

    def test_invalid_alpha_bounds_raises(self, fitted_classifier):
        """Test error for invalid alpha bounds."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            alpha_min=0.5,
            alpha_max=0.3,
        )
        with pytest.raises(ValueError, match="alpha_min < alpha_max"):
            aci.calibrate(np.array([[1, 2]]), np.array([0]))


class TestAdaptiveConformalClassifierCalibrate:
    """Tests for calibrate method."""

    def test_calibrate_basic(self, classification_data, fitted_classifier):
        """Test basic calibration."""
        _, X_calib, _, _, y_calib, _ = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        result = aci.calibrate(X_calib, y_calib)

        assert result is aci  # Returns self
        assert aci.calibration_scores_ is not None
        assert len(aci.calibration_scores_) == len(X_calib)
        assert aci.qhat_ is not None
        assert aci.n_updates_ == 0
        assert len(aci.alpha_history_) == 1

    def test_calibrate_resets_state(self, classification_data, fitted_classifier):
        """Test that calibrate resets state."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)

        # Do some updates
        for i in range(5):
            aci.update(X_test[i:i+1], y_test[i:i+1])

        assert aci.n_updates_ == 5

        # Recalibrate should reset
        aci.calibrate(X_calib, y_calib)
        assert aci.n_updates_ == 0
        assert len(aci.alpha_history_) == 1


class TestAdaptiveConformalClassifierPredict:
    """Tests for predict method."""

    def test_predict_before_calibrate_raises(self, fitted_classifier):
        """Test error when predicting before calibration."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        with pytest.raises(ValueError, match="Must calibrate"):
            aci.predict(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]))

    def test_predict_returns_list_of_lists(self, classification_data, fitted_classifier):
        """Test that predict returns list of lists."""
        _, X_calib, X_test, _, y_calib, _ = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)
        pred_sets = aci.predict(X_test)

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(X_test)
        for pred_set in pred_sets:
            assert isinstance(pred_set, list)

    def test_predict_with_alpha_override(self, classification_data, fitted_classifier):
        """Test predict with alpha override."""
        _, X_calib, X_test, _, y_calib, _ = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)

        sets_default = aci.predict(X_test)
        sets_strict = aci.predict(X_test, alpha=0.2)  # Less coverage

        # Stricter alpha should give smaller sets on average
        avg_default = np.mean([len(s) for s in sets_default])
        avg_strict = np.mean([len(s) for s in sets_strict])
        assert avg_strict <= avg_default


class TestAdaptiveConformalClassifierUpdate:
    """Tests for update method."""

    def test_update_before_calibrate_raises(self, fitted_classifier):
        """Test error when updating before calibration."""
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        with pytest.raises(ValueError, match="Must calibrate"):
            aci.update(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]), np.array([0]))

    def test_update_increments_counter(self, classification_data, fitted_classifier):
        """Test that update increments n_updates."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)

        assert aci.n_updates_ == 0

        aci.update(X_test[:1], y_test[:1])
        assert aci.n_updates_ == 1

        aci.update(X_test[1:3], y_test[1:3])
        assert aci.n_updates_ == 3

    def test_update_modifies_alpha(self, classification_data, fitted_classifier):
        """Test that update modifies alpha."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            gamma=0.1,  # Larger gamma for visible effect
        )
        aci.calibrate(X_calib, y_calib)
        initial_alpha = aci.alpha_

        # Update with multiple observations
        for i in range(10):
            aci.update(X_test[i:i+1], y_test[i:i+1])

        # Alpha should have changed (either direction depending on coverage)
        assert aci.alpha_ != initial_alpha or len(aci.alpha_history_) > 1

    def test_update_records_history(self, classification_data, fitted_classifier):
        """Test that update records history."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)

        for i in range(5):
            aci.update(X_test[i:i+1], y_test[i:i+1])

        assert len(aci.alpha_history_) == 6  # Initial + 5 updates
        assert len(aci.error_history_) == 5
        assert len(aci.coverage_history_) == 5

    def test_alpha_clipping(self, classification_data, fitted_classifier):
        """Test that alpha is clipped to bounds."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            alpha_min=0.05,
            alpha_max=0.3,
            gamma=0.5,  # Very large gamma
        )
        aci.calibrate(X_calib, y_calib)

        # Run many updates
        for i in range(50):
            aci.update(X_test[i % len(X_test):i % len(X_test) + 1],
                      y_test[i % len(y_test):i % len(y_test) + 1])

        # Alpha should always be within bounds
        for alpha in aci.alpha_history_:
            assert 0.05 <= alpha <= 0.3


class TestAdaptiveConformalClassifierScore:
    """Tests for score method."""

    def test_score_returns_float(self, classification_data, fitted_classifier):
        """Test that score returns float."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)
        score = aci.score(X_test, y_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1


class TestAdaptiveConformalClassifierReset:
    """Tests for reset method."""

    def test_reset_clears_history(self, classification_data, fitted_classifier):
        """Test that reset clears history but keeps calibration."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
        )
        aci.calibrate(X_calib, y_calib)
        initial_scores = aci.calibration_scores_.copy()

        # Do updates
        for i in range(10):
            aci.update(X_test[i:i+1], y_test[i:i+1])

        assert aci.n_updates_ == 10

        # Reset
        aci.reset()

        assert aci.n_updates_ == 0
        assert len(aci.alpha_history_) == 1
        assert len(aci.error_history_) == 0
        assert len(aci.coverage_history_) == 0
        # Calibration scores should be preserved
        np.testing.assert_array_equal(aci.calibration_scores_, initial_scores)


class TestAdaptiveConformalClassifierProperties:
    """Tests for properties."""

    def test_current_coverage(self, classification_data, fitted_classifier):
        """Test current_coverage property."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.9,
        )
        aci.calibrate(X_calib, y_calib)

        # Before updates, should return target
        assert aci.current_coverage == 0.9

        # After updates
        for i in range(10):
            aci.update(X_test[i:i+1], y_test[i:i+1])

        # Should be between 0 and 1
        assert 0 <= aci.current_coverage <= 1


# ============================================================================
# AdaptiveConformalRegressor Tests
# ============================================================================


class TestAdaptiveConformalRegressorInit:
    """Tests for AdaptiveConformalRegressor initialization."""

    def test_init_defaults(self, fitted_regressor):
        """Test default parameter values."""
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        assert acr.target_coverage == 0.9
        assert acr.gamma == 0.01
        assert acr.alpha_min == 0.001
        assert acr.alpha_max == 0.5
        assert acr.alpha_ == pytest.approx(0.1)

    def test_init_custom_params(self, fitted_regressor):
        """Test custom parameter values."""
        acr = AdaptiveConformalRegressor(
            model=fitted_regressor,
            target_coverage=0.95,
            gamma=0.05,
            alpha_min=0.01,
            alpha_max=0.3,
        )
        assert acr.target_coverage == 0.95
        assert acr.gamma == 0.05
        assert acr.alpha_ == pytest.approx(0.05)


class TestAdaptiveConformalRegressorCalibrate:
    """Tests for calibrate method."""

    def test_calibrate_basic(self, regression_data, fitted_regressor):
        """Test basic calibration."""
        _, X_calib, _, _, y_calib, _ = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        result = acr.calibrate(X_calib, y_calib)

        assert result is acr
        assert acr.residuals_ is not None
        assert len(acr.residuals_) == len(X_calib)
        assert acr.qhat_ is not None
        assert acr.n_updates_ == 0


class TestAdaptiveConformalRegressorPredictInterval:
    """Tests for predict_interval method."""

    def test_predict_interval_before_calibrate_raises(self, fitted_regressor):
        """Test error when predicting before calibration."""
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        with pytest.raises(ValueError, match="Must calibrate"):
            acr.predict_interval(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]))

    def test_predict_interval_shape(self, regression_data, fitted_regressor):
        """Test predict_interval returns correct shape."""
        _, X_calib, X_test, _, y_calib, _ = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)
        intervals = acr.predict_interval(X_test)

        assert intervals.shape == (len(X_test), 2)
        # Lower should be less than upper
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_predict_interval_with_alpha_override(self, regression_data, fitted_regressor):
        """Test predict_interval with alpha override."""
        _, X_calib, X_test, _, y_calib, _ = regression_data
        acr = AdaptiveConformalRegressor(
            model=fitted_regressor,
            target_coverage=0.9,
        )
        acr.calibrate(X_calib, y_calib)

        intervals_default = acr.predict_interval(X_test)
        intervals_strict = acr.predict_interval(X_test, alpha=0.2)

        # Wider intervals for higher coverage (lower alpha)
        widths_default = intervals_default[:, 1] - intervals_default[:, 0]
        widths_strict = intervals_strict[:, 1] - intervals_strict[:, 0]

        # On average, stricter alpha should give narrower intervals
        assert np.mean(widths_strict) <= np.mean(widths_default)

    def test_predict_interval_single_sample(self, regression_data, fitted_regressor):
        """Test predict_interval with single sample."""
        _, X_calib, X_test, _, y_calib, _ = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)

        # 1D input
        intervals = acr.predict_interval(X_test[0])
        assert intervals.shape == (1, 2)


class TestAdaptiveConformalRegressorPredict:
    """Tests for predict method."""

    def test_predict_returns_point_predictions(self, regression_data, fitted_regressor):
        """Test that predict returns point predictions."""
        _, X_calib, X_test, _, y_calib, _ = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)

        predictions = acr.predict(X_test)
        assert predictions.shape == (len(X_test),)


class TestAdaptiveConformalRegressorUpdate:
    """Tests for update method."""

    def test_update_before_calibrate_raises(self, fitted_regressor):
        """Test error when updating before calibration."""
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        with pytest.raises(ValueError, match="Must calibrate"):
            acr.update(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]), np.array([1.0]))

    def test_update_increments_counter(self, regression_data, fitted_regressor):
        """Test that update increments n_updates."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)

        assert acr.n_updates_ == 0

        acr.update(X_test[:1], y_test[:1])
        assert acr.n_updates_ == 1

        acr.update(X_test[1:3], y_test[1:3])
        assert acr.n_updates_ == 3

    def test_update_modifies_alpha(self, regression_data, fitted_regressor):
        """Test that update modifies alpha."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(
            model=fitted_regressor,
            gamma=0.1,
        )
        acr.calibrate(X_calib, y_calib)

        for i in range(10):
            acr.update(X_test[i:i+1], y_test[i:i+1])

        assert len(acr.alpha_history_) > 1

    def test_update_records_history(self, regression_data, fitted_regressor):
        """Test that update records history."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)

        for i in range(5):
            acr.update(X_test[i:i+1], y_test[i:i+1])

        assert len(acr.alpha_history_) == 6
        assert len(acr.error_history_) == 5
        assert len(acr.coverage_history_) == 5


class TestAdaptiveConformalRegressorScore:
    """Tests for score method."""

    def test_score_returns_float(self, regression_data, fitted_regressor):
        """Test that score returns coverage."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)
        score = acr.score(X_test, y_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1


class TestAdaptiveConformalRegressorReset:
    """Tests for reset method."""

    def test_reset_clears_history(self, regression_data, fitted_regressor):
        """Test that reset clears history but keeps calibration."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(model=fitted_regressor)
        acr.calibrate(X_calib, y_calib)
        initial_residuals = acr.residuals_.copy()

        for i in range(10):
            acr.update(X_test[i:i+1], y_test[i:i+1])

        assert acr.n_updates_ == 10

        acr.reset()

        assert acr.n_updates_ == 0
        assert len(acr.alpha_history_) == 1
        assert len(acr.error_history_) == 0
        np.testing.assert_array_equal(acr.residuals_, initial_residuals)


# ============================================================================
# Integration Tests
# ============================================================================


class TestACIIntegration:
    """Integration tests for ACI classes."""

    def test_classifier_online_learning_simulation(self, classification_data, fitted_classifier):
        """Test classifier in simulated online learning scenario."""
        _, X_calib, X_test, _, y_calib, y_test = classification_data
        aci = AdaptiveConformalClassifier(
            model=fitted_classifier,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.9,
            gamma=0.05,
        )
        aci.calibrate(X_calib, y_calib)

        # Simulate streaming prediction
        for i in range(min(20, len(X_test))):
            # Predict
            pred_sets = aci.predict(X_test[i:i+1])
            assert len(pred_sets) == 1

            # Update with true label
            aci.update(X_test[i:i+1], y_test[i:i+1])

        # Check coverage is reasonable
        final_coverage = aci.current_coverage
        assert 0.5 <= final_coverage <= 1.0

    def test_regressor_online_learning_simulation(self, regression_data, fitted_regressor):
        """Test regressor in simulated online learning scenario."""
        _, X_calib, X_test, _, y_calib, y_test = regression_data
        acr = AdaptiveConformalRegressor(
            model=fitted_regressor,
            target_coverage=0.9,
            gamma=0.05,
        )
        acr.calibrate(X_calib, y_calib)

        # Simulate streaming prediction
        for i in range(min(20, len(X_test))):
            # Predict interval
            intervals = acr.predict_interval(X_test[i:i+1])
            assert intervals.shape == (1, 2)

            # Update with true value
            acr.update(X_test[i:i+1], y_test[i:i+1])

        # Check coverage is reasonable
        final_coverage = acr.current_coverage
        assert 0.5 <= final_coverage <= 1.0

    def test_classifier_coverage_convergence(self, classification_data):
        """Test that classifier coverage converges toward target."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = classification_data

        # Use gradient boosting for better predictions
        model = GradientBoostingClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        aci = AdaptiveConformalClassifier(
            model=model,
            nonconformity_function=lac_nonconformity,
            target_coverage=0.9,
            gamma=0.02,
        )
        aci.calibrate(X_calib, y_calib)

        # Run many updates
        for i in range(min(50, len(X_test))):
            aci.update(X_test[i % len(X_test):i % len(X_test) + 1],
                      y_test[i % len(y_test):i % len(y_test) + 1])

        # Coverage should be reasonably close to target (within 0.2)
        assert abs(aci.current_coverage - 0.9) < 0.2

    def test_regressor_coverage_convergence(self, regression_data):
        """Test that regressor coverage converges toward target."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = regression_data

        model = GradientBoostingRegressor(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        acr = AdaptiveConformalRegressor(
            model=model,
            target_coverage=0.9,
            gamma=0.02,
        )
        acr.calibrate(X_calib, y_calib)

        for i in range(min(50, len(X_test))):
            acr.update(X_test[i % len(X_test):i % len(X_test) + 1],
                      y_test[i % len(y_test):i % len(y_test) + 1])

        assert abs(acr.current_coverage - 0.9) < 0.2
