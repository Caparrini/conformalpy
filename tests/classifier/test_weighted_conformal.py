# File: tests/classifier/test_weighted_conformal.py
"""
Tests for WeightedConformalClassifier.

Weighted Conformal Prediction handles covariate shift by using importance
weights when computing calibration quantiles.

Reference:
    Tibshirani et al. (2019). "Conformal Prediction Under Covariate Shift."
    NeurIPS.
"""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def binary_data():
    """Binary classification dataset."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_classes=2,
        n_informative=5,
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
def multiclass_data():
    """Multiclass classification dataset."""
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_classes=4,
        n_informative=6,
        n_clusters_per_class=1,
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
def fitted_rf(binary_data):
    """Fitted Random Forest classifier."""
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(binary_data["X_train"], binary_data["y_train"])
    return rf


@pytest.fixture
def fitted_multiclass_rf(multiclass_data):
    """Fitted Random Forest for multiclass."""
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(multiclass_data["X_train"], multiclass_data["y_train"])
    return rf


# =============================================================================
# Test: Initialization
# =============================================================================


class TestWeightedConformalInit:
    """Tests for WeightedConformalClassifier initialization."""

    def test_init_defaults(self):
        """Test default initialization."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier()
        assert wcc.model is None
        assert wcc.alpha == 0.1
        assert wcc.nonconformity_function is None
        assert wcc.random_state is None

    def test_init_custom_params(self, fitted_rf):
        """Test initialization with custom parameters."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            alpha=0.05,
            nonconformity_function=lac_nonconformity,
            random_state=123,
        )
        assert wcc.model == fitted_rf
        assert wcc.alpha == 0.05
        assert wcc.nonconformity_function == lac_nonconformity
        assert wcc.random_state == 123


# =============================================================================
# Test: Calibration
# =============================================================================


class TestWeightedConformalCalibrate:
    """Tests for calibration."""

    def test_calibrate_returns_scores(self, fitted_rf, binary_data):
        """Calibrate should return nonconformity scores."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        scores = wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(binary_data["y_calib"])

    def test_calibrate_sets_attributes(self, fitted_rf, binary_data):
        """Calibrate should set fitted attributes."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        assert hasattr(wcc, "classes_")
        assert hasattr(wcc, "n_classes_")
        assert hasattr(wcc, "qhat_")
        assert hasattr(wcc, "calibration_scores_")
        assert hasattr(wcc, "calibration_weights_")

    def test_calibrate_with_uniform_weights(self, fitted_rf, binary_data):
        """Calibrate with uniform weights should work."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        n_calib = len(binary_data["y_calib"])
        weights = np.ones(n_calib)

        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"], weights=weights)

        assert wcc.qhat_ is not None
        assert np.allclose(wcc.calibration_weights_, 1.0 / n_calib)

    def test_calibrate_with_custom_weights(self, fitted_rf, binary_data):
        """Calibrate with custom weights should work."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        n_calib = len(binary_data["y_calib"])
        # Create some non-uniform weights
        weights = np.random.RandomState(42).uniform(0.5, 2.0, n_calib)

        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"], weights=weights)

        assert wcc.qhat_ is not None
        assert len(wcc.calibration_weights_) == n_calib

    def test_calibrate_without_nonconformity_function(self, fitted_rf, binary_data):
        """Calibrate without explicit nonconformity function should use default LAC."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf)
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        # Should work with default LAC scoring
        assert wcc.qhat_ is not None


# =============================================================================
# Test: Input Validation
# =============================================================================


class TestWeightedConformalValidation:
    """Tests for input validation."""

    def test_calibrate_without_model_raises(self, binary_data):
        """Calibrate without model should raise."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier()
        with pytest.raises(ValueError, match="Model must be set"):
            wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

    def test_calibrate_wrong_weights_length(self, fitted_rf, binary_data):
        """Weights with wrong length should raise."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf)
        wrong_weights = np.ones(10)  # Wrong length

        with pytest.raises(ValueError, match="must match"):
            wcc.calibrate(
                binary_data["X_calib"],
                binary_data["y_calib"],
                weights=wrong_weights,
            )

    def test_calibrate_negative_weights_raises(self, fitted_rf, binary_data):
        """Negative weights should raise."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf)
        n_calib = len(binary_data["y_calib"])
        negative_weights = np.ones(n_calib)
        negative_weights[0] = -1.0

        with pytest.raises(ValueError, match="non-negative"):
            wcc.calibrate(
                binary_data["X_calib"],
                binary_data["y_calib"],
                weights=negative_weights,
            )

    def test_predict_before_calibrate_raises(self, fitted_rf, binary_data):
        """Predict before calibrate should raise."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf)
        with pytest.raises(ValueError, match="calibrated"):
            wcc.predict(binary_data["X_test"])


# =============================================================================
# Test: Prediction
# =============================================================================


class TestWeightedConformalPredict:
    """Tests for prediction."""

    def test_predict_returns_list_of_lists(self, fitted_rf, binary_data):
        """Predict should return list of lists."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])
        pred_sets = wcc.predict(binary_data["X_test"])

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(binary_data["X_test"])
        assert all(isinstance(s, list) for s in pred_sets)

    def test_predict_with_alpha_override(self, fitted_rf, binary_data):
        """Predict with different alpha should work."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        pred_05 = wcc.predict(binary_data["X_test"], alpha=0.05)
        pred_20 = wcc.predict(binary_data["X_test"], alpha=0.20)

        # Smaller alpha -> larger sets (higher coverage target)
        sizes_05 = [len(s) for s in pred_05]
        sizes_20 = [len(s) for s in pred_20]

        assert np.mean(sizes_05) >= np.mean(sizes_20)

    def test_predict_multiple_alphas(self, fitted_rf, binary_data):
        """Predict with multiple alphas should return 3D array."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        alphas = [0.05, 0.10, 0.20]
        result = wcc.predict(binary_data["X_test"], alpha=alphas)

        n_test = len(binary_data["X_test"])
        assert result.shape == (n_test, 2, 3)  # (samples, classes, alphas)
        assert result.dtype == bool


# =============================================================================
# Test: Coverage
# =============================================================================


class TestWeightedConformalCoverage:
    """Tests for coverage guarantees."""

    def test_marginal_coverage_unweighted(self, fitted_rf, binary_data):
        """Marginal coverage should be near target for unweighted case."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        alpha = 0.1
        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        coverage = wcc.score(binary_data["X_test"], binary_data["y_test"])

        # With finite samples, allow some slack
        assert coverage >= 1 - alpha - 0.10

    def test_marginal_coverage_multiclass(self, fitted_multiclass_rf, multiclass_data):
        """Marginal coverage for multiclass should be near target."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        alpha = 0.1
        wcc = WeightedConformalClassifier(
            model=fitted_multiclass_rf,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])

        coverage = wcc.score(multiclass_data["X_test"], multiclass_data["y_test"])

        assert coverage >= 1 - alpha - 0.10

    def test_coverage_with_weights(self, fitted_rf, binary_data):
        """Coverage with weights should still be reasonable."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        alpha = 0.1
        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
        )

        # Create some random weights
        n_calib = len(binary_data["y_calib"])
        rng = np.random.RandomState(42)
        weights = rng.uniform(0.5, 2.0, n_calib)

        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"], weights=weights)

        coverage = wcc.score(binary_data["X_test"], binary_data["y_test"])

        # Coverage may vary with weights, but should still be reasonable
        assert 0.5 < coverage < 1.0


# =============================================================================
# Test: Weighted Quantile Function
# =============================================================================


class TestWeightedQuantile:
    """Tests for weighted quantile computation."""

    def test_weighted_quantile_uniform_weights(self):
        """Weighted quantile with uniform weights should match regular quantile."""
        from conformalpy.classifier.weighted_conformal import weighted_quantile

        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = np.ones(5)

        q50 = weighted_quantile(scores, weights, 0.5)
        q90 = weighted_quantile(scores, weights, 0.9)

        # With uniform weights, should be close to regular quantile
        assert 2.0 <= q50 <= 4.0
        assert q90 >= 4.0

    def test_weighted_quantile_non_uniform(self):
        """Weighted quantile with non-uniform weights."""
        from conformalpy.classifier.weighted_conformal import weighted_quantile

        scores = np.array([1.0, 2.0, 3.0])
        # Weight heavily on first score
        weights = np.array([10.0, 1.0, 1.0])

        q50 = weighted_quantile(scores, weights, 0.5)

        # Should be pulled toward the heavily weighted score
        assert q50 <= 2.0

    def test_weighted_quantile_empty_array(self):
        """Weighted quantile of empty array should return inf."""
        from conformalpy.classifier.weighted_conformal import weighted_quantile

        scores = np.array([])
        weights = np.array([])

        result = weighted_quantile(scores, weights, 0.5)
        assert np.isinf(result)


# =============================================================================
# Test: Top-K Prediction
# =============================================================================


class TestWeightedConformalTopK:
    """Tests for top-K prediction."""

    def test_predict_top_k(self, fitted_multiclass_rf, multiclass_data):
        """predict_top_k should return exactly k classes."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_multiclass_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])

        k = 2
        top_k_sets = wcc.predict_top_k(multiclass_data["X_test"], k=k)

        assert len(top_k_sets) == len(multiclass_data["X_test"])
        assert all(len(s) == k for s in top_k_sets)

    def test_predict_top_k_invalid_k(self, fitted_rf, binary_data):
        """Invalid k should raise."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf)
        wcc.calibrate(binary_data["X_calib"], binary_data["y_calib"])

        with pytest.raises(ValueError, match="positive integer"):
            wcc.predict_top_k(binary_data["X_test"], k=0)

        with pytest.raises(ValueError, match="exceeds"):
            wcc.predict_top_k(binary_data["X_test"], k=10)


# =============================================================================
# Test: Sklearn Compatibility
# =============================================================================


class TestWeightedConformalSklearn:
    """Tests for sklearn compatibility."""

    def test_get_params(self, fitted_rf):
        """get_params should return all constructor parameters."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            alpha=0.05,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        params = wcc.get_params()

        assert params["model"] == fitted_rf
        assert params["alpha"] == 0.05
        assert params["nonconformity_function"] == lac_nonconformity
        assert params["random_state"] == 42

    def test_set_params(self, fitted_rf):
        """set_params should update parameters."""
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf, alpha=0.1)
        wcc.set_params(alpha=0.05)

        assert wcc.alpha == 0.05

    def test_clone(self, fitted_rf):
        """sklearn clone should work."""
        from sklearn.base import clone
        from conformalpy.classifier import WeightedConformalClassifier

        wcc = WeightedConformalClassifier(model=fitted_rf, alpha=0.05)
        wcc_clone = clone(wcc)

        # Clone creates a new object with same parameters
        assert wcc_clone is not wcc
        assert wcc_clone.alpha == 0.05

    def test_fit_method(self, fitted_rf, binary_data):
        """fit() should work as alias for calibrate()."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        wcc = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        result = wcc.fit(binary_data["X_calib"], binary_data["y_calib"])

        assert result is wcc
        assert wcc.qhat_ is not None


# =============================================================================
# Test: Covariate Shift Scenario
# =============================================================================


class TestWeightedConformalCovariateShift:
    """Tests for covariate shift handling."""

    def test_weights_affect_qhat(self, fitted_rf, binary_data):
        """Different weights should affect the computation path."""
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        n_calib = len(binary_data["y_calib"])

        # Create weights that heavily favor samples with high scores
        # First calibrate to get scores
        wcc_temp = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc_temp.calibrate(binary_data["X_calib"], binary_data["y_calib"])
        scores = wcc_temp.calibration_scores_

        # Create extreme weights: high weight on high-score samples
        weights_high = np.ones(n_calib)
        high_score_mask = scores > np.median(scores)
        weights_high[high_score_mask] = 100.0

        # Create extreme weights: high weight on low-score samples
        weights_low = np.ones(n_calib)
        weights_low[~high_score_mask] = 100.0

        # Calibrate with each set of weights
        wcc_high = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc_high.calibrate(
            binary_data["X_calib"], binary_data["y_calib"], weights=weights_high
        )

        wcc_low = WeightedConformalClassifier(
            model=fitted_rf,
            nonconformity_function=lac_nonconformity,
        )
        wcc_low.calibrate(
            binary_data["X_calib"], binary_data["y_calib"], weights=weights_low
        )

        # With extreme weights, qhat values should differ
        # High weight on high scores -> higher qhat
        # High weight on low scores -> lower qhat
        assert wcc_high.qhat_ >= wcc_low.qhat_

    def test_simulated_covariate_shift(self):
        """
        Test coverage under simulated covariate shift.

        We simulate a scenario where test distribution differs from calibration
        by systematically shifting feature values.
        """
        from conformalpy.classifier import WeightedConformalClassifier
        from conformalpy.nonconformity import lac_nonconformity

        # Create data
        rng = np.random.RandomState(42)
        n = 500

        # Calibration data: X from N(0, 1)
        X_train = rng.randn(n, 5)
        y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(int)

        X_calib = rng.randn(n, 5)
        y_calib = (X_calib[:, 0] + X_calib[:, 1] > 0).astype(int)

        # Test data: X from N(1, 1) - shifted!
        X_test = rng.randn(n, 5) + 1.0
        y_test = (X_test[:, 0] + X_test[:, 1] > 0).astype(int)

        # Train model
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        # Estimate importance weights using simple density ratio
        # P_test(x) / P_calib(x) ≈ exp(-||x-1||^2/2 + ||x||^2/2) = exp(x.sum() - d/2)
        # For simplicity, use a heuristic based on first feature
        weights = np.exp(X_calib.sum(axis=1) - 2.5)
        weights = np.clip(weights, 0.1, 10.0)  # Clip extreme weights

        # Calibrate with weights
        wcc = WeightedConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        wcc.calibrate(X_calib, y_calib, weights=weights)

        # Check that we get prediction sets
        pred_sets = wcc.predict(X_test)
        assert len(pred_sets) == n

        # Coverage may be affected by shift, but should be non-trivial
        coverage = wcc.score(X_test, y_test)
        assert 0.4 < coverage < 1.0
