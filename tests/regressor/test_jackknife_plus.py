# File: tests/regressor/test_jackknife_plus.py
"""
Tests for Jackknife+ conformal regression.

Jackknife+ is the leave-one-out (LOO) variant of CV+, providing
valid prediction intervals without a separate calibration set.

Benefits:
- Uses all data for training and calibration
- Maximum use of available samples
- Finite-sample coverage guarantee
"""

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def regression_data():
    """Generate regression data for Jackknife+ tests."""
    np.random.seed(42)
    X, y = make_regression(
        n_samples=200,  # Small for LOO efficiency
        n_features=10,
        n_informative=5,
        noise=10,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


@pytest.fixture
def heteroscedastic_data():
    """Generate heteroscedastic regression data."""
    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 5)
    noise_scale = 1 + 2 * np.abs(X[:, 0])
    y = 3 * X[:, 0] + 2 * X[:, 1] + np.random.randn(n_samples) * noise_scale

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


# =============================================================================
# Test: Basic Functionality
# =============================================================================


class TestJackknifePlusBasic:
    """Tests for basic Jackknife+ functionality."""

    def test_fit_returns_self(self, regression_data):
        """fit() should return self for method chaining."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        result = jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )

        assert result is jp

    def test_stores_fitted_attributes(self, regression_data):
        """Should store qhat_ and residuals_ after fit."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )

        assert hasattr(jp, "qhat_")
        assert hasattr(jp, "residuals_")
        assert len(jp.residuals_) == len(regression_data["X_train"])

    def test_predict_interval_returns_correct_shape(self, regression_data):
        """predict_interval() should return (n_samples, 2) array."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )
        intervals = jp.predict_interval(regression_data["X_test"])

        assert intervals.shape == (len(regression_data["X_test"]), 2)

    def test_intervals_valid(self, regression_data):
        """Lower bound should be <= upper bound."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )
        intervals = jp.predict_interval(regression_data["X_test"])

        assert np.all(intervals[:, 0] <= intervals[:, 1])


# =============================================================================
# Test: Coverage Guarantee
# =============================================================================


class TestJackknifePlusCoverage:
    """Tests for Jackknife+ coverage guarantees."""

    def test_coverage_basic(self, regression_data):
        """Coverage should be >= 1 - alpha."""
        from conformalpy.evaluation import interval_coverage_score
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=RandomForestRegressor(n_estimators=50, random_state=42),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )
        intervals = jp.predict_interval(regression_data["X_test"])

        coverage = interval_coverage_score(regression_data["y_test"], intervals)
        # Allow tolerance for finite sample
        assert coverage >= 0.80, f"Coverage {coverage:.2%} < 0.80"

    def test_score_returns_coverage(self, regression_data):
        """score() should return coverage on test data."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=RandomForestRegressor(n_estimators=50, random_state=42),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )
        score = jp.score(
            regression_data["X_test"],
            regression_data["y_test"],
        )

        assert 0 <= score <= 1
        assert score >= 0.80


# =============================================================================
# Test: Leave-One-Out Behavior
# =============================================================================


class TestJackknifePlusLOO:
    """Tests for Jackknife+ leave-one-out mechanics."""

    def test_stores_loo_residuals(self, regression_data):
        """Should store LOO residuals equal to training set size."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )

        assert hasattr(jp, "residuals_")
        assert len(jp.residuals_) == len(regression_data["X_train"])

    def test_refits_model_on_full_data(self, regression_data):
        """After LOO, should refit model on full training data."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )

        # Final model should be fitted on full data
        assert hasattr(jp, "model_")
        # Can make predictions
        preds = jp.model_.predict(regression_data["X_test"][:5])
        assert len(preds) == 5


# =============================================================================
# Test: Different Alpha Values
# =============================================================================


class TestJackknifePlusAlpha:
    """Tests for Jackknife+ with different alpha values."""

    def test_smaller_alpha_wider_intervals(self, regression_data):
        """Smaller alpha should produce wider intervals on average."""
        from conformalpy.evaluation import average_interval_width
        from conformalpy.regressor import JackknifePlusRegressor

        results = {}
        for alpha in [0.05, 0.1, 0.2]:
            jp = JackknifePlusRegressor(
                base_estimator=Ridge(),
                alpha=alpha,
            )

            jp.fit(
                regression_data["X_train"],
                regression_data["y_train"],
            )
            intervals = jp.predict_interval(regression_data["X_test"])
            results[alpha] = average_interval_width(intervals)

        # Smaller alpha => wider intervals
        assert results[0.05] >= results[0.1]
        assert results[0.1] >= results[0.2]


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================


class TestJackknifePlusSklearn:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, regression_data):
        """get_params() should return constructor parameters."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        params = jp.get_params()

        assert "alpha" in params
        assert "base_estimator" in params
        assert params["alpha"] == 0.1

    def test_set_params(self, regression_data):
        """set_params() should update parameters."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp.set_params(alpha=0.2)

        assert jp.alpha == 0.2

    def test_clone_works(self, regression_data):
        """sklearn clone() should work."""
        from sklearn.base import clone

        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        jp_clone = clone(jp)

        assert jp_clone.alpha == jp.alpha


# =============================================================================
# Test: Error Handling
# =============================================================================


class TestJackknifePlusErrors:
    """Tests for error handling."""

    def test_predict_before_fit_raises(self, regression_data):
        """predict_interval() before fit() should raise error."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
        )

        with pytest.raises((NotFittedError, ValueError)):
            jp.predict_interval(regression_data["X_test"])

    def test_no_base_estimator_raises(self, regression_data):
        """Missing base_estimator should raise error."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=None,
            alpha=0.1,
        )

        with pytest.raises(ValueError):
            jp.fit(
                regression_data["X_train"],
                regression_data["y_train"],
            )


# =============================================================================
# Test: CV+ Mode (faster alternative)
# =============================================================================


class TestJackknifePlusCVMode:
    """Tests for CV+ mode as faster alternative to full LOO."""

    def test_cv_mode(self, regression_data):
        """Should support CV-based residuals instead of LOO."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
            cv=5,  # Use 5-fold CV instead of LOO
        )

        jp.fit(
            regression_data["X_train"],
            regression_data["y_train"],
        )
        intervals = jp.predict_interval(regression_data["X_test"])

        assert intervals.shape == (len(regression_data["X_test"]), 2)


# =============================================================================
# Test: Per-fold estimators (proper Barber et al. 2021 jackknife+)
# =============================================================================


class TestJackknifePlusPerFoldEstimators:
    """The reimplementation must retain per-fold estimators and use them
    at predict time, not just a single refit-on-full-data model."""

    def test_stores_per_fold_estimators_loo(self, regression_data):
        """LOO mode should retain n per-fold estimators."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(base_estimator=Ridge(), alpha=0.1)
        jp.fit(regression_data["X_train"], regression_data["y_train"])

        n_train = len(regression_data["X_train"])
        assert hasattr(jp, "estimators_")
        assert len(jp.estimators_) == n_train
        assert hasattr(jp, "fold_assignment_")
        assert jp.fold_assignment_.shape == (n_train,)
        # Each LOO sample i is held out exactly by estimator i.
        assert np.array_equal(jp.fold_assignment_, np.arange(n_train))

    def test_stores_per_fold_estimators_kfold(self, regression_data):
        """K-fold mode should retain K per-fold estimators."""
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(base_estimator=Ridge(), alpha=0.1, cv=5, random_state=0)
        jp.fit(regression_data["X_train"], regression_data["y_train"])

        assert len(jp.estimators_) == 5
        assert jp.fold_assignment_.min() >= 0
        assert jp.fold_assignment_.max() == 4

    def test_intervals_use_per_fold_predictions(self, regression_data):
        """Intervals must depend on the per-fold estimators, not just qhat.

        Removing one of the stored estimators after fit should change the
        produced intervals (the new implementation reads from
        ``self.estimators_`` at predict time).
        """
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(base_estimator=Ridge(), alpha=0.1, cv=5, random_state=0)
        jp.fit(regression_data["X_train"], regression_data["y_train"])
        intervals_before = jp.predict_interval(regression_data["X_test"][:5])

        # Replace one estimator with a heavily biased one and verify that
        # predict_interval changes — proves it actually consults the
        # per-fold predictors rather than ignoring them.
        biased = Ridge()
        biased.fit(
            regression_data["X_train"],
            regression_data["y_train"] + 1e6,
        )
        jp.estimators_[0] = biased
        intervals_after = jp.predict_interval(regression_data["X_test"][:5])

        assert not np.allclose(intervals_before, intervals_after)


# =============================================================================
# Test: Empirical coverage close to nominal on a controlled problem
# =============================================================================


class TestJackknifePlusEmpiricalCoverage:
    """Sanity check that the new construction achieves nominal coverage."""

    def test_kfold_coverage_close_to_target(self):
        """On a benign problem with a well-specified model, empirical
        coverage with K-fold CV+ should be at least 1 − α minus a small
        finite-sample slack."""
        from conformalpy.regressor import JackknifePlusRegressor

        rng = np.random.default_rng(0)
        n = 500
        X = rng.normal(size=(n, 3))
        y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=1.0, size=n)
        X_test = rng.normal(size=(2000, 3))
        y_test = X_test @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=1.0, size=2000)

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
            cv=10,
            random_state=0,
        )
        jp.fit(X, y)
        intervals = jp.predict_interval(X_test)
        coverage = float(np.mean((y_test >= intervals[:, 0]) & (y_test <= intervals[:, 1])))
        assert coverage >= 0.85, f"Coverage {coverage:.3f} < 0.85"
