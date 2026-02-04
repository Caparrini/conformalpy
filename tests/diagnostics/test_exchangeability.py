# File: tests/diagnostics/test_exchangeability.py
"""
Tests for exchangeability testing module.

Tests cover conformal p-value computation, PowerMartingale,
SimpleJumper, and the high-level ExchangeabilityTest class.
"""
import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def uniform_p_values():
    """Generate uniform p-values (exchangeable data)."""
    rng = np.random.default_rng(42)
    return rng.uniform(size=200)


@pytest.fixture
def non_uniform_p_values():
    """Generate non-uniform p-values (non-exchangeable data)."""
    rng = np.random.default_rng(42)
    # Concentrated near 0 = model is systematically wrong
    return rng.beta(a=0.3, b=5.0, size=200)


@pytest.fixture
def regression_data():
    """Generate regression data for integration tests."""
    X, y = make_regression(
        n_samples=600, n_features=5, noise=10.0, random_state=42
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


# =============================================================================
# Test: compute_conformal_p_values
# =============================================================================


class TestConformalPValues:
    """Tests for conformal p-value computation."""

    def test_returns_array(self):
        """Should return a numpy array."""
        from conformalpy.diagnostics import compute_conformal_p_values

        calib = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        test = np.array([0.2, 0.8])
        p_values = compute_conformal_p_values(calib, test, random_state=42)

        assert isinstance(p_values, np.ndarray)
        assert len(p_values) == 2

    def test_values_in_unit_interval(self):
        """P-values should be in (0, 1]."""
        from conformalpy.diagnostics import compute_conformal_p_values

        rng = np.random.default_rng(42)
        calib = rng.uniform(size=100)
        test = rng.uniform(size=50)

        p_values = compute_conformal_p_values(calib, test, random_state=42)

        assert np.all(p_values > 0)
        assert np.all(p_values <= 1)

    def test_small_score_gives_large_p_value(self):
        """Smaller nonconformity scores should get larger p-values."""
        from conformalpy.diagnostics import compute_conformal_p_values

        calib = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        test = np.array([0.05, 0.95])

        p_values = compute_conformal_p_values(calib, test, random_state=42)

        # Small score (0.05) should have high p-value (many calib >= it)
        # Large score (0.95) should have low p-value (few calib >= it)
        assert p_values[0] > p_values[1]

    def test_reproducibility(self):
        """Same random_state should produce same p-values."""
        from conformalpy.diagnostics import compute_conformal_p_values

        calib = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        test = np.array([0.2, 0.8])

        p1 = compute_conformal_p_values(calib, test, random_state=42)
        p2 = compute_conformal_p_values(calib, test, random_state=42)

        np.testing.assert_array_equal(p1, p2)

    def test_uniform_under_exchangeability(self):
        """P-values should be approximately uniform under exchangeability."""
        from conformalpy.diagnostics import compute_conformal_p_values
        from scipy.stats import kstest

        rng = np.random.default_rng(42)
        # Generate exchangeable data (all from same distribution)
        all_scores = rng.exponential(size=1000)
        calib = all_scores[:500]
        test = all_scores[500:]

        p_values = compute_conformal_p_values(calib, test, random_state=42)

        # KS test for uniformity
        stat, p = kstest(p_values, "uniform")
        assert p > 0.01, f"P-values not uniform: KS stat={stat:.4f}, p={p:.4f}"


# =============================================================================
# Test: PowerMartingale
# =============================================================================


class TestPowerMartingale:
    """Tests for the PowerMartingale class."""

    def test_initialization(self):
        """Should initialize with default values."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale()
        assert pm.epsilon == 0.92
        assert pm.current_value_ == 1.0
        assert len(pm.martingale_values_) == 1

    def test_invalid_epsilon(self):
        """Should raise ValueError for invalid epsilon."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        with pytest.raises(ValueError, match="epsilon"):
            PowerMartingale(epsilon=0.0)
        with pytest.raises(ValueError, match="epsilon"):
            PowerMartingale(epsilon=1.0)
        with pytest.raises(ValueError, match="epsilon"):
            PowerMartingale(epsilon=-0.5)

    def test_update_returns_values(self, uniform_p_values):
        """update() should return martingale values array."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale(epsilon=0.92)
        values = pm.update(uniform_p_values)

        assert isinstance(values, np.ndarray)
        assert len(values) == len(uniform_p_values)

    def test_stays_near_one_for_uniform(self, uniform_p_values):
        """Martingale should stay near 1 for uniform p-values."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale(epsilon=0.92)
        pm.update(uniform_p_values)

        # Should not exceed threshold under exchangeability (with high prob)
        assert not pm.exceeds_threshold(1000), (
            f"Martingale exceeded 1000 for uniform p-values: {pm.current_value_:.2f}"
        )

    def test_grows_for_non_uniform(self, non_uniform_p_values):
        """Martingale should grow for non-uniform (biased) p-values."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale(epsilon=0.92)
        pm.update(non_uniform_p_values)

        # Should exceed threshold for highly non-uniform p-values
        assert pm.exceeds_threshold(10), (
            f"Martingale didn't grow for biased p-values: {pm.current_value_:.2f}"
        )

    def test_reset(self, uniform_p_values):
        """reset() should restore initial state."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale()
        pm.update(uniform_p_values)
        pm.reset()

        assert pm.current_value_ == 1.0
        assert len(pm.martingale_values_) == 1

    def test_monotonic_product(self):
        """Martingale should be a product of betting values."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale

        pm = PowerMartingale(epsilon=0.5)
        p_values = np.array([0.3, 0.7, 0.1])
        pm.update(p_values)

        # Verify the product formula
        epsilon = 0.5
        expected = 1.0
        for p in p_values:
            expected *= epsilon * p ** (epsilon - 1)

        np.testing.assert_almost_equal(pm.current_value_, expected, decimal=10)


# =============================================================================
# Test: SimpleJumper
# =============================================================================


class TestSimpleJumper:
    """Tests for the SimpleJumper adaptive martingale."""

    def test_initialization(self):
        """Should initialize with default grid."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        sj = SimpleJumper()
        assert len(sj.epsilon_grid) > 0
        assert sj.current_value_ == 1.0

    def test_custom_grid(self):
        """Should accept custom epsilon grid."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        grid = [0.1, 0.5, 0.9]
        sj = SimpleJumper(epsilon_grid=grid)
        assert len(sj.epsilon_grid) == 3

    def test_invalid_grid(self):
        """Should raise for invalid epsilon values."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        with pytest.raises(ValueError, match="epsilon"):
            SimpleJumper(epsilon_grid=[0.0, 0.5])
        with pytest.raises(ValueError, match="epsilon"):
            SimpleJumper(epsilon_grid=[0.5, 1.0])

    def test_stays_near_one_for_uniform(self, uniform_p_values):
        """Should stay near 1 for uniform p-values."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        sj = SimpleJumper()
        sj.update(uniform_p_values)

        assert not sj.exceeds_threshold(1000)

    def test_grows_for_non_uniform(self, non_uniform_p_values):
        """Should grow for non-uniform p-values."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        sj = SimpleJumper()
        sj.update(non_uniform_p_values)

        assert sj.exceeds_threshold(10)

    def test_at_least_as_good_as_fixed(self, non_uniform_p_values):
        """SimpleJumper should be at least as powerful as any single epsilon."""
        from conformalpy.diagnostics.exchangeability import PowerMartingale, SimpleJumper

        sj = SimpleJumper()
        sj.update(non_uniform_p_values)

        # Compare with a fixed power martingale
        pm = PowerMartingale(epsilon=0.5)
        pm.update(non_uniform_p_values)

        # The grid (which includes 0.5) should always be >= the fixed version
        # Note: SimpleJumper takes max over grid, so it dominates each member
        assert max(sj.martingale_values_) >= max(pm.martingale_values_) * 0.99

    def test_best_epsilon(self, non_uniform_p_values):
        """best_epsilon() should return a valid epsilon."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        sj = SimpleJumper()
        sj.update(non_uniform_p_values)

        best = sj.best_epsilon()
        assert 0 < best < 1
        assert best in sj.epsilon_grid

    def test_reset(self, uniform_p_values):
        """reset() should restore initial state."""
        from conformalpy.diagnostics.exchangeability import SimpleJumper

        sj = SimpleJumper()
        sj.update(uniform_p_values)
        sj.reset()

        assert sj.current_value_ == 1.0
        assert np.all(sj.grid_values_ == 1.0)


# =============================================================================
# Test: ExchangeabilityTest
# =============================================================================


class TestExchangeabilityTest:
    """Tests for the high-level ExchangeabilityTest class."""

    def test_default_initialization(self):
        """Should initialize with default parameters."""
        from conformalpy.diagnostics import ExchangeabilityTest

        et = ExchangeabilityTest()
        assert et.method == "simple_jumper"
        assert et.threshold == 100.0

    @pytest.mark.parametrize("method", ["power", "simple_jumper"])
    def test_test_returns_dict(self, method):
        """test() should return a result dictionary."""
        from conformalpy.diagnostics import ExchangeabilityTest

        rng = np.random.default_rng(42)
        calib = rng.exponential(size=100)
        test = rng.exponential(size=50)

        et = ExchangeabilityTest(method=method, threshold=100)
        result = et.test(calib, test, random_state=42)

        assert isinstance(result, dict)
        assert "rejected" in result
        assert "max_martingale" in result
        assert "p_values" in result
        assert "martingale_values" in result
        assert "threshold" in result
        assert "significance" in result

    def test_not_rejected_for_exchangeable(self):
        """Should not reject exchangeability for iid data."""
        from conformalpy.diagnostics import ExchangeabilityTest

        rng = np.random.default_rng(42)
        # Same distribution for calib and test
        calib = rng.normal(size=200)
        test = rng.normal(size=100)

        et = ExchangeabilityTest(method="simple_jumper", threshold=100)
        result = et.test(calib, test, random_state=42)

        assert not result["rejected"], (
            f"Falsely rejected exchangeability: max_M={result['max_martingale']:.2f}"
        )

    def test_rejected_for_shifted_data(self):
        """Should reject exchangeability when distributions differ."""
        from conformalpy.diagnostics import ExchangeabilityTest

        rng = np.random.default_rng(42)
        calib = rng.normal(loc=0, scale=1, size=200)
        # Test data from very different distribution
        test = rng.normal(loc=10, scale=1, size=200)

        et = ExchangeabilityTest(method="simple_jumper", threshold=100)
        result = et.test(calib, test, random_state=42)

        assert result["rejected"], (
            f"Failed to detect distribution shift: max_M={result['max_martingale']:.2f}"
        )

    def test_test_from_p_values(self, uniform_p_values):
        """test_from_p_values() should work with pre-computed p-values."""
        from conformalpy.diagnostics import ExchangeabilityTest

        et = ExchangeabilityTest(threshold=100)
        result = et.test_from_p_values(uniform_p_values)

        assert isinstance(result, dict)
        assert "rejected" in result
        assert len(result["p_values"]) == len(uniform_p_values)

    def test_significance_level(self):
        """Significance should be 1/threshold."""
        from conformalpy.diagnostics import ExchangeabilityTest

        et = ExchangeabilityTest(threshold=20)
        rng = np.random.default_rng(42)
        result = et.test(rng.normal(size=100), rng.normal(size=50))

        assert result["significance"] == pytest.approx(0.05)

    def test_invalid_method(self):
        """Should raise for invalid method."""
        from conformalpy.diagnostics import ExchangeabilityTest

        et = ExchangeabilityTest(method="invalid")
        with pytest.raises(ValueError, match="method"):
            et.test(np.array([1, 2, 3]), np.array([4, 5]))

    def test_stores_attributes(self):
        """Should store attributes after test()."""
        from conformalpy.diagnostics import ExchangeabilityTest

        rng = np.random.default_rng(42)
        et = ExchangeabilityTest()
        et.test(rng.normal(size=100), rng.normal(size=50))

        assert hasattr(et, "martingale_")
        assert hasattr(et, "p_values_")
        assert hasattr(et, "rejected_")
        assert hasattr(et, "max_martingale_")


# =============================================================================
# Test: Integration with ConformalRegressor
# =============================================================================


class TestExchangeabilityIntegration:
    """Integration tests with conformal regressors."""

    def test_with_conformal_regressor(self, regression_data):
        """Should work end-to-end with ConformalRegressor."""
        from conformalpy.diagnostics import ExchangeabilityTest
        from conformalpy.regressor import ConformalRegressor

        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(regression_data["X_train"], regression_data["y_train"])

        # Calibrate
        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # Compute test scores
        test_preds = model.predict(regression_data["X_test"])
        test_scores = np.abs(regression_data["y_test"] - test_preds)

        # Test exchangeability
        et = ExchangeabilityTest(threshold=100)
        result = et.test(cr.calibration_scores_, test_scores, random_state=42)

        # Should not reject for same-distribution data
        assert isinstance(result["rejected"], bool)
        assert len(result["p_values"]) == len(test_scores)

    def test_detects_drift_in_regression(self, regression_data):
        """Should detect when test distribution differs from calibration."""
        from conformalpy.diagnostics import ExchangeabilityTest
        from conformalpy.regressor import ConformalRegressor

        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(regression_data["X_train"], regression_data["y_train"])

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # Create shifted test data (simulate distribution drift)
        X_shifted = regression_data["X_test"] + 20  # Large shift
        test_preds = model.predict(X_shifted)
        test_scores = np.abs(regression_data["y_test"] - test_preds)

        et = ExchangeabilityTest(threshold=20)
        result = et.test(cr.calibration_scores_, test_scores, random_state=42)

        assert result["rejected"], (
            f"Failed to detect distribution drift: max_M={result['max_martingale']:.2f}"
        )


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestExchangeabilityEdgeCases:
    """Tests for edge cases."""

    def test_single_test_point(self):
        """Should handle a single test point."""
        from conformalpy.diagnostics import ExchangeabilityTest

        et = ExchangeabilityTest()
        result = et.test(np.array([1, 2, 3, 4, 5]), np.array([3]), random_state=42)

        assert len(result["p_values"]) == 1
        assert len(result["martingale_values"]) == 1

    def test_large_sample(self):
        """Should handle large samples efficiently."""
        from conformalpy.diagnostics import ExchangeabilityTest

        rng = np.random.default_rng(42)
        calib = rng.normal(size=5000)
        test = rng.normal(size=1000)

        et = ExchangeabilityTest()
        result = et.test(calib, test, random_state=42)

        assert len(result["martingale_values"]) == 1000

    def test_identical_scores(self):
        """Should handle identical scores (all ties)."""
        from conformalpy.diagnostics import compute_conformal_p_values

        calib = np.ones(10)
        test = np.ones(5)

        p_values = compute_conformal_p_values(calib, test, random_state=42)
        # All scores equal, so all p-values should be close to 1
        assert np.all(p_values > 0)
        assert np.all(p_values <= 1)
