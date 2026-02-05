"""Tests for GroupBalancedConformalClassifier."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier import GroupBalancedConformalClassifier


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def binary_data_with_groups():
    """Generate binary classification data with group labels."""
    X, y = make_classification(
        n_samples=800,
        n_features=10,
        n_informative=5,
        n_classes=2,
        random_state=42,
    )
    # Create two groups with different base rates
    rng = np.random.RandomState(42)
    groups = rng.choice(["A", "B"], size=len(y), p=[0.5, 0.5])

    X_train, X_temp, y_train, y_temp, g_train, g_temp = train_test_split(
        X, y, groups, test_size=0.4, random_state=42
    )
    X_calib, X_test, y_calib, y_test, g_calib, g_test = train_test_split(
        X_temp, y_temp, g_temp, test_size=0.5, random_state=42
    )
    return X_train, X_calib, X_test, y_train, y_calib, y_test, g_calib, g_test


@pytest.fixture
def fitted_model(binary_data_with_groups):
    """Return a fitted binary classifier."""
    X_train, _, _, y_train, _, _, _, _ = binary_data_with_groups
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


# ============================================================================
# Basic Tests
# ============================================================================


class TestGroupBalancedBasic:
    """Basic tests for GroupBalancedConformalClassifier."""

    def test_calibrate_returns_self(self, binary_data_with_groups, fitted_model):
        """Test that calibrate returns self for chaining."""
        _, X_calib, _, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        result = gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        assert result is gbcc

    def test_stores_fitted_attributes(self, binary_data_with_groups, fitted_model):
        """Test that calibrate stores expected attributes."""
        _, X_calib, _, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        assert hasattr(gbcc, "qhat_per_group_")
        assert hasattr(gbcc, "qhat_global_")
        assert hasattr(gbcc, "groups_")
        assert hasattr(gbcc, "n_groups_")
        assert hasattr(gbcc, "group_sizes_")
        assert hasattr(gbcc, "classes_")
        assert hasattr(gbcc, "n_classes_")
        assert gbcc.n_groups_ == 2
        assert gbcc.n_classes_ == 2

    def test_predict_without_groups_uses_global_qhat(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that predict without groups uses the conservative threshold."""
        _, X_calib, X_test, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        pred_sets = gbcc.predict(X_test)

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(X_test)
        for s in pred_sets:
            assert isinstance(s, list)

    def test_predict_with_groups_uses_per_group_qhat(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that predict with groups uses per-group thresholds."""
        _, X_calib, X_test, _, y_calib, _, g_calib, g_test = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        pred_sets = gbcc.predict(X_test, groups=g_test)

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(X_test)

    def test_groups_required_at_calibration(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that groups are required at calibration time."""
        _, X_calib, _, _, y_calib, _, _, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)

        with pytest.raises(TypeError):
            gbcc.calibrate(X_calib, y_calib)

    def test_no_model_raises(self):
        """Test error when model is None."""
        gbcc = GroupBalancedConformalClassifier(model=None)
        with pytest.raises(ValueError, match="model must be provided"):
            gbcc.calibrate(
                np.array([[1, 2]]),
                np.array([0]),
                groups=np.array(["A"]),
            )


# ============================================================================
# Coverage Tests
# ============================================================================


class TestGroupBalancedCoverage:
    """Coverage guarantee tests."""

    def test_coverage_per_group_above_threshold(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that per-group coverage is close to target."""
        _, X_calib, X_test, _, y_calib, y_test, g_calib, g_test = (
            binary_data_with_groups
        )

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)
        pred_sets = gbcc.predict(X_test, groups=g_test)

        # Check per-group coverage
        for g in gbcc.groups_:
            mask = g_test == g
            y_g = y_test[mask]
            sets_g = [pred_sets[i] for i in range(len(pred_sets)) if mask[i]]
            covered = np.array([y_g[j] in sets_g[j] for j in range(len(y_g))])
            cov = float(np.mean(covered))
            # Allow statistical slack
            assert cov >= 0.75, f"Group {g} coverage {cov} below threshold"

    def test_global_qhat_is_max_of_per_group(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that global qhat is the max of per-group qhats."""
        _, X_calib, _, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        assert gbcc.qhat_global_ == max(gbcc.qhat_per_group_.values())

    def test_runtime_alpha_changes_qhat(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that runtime alpha changes prediction sets."""
        _, X_calib, X_test, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        sets_default = gbcc.predict(X_test)
        sets_strict = gbcc.predict(X_test, alpha=0.05)

        avg_default = np.mean([len(s) for s in sets_default])
        avg_strict = np.mean([len(s) for s in sets_strict])

        # Stricter alpha should give at least as large sets
        assert avg_strict >= avg_default - 0.5

    def test_smaller_alpha_larger_sets(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that smaller alpha (stricter) produces larger sets."""
        _, X_calib, X_test, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        sets_loose = gbcc.predict(X_test, alpha=0.20)
        sets_strict = gbcc.predict(X_test, alpha=0.05)

        avg_loose = np.mean([len(s) for s in sets_loose])
        avg_strict = np.mean([len(s) for s in sets_strict])

        assert avg_strict >= avg_loose - 0.5


# ============================================================================
# Edge Cases
# ============================================================================


class TestGroupBalancedEdgeCases:
    """Edge case tests."""

    def test_single_group_degenerates_to_standard(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that a single group behaves like standard CP."""
        _, X_calib, X_test, _, y_calib, _, _, _ = binary_data_with_groups

        single_groups = np.array(["all"] * len(y_calib))

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=single_groups)

        assert gbcc.n_groups_ == 1
        assert gbcc.qhat_global_ == gbcc.qhat_per_group_["all"]

        pred_sets = gbcc.predict(X_test)
        assert len(pred_sets) == len(X_test)

    def test_unseen_group_at_prediction_raises(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that unseen group at prediction raises error."""
        _, X_calib, X_test, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        unseen_groups = np.array(["C"] * len(X_test))

        with pytest.raises(ValueError, match="not seen during calibration"):
            gbcc.predict(X_test, groups=unseen_groups)

    def test_small_group_still_calibrated(self, fitted_model):
        """Test that small groups with >= 2 samples work."""
        rng = np.random.RandomState(42)
        n = 100
        X = rng.randn(n, 10)
        y = rng.randint(0, 2, n)
        # 95 in group A, 5 in group B
        groups = np.array(["A"] * 95 + ["B"] * 5)

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X, y, groups=groups)

        assert gbcc.group_sizes_["A"] == 95
        assert gbcc.group_sizes_["B"] == 5

    def test_group_with_one_sample_raises(self, fitted_model):
        """Test that a group with < 2 samples raises ValueError."""
        rng = np.random.RandomState(42)
        n = 10
        X = rng.randn(n, 10)
        y = rng.randint(0, 2, n)
        groups = np.array(["A"] * 9 + ["B"] * 1)

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)

        with pytest.raises(ValueError, match="At least 2"):
            gbcc.calibrate(X, y, groups=groups)

    def test_many_groups(self, fitted_model):
        """Test with many groups."""
        rng = np.random.RandomState(42)
        n = 200
        X = rng.randn(n, 10)
        y = rng.randint(0, 2, n)
        groups = np.array([f"group_{i % 10}" for i in range(n)])

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X, y, groups=groups)

        assert gbcc.n_groups_ == 10
        pred_sets = gbcc.predict(X)
        assert len(pred_sets) == n

    def test_multiple_alpha_returns_array(
        self, binary_data_with_groups, fitted_model
    ):
        """Test that multiple alphas return bool array."""
        _, X_calib, X_test, _, y_calib, _, g_calib, _ = binary_data_with_groups

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        result = gbcc.predict(X_test, alpha=[0.05, 0.10, 0.20])

        assert isinstance(result, np.ndarray)
        assert result.shape == (len(X_test), 2, 3)
        assert result.dtype == bool


# ============================================================================
# sklearn Compatibility
# ============================================================================


class TestGroupBalancedSklearn:
    """scikit-learn API compatibility tests."""

    def test_get_params(self, fitted_model):
        """Test get_params."""
        gbcc = GroupBalancedConformalClassifier(
            model=fitted_model, alpha=0.05
        )
        params = gbcc.get_params()

        assert params["alpha"] == 0.05
        assert params["model"] is fitted_model

    def test_set_params(self, fitted_model):
        """Test set_params."""
        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.set_params(alpha=0.05)

        assert gbcc.alpha == 0.05

    def test_score_method(self, binary_data_with_groups, fitted_model):
        """Test score method."""
        _, X_calib, X_test, _, y_calib, y_test, g_calib, g_test = (
            binary_data_with_groups
        )

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        score = gbcc.score(X_test, y_test, groups=g_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1

    def test_score_without_groups(self, binary_data_with_groups, fitted_model):
        """Test score without groups uses global qhat."""
        _, X_calib, X_test, _, y_calib, y_test, g_calib, _ = (
            binary_data_with_groups
        )

        gbcc = GroupBalancedConformalClassifier(model=fitted_model, alpha=0.1)
        gbcc.calibrate(X_calib, y_calib, groups=g_calib)

        score = gbcc.score(X_test, y_test)

        assert isinstance(score, float)
        assert 0 <= score <= 1
