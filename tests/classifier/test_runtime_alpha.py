# File: tests/classifier/test_runtime_alpha.py
"""
Tests for runtime alpha parameter in ConformalClassifier.predict().

This tests the MAPIE-like feature of specifying alpha at prediction time
without needing to recalibrate.
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity import lac_nonconformity


@pytest.fixture
def binary_data():
    """Create binary classification data with train/calib/test splits."""
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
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
def multiclass_data():
    """Create multiclass classification data."""
    X, y = make_classification(
        n_samples=1200,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=4,
        n_clusters_per_class=1,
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
def fitted_classifier(binary_data):
    """Create a fitted and calibrated ConformalClassifier."""
    X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    cc = ConformalClassifier(
        model=model,
        alpha=0.1,
        nonconformity_function=lac_nonconformity,
    )
    cc.calibrate(X_calib, y_calib)
    return cc, X_test, y_test


class TestPredictWithScalarAlpha:
    """Test predict() with scalar alpha parameter."""

    def test_default_alpha_returns_list(self, fitted_classifier):
        """Default alpha (None) should return list[list[int]]."""
        cc, X_test, _ = fitted_classifier
        sets = cc.predict(X_test)

        assert isinstance(sets, list)
        assert all(isinstance(s, list) for s in sets)
        assert len(sets) == len(X_test)

    def test_scalar_alpha_returns_list(self, fitted_classifier):
        """Scalar alpha should return list[list[int]]."""
        cc, X_test, _ = fitted_classifier
        sets = cc.predict(X_test, alpha=0.05)

        assert isinstance(sets, list)
        assert all(isinstance(s, list) for s in sets)
        assert len(sets) == len(X_test)

    def test_stricter_alpha_larger_sets(self, fitted_classifier):
        """Smaller alpha (stricter) should produce larger prediction sets on average."""
        cc, X_test, _ = fitted_classifier

        sets_strict = cc.predict(X_test, alpha=0.05)  # 95% coverage target
        sets_loose = cc.predict(X_test, alpha=0.20)   # 80% coverage target

        avg_size_strict = np.mean([len(s) for s in sets_strict])
        avg_size_loose = np.mean([len(s) for s in sets_loose])

        # Stricter alpha should give larger or equal sets
        assert avg_size_strict >= avg_size_loose

    def test_override_init_alpha(self, fitted_classifier):
        """Runtime alpha should override init alpha."""
        cc, X_test, _ = fitted_classifier

        # Init alpha was 0.1, override with 0.05
        sets_default = cc.predict(X_test)  # Uses 0.1
        sets_override = cc.predict(X_test, alpha=0.05)  # Override

        # Different alphas should generally produce different results
        # (at least for some samples)
        default_sizes = [len(s) for s in sets_default]
        override_sizes = [len(s) for s in sets_override]

        # At stricter alpha, average size should be >= default
        assert np.mean(override_sizes) >= np.mean(default_sizes) - 0.1  # Allow small tolerance


class TestPredictWithMultipleAlphas:
    """Test predict() with array of alpha values."""

    def test_array_alpha_returns_ndarray(self, fitted_classifier):
        """Array alpha should return (n_samples, n_classes, n_alphas) bool array."""
        cc, X_test, _ = fitted_classifier
        alphas = [0.05, 0.1, 0.2]

        result = cc.predict(X_test, alpha=alphas)

        assert isinstance(result, np.ndarray)
        assert result.dtype == bool
        assert result.shape == (len(X_test), 2, 3)  # Binary classification

    def test_coverage_ordering(self, fitted_classifier):
        """Coverage should decrease as alpha increases."""
        cc, X_test, y_test = fitted_classifier
        alphas = [0.05, 0.1, 0.15, 0.2]

        result = cc.predict(X_test, alpha=alphas)

        # Compute coverage for each alpha
        coverages = []
        for a_idx in range(len(alphas)):
            # For each sample, check if true label is in the set
            covered = [
                result[i, y_test[i], a_idx]
                for i in range(len(y_test))
            ]
            coverages.append(np.mean(covered))

        # Coverage should (generally) decrease as alpha increases
        # Allow some tolerance due to finite sample effects
        for i in range(len(coverages) - 1):
            assert coverages[i] >= coverages[i + 1] - 0.05

    def test_set_size_ordering(self, fitted_classifier):
        """Average set size should decrease as alpha increases."""
        cc, X_test, _ = fitted_classifier
        alphas = [0.05, 0.1, 0.2]

        result = cc.predict(X_test, alpha=alphas)

        # Compute average set size for each alpha
        avg_sizes = []
        for a_idx in range(len(alphas)):
            sizes = [result[i, :, a_idx].sum() for i in range(len(X_test))]
            avg_sizes.append(np.mean(sizes))

        # Set size should decrease as alpha increases
        assert avg_sizes[0] >= avg_sizes[1] >= avg_sizes[2]

    def test_single_element_list_alpha(self, fitted_classifier):
        """List with single alpha should return 3D array."""
        cc, X_test, _ = fitted_classifier

        result = cc.predict(X_test, alpha=[0.1])

        assert isinstance(result, np.ndarray)
        assert result.shape == (len(X_test), 2, 1)


class TestAlphaConsistency:
    """Test that runtime alpha matches separate calibration."""

    def test_predict_alpha_matches_init_alpha(self, binary_data):
        """predict(alpha=x) should match ConformalClassifier(alpha=x).predict()."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        for alpha in [0.05, 0.1, 0.15, 0.2]:
            # Method 1: Set alpha at init
            cc1 = ConformalClassifier(
                model=model,
                alpha=alpha,
                nonconformity_function=lac_nonconformity,
            )
            cc1.calibrate(X_calib, y_calib)
            sets1 = cc1.predict(X_test)

            # Method 2: Set different alpha at init, override at predict
            cc2 = ConformalClassifier(
                model=model,
                alpha=0.5,  # Different init alpha
                nonconformity_function=lac_nonconformity,
            )
            cc2.calibrate(X_calib, y_calib)
            sets2 = cc2.predict(X_test, alpha=alpha)  # Override

            # Results should be identical
            assert sets1 == sets2, f"Mismatch at alpha={alpha}"


class TestMultipleAlphasMulticlass:
    """Test multiple alphas with multiclass classification."""

    def test_multiclass_shape(self, multiclass_data):
        """Test correct shape for multiclass with multiple alphas."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = multiclass_data

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X_calib, y_calib)

        alphas = [0.05, 0.1, 0.2, 0.3]
        result = cc.predict(X_test, alpha=alphas)

        assert result.shape == (len(X_test), 4, 4)  # 4 classes, 4 alphas

    def test_multiclass_coverage(self, multiclass_data):
        """Test coverage guarantees for multiclass."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = multiclass_data

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X_calib, y_calib)

        alphas = [0.05, 0.1, 0.2]
        result = cc.predict(X_test, alpha=alphas)

        # Check coverage for each alpha
        for a_idx, alpha in enumerate(alphas):
            covered = [
                result[i, y_test[i], a_idx]
                for i in range(len(y_test))
            ]
            coverage = np.mean(covered)
            # Coverage should be approximately >= 1 - alpha
            # Allow some slack for finite sample effects
            assert coverage >= (1 - alpha) - 0.1, f"Coverage {coverage} too low for alpha={alpha}"


class TestMondrianRuntimeAlpha:
    """Test runtime alpha with Mondrian conformal prediction."""

    def test_mondrian_scalar_alpha(self, binary_data):
        """Mondrian with scalar runtime alpha."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        cc.calibrate(X_calib, y_calib)

        # Test with different alphas
        sets_strict = cc.predict(X_test, alpha=0.05)
        sets_loose = cc.predict(X_test, alpha=0.2)

        assert isinstance(sets_strict, list)
        assert isinstance(sets_loose, list)

        # Stricter alpha should give larger sets on average
        avg_strict = np.mean([len(s) for s in sets_strict])
        avg_loose = np.mean([len(s) for s in sets_loose])
        assert avg_strict >= avg_loose

    def test_mondrian_multiple_alphas(self, binary_data):
        """Mondrian with multiple runtime alphas."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        cc.calibrate(X_calib, y_calib)

        alphas = [0.05, 0.1, 0.2]
        result = cc.predict(X_test, alpha=alphas)

        assert result.shape == (len(X_test), 2, 3)


class TestFlexibleMondrianRuntimeAlpha:
    """Test runtime alpha with Flexible Mondrian (groups)."""

    def test_flexible_mondrian_scalar_alpha(self, binary_data):
        """Flexible Mondrian with scalar runtime alpha."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # Create groups based on a feature
        groups_calib = (X_calib[:, 0] > 0).astype(int)
        groups_test = (X_test[:, 0] > 0).astype(int)

        cc.calibrate(X_calib, y_calib, groups=groups_calib)

        # Test with runtime alpha
        sets = cc.predict(X_test, alpha=0.05, groups=groups_test)

        assert isinstance(sets, list)
        assert len(sets) == len(X_test)

    def test_flexible_mondrian_multiple_alphas(self, binary_data):
        """Flexible Mondrian with multiple runtime alphas."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        # Create groups
        groups_calib = (X_calib[:, 0] > 0).astype(int)
        groups_test = (X_test[:, 0] > 0).astype(int)

        cc.calibrate(X_calib, y_calib, groups=groups_calib)

        alphas = [0.05, 0.1, 0.15]
        result = cc.predict(X_test, alpha=alphas, groups=groups_test)

        assert result.shape == (len(X_test), 2, 3)


class TestEdgeCases:
    """Test edge cases for runtime alpha."""

    def test_alpha_zero_raises_or_full_sets(self, fitted_classifier):
        """Alpha very close to 0 should give full sets."""
        cc, X_test, _ = fitted_classifier

        # Very small alpha - should include all classes
        sets = cc.predict(X_test, alpha=0.001)

        # Most samples should have all classes
        sizes = [len(s) for s in sets]
        assert np.mean(sizes) > 1.5  # Close to 2 for binary

    def test_alpha_near_one_small_sets(self, fitted_classifier):
        """Alpha close to 1 should give small/empty sets."""
        cc, X_test, _ = fitted_classifier

        sets = cc.predict(X_test, alpha=0.99)

        # Sets should be smaller on average
        sizes = [len(s) for s in sets]
        assert np.mean(sizes) < 1.5

    def test_empty_alpha_list(self, fitted_classifier):
        """Empty alpha list should raise or return empty."""
        cc, X_test, _ = fitted_classifier

        result = cc.predict(X_test, alpha=[])
        assert result.shape == (len(X_test), 2, 0)

    def test_numpy_array_alpha(self, fitted_classifier):
        """Alpha as numpy array should work."""
        cc, X_test, _ = fitted_classifier

        alphas = np.array([0.05, 0.1, 0.2])
        result = cc.predict(X_test, alpha=alphas)

        assert result.shape == (len(X_test), 2, 3)


class TestBackwardCompatibility:
    """Test that existing code continues to work."""

    def test_no_alpha_same_as_before(self, binary_data):
        """predict() without alpha should work exactly as before."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X_calib, y_calib)

        # Old-style call
        sets = cc.predict(X_test)

        # Should return list of lists
        assert isinstance(sets, list)
        assert all(isinstance(s, list) for s in sets)

        # Each element should be a list of integers
        for s in sets:
            assert all(isinstance(x, int) for x in s)

    def test_score_method_unchanged(self, binary_data):
        """score() method should still work."""
        X_train, X_calib, X_test, y_train, y_calib, y_test = binary_data

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(X_calib, y_calib)

        coverage = cc.score(X_test, y_test)

        assert isinstance(coverage, float)
        assert 0 <= coverage <= 1
        # Should achieve approximate coverage
        assert coverage >= 0.85
