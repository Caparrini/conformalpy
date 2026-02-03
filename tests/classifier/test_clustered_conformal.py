# File: tests/classifier/test_clustered_conformal.py
"""
Tests for Clustered Conformal Prediction.

Clustered CP uses class clustering to achieve class-conditional coverage
guarantees when there are many classes (K > 20) and limited calibration
data per class.

Reference:
    Ding et al. (2023). "Class-Conditional Conformal Prediction with Many Classes."
    NeurIPS.
"""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.base import clone


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def binary_data():
    """Generate binary classification data."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_classes=2,
        n_informative=5,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.5, random_state=42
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
def multiclass_data():
    """Generate 5-class data for basic multiclass tests."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=1500,
        n_features=15,
        n_classes=5,
        n_informative=10,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.5, random_state=42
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
def many_classes_data():
    """Generate data with 30 classes (typical use case for clustered CP)."""
    np.random.seed(42)
    n_classes = 30
    n_samples_per_class = 100
    n_samples = n_classes * n_samples_per_class
    n_features = 20

    # Generate features and labels manually for more control
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_samples, n_features))
    y = np.repeat(np.arange(n_classes), n_samples_per_class)

    # Add class-specific signal
    for c in range(n_classes):
        mask = y == c
        X[mask, c % n_features] += 2.0  # Add signal to class

    # Shuffle
    perm = rng.permutation(n_samples)
    X, y = X[perm], y[perm]

    # Split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=42
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
        "n_classes": n_classes,
    }


@pytest.fixture
def imbalanced_data():
    """Generate highly imbalanced multi-class data."""
    np.random.seed(42)
    n_classes = 10
    n_features = 10

    # Imbalanced class sizes: first few classes have many samples, last few have few
    class_sizes = [200, 150, 100, 80, 60, 40, 20, 10, 5, 5]
    n_samples = sum(class_sizes)

    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_samples, n_features))
    y = np.concatenate([np.full(size, i) for i, size in enumerate(class_sizes)])

    # Add signal
    for c in range(n_classes):
        mask = y == c
        X[mask, c % n_features] += 1.5

    # Shuffle
    perm = rng.permutation(n_samples)
    X, y = X[perm], y[perm]

    # Split (use random split for imbalanced)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.5, random_state=42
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
        "n_classes": n_classes,
    }


@pytest.fixture
def trained_rf(multiclass_data):
    """Pre-trained RandomForest for multiclass data."""
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(multiclass_data["X_train"], multiclass_data["y_train"])
    return rf


@pytest.fixture
def trained_rf_many_classes(many_classes_data):
    """Pre-trained RandomForest for many-class data."""
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(many_classes_data["X_train"], many_classes_data["y_train"])
    return rf


# =============================================================================
# Test: Basic Functionality
# =============================================================================


class TestClusteredBasic:
    """Tests for basic ClusteredConformalClassifier functionality."""

    def test_calibrate_returns_scores(self, multiclass_data, trained_rf):
        """calibrate() should return nonconformity scores."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        scores = ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(multiclass_data["y_calib"])

    def test_fit_returns_self(self, multiclass_data, trained_rf):
        """fit() should return self for method chaining."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        result = ccc.fit(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        assert result is ccc

    def test_stores_fitted_attributes(self, multiclass_data, trained_rf):
        """Should store required attributes after calibration."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        assert hasattr(ccc, "classes_")
        assert hasattr(ccc, "n_classes_")
        assert hasattr(ccc, "cluster_assignments_")
        assert hasattr(ccc, "qhat_per_cluster_")
        assert hasattr(ccc, "qhat_")
        assert hasattr(ccc, "n_clusters_")

    def test_predict_returns_list_of_lists(self, multiclass_data, trained_rf):
        """predict() should return list of prediction sets."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )
        pred_sets = ccc.predict(multiclass_data["X_test"])

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(multiclass_data["X_test"])
        assert all(isinstance(s, list) for s in pred_sets)

    def test_cluster_assignments_stored(self, multiclass_data, trained_rf):
        """cluster_assignments_ should map each class to a cluster."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        # Each class should have a cluster assignment
        for c in ccc.classes_:
            assert c in ccc.cluster_assignments_

    def test_qhat_per_cluster_stored(self, multiclass_data, trained_rf):
        """qhat_per_cluster_ should contain quantile for each cluster."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        # Each cluster should have a qhat
        cluster_ids = set(ccc.cluster_assignments_.values())
        for cid in cluster_ids:
            assert cid in ccc.qhat_per_cluster_
            assert isinstance(ccc.qhat_per_cluster_[cid], float)


# =============================================================================
# Test: Coverage Guarantees
# =============================================================================


class TestClusteredCoverage:
    """Tests for coverage guarantees."""

    def test_coverage_marginal(self, multiclass_data, trained_rf):
        """Marginal coverage should be >= 1 - alpha (with tolerance)."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.evaluation import coverage_score

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )
        pred_sets = ccc.predict(multiclass_data["X_test"])

        coverage = coverage_score(pred_sets, multiclass_data["y_test"])
        # Allow tolerance for finite sample
        assert coverage >= 0.85, f"Coverage {coverage:.2%} < 0.85"

    def test_coverage_per_cluster(self, many_classes_data, trained_rf_many_classes):
        """Coverage should be reasonable per cluster."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )
        pred_sets = ccc.predict(many_classes_data["X_test"])
        y_test = many_classes_data["y_test"]

        # Check coverage per cluster
        cluster_info = ccc.get_cluster_info()
        for cluster_id, classes in cluster_info["classes_per_cluster"].items():
            # Get test samples from this cluster's classes
            mask = np.isin(y_test, classes)
            if np.sum(mask) < 10:
                continue  # Skip clusters with too few test samples

            y_cluster = y_test[mask]
            pred_cluster = [pred_sets[i] for i in range(len(y_test)) if mask[i]]

            covered = np.array([
                y_cluster[i] in pred_cluster[i]
                for i in range(len(y_cluster))
            ])
            cluster_coverage = np.mean(covered)

            # Cluster coverage should be reasonable (allow wider tolerance)
            assert cluster_coverage >= 0.7, (
                f"Cluster {cluster_id} coverage {cluster_coverage:.2%} < 0.70"
            )

    def test_coverage_many_classes(self, many_classes_data, trained_rf_many_classes):
        """Coverage should hold for many-class problems (primary use case)."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.evaluation import coverage_score

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )
        pred_sets = ccc.predict(many_classes_data["X_test"])

        coverage = coverage_score(pred_sets, many_classes_data["y_test"])
        assert coverage >= 0.85, f"Coverage {coverage:.2%} < 0.85"

    def test_coverage_imbalanced_classes(self, imbalanced_data):
        """Coverage should hold for imbalanced class distributions."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.evaluation import coverage_score

        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(imbalanced_data["X_train"], imbalanced_data["y_train"])

        ccc = ClusteredConformalClassifier(
            model=rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            min_samples_per_class=3,  # Lower threshold for rare classes
            random_state=42,
        )

        ccc.calibrate(
            imbalanced_data["X_calib"],
            imbalanced_data["y_calib"],
        )
        pred_sets = ccc.predict(imbalanced_data["X_test"])

        coverage = coverage_score(pred_sets, imbalanced_data["y_test"])
        # More tolerance for imbalanced case
        assert coverage >= 0.80, f"Coverage {coverage:.2%} < 0.80"


# =============================================================================
# Test: Clustering Behavior
# =============================================================================


class TestClusteredClustering:
    """Tests for clustering behavior."""

    def test_gamma_auto_computation(self, many_classes_data, trained_rf_many_classes):
        """Auto gamma should be K / (K + 75)."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            gamma="auto",
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )

        expected_gamma = many_classes_data["n_classes"] / (
            many_classes_data["n_classes"] + 75
        )
        assert abs(ccc._gamma - expected_gamma) < 0.01

    def test_n_clusters_auto_computation(self, many_classes_data, trained_rf_many_classes):
        """Auto n_clusters should be min(K // 2, 10)."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            n_clusters="auto",
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )

        n_classes = many_classes_data["n_classes"]
        expected_n_clusters = min(n_classes // 2, 10)
        assert ccc.n_clusters_ == expected_n_clusters

    def test_manual_gamma_and_n_clusters(self, multiclass_data, trained_rf):
        """Manual gamma and n_clusters should be respected."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            gamma=0.4,
            n_clusters=2,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        assert ccc._gamma == 0.4
        assert ccc.n_clusters_ == 2

    def test_quantile_embeddings_computed(self, many_classes_data, trained_rf_many_classes):
        """Quantile embeddings should be computed for valid classes."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            quantile_levels=(0.5, 0.7, 0.9),
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )

        # Embeddings should exist for classes not in null cluster
        for c in ccc.classes_:
            if c not in ccc.null_cluster_classes_:
                assert c in ccc.class_embeddings_
                # Embedding length = len(quantile_levels) + 1 (for 1-alpha)
                assert len(ccc.class_embeddings_[c]) == 4  # 3 levels + 1-alpha


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestClusteredEdgeCases:
    """Tests for edge cases."""

    def test_insufficient_samples_to_null_cluster(self, imbalanced_data):
        """Classes with insufficient samples should go to null cluster."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(imbalanced_data["X_train"], imbalanced_data["y_train"])

        ccc = ClusteredConformalClassifier(
            model=rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            min_samples_per_class=15,  # High threshold to force some to null
            random_state=42,
        )

        ccc.calibrate(
            imbalanced_data["X_calib"],
            imbalanced_data["y_calib"],
        )

        # Some classes should be in null cluster
        assert len(ccc.null_cluster_classes_) > 0
        # Null cluster classes should have cluster_id = -1
        for c in ccc.null_cluster_classes_:
            assert ccc.cluster_assignments_[c] == -1

    def test_single_cluster_degenerates_to_marginal(self, multiclass_data, trained_rf):
        """With n_clusters=1, should behave like marginal CP."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            n_clusters=1,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        # All classes should be in cluster 0
        cluster_ids = set(ccc.cluster_assignments_.values())
        valid_cluster_ids = cluster_ids - {-1}  # Exclude null cluster
        assert len(valid_cluster_ids) == 1

    def test_very_small_calibration_set_fallback(self, binary_data):
        """Very small calibration set should trigger fallback to standard CP."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        rf = LogisticRegression()
        rf.fit(binary_data["X_train"], binary_data["y_train"])

        ccc = ClusteredConformalClassifier(
            model=rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        # Use very small calibration set
        X_small = binary_data["X_calib"][:5]
        y_small = binary_data["y_calib"][:5]

        with pytest.warns(UserWarning, match="Calibration set too small"):
            ccc.calibrate(X_small, y_small)

        # Should still work
        pred_sets = ccc.predict(binary_data["X_test"])
        assert len(pred_sets) == len(binary_data["X_test"])

    def test_get_cluster_info(self, many_classes_data, trained_rf_many_classes):
        """get_cluster_info() should return complete cluster information."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf_many_classes,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            many_classes_data["X_calib"],
            many_classes_data["y_calib"],
        )

        info = ccc.get_cluster_info()

        assert "n_clusters" in info
        assert "cluster_assignments" in info
        assert "null_cluster_classes" in info
        assert "qhat_per_cluster" in info
        assert "classes_per_cluster" in info

    def test_predict_before_calibrate_raises(self, multiclass_data, trained_rf):
        """predict() before calibrate() should raise ValueError."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="must be calibrated"):
            ccc.predict(multiclass_data["X_test"])

    def test_no_model_raises(self, multiclass_data):
        """calibrate() without model should raise ValueError."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=None,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="Model must be set"):
            ccc.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])

    def test_no_nonconformity_function_raises(self, multiclass_data, trained_rf):
        """calibrate() without nonconformity_function should raise ValueError."""
        from conformalpy.classifier import ClusteredConformalClassifier

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=None,
        )

        with pytest.raises(ValueError, match="nonconformity_function must be provided"):
            ccc.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])


# =============================================================================
# Test: Runtime Alpha
# =============================================================================


class TestClusteredRuntimeAlpha:
    """Tests for runtime alpha support."""

    def test_predict_with_different_alpha(self, multiclass_data, trained_rf):
        """predict() should support different alpha at runtime."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.evaluation import coverage_score

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        # Predict with different alpha
        pred_sets_05 = ccc.predict(multiclass_data["X_test"], alpha=0.05)
        pred_sets_20 = ccc.predict(multiclass_data["X_test"], alpha=0.20)

        coverage_05 = coverage_score(pred_sets_05, multiclass_data["y_test"])
        coverage_20 = coverage_score(pred_sets_20, multiclass_data["y_test"])

        # Lower alpha (stricter) should have higher coverage
        assert coverage_05 >= coverage_20 - 0.05  # Allow small tolerance

    def test_predict_with_multiple_alphas(self, multiclass_data, trained_rf):
        """predict() with multiple alphas should return 3D array."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        alphas = [0.05, 0.1, 0.2]
        result = ccc.predict(multiclass_data["X_test"], alpha=alphas)

        n_samples = len(multiclass_data["X_test"])
        n_classes = ccc.n_classes_

        assert isinstance(result, np.ndarray)
        assert result.shape == (n_samples, n_classes, len(alphas))
        assert result.dtype == bool

    def test_smaller_alpha_larger_sets(self, multiclass_data, trained_rf):
        """Smaller alpha should produce larger prediction sets on average."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.evaluation import average_set_size

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        pred_sets_05 = ccc.predict(multiclass_data["X_test"], alpha=0.05)
        pred_sets_20 = ccc.predict(multiclass_data["X_test"], alpha=0.20)

        avg_size_05 = average_set_size(pred_sets_05)
        avg_size_20 = average_set_size(pred_sets_20)

        assert avg_size_05 >= avg_size_20


# =============================================================================
# Test: Scikit-learn Compatibility
# =============================================================================


class TestClusteredSklearn:
    """Tests for scikit-learn compatibility."""

    def test_get_params(self, trained_rf):
        """get_params() should return all constructor parameters."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.15,
            nonconformity_function=lac_nonconformity,
            gamma=0.3,
            n_clusters=5,
            min_samples_per_class=10,
            random_state=123,
        )

        params = ccc.get_params()

        assert params["alpha"] == 0.15
        assert params["gamma"] == 0.3
        assert params["n_clusters"] == 5
        assert params["min_samples_per_class"] == 10
        assert params["random_state"] == 123

    def test_set_params(self, trained_rf):
        """set_params() should update parameters."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        ccc.set_params(alpha=0.2, gamma=0.5)

        assert ccc.alpha == 0.2
        assert ccc.gamma == 0.5

    def test_clone(self, multiclass_data, trained_rf):
        """sklearn clone should work correctly."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            gamma=0.4,
            n_clusters=3,
            random_state=42,
        )

        ccc_clone = clone(ccc)

        assert ccc_clone.alpha == ccc.alpha
        assert ccc_clone.gamma == ccc.gamma
        assert ccc_clone.n_clusters == ccc.n_clusters
        assert not hasattr(ccc_clone, "qhat_")  # Clone should not be fitted

    def test_score_method(self, multiclass_data, trained_rf):
        """score() should return coverage."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )

        score = ccc.score(multiclass_data["X_test"], multiclass_data["y_test"])

        assert 0.0 <= score <= 1.0
        assert score >= 0.85  # Should have reasonable coverage


# =============================================================================
# Test: Different Nonconformity Functions
# =============================================================================


class TestClusteredNonconformity:
    """Tests with different nonconformity functions."""

    def test_with_aps_nonconformity(self, multiclass_data, trained_rf):
        """Should work with APS nonconformity function."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import aps_nonconformity
        from conformalpy.evaluation import coverage_score

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lambda y, p: aps_nonconformity(y, p, random_state=42),
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )
        pred_sets = ccc.predict(multiclass_data["X_test"])

        coverage = coverage_score(pred_sets, multiclass_data["y_test"])
        assert coverage >= 0.85

    def test_with_raps_nonconformity(self, multiclass_data, trained_rf):
        """Should work with RAPS nonconformity function."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import raps_nonconformity
        from conformalpy.evaluation import coverage_score

        ccc = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lambda y, p: raps_nonconformity(
                y, p, k_reg=1, lambda_reg=0.1, random_state=42
            ),
            random_state=42,
        )

        ccc.calibrate(
            multiclass_data["X_calib"],
            multiclass_data["y_calib"],
        )
        pred_sets = ccc.predict(multiclass_data["X_test"])

        coverage = coverage_score(pred_sets, multiclass_data["y_test"])
        assert coverage >= 0.85


# =============================================================================
# Test: Reproducibility
# =============================================================================


class TestClusteredReproducibility:
    """Tests for reproducibility with random_state."""

    def test_same_random_state_same_results(self, multiclass_data, trained_rf):
        """Same random_state should produce identical results."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc1 = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        ccc1.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])
        pred1 = ccc1.predict(multiclass_data["X_test"])

        ccc2 = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        ccc2.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])
        pred2 = ccc2.predict(multiclass_data["X_test"])

        # Same results
        assert pred1 == pred2
        assert ccc1.cluster_assignments_ == ccc2.cluster_assignments_

    def test_different_random_state_may_differ(self, multiclass_data, trained_rf):
        """Different random_state may produce different clustering."""
        from conformalpy.classifier import ClusteredConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        ccc1 = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        ccc1.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])

        ccc2 = ClusteredConformalClassifier(
            model=trained_rf,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            random_state=123,
        )
        ccc2.calibrate(multiclass_data["X_calib"], multiclass_data["y_calib"])

        # Both should work, but might have different clustering
        # (not guaranteed to be different, but structure should be valid)
        assert len(ccc1.cluster_assignments_) == len(ccc2.cluster_assignments_)
