"""Tests for top-K prediction sets."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from conformalpy.classifier import ConformalClassifier, CVPlusClassifier
from conformalpy.nonconformity.classification import lac_nonconformity


@pytest.fixture
def binary_data():
    """Create binary classification data."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_classes=2,
        random_state=42,
    )
    return X, y


@pytest.fixture
def multiclass_data():
    """Create 5-class classification data."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    return X, y


@pytest.fixture
def fitted_binary_classifier(binary_data):
    """Create calibrated binary classifier."""
    X, y = binary_data
    model = LogisticRegression(random_state=42)
    model.fit(X[:300], y[:300])

    clf = ConformalClassifier(
        model=model,
        alpha=0.1,
        nonconformity_function=lac_nonconformity,
    )
    clf.calibrate(X[300:400], y[300:400])
    return clf, X[400:], y[400:]


@pytest.fixture
def fitted_multiclass_classifier(multiclass_data):
    """Create calibrated multiclass classifier."""
    X, y = multiclass_data
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X[:300], y[:300])

    clf = ConformalClassifier(
        model=model,
        alpha=0.1,
        nonconformity_function=lac_nonconformity,
    )
    clf.calibrate(X[300:400], y[300:400])
    return clf, X[400:], y[400:]


class TestPredictTopK:
    """Tests for predict_top_k method."""

    def test_top_k_returns_correct_size(self, fitted_multiclass_classifier):
        """Each prediction set should have exactly k elements."""
        clf, X_test, y_test = fitted_multiclass_classifier

        for k in [1, 2, 3, 4, 5]:
            top_k_sets = clf.predict_top_k(X_test, k=k)
            assert all(len(s) == k for s in top_k_sets)

    def test_top_k_returns_list_of_lists(self, fitted_multiclass_classifier):
        """predict_top_k should return list of lists of ints."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=3)

        assert isinstance(top_k_sets, list)
        assert len(top_k_sets) == len(X_test)
        assert all(isinstance(s, list) for s in top_k_sets)
        assert all(isinstance(c, int) for s in top_k_sets for c in s)

    def test_top_1_matches_point_prediction(self, fitted_multiclass_classifier):
        """Top-1 should match argmax prediction."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_1_sets = clf.predict_top_k(X_test, k=1)
        point_preds = clf.model.predict(X_test)

        top_1_preds = [s[0] for s in top_1_sets]
        np.testing.assert_array_equal(top_1_preds, point_preds)

    def test_top_k_ordered_by_probability(self, fitted_multiclass_classifier):
        """Classes should be ordered by decreasing probability."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=3)
        probas = clf.model.predict_proba(X_test)

        for i, s in enumerate(top_k_sets):
            # Check that probabilities are in decreasing order
            probs_in_set = [probas[i, c] for c in s]
            assert probs_in_set == sorted(probs_in_set, reverse=True)

    def test_top_k_classes_are_valid(self, fitted_multiclass_classifier):
        """All returned classes should be in valid range."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=3)

        for s in top_k_sets:
            assert all(0 <= c < clf.n_classes_ for c in s)

    def test_top_k_no_duplicates(self, fitted_multiclass_classifier):
        """Prediction sets should not contain duplicates."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=3)

        for s in top_k_sets:
            assert len(s) == len(set(s))

    def test_top_k_equals_n_classes_returns_all(self, fitted_multiclass_classifier):
        """k=n_classes should return all classes sorted by probability."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=clf.n_classes_)

        for s in top_k_sets:
            assert len(s) == clf.n_classes_
            assert set(s) == set(range(clf.n_classes_))

    def test_top_k_binary(self, fitted_binary_classifier):
        """Top-K should work for binary classification."""
        clf, X_test, y_test = fitted_binary_classifier

        top_1_sets = clf.predict_top_k(X_test, k=1)
        top_2_sets = clf.predict_top_k(X_test, k=2)

        assert all(len(s) == 1 for s in top_1_sets)
        assert all(len(s) == 2 for s in top_2_sets)
        assert all(set(s) == {0, 1} for s in top_2_sets)


class TestPredictTopKErrors:
    """Tests for predict_top_k error handling."""

    def test_top_k_not_calibrated(self, multiclass_data):
        """Should raise error if not calibrated."""
        X, y = multiclass_data
        model = LogisticRegression(random_state=42)
        model.fit(X[:300], y[:300])

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="must be calibrated"):
            clf.predict_top_k(X[400:], k=3)

    def test_top_k_invalid_k_zero(self, fitted_multiclass_classifier):
        """Should raise error for k=0."""
        clf, X_test, y_test = fitted_multiclass_classifier

        with pytest.raises(ValueError, match="positive integer"):
            clf.predict_top_k(X_test, k=0)

    def test_top_k_invalid_k_negative(self, fitted_multiclass_classifier):
        """Should raise error for negative k."""
        clf, X_test, y_test = fitted_multiclass_classifier

        with pytest.raises(ValueError, match="positive integer"):
            clf.predict_top_k(X_test, k=-1)

    def test_top_k_exceeds_n_classes(self, fitted_multiclass_classifier):
        """Should raise error if k > n_classes."""
        clf, X_test, y_test = fitted_multiclass_classifier

        with pytest.raises(ValueError, match="exceeds number of classes"):
            clf.predict_top_k(X_test, k=10)

    def test_top_k_invalid_k_float(self, fitted_multiclass_classifier):
        """Should raise error for float k."""
        clf, X_test, y_test = fitted_multiclass_classifier

        with pytest.raises(ValueError, match="positive integer"):
            clf.predict_top_k(X_test, k=2.5)


class TestPredictTopKCoverage:
    """Tests for top-K coverage properties."""

    def test_top_k_coverage_increases_with_k(self, fitted_multiclass_classifier):
        """Coverage should increase (or stay same) as k increases."""
        clf, X_test, y_test = fitted_multiclass_classifier

        coverages = []
        for k in range(1, clf.n_classes_ + 1):
            top_k_sets = clf.predict_top_k(X_test, k=k)
            covered = [y_test[i] in top_k_sets[i] for i in range(len(y_test))]
            coverages.append(np.mean(covered))

        # Coverage should be monotonically increasing
        for i in range(1, len(coverages)):
            assert coverages[i] >= coverages[i - 1]

        # k=n_classes should have 100% coverage
        assert coverages[-1] == 1.0

    def test_top_k_coverage_at_full_k(self, fitted_multiclass_classifier):
        """k=n_classes should always cover true label."""
        clf, X_test, y_test = fitted_multiclass_classifier

        top_k_sets = clf.predict_top_k(X_test, k=clf.n_classes_)

        for i, s in enumerate(top_k_sets):
            assert y_test[i] in s


class TestCVPlusTopK:
    """Tests for CVPlusClassifier.predict_top_k method."""

    @pytest.fixture
    def fitted_cvplus(self, multiclass_data):
        """Create fitted CVPlusClassifier."""
        X, y = multiclass_data
        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(random_state=42, max_iter=1000),
            alpha=0.1,
            n_splits=3,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        cvp.fit(X[:400], y[:400])
        return cvp, X[400:], y[400:]

    def test_cvplus_top_k_returns_correct_size(self, fitted_cvplus):
        """Each prediction set should have exactly k elements."""
        cvp, X_test, y_test = fitted_cvplus

        for k in [1, 2, 3]:
            top_k_sets = cvp.predict_top_k(X_test, k=k)
            assert all(len(s) == k for s in top_k_sets)

    def test_cvplus_top_1_matches_point_prediction(self, fitted_cvplus):
        """Top-1 should match argmax prediction."""
        cvp, X_test, y_test = fitted_cvplus

        top_1_sets = cvp.predict_top_k(X_test, k=1)
        point_preds = cvp.model_.predict(X_test)

        top_1_preds = [s[0] for s in top_1_sets]
        np.testing.assert_array_equal(top_1_preds, point_preds)

    def test_cvplus_top_k_ordered_by_probability(self, fitted_cvplus):
        """Classes should be ordered by decreasing probability."""
        cvp, X_test, y_test = fitted_cvplus

        top_k_sets = cvp.predict_top_k(X_test, k=3)
        probas = cvp.predict_proba(X_test)

        for i, s in enumerate(top_k_sets):
            probs_in_set = [probas[i, c] for c in s]
            assert probs_in_set == sorted(probs_in_set, reverse=True)

    def test_cvplus_top_k_not_fitted(self, multiclass_data):
        """Should raise error if not fitted."""
        X, y = multiclass_data
        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="must be fit"):
            cvp.predict_top_k(X[400:], k=3)
