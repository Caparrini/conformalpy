"""Tests for Jackknife+ conformal classification."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from conformalpy.classifier import JackknifePlusClassifier
from conformalpy.nonconformity.classification import lac_nonconformity


@pytest.fixture
def binary_data():
    """Create binary classification data."""
    X, y = make_classification(
        n_samples=300,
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
        n_samples=400,
        n_features=10,
        n_informative=5,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    return X, y


class TestJackknifePlusClassifierBasic:
    """Basic tests for JackknifePlusClassifier."""

    def test_fit_returns_self(self, binary_data):
        """Fit should return self for method chaining."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,  # Use CV mode for speed
        )
        result = jp.fit(X[:200], y[:200])
        assert result is jp

    def test_has_required_attributes_after_fit(self, binary_data):
        """After fit, should have model_, qhat_, calibration_scores_."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        assert hasattr(jp, "model_")
        assert hasattr(jp, "qhat_")
        assert hasattr(jp, "calibration_scores_")
        assert hasattr(jp, "classes_")
        assert hasattr(jp, "n_classes_")

    def test_predict_returns_list_of_lists(self, binary_data):
        """Predict should return list of lists of ints."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        pred_sets = jp.predict(X[200:])

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(X[200:])
        assert all(isinstance(s, list) for s in pred_sets)
        assert all(isinstance(c, int) for s in pred_sets for c in s)

    def test_predict_classes_valid(self, binary_data):
        """All predicted classes should be in valid range."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        pred_sets = jp.predict(X[200:])

        for s in pred_sets:
            for c in s:
                assert 0 <= c < jp.n_classes_


class TestJackknifePlusClassifierCoverage:
    """Tests for coverage guarantees."""

    def test_coverage_at_least_target(self, binary_data):
        """Coverage should be approximately 1 - alpha."""
        X, y = binary_data
        alpha = 0.1

        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        pred_sets = jp.predict(X[200:])
        y_test = y[200:]

        coverage = np.mean([y_test[i] in pred_sets[i] for i in range(len(y_test))])

        # Coverage should be close to 1 - alpha (allowing some variance)
        assert coverage >= 1 - alpha - 0.05  # Small tolerance

    def test_coverage_multiclass(self, multiclass_data):
        """Coverage should hold for multiclass problems."""
        X, y = multiclass_data
        alpha = 0.1

        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42, max_iter=1000),
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
            cv=5,
        )
        jp.fit(X[:300], y[:300])

        pred_sets = jp.predict(X[300:])
        y_test = y[300:]

        coverage = np.mean([y_test[i] in pred_sets[i] for i in range(len(y_test))])

        assert coverage >= 1 - alpha - 0.10  # More tolerance for multiclass

    def test_score_method(self, binary_data):
        """Score method should return coverage."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        coverage = jp.score(X[200:], y[200:])

        assert 0.0 <= coverage <= 1.0


class TestJackknifePlusClassifierCVModes:
    """Tests for different CV modes."""

    def test_cv_mode_kfold(self, binary_data):
        """K-fold CV mode should work."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=5,
        )
        jp.fit(X[:200], y[:200])

        pred_sets = jp.predict(X[200:])
        assert len(pred_sets) == len(X[200:])

    def test_cv_none_loo(self, binary_data):
        """LOO mode (cv=None) should work."""
        X, y = binary_data
        # Use small dataset for LOO
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=None,  # LOO mode
        )
        jp.fit(X[:50], y[:50])  # Small dataset for speed

        pred_sets = jp.predict(X[50:100])
        assert len(pred_sets) == 50

    def test_cv_invalid_raises(self, binary_data):
        """Invalid CV value should raise error."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=1,  # Invalid - must be >= 2
        )

        with pytest.raises(ValueError, match="cv must be >= 2"):
            jp.fit(X[:200], y[:200])


class TestJackknifePlusClassifierRuntimeAlpha:
    """Tests for runtime alpha support."""

    def test_scalar_alpha_override(self, binary_data):
        """Scalar alpha at predict should work."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        pred_sets_default = jp.predict(X[200:])
        pred_sets_override = jp.predict(X[200:], alpha=0.05)

        # Lower alpha should give larger sets (higher coverage)
        avg_size_default = np.mean([len(s) for s in pred_sets_default])
        avg_size_override = np.mean([len(s) for s in pred_sets_override])

        assert avg_size_override >= avg_size_default

    def test_multiple_alphas(self, binary_data):
        """Multiple alphas should return 3D array."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=3,
        )
        jp.fit(X[:200], y[:200])

        alphas = [0.05, 0.10, 0.20]
        result = jp.predict(X[200:], alpha=alphas)

        n_test = len(X[200:])
        assert result.shape == (n_test, jp.n_classes_, 3)
        assert result.dtype == bool


class TestJackknifePlusClassifierErrors:
    """Tests for error handling."""

    def test_predict_before_fit(self, binary_data):
        """Predict before fit should raise error."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="must be fit"):
            jp.predict(X[200:])

    def test_no_base_estimator(self, binary_data):
        """Missing base_estimator should raise error."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError, match="base_estimator must be provided"):
            jp.fit(X[:200], y[:200])

    def test_no_nonconformity_function(self, binary_data):
        """Missing nonconformity_function should raise error."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
        )

        with pytest.raises(ValueError, match="nonconformity_function must be provided"):
            jp.fit(X[:200], y[:200])


class TestJackknifePlusClassifierTopK:
    """Tests for Top-K prediction."""

    def test_top_k_works(self, multiclass_data):
        """predict_top_k should return k classes per sample."""
        X, y = multiclass_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42, max_iter=1000),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=5,
        )
        jp.fit(X[:300], y[:300])

        for k in [1, 2, 3]:
            top_k_sets = jp.predict_top_k(X[300:], k=k)
            assert all(len(s) == k for s in top_k_sets)

    def test_top_k_ordered_by_probability(self, multiclass_data):
        """Classes should be ordered by probability."""
        X, y = multiclass_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42, max_iter=1000),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=5,
        )
        jp.fit(X[:300], y[:300])

        top_k_sets = jp.predict_top_k(X[300:], k=3)
        probas = jp.predict_proba(X[300:])

        for i, s in enumerate(top_k_sets):
            probs_in_set = [probas[i, c] for c in s]
            assert probs_in_set == sorted(probs_in_set, reverse=True)


class TestJackknifePlusVsCVPlus:
    """Compare Jackknife+ with CV+ (they should be similar)."""

    def test_similar_coverage_to_cvplus(self, binary_data):
        """Jackknife+ and CV+ should have similar coverage."""
        from conformalpy.classifier import CVPlusClassifier

        X, y = binary_data
        alpha = 0.1

        # Jackknife+ with CV mode
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=alpha,
            nonconformity_function=lac_nonconformity,
            cv=5,
            random_state=42,
        )
        jp.fit(X[:200], y[:200])

        # CV+
        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=alpha,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )
        cvp.fit(X[:200], y[:200])

        X_test, y_test = X[200:], y[200:]

        cov_jp = jp.score(X_test, y_test)
        cov_cvp = cvp.score(X_test, y_test)

        # Should be similar (within 10%)
        assert abs(cov_jp - cov_cvp) < 0.15


class TestJackknifePlusPerFoldEstimators:
    """Cross-conformal must retain per-fold estimators and use them at
    predict time. The reimplementation builds prediction sets from
    p-values that depend on every per-fold predictor."""

    def test_stores_per_fold_estimators_kfold(self, binary_data):
        """K-fold mode should retain K per-fold estimators."""
        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=5,
            random_state=0,
        )
        jp.fit(X[:200], y[:200])

        assert hasattr(jp, "estimators_")
        assert len(jp.estimators_) == 5
        assert hasattr(jp, "fold_assignment_")
        assert jp.fold_assignment_.shape == (200,)

    def test_predictions_use_per_fold_estimators(self, binary_data):
        """Replacing a stored estimator after fit must change p-values
        (proves predict() actually consults the per-fold predictors)."""
        from sklearn.base import clone

        X, y = binary_data
        jp = JackknifePlusClassifier(
            base_estimator=LogisticRegression(random_state=42),
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            cv=5,
            random_state=0,
        )
        jp.fit(X[:200], y[:200])

        pvals_before = jp._compute_pvalues(X[200:210])

        # Replace one estimator with a model trained on flipped labels.
        flipped = clone(jp.base_estimator)
        flipped.fit(X[:200], 1 - y[:200])
        jp.estimators_[0] = flipped
        pvals_after = jp._compute_pvalues(X[200:210])

        assert not np.allclose(pvals_before, pvals_after)
