# File: tests/classifier/test_cv_plus.py
"""
Tests for CV+ (Cross-Validation+) conformal prediction.

CV+ uses cross-validation to compute nonconformity scores, allowing
all data to be used for both training and calibration.

Benefits:
- Larger effective training set
- More calibration samples for tighter bounds
- Finite-sample coverage guarantee
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def classification_data():
    """Generate classification data for CV+ tests."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_classes=2,
        n_informative=5,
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
def multiclass_data():
    """Generate 3-class data for CV+ tests."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=1500,
        n_features=10,
        n_classes=3,
        n_informative=6,
        n_clusters_per_class=1,
        random_state=42,
    )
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


class TestCVPlusBasic:
    """Tests for basic CV+ functionality."""

    def test_fit_returns_self(self, classification_data):
        """fit() should return self for method chaining."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        result = cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )

        assert result is cvp

    def test_stores_fitted_attributes(self, classification_data):
        """Should store qhat_, n_classes_, and classes_ after fit."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )

        assert hasattr(cvp, "qhat_")
        assert hasattr(cvp, "n_classes_")
        assert hasattr(cvp, "classes_")
        assert cvp.n_classes_ == 2

    def test_predict_returns_list_of_lists(self, classification_data):
        """predict() should return list of prediction sets."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )
        pred_sets = cvp.predict(classification_data["X_test"])

        assert isinstance(pred_sets, list)
        assert len(pred_sets) == len(classification_data["X_test"])
        assert all(isinstance(s, list) for s in pred_sets)


# =============================================================================
# Test: Coverage Guarantee
# =============================================================================


class TestCVPlusCoverage:
    """Tests for CV+ coverage guarantees."""

    def test_coverage_binary(self, classification_data):
        """Coverage should be >= 1 - alpha for binary classification."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.evaluation import coverage_score
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=RandomForestClassifier(n_estimators=50, random_state=42),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )
        pred_sets = cvp.predict(classification_data["X_test"])

        coverage = coverage_score(pred_sets, classification_data["y_test"])
        # Allow tolerance for finite sample
        assert coverage >= 0.85, f"Coverage {coverage:.2%} < 0.85"

    def test_coverage_multiclass(self, multiclass_data):
        """Coverage should be >= 1 - alpha for multiclass."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.evaluation import coverage_score
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=RandomForestClassifier(n_estimators=50, random_state=42),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        cvp.fit(
            multiclass_data["X_train"],
            multiclass_data["y_train"],
        )
        pred_sets = cvp.predict(multiclass_data["X_test"])

        coverage = coverage_score(pred_sets, multiclass_data["y_test"])
        # Allow tolerance for finite sample
        assert coverage >= 0.85, f"Coverage {coverage:.2%} < 0.85"

    def test_score_returns_coverage(self, classification_data):
        """score() should return coverage on test data."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=RandomForestClassifier(n_estimators=50, random_state=42),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
            random_state=42,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )
        score = cvp.score(
            classification_data["X_test"],
            classification_data["y_test"],
        )

        assert 0 <= score <= 1
        assert score >= 0.85


# =============================================================================
# Test: Cross-Validation Behavior
# =============================================================================


class TestCVPlusCrossValidation:
    """Tests for CV+ cross-validation mechanics."""

    def test_different_n_splits(self, classification_data):
        """Should work with different numbers of CV splits."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        for n_splits in [3, 5, 10]:
            cvp = CVPlusClassifier(
                base_estimator=LogisticRegression(),
                alpha=0.1,
                n_splits=n_splits,
                nonconformity_function=lac_nonconformity,
            )

            cvp.fit(
                classification_data["X_train"],
                classification_data["y_train"],
            )
            pred_sets = cvp.predict(classification_data["X_test"])

            assert len(pred_sets) == len(classification_data["X_test"])

    def test_stores_cv_scores(self, classification_data):
        """Should store nonconformity scores from CV."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )

        # Should have stored scores equal to training set size
        assert hasattr(cvp, "calibration_scores_")
        assert len(cvp.calibration_scores_) == len(classification_data["X_train"])

    def test_refits_model_on_full_data(self, classification_data):
        """After CV, should refit model on full training data."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )

        # Final model should be fitted on full data
        assert hasattr(cvp, "model_")
        # Can make predictions
        probs = cvp.model_.predict_proba(classification_data["X_test"][:5])
        assert probs.shape == (5, 2)


# =============================================================================
# Test: Different Alpha Values
# =============================================================================


class TestCVPlusAlpha:
    """Tests for CV+ with different alpha values."""

    def test_smaller_alpha_larger_sets(self, classification_data):
        """Smaller alpha should produce larger prediction sets on average."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.evaluation import average_set_size
        from conformalpy.nonconformity.classification import lac_nonconformity

        results = {}
        for alpha in [0.05, 0.1, 0.2]:
            cvp = CVPlusClassifier(
                base_estimator=RandomForestClassifier(n_estimators=50, random_state=42),
                alpha=alpha,
                n_splits=5,
                nonconformity_function=lac_nonconformity,
                random_state=42,
            )

            cvp.fit(
                classification_data["X_train"],
                classification_data["y_train"],
            )
            pred_sets = cvp.predict(classification_data["X_test"])
            results[alpha] = average_set_size(pred_sets)

        # Smaller alpha => larger sets
        assert results[0.05] >= results[0.1]
        assert results[0.1] >= results[0.2]

    def test_larger_alpha_smaller_qhat(self, classification_data):
        """Larger alpha should have smaller qhat threshold."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        qhats = {}
        for alpha in [0.05, 0.1, 0.2]:
            cvp = CVPlusClassifier(
                base_estimator=LogisticRegression(),
                alpha=alpha,
                n_splits=5,
                nonconformity_function=lac_nonconformity,
            )

            cvp.fit(
                classification_data["X_train"],
                classification_data["y_train"],
            )
            qhats[alpha] = cvp.qhat_

        # Larger alpha => smaller qhat
        assert qhats[0.05] >= qhats[0.1]
        assert qhats[0.1] >= qhats[0.2]


# =============================================================================
# Test: sklearn Compatibility
# =============================================================================


class TestCVPlusSklearn:
    """Tests for sklearn API compatibility."""

    def test_get_params(self, classification_data):
        """get_params() should return constructor parameters."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        params = cvp.get_params()

        assert "alpha" in params
        assert "n_splits" in params
        assert "base_estimator" in params
        assert params["alpha"] == 0.1
        assert params["n_splits"] == 5

    def test_set_params(self, classification_data):
        """set_params() should update parameters."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.set_params(alpha=0.2, n_splits=10)

        assert cvp.alpha == 0.2
        assert cvp.n_splits == 10

    def test_clone_works(self, classification_data):
        """sklearn clone() should work."""
        from sklearn.base import clone

        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp_clone = clone(cvp)

        assert cvp_clone.alpha == cvp.alpha
        assert cvp_clone.n_splits == cvp.n_splits


# =============================================================================
# Test: Error Handling
# =============================================================================


class TestCVPlusErrors:
    """Tests for error handling."""

    def test_predict_before_fit_raises(self, classification_data):
        """predict() before fit() should raise error."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises((NotFittedError, ValueError)):
            cvp.predict(classification_data["X_test"])

    def test_invalid_n_splits_raises(self, classification_data):
        """Invalid n_splits should raise error."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=1,  # Invalid: must be >= 2
            nonconformity_function=lac_nonconformity,
        )

        with pytest.raises(ValueError):
            cvp.fit(
                classification_data["X_train"],
                classification_data["y_train"],
            )

    def test_no_nonconformity_function_raises(self, classification_data):
        """Missing nonconformity function should raise error."""
        from conformalpy.classifier import CVPlusClassifier

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=None,
        )

        with pytest.raises(ValueError):
            cvp.fit(
                classification_data["X_train"],
                classification_data["y_train"],
            )


# =============================================================================
# Test: Comparison with Standard ICP
# =============================================================================


class TestCVPlusComparison:
    """Tests comparing CV+ with standard ICP."""

    def test_cvplus_uses_all_data_for_calibration(self, classification_data):
        """CV+ should use all training data for calibration scores."""
        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )

        cvp.fit(
            classification_data["X_train"],
            classification_data["y_train"],
        )

        # All training samples should have calibration scores
        assert len(cvp.calibration_scores_) == len(classification_data["X_train"])
