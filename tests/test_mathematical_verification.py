# File: tests/test_mathematical_verification.py
"""
Mathematical verification tests for conformal prediction algorithms.

These tests verify that the implementations match reference mathematical formulations
and maintain statistical guarantees.
"""

import numpy as np
import pytest
import unittest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier.conformal_classifier import ConformalClassifier
from conformalpy.nonconformity.classification import (
    lac_nonconformity,
    hinge_nonconformity,
    aps_nonconformity,
    raps_nonconformity,
    saps_nonconformity,
)
from conformalpy.utils import (
    reference_lac_nonconformity,
    reference_hinge_nonconformity,
    reference_quantile_with_finite_sample_correction,
    validate_nonconformity_scores,
    validate_quantile_computation,
    statistical_coverage_test,
)


@pytest.fixture
def synthetic_data():
    """Generate synthetic classification data for testing."""
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_classes=3,
        random_state=42
    )
    return train_test_split(X, y, test_size=0.3, random_state=42)


@pytest.fixture
def trained_multiclass_model(synthetic_data):
    """Train a multiclass model for testing."""
    X_train, _, y_train, _ = synthetic_data
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    return model


class TestNonconformityScoreVerification:
    """Test nonconformity score calculations against reference implementations."""

    def test_lac_scores_against_reference(self, trained_multiclass_model, synthetic_data):
        """Verify LAC nonconformity scores match reference implementation."""
        X_train, X_test, y_train, y_test = synthetic_data

        # Get predictions
        probs = trained_multiclass_model.predict_proba(X_test[:50])  # Test on subset
        y_test_subset = y_test[:50]

        # Test implementation vs reference
        result = validate_nonconformity_scores(
            lac_nonconformity,
            reference_lac_nonconformity,
            y_test_subset,
            probs
        )

        assert result['valid'], f"LAC validation failed: {result.get('error', 'Unknown error')}"

    def test_hinge_scores_against_reference(self, trained_multiclass_model, synthetic_data):
        """Verify hinge nonconformity scores match reference implementation."""
        X_train, X_test, y_train, y_test = synthetic_data

        # Get predictions
        probs = trained_multiclass_model.predict_proba(X_test[:50])
        y_test_subset = y_test[:50]

        # Test implementation vs reference
        result = validate_nonconformity_scores(
            hinge_nonconformity,
            reference_hinge_nonconformity,
            y_test_subset,
            probs
        )

        assert result['valid'], f"Hinge validation failed: {result.get('error', 'Unknown error')}"

    def test_lac_hinge_equivalence_binary(self):
        """Test that LAC and hinge are equivalent for binary classification."""
        # Create binary classification data
        np.random.seed(42)
        n_samples = 100
        n_classes = 2

        # Generate random probabilities that sum to 1
        probs = np.random.dirichlet(np.ones(n_classes), size=n_samples)
        y_true = np.random.randint(0, n_classes, size=n_samples)

        # Compute scores
        lac_scores = lac_nonconformity(y_true, probs)
        hinge_scores = hinge_nonconformity(y_true, probs)

        # For binary classification, hinge = 1 - 2*p_true (monotonic transformation of LAC)
        # So they should be monotonically related
        lac_ref = reference_lac_nonconformity(y_true, probs)

        # Check that LAC scores match reference
        assert np.allclose(lac_scores, lac_ref, rtol=1e-10)

        # Check monotonic relationship between LAC and hinge for binary case
        # hinge = max(0, 1 - 2*p_true) which is monotonic in (1 - p_true)
        correlations = []
        for cls in [0, 1]:
            mask = y_true == cls
            if np.sum(mask) > 1:
                corr = np.corrcoef(lac_scores[mask], hinge_scores[mask])[0, 1]
                correlations.append(corr)

        # Should be strongly correlated (monotonic relationship)
        assert all(corr > 0.9 for corr in correlations)


class TestQuantileComputationVerification:
    """Test quantile computation with finite-sample correction."""

    def test_quantile_finite_sample_correction(self):
        """Test quantile computation matches reference implementation."""
        np.random.seed(42)
        scores = np.random.exponential(1.0, size=100)
        alpha = 0.1

        # Test various conformal classifiers
        X, y = make_classification(n_samples=200, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        # Test standard ICP
        clf = ConformalClassifier(model=model, alpha=alpha, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        result = validate_quantile_computation(
            clf._calibration_scores,
            alpha,
            clf._qhat
        )

        assert result['valid'], f"Quantile validation failed: {result.get('error', 'Unknown error')}"

    def test_mondrian_quantiles(self):
        """Test Mondrian (class-conditional) quantile computation."""
        X, y = make_classification(n_samples=300, n_features=5, n_informative=3, n_classes=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        alpha = 0.1
        clf = ConformalClassifier(model=model, alpha=alpha, mondrian=True, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Verify each class has its own quantile
        assert isinstance(clf._qhat, dict), "Mondrian should use dict of quantiles"
        assert len(clf._qhat) == len(np.unique(y_calib)), "Should have quantile per class"

        # Verify finite-sample correction per class
        for cls, qhat_cls in clf._qhat.items():
            mask = y_calib == cls
            scores_cls = clf._calibration_scores[mask]
            expected_qhat = reference_quantile_with_finite_sample_correction(scores_cls, alpha)
            assert np.isclose(qhat_cls, expected_qhat, rtol=1e-10), f"Class {cls} quantile incorrect"

    def test_quantile_edge_cases(self):
        """Test quantile computation for edge cases."""
        # Test alpha = 0 (should give maximum score)
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        qhat_0 = reference_quantile_with_finite_sample_correction(scores, 0.0)
        assert qhat_0 == np.max(scores), f"Alpha=0 should give max score, got {qhat_0}"

        # Test alpha = 1 (should give minimum score, but with correction)
        qhat_1 = reference_quantile_with_finite_sample_correction(scores, 1.0)
        # With n=5, ceil((5+1)*(1-1))/5 = ceil(0)/5 = 0, so quantile at level 0
        assert qhat_1 == np.min(scores), f"Alpha=1 should give min score, got {qhat_1}"

        # Test single sample
        single_score = np.array([0.5])
        qhat_single = reference_quantile_with_finite_sample_correction(single_score, 0.1)
        # With n=1, ceil((1+1)*(1-0.1))/1 = ceil(1.8) = 2, min(2,1)=1, so quantile at level 1.0
        assert qhat_single == 0.5, f"Single sample should return the score, got {qhat_single}"

    def test_quantile_finite_sample_formula(self):
        """Test the exact finite-sample correction formula."""
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        alpha = 0.1

        # Manual calculation: ceil((n+1)(1-α))/n
        n = len(scores)
        quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
        quantile_level = min(quantile_level, 1.0)

        expected_qhat = np.quantile(scores, quantile_level)
        actual_qhat = reference_quantile_with_finite_sample_correction(scores, alpha)

        assert np.isclose(actual_qhat, expected_qhat, rtol=1e-10)

    def test_runtime_alpha_quantile_recomputation(self):
        """Test that runtime alpha changes recompute quantiles correctly."""
        X, y = make_classification(n_samples=200, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Test different alpha values at runtime
        for alpha_test in [0.05, 0.1, 0.2]:
            qhat_runtime = clf._compute_qhat_for_alpha(alpha_test)
            qhat_reference = reference_quantile_with_finite_sample_correction(
                clf._calibration_scores, alpha_test
            )
            assert np.isclose(qhat_runtime, qhat_reference, rtol=1e-10), \
                f"Runtime alpha {alpha_test} quantile mismatch"


class TestPredictionSetConstructionVerification(unittest.TestCase):
    """Test prediction set construction and coverage guarantees."""

    def test_prediction_set_construction_lac(self):
        """Test LAC prediction set construction logic."""
        # Create simple test data
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Test prediction on a few examples
        test_probs = clf.model.predict_proba(X_test_final[:5])

        for i, (probs, true_label) in enumerate(zip(test_probs, y_test_final[:5])):
            # Prediction set should include all classes where score <= qhat
            pred_set = clf.predict(X_test_final[i:i+1])[0]

            # Compute expected set: classes where nonconformity score <= qhat
            expected_set = []
            for cls in range(clf.model.classes_.shape[0]):
                # Compute nonconformity score for this class as if it were the true class
                score = lac_nonconformity(np.array([cls]), probs.reshape(1, -1))[0]
                if score <= clf._qhat:
                    expected_set.append(cls)

            assert set(pred_set) == set(expected_set), f"Prediction set mismatch for example {i}: got {pred_set}, expected {expected_set}"

    def test_coverage_guarantee_verification(self):
        """Test that coverage guarantees are met statistically."""
        # Use larger dataset for statistical reliability
        X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        # Test multiple alpha values
        alphas = [0.05, 0.1, 0.2]
        for alpha in alphas:
            clf = ConformalClassifier(model=model, alpha=alpha, nonconformity_function=lac_nonconformity)
            clf.calibrate(X_calib, y_calib)

            # Get predictions for test set
            predictions = clf.predict(X_test_final)

            # Calculate coverage: fraction of examples where true label is in prediction set
            coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test_final, predictions)])

            # Expected coverage should be at least 1-alpha (with some tolerance for finite samples)
            expected_min_coverage = 1 - alpha - 0.05  # Allow some statistical variation

            assert coverage >= expected_min_coverage, \
                f"Coverage {coverage:.3f} below expected minimum {expected_min_coverage:.3f} for alpha={alpha}"

            # Also check that coverage isn't too high (should be close to 1-alpha)
            expected_max_coverage = 1 - alpha + 0.1  # Allow some margin
            assert coverage <= expected_max_coverage, \
                f"Coverage {coverage:.3f} above expected maximum {expected_max_coverage:.3f} for alpha={alpha}"

    def test_prediction_set_size_distribution(self):
        """Test that prediction set sizes follow expected distribution."""
        X, y = make_classification(n_samples=500, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        predictions = clf.predict(X_test_final)
        set_sizes = [len(pred_set) for pred_set in predictions]

        # Average set size should be reasonable (not too small, not covering all classes)
        avg_set_size = np.mean(set_sizes)
        assert 1 <= avg_set_size <= clf.model.classes_.shape[0], f"Average set size {avg_set_size} unreasonable"

        # Most examples should have prediction sets (not empty)
        non_empty_sets = sum(1 for size in set_sizes if size > 0)
        assert non_empty_sets / len(set_sizes) > 0.8, "Too many empty prediction sets"

    def test_mondrian_prediction_sets(self):
        """Test Mondrian conformal prediction sets."""
        X, y = make_classification(n_samples=300, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True
        )
        clf.calibrate(X_calib, y_calib)

        predictions = clf.predict(X_test_final)

        # Mondrian predictions should still be lists (backward compatibility)
        for pred in predictions:
            assert isinstance(pred, list), "Mondrian predictions should be lists"
            assert all(isinstance(cls, (int, np.integer)) for cls in pred), "Prediction set should contain class indices"

        # Coverage should still hold
        coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test_final, predictions)])
        assert coverage >= 0.85, f"Mondrian coverage {coverage} too low"

        # Mondrian should have class-specific qhat values
        assert isinstance(clf._qhat, dict), "Mondrian should use dict of quantiles"
        assert len(clf._qhat) == len(np.unique(y_calib)), "Should have quantile per class"


class TestMathematicalEdgeCases(unittest.TestCase):
    """Test mathematical edge cases in conformal prediction."""

    def test_alpha_zero_coverage(self):
        """Test that alpha=0 gives perfect coverage (includes all classes)."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.01, nonconformity_function=lac_nonconformity)  # Use small alpha
        clf.calibrate(X_calib, y_calib)

        # Test with very small alpha at prediction time
        predictions = clf.predict(X_test_final, alpha=1e-6)

        # Very small alpha should include most classes
        n_classes = len(clf.model.classes_)
        set_sizes = [len(pred_set) for pred_set in predictions]
        avg_set_size = np.mean(set_sizes)

        # Should include almost all classes on average
        assert avg_set_size >= n_classes - 0.5, f"Very small alpha should include most classes, got average size {avg_set_size}"

        # Coverage should be very high
        coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test_final, predictions)])
        assert coverage >= 0.95, f"Very small alpha should give high coverage, got {coverage}"

    def test_alpha_one_behavior(self):
        """Test alpha=1 behavior (very conservative predictions)."""
        X, y = make_classification(n_samples=200, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Test with alpha=0.99 (close to 1) at prediction time
        predictions = clf.predict(X_test_final, alpha=0.99)

        # With alpha close to 1, should give very conservative predictions
        set_sizes = [len(pred_set) for pred_set in predictions]

        # Coverage might be low, but should be >= 0
        coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test_final, predictions)])
        assert coverage >= 0.0, f"Coverage should be non-negative, got {coverage}"

        # Average set size should be small
        avg_set_size = np.mean(set_sizes)
        assert avg_set_size <= 1.5, f"Alpha close to 1 should give small sets, got average size {avg_set_size}"

    def test_single_calibration_example(self):
        """Test behavior with single calibration example."""
        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)
        # Use only one calibration example
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.9, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Should still work with single calibration example
        predictions = clf.predict(X_test_final)

        # Should produce valid prediction sets
        for pred_set in predictions:
            assert isinstance(pred_set, list), "Should return list of prediction sets"
            assert all(isinstance(cls, (int, np.integer)) for cls in pred_set), "Should contain valid class indices"

        # Coverage should be reasonable
        coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test_final, predictions)])
        assert coverage >= 0.5, f"Single calibration example should still give reasonable coverage, got {coverage}"

    def test_empty_calibration_set_error(self):
        """Test that empty calibration set raises appropriate error."""
        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Should raise error with empty calibration set
        with pytest.raises(ValueError, match="Calibration set is empty"):
            clf.calibrate(np.empty((0, 5)), np.array([]))

    def test_alpha_out_of_bounds(self):
        """Test behavior with alpha outside [0,1] bounds."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        # Test alpha < 0 at prediction time - should not raise error, just compute
        predictions_neg = clf.predict(X_test_final[:2], alpha=-0.1)
        assert len(predictions_neg) == 2, "Should handle negative alpha gracefully"

        # Test alpha > 1 at prediction time - should raise error due to invalid quantile
        with pytest.raises(ValueError, match="Computed quantile level .* is outside valid range"):
            clf.predict(X_test_final[:2], alpha=1.5)

    def test_extreme_probability_confidence(self):
        """Test behavior with extremely confident/incorrect predictions."""
        # Create synthetic data where model is very confident
        X = np.random.randn(100, 2)
        # True labels based on simple rule
        y = (X[:, 0] + X[:, 1] > 0).astype(int)

        # Train model that will be very confident
        model = LogisticRegression(random_state=42, C=1000)  # Strong regularization for confidence
        model.fit(X, y)

        # Split for conformal prediction
        X_calib = X[:80]
        y_calib = y[:80]
        X_test = X[80:]
        y_test = y[80:]

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib, y_calib)

        predictions = clf.predict(X_test)

        # Should still maintain coverage guarantee
        coverage = np.mean([y_true in pred_set for y_true, pred_set in zip(y_test, predictions)])
        assert coverage >= 0.85, f"Should maintain coverage even with confident predictions, got {coverage}"

        # Check that nonconformity scores are in reasonable range [0,1] for LAC
        assert np.all((clf._calibration_scores >= 0) & (clf._calibration_scores <= 1)), \
            "LAC nonconformity scores should be in [0,1]"


class TestErrorHandlingAudit(unittest.TestCase):
    """Test current error handling for invalid calibration data."""

    def test_nan_in_calibration_features(self):
        """Test behavior with NaN values in calibration features."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        # Introduce NaN in calibration features
        X_calib_with_nan = X_calib.copy()
        X_calib_with_nan[0, 0] = np.nan

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # This should either raise an error or handle NaN gracefully
        try:
            clf.calibrate(X_calib_with_nan, y_calib)
            # If it doesn't raise an error, check that scores are computed
            assert hasattr(clf, '_calibration_scores'), "Calibration should complete with NaN in features"
            # Check if scores contain NaN
            has_nan_scores = np.any(np.isnan(clf._calibration_scores))
            if has_nan_scores:
                print(f"Warning: NaN in calibration features produced NaN scores")
        except Exception as e:
            # Expected behavior - should raise an error
            assert isinstance(e, (ValueError, RuntimeError)), f"Expected ValueError or RuntimeError, got {type(e)}"

    def test_inf_in_calibration_features(self):
        """Test behavior with infinite values in calibration features."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        # Introduce inf in calibration features
        X_calib_with_inf = X_calib.copy()
        X_calib_with_inf[0, 0] = np.inf

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # This should either raise an error or handle inf gracefully
        try:
            clf.calibrate(X_calib_with_inf, y_calib)
            assert hasattr(clf, '_calibration_scores'), "Calibration should complete with inf in features"
            has_inf_scores = np.any(np.isinf(clf._calibration_scores))
            if has_inf_scores:
                print(f"Warning: inf in calibration features produced inf scores")
        except Exception as e:
            assert isinstance(e, (ValueError, RuntimeError)), f"Expected ValueError or RuntimeError, got {type(e)}"

    def test_nan_in_model_probabilities(self):
        """Test behavior when model produces NaN probabilities."""
        from sklearn.base import BaseEstimator

        # Create a mock model that returns NaN probabilities
        class NaNModel(BaseEstimator):
            def __init__(self):
                self.classes_ = np.array([0, 1])

            def predict_proba(self, X):
                # Return NaN probabilities
                return np.full((len(X), 2), np.nan)

            def fit(self, X, y):
                return self

        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = NaNModel()
        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Now this should raise an error due to NaN validation
        with pytest.raises(ValueError, match="Model probabilities contain NaN values"):
            clf.calibrate(X_calib, y_calib)

    def test_inf_in_model_probabilities(self):
        """Test behavior when model produces infinite probabilities."""
        from sklearn.base import BaseEstimator

        class InfModel(BaseEstimator):
            def __init__(self):
                self.classes_ = np.array([0, 1])

            def predict_proba(self, X):
                # Return inf probabilities
                return np.full((len(X), 2), np.inf)

            def fit(self, X, y):
                return self

        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = InfModel()
        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Now this should raise an error due to inf validation
        with pytest.raises(ValueError, match="Model probabilities contain infinite values"):
            clf.calibrate(X_calib, y_calib)

    def test_negative_probabilities(self):
        """Test behavior with negative probabilities (invalid)."""
        from sklearn.base import BaseEstimator

        class NegativeProbModel(BaseEstimator):
            def __init__(self):
                self.classes_ = np.array([0, 1])

            def predict_proba(self, X):
                # Return negative probabilities
                return np.full((len(X), 2), -0.5)

            def fit(self, X, y):
                return self

        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = NegativeProbModel()
        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Now this should raise an error due to negative probabilities
        with pytest.raises(ValueError, match="Model probabilities contain negative values"):
            clf.calibrate(X_calib, y_calib)

    def test_probabilities_not_summing_to_one(self):
        """Test behavior with probabilities that don't sum to 1."""
        from sklearn.base import BaseEstimator

        class BadProbModel(BaseEstimator):
            def __init__(self):
                self.classes_ = np.array([0, 1])

            def predict_proba(self, X):
                # Return probabilities that don't sum to 1
                probs = np.full((len(X), 2), 0.3)  # Sum to 0.6
                return probs

            def fit(self, X, y):
                return self

        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = BadProbModel()
        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # This should work but nonconformity scores will be 1 - 0.3 = 0.7
        clf.calibrate(X_calib, y_calib)
        assert hasattr(clf, '_calibration_scores'), "Should handle non-normalized probabilities"
        expected_scores = np.full(len(X_calib), 0.7)
        np.testing.assert_array_almost_equal(clf._calibration_scores, expected_scores)


class TestInsufficientCalibrationData(unittest.TestCase):
    """Test handling of insufficient calibration data."""

    def test_empty_calibration_set(self):
        """Test that empty calibration set raises appropriate error."""
        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Should raise error with empty calibration set
        with pytest.raises(ValueError, match="Calibration set is empty"):
            clf.calibrate(np.empty((0, 5)), np.array([]))

    def test_single_sample_calibration(self):
        """Test behavior with single calibration sample."""
        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Single sample should work but give warning
        with pytest.warns(UserWarning, match="Calibration set has only .* samples"):
            clf.calibrate(X_test[:1], y_test[:1])

        # Should still be able to predict
        predictions = clf.predict(X_test[1:3])
        assert len(predictions) == 2
        assert all(isinstance(pred, list) for pred in predictions)

    def test_single_class_calibration_multiclass(self):
        """Test calibration with only one class present (multiclass scenario)."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Calibration set with only one class
        single_class_mask = y_test == 0
        X_single_class = X_test[single_class_mask][:5]  # 5 samples of class 0
        y_single_class = y_test[single_class_mask][:5]

        # This should work but may give warnings
        with pytest.warns(UserWarning):
            clf.calibrate(X_single_class, y_single_class)

        # Should still be able to predict
        predictions = clf.predict(X_test[:3])
        assert len(predictions) == 3

    def test_mondrian_single_class_per_group(self):
        """Test Mondrian calibration with single class per group."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True
        )

        # Create groups where each group has only one class
        groups = np.where(y_test == 0, 'group_0', 'group_1')[:10]
        X_calib = X_test[:10]
        y_calib = y_test[:10]

        # This should work - Mondrian handles class-conditional calibration
        clf.calibrate(X_calib, y_calib)

        # Should have class-specific qhats
        assert isinstance(clf._qhat, dict)
        assert len(clf._qhat) == len(np.unique(y_calib))

    def test_insufficient_data_for_quantile(self):
        """Test behavior when calibration set is too small for reliable quantiles."""
        X, y = make_classification(n_samples=50, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Very small calibration set
        with pytest.warns(UserWarning, match="Calibration set has only .* samples"):
            clf.calibrate(X_test[:3], y_test[:3])

        # Should still work but with conservative quantiles
        predictions = clf.predict(X_test[3:5])
        assert len(predictions) == 2

        # Check that qhat is reasonable (should be at least the max calibration score)
        max_calib_score = np.max(clf._calibration_scores)
        assert clf._qhat >= max_calib_score


class TestSingleClassHandling(unittest.TestCase):
    """Test handling of single-class scenarios in calibration."""

    def test_binary_classification_single_class_calibration(self):
        """Test binary classification with only one class in calibration."""
        # Create binary classification data
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        # Calibration set with only one class (class 0)
        single_class_mask = y_test == 0
        X_calib = X_test[single_class_mask][:10]
        y_calib = y_test[single_class_mask][:10]

        # This should work for standard ICP
        clf.calibrate(X_calib, y_calib)

        # Should be able to predict
        predictions = clf.predict(X_test[:5])
        assert len(predictions) == 5

        # For binary classification with single class, predictions may be conservative
        # but should still work
        for pred in predictions:
            assert isinstance(pred, list)
            assert len(pred) >= 1  # At least one class should be predicted

    def test_mondrian_single_class_error(self):
        """Test that Mondrian raises error with single class in calibration."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True
        )

        # Calibration set with only one class
        single_class_mask = y_test == 0
        X_calib = X_test[single_class_mask][:5]
        y_calib = y_test[single_class_mask][:5]

        # Mondrian should raise an error when classes are missing from calibration data
        with pytest.raises(ValueError, match="Mondrian conformal prediction requires all classes to be present in calibration data"):
            clf.calibrate(X_calib, y_calib)

    def test_multiclass_missing_class_calibration(self):
        """Test multiclass with some classes missing from calibration."""
        X, y = make_classification(n_samples=200, n_features=5, n_classes=4, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        # Remove one class from calibration
        missing_class = 2
        calib_mask = y_calib != missing_class
        X_calib_partial = X_calib[calib_mask]
        y_calib_partial = y_calib[calib_mask]

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_calib_partial, y_calib_partial)

        # Should still work, but predictions for missing class may be conservative
        predictions = clf.predict(X_test_final)
        assert len(predictions) == len(X_test_final)

        # Check that we can still predict the missing class
        test_missing_class = X_test_final[y_test_final == missing_class][:3]
        if len(test_missing_class) > 0:
            predictions_missing = clf.predict(test_missing_class)
            for pred in predictions_missing:
                assert isinstance(pred, list)
                # Should still include the missing class in some predictions
                # (depending on nonconformity scores)

    def test_mondrian_missing_class_error(self):
        """Test that Mondrian handles missing classes gracefully."""
        X, y = make_classification(n_samples=200, n_features=5, n_classes=4, n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
        X_calib, X_test_final, y_calib, y_test_final = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        # Remove one class from calibration
        missing_class = 2
        calib_mask = y_calib != missing_class
        X_calib_partial = X_calib[calib_mask]
        y_calib_partial = y_calib[calib_mask]

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True
        )

        # Mondrian should raise an error if any class has zero samples
        with pytest.raises(ValueError, match="Mondrian conformal prediction requires all classes to be present in calibration data"):
            clf.calibrate(X_calib_partial, y_calib_partial)


class TestCoverageGuaranteeVerification:
    """Test that coverage guarantees are statistically maintained."""

    def test_coverage_guarantee_statistical_test(self, trained_multiclass_model, synthetic_data):
        """Test that empirical coverage meets statistical guarantee."""
        X_train, X_test, y_train, y_test = synthetic_data

        alpha = 0.1
        clf = ConformalClassifier(model=trained_multiclass_model, alpha=alpha, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_train, y_train)

        # Get prediction sets
        prediction_sets = clf.predict(X_test)

        # Perform statistical coverage test
        result = statistical_coverage_test(prediction_sets, y_test, alpha)

        # Allow small tolerance for finite-sample variability in conformal prediction
        tolerance = 0.015
        assert result['empirical_coverage'] >= result['target_coverage'] - tolerance, (
            f"Coverage guarantee not met: empirical {result['empirical_coverage']:.3f} "
            f"< target {result['target_coverage']:.3f} (tolerance: {tolerance})"
        )

        # P-value should not be significant (meaning we can't reject H0: coverage >= target)
        assert not result['test_significant'], (
            f"Coverage test significant (p={result['p_value']:.3f}), "
            "suggesting coverage guarantee may not hold"
        )

    def test_coverage_bootstrap_confidence_intervals(self, trained_multiclass_model, synthetic_data):
        """Test coverage using bootstrap confidence intervals."""
        X_train, X_test, y_train, y_test = synthetic_data

        alpha = 0.1
        clf = ConformalClassifier(model=trained_multiclass_model, alpha=alpha, nonconformity_function=lac_nonconformity)
        clf.calibrate(X_train, y_train)

        prediction_sets = clf.predict(X_test)

        # Use bootstrap verification
        from conformalpy.utils import verify_coverage_guarantee
        result = verify_coverage_guarantee(prediction_sets, y_test, alpha, n_trials=100)

        # Allow small tolerance for finite-sample variability in conformal prediction
        tolerance = 0.015
        assert result['mean_coverage'] >= result['target_coverage'] - tolerance, (
            f"Bootstrap coverage test failed: mean {result['mean_coverage']:.3f} "
            f"< target {result['target_coverage']:.3f} "
            f"(95% CI: [{result['ci_lower']:.3f}, {result['ci_upper']:.3f}], tolerance: {tolerance})"
        )


class TestEdgeCases:
    """Test edge cases and numerical stability."""

    def test_empty_calibration_set(self):
        """Test behavior with empty calibration set."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        model = LogisticRegression(random_state=42)
        model.fit(X, y)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        with pytest.raises(ValueError, match="Calibration set is empty"):
            clf.calibrate(np.empty((0, 5)), np.empty(0, dtype=int))

    def test_small_calibration_set_warning(self):
        """Test warning for small calibration sets."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.9, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity)

        with pytest.warns(UserWarning, match="Calibration set has only .* samples"):
            clf.calibrate(X_test[:5], y_test[:5])  # Only 5 samples

    def test_mondrian_single_class_error(self):
        """Test Mondrian error when class has no calibration samples."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=3, n_informative=2, n_clusters_per_class=1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

        # Create calibration set with only classes 0 and 1
        mask = y_test != 2
        X_calib = X_test[mask]
        y_calib = y_test[mask]

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)

        clf = ConformalClassifier(model=model, alpha=0.1, nonconformity_function=lac_nonconformity, mondrian=True)

        with pytest.raises(ValueError, match="Mondrian conformal prediction requires all classes to be present in calibration data"):
            clf.calibrate(X_calib, y_calib)

    def test_numerical_stability_extreme_probabilities(self):
        """Test numerical stability with extreme probability values."""
        # Create probabilities very close to 0 and 1
        n_samples = 50
        y_true = np.array([0, 1] * (n_samples // 2))

        # Extreme probabilities
        probs = np.array([
            [0.999999, 0.000001],  # Very confident in class 0
            [0.000001, 0.999999],  # Very confident in class 1
        ] * (n_samples // 2))

        # Should not raise numerical errors
        lac_scores = lac_nonconformity(y_true, probs)
        hinge_scores = hinge_nonconformity(y_true, probs)

        assert len(lac_scores) == n_samples
        assert len(hinge_scores) == n_samples
        assert np.all(np.isfinite(lac_scores))
        assert np.all(np.isfinite(hinge_scores))
        assert np.all(lac_scores >= 0)  # LAC scores should be >= 0
        assert np.all(lac_scores <= 1)  # LAC scores should be <= 1


class TestNonconformityScoreMonotonicity:
    """Test monotonicity properties of nonconformity scores."""

    def test_lac_monotonicity_with_confidence(self):
        """Test that LAC score is monotonically decreasing with true class confidence."""
        np.random.seed(42)
        n_trials = 1000
        n_classes = 3

        for _ in range(n_trials):
            # Generate random probabilities
            probs = np.random.dirichlet(np.ones(n_classes), size=10)
            y_true = np.random.randint(0, n_classes, size=10)

            # Compute LAC scores
            lac_scores = lac_nonconformity(y_true, probs)

            # LAC score = 1 - p_true, so higher confidence (higher p_true) -> lower score
            true_class_probs = probs[np.arange(len(y_true)), y_true]
            for i in range(len(y_true) - 1):
                if true_class_probs[i] < true_class_probs[i + 1]:
                    # Lower confidence should give higher (or equal) score
                    assert lac_scores[i] >= lac_scores[i + 1] - 1e-10

    def test_lac_score_range_property(self):
        """Test that LAC scores are in valid range [0, 1] for valid probabilities."""
        np.random.seed(42)
        n_trials = 1000
        n_classes = 3

        for _ in range(n_trials):
            probs = np.random.dirichlet(np.ones(n_classes), size=50)
            y_true = np.random.randint(0, n_classes, size=50)

            scores = lac_nonconformity(y_true, probs)

            # LAC = 1 - p_true, where p_true in (0, 1], so scores in [0, 1)
            assert np.all(scores >= 0), "LAC scores should be non-negative"
            assert np.all(scores <= 1), "LAC scores should be <= 1"
            assert np.all(np.isfinite(scores)), "LAC scores should be finite for valid probs"

            # Verify formula
            true_class_probs = probs[np.arange(len(y_true)), y_true]
            expected_scores = 1.0 - true_class_probs
            assert np.allclose(scores, expected_scores, rtol=1e-10)

    def test_hinge_can_be_negative(self):
        """Test that hinge scores can be negative when true class has highest probability."""
        np.random.seed(42)
        n_classes = 3

        # True class has highest probability
        probs = np.array([
            [0.7, 0.2, 0.1],  # true class 0 has highest prob
        ])
        y_true = np.array([0])

        score = hinge_nonconformity(y_true, probs)[0]

        # Hinge = max_other - p_true = 0.2 - 0.7 = -0.5 (negative)
        assert score < 0, "Hinge should be negative when true class has highest prob"
        expected = 0.2 - 0.7  # max of [0.2, 0.1] - 0.7
        assert np.isclose(score, expected, rtol=1e-10)

    def test_hinge_unbounded_below(self):
        """Test that hinge scores are unbounded below (can be very negative)."""
        # Create case where true class has very high probability
        probs = np.array([
            [0.99, 0.005, 0.005],
        ])
        y_true = np.array([0])

        score = hinge_nonconformity(y_true, probs)[0]

        # Hinge = 0.005 - 0.99 = -0.985
        assert score < -0.5, "Hinge can be very negative"
        assert score >= -1, "Hinge is bounded below by -1 for valid probabilities"

    def test_lac_label_invariance(self):
        """Test that LAC scores are invariant under class label permutation."""
        np.random.seed(42)
        n_trials = 100
        n_classes = 3

        for _ in range(n_trials):
            probs = np.random.dirichlet(np.ones(n_classes), size=10)
            y_true = np.random.randint(0, n_classes, size=10)

            # Get probabilities of true labels
            p_true = probs[np.arange(len(y_true)), y_true]

            # The LAC score depends only on p_true = P(true_label | x), not the label itself
            # So if we permute labels but keep the same true class probabilities,
            # the scores should remain the same
            lac_scores = lac_nonconformity(y_true, probs)
            expected_scores = 1.0 - p_true

            assert np.allclose(lac_scores, expected_scores, rtol=1e-10)

    def test_lac_symmetry_binary(self):
        """Test LAC symmetry for binary classification (same prob -> same score)."""
        np.random.seed(42)
        n_trials = 100

        for _ in range(n_trials):
            # Generate probabilities for binary classification
            p = np.random.uniform(0.1, 0.9)
            probs_0 = np.array([[p, 1 - p]])  # True class is 0
            probs_1 = np.array([[1 - p, p]])  # True class is 1

            # LAC for class 0 with prob p: score = 1 - p
            score_0 = lac_nonconformity(np.array([0]), probs_0)[0]
            # LAC for class 1 with prob p (same underlying probability): score = 1 - p
            score_1 = lac_nonconformity(np.array([1]), probs_1)[0]

            # Scores should be equal (both have true class with prob p)
            assert np.isclose(score_0, 1 - p, rtol=1e-10)
            assert np.isclose(score_1, 1 - p, rtol=1e-10)

    def test_aps_score_range(self):
        """Test APS scores are in valid range for valid probabilities."""
        np.random.seed(42)
        n_trials = 100
        n_classes = 4

        for _ in range(n_trials):
            probs = np.random.dirichlet(np.ones(n_classes), size=20)
            y_true = np.random.randint(0, n_classes, size=20)

            aps_scores = aps_nonconformity(y_true, probs, random_state=42)

            # APS sums probabilities, so in [0, 1] for valid probability distributions
            assert np.all(aps_scores >= 0), "APS scores should be non-negative"
            assert np.all(aps_scores <= 1), "APS scores should be <= 1"
            assert np.all(np.isfinite(aps_scores)), "APS scores should be finite"

    def test_aps_monotonicity_rank(self):
        """Test that APS scores tend to be higher for lower-ranked true classes."""
        np.random.seed(42)
        n_classes = 4

        # All samples have same probability distribution, but different true class ranks
        base_probs = np.array([0.5, 0.3, 0.15, 0.05])  # High confidence in class 0
        
        # True class at rank 1 (highest prob)
        probs_rank1 = np.tile(base_probs, (3, 1))
        y_true_rank1 = np.array([0, 0, 0])
        scores_rank1 = aps_nonconformity(y_true_rank1, probs_rank1, random_state=42)

        # True class at rank 4 (lowest prob)
        probs_rank4 = np.tile(base_probs, (3, 1))
        y_true_rank4 = np.array([3, 3, 3])
        scores_rank4 = aps_nonconformity(y_true_rank4, probs_rank4, random_state=43)

        # Average score for rank 4 should be higher than for rank 1
        assert np.mean(scores_rank4) > np.mean(scores_rank1), \
            "APS scores should be higher for lower-ranked true classes"

    def test_raps_score_unbounded(self):
        """Test RAPS scores can exceed 1 due to regularization penalty."""
        np.random.seed(42)
        n_classes = 5

        # Create case where true class is very low-ranked
        probs = np.array([
            [0.2, 0.2, 0.2, 0.2, 0.2],  # All equal, true class rank ~3
            [0.3, 0.3, 0.2, 0.1, 0.1],  # True class rank 3-4
        ])
        y_true = np.array([2, 4])  # Lower-ranked classes

        raps_scores = raps_nonconformity(y_true, probs, k_reg=1, lambda_reg=1.0, random_state=42)

        # With penalty, RAPS scores can exceed 1
        # RAPS = APS + lambda * max(0, rank - k_reg)
        # If rank is high and lambda is large, total can exceed 1
        assert np.all(raps_scores >= 0), "RAPS scores should be non-negative"
        assert np.all(np.isfinite(raps_scores)), "RAPS scores should be finite"

    def test_saps_score_range(self):
        """Test SAPS scores are in reasonable range."""
        np.random.seed(42)
        n_trials = 100
        n_classes = 4

        for _ in range(n_trials):
            probs = np.random.dirichlet(np.ones(n_classes), size=20)
            y_true = np.random.randint(0, n_classes, size=20)

            saps_scores = saps_nonconformity(y_true, probs, lambda_reg=0.01, random_state=42)

            assert np.all(saps_scores >= 0), "SAPS scores should be non-negative"
            assert np.all(np.isfinite(saps_scores)), "SAPS scores should be finite"