# File: tests/nonconformity/test_saps.py
"""
Tests for SAPS (Sorted Adaptive Prediction Sets) nonconformity score.

SAPS uses only the maximum probability and rank information, making it
more robust to miscalibrated probability estimates from deep classifiers.

Reference:
    Huang et al. (2024). "Conformal Prediction for Deep Classifier via Label Ranking."
    ICML.
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def simple_probs():
    """Simple probability matrix for testing."""
    return np.array(
        [
            [0.7, 0.2, 0.1],  # Class 0 is top-ranked
            [0.1, 0.6, 0.3],  # Class 1 is top-ranked
            [0.5, 0.4, 0.1],  # Class 0 is top-ranked, class 2 is rank 3
            [0.3, 0.3, 0.4],  # Class 2 is top-ranked
        ]
    )


@pytest.fixture
def multiclass_data():
    """Generate multiclass data for integration tests."""
    np.random.seed(42)
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_classes=5,
        n_informative=8,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


# =============================================================================
# Test: Basic Functionality
# =============================================================================


class TestSapsBasic:
    """Tests for basic SAPS functionality."""

    def test_returns_array(self, simple_probs):
        """saps_nonconformity should return a numpy array."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2, 2])
        scores = saps_nonconformity(y_true, simple_probs, random_state=42)

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(y_true)

    def test_correct_shape(self, simple_probs):
        """Output shape should match input samples."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2, 2])
        scores = saps_nonconformity(y_true, simple_probs, random_state=42)

        assert scores.shape == (4,)

    def test_scores_non_negative(self, simple_probs):
        """SAPS scores should be non-negative."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2, 2])
        scores = saps_nonconformity(y_true, simple_probs, random_state=42)

        assert np.all(scores >= 0)

    def test_top_ranked_class_smaller_score(self, simple_probs):
        """When true class is top-ranked, score should be smaller on average."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # y_true[0] = 0, which is top-ranked in simple_probs[0] (rank 1)
        # y_true[2] = 2, which is rank 3 in simple_probs[2]
        y_true = np.array([0, 1, 2, 2])
        scores = saps_nonconformity(y_true, simple_probs, lambda_reg=0.1, random_state=42)

        # Score for rank-1 (score[0]) should be smaller than rank-3 (score[2])
        # With lambda=0.1, the rank penalty is more significant
        # score[0] = u * 0.7 (rank 1)
        # score[2] = 0.5 + (3 - 2 + u) * 0.1 = 0.5 + (1 + u) * 0.1 >= 0.6
        assert scores[0] < scores[2], f"Expected score[0]={scores[0]:.4f} < score[2]={scores[2]:.4f}"

    def test_reproducibility_with_random_state(self, simple_probs):
        """Same random_state should produce identical results."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2, 2])

        scores1 = saps_nonconformity(y_true, simple_probs, random_state=42)
        scores2 = saps_nonconformity(y_true, simple_probs, random_state=42)

        np.testing.assert_array_equal(scores1, scores2)

    def test_different_random_states_differ(self, simple_probs):
        """Different random_states should produce different results."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2, 2])

        scores1 = saps_nonconformity(y_true, simple_probs, random_state=42)
        scores2 = saps_nonconformity(y_true, simple_probs, random_state=123)

        assert not np.allclose(scores1, scores2)


# =============================================================================
# Test: Formula Verification
# =============================================================================


class TestSapsFormula:
    """Tests to verify the SAPS formula implementation."""

    def test_rank_1_formula(self):
        """When true class is rank 1, score = u * max_prob."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # True class 0 is rank 1 (highest probability)
        y_prob = np.array([[0.8, 0.1, 0.1]])
        y_true = np.array([0])

        # With a fixed seed, we can predict the random u value
        rng = np.random.default_rng(42)
        expected_u = rng.uniform()
        expected_score = expected_u * 0.8

        scores = saps_nonconformity(y_true, y_prob, lambda_reg=0.01, random_state=42)

        np.testing.assert_almost_equal(scores[0], expected_score)

    def test_rank_greater_than_1_formula(self):
        """When true class is not rank 1, score = max_prob + (rank - 2 + u) * lambda."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # True class 2 is rank 3 (lowest probability)
        y_prob = np.array([[0.6, 0.3, 0.1]])
        y_true = np.array([2])
        lambda_reg = 0.1

        # Compute expected score
        rng = np.random.default_rng(42)
        expected_u = rng.uniform()
        max_prob = 0.6
        rank = 3
        expected_score = max_prob + (rank - 2 + expected_u) * lambda_reg

        scores = saps_nonconformity(y_true, y_prob, lambda_reg=lambda_reg, random_state=42)

        np.testing.assert_almost_equal(scores[0], expected_score)

    def test_lambda_effect(self):
        """Larger lambda should increase scores for lower-ranked classes."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # True class 2 is rank 3
        y_prob = np.array([[0.6, 0.3, 0.1]])
        y_true = np.array([2])

        scores_small_lambda = saps_nonconformity(y_true, y_prob, lambda_reg=0.01, random_state=42)
        scores_large_lambda = saps_nonconformity(y_true, y_prob, lambda_reg=0.5, random_state=42)

        # Same u value, so larger lambda -> larger score
        assert scores_large_lambda[0] > scores_small_lambda[0]

    def test_lambda_no_effect_on_rank_1(self):
        """Lambda should have minimal effect when true class is rank 1."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # True class 0 is rank 1
        y_prob = np.array([[0.8, 0.1, 0.1]])
        y_true = np.array([0])

        scores_small = saps_nonconformity(y_true, y_prob, lambda_reg=0.01, random_state=42)
        scores_large = saps_nonconformity(y_true, y_prob, lambda_reg=1.0, random_state=42)

        # Rank 1 formula doesn't use lambda
        np.testing.assert_almost_equal(scores_small[0], scores_large[0])


# =============================================================================
# Test: Input Validation
# =============================================================================


class TestSapsValidation:
    """Tests for input validation."""

    def test_invalid_y_prob_shape(self):
        """Should raise ValueError for 1D y_prob."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1])
        y_prob = np.array([0.5, 0.5])  # 1D, should be 2D

        with pytest.raises(ValueError, match="2D array"):
            saps_nonconformity(y_true, y_prob)

    def test_mismatched_lengths(self):
        """Should raise ValueError when y_true and y_prob have different lengths."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 1, 2])
        y_prob = np.array([[0.5, 0.5], [0.3, 0.7]])  # Only 2 samples

        with pytest.raises(ValueError, match="must match"):
            saps_nonconformity(y_true, y_prob)

    def test_invalid_labels(self):
        """Should raise ValueError for out-of-range labels."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0, 5])  # 5 is out of range for 3 classes
        y_prob = np.array([[0.5, 0.3, 0.2], [0.3, 0.3, 0.4]])

        with pytest.raises(ValueError, match="integers between"):
            saps_nonconformity(y_true, y_prob)

    def test_negative_lambda_raises(self):
        """Should raise ValueError for negative lambda_reg."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_true = np.array([0])
        y_prob = np.array([[0.5, 0.3, 0.2]])

        with pytest.raises(ValueError, match="lambda_reg"):
            saps_nonconformity(y_true, y_prob, lambda_reg=-0.1)


# =============================================================================
# Test: Comparison with Other Methods
# =============================================================================


class TestSapsComparison:
    """Tests comparing SAPS with other nonconformity functions."""

    def test_saps_vs_aps_different_scores(self, simple_probs):
        """SAPS and APS should produce different scores."""
        from conformalpy.nonconformity.classification import (
            aps_nonconformity,
            saps_nonconformity,
        )

        y_true = np.array([0, 1, 2, 2])

        saps_scores = saps_nonconformity(y_true, simple_probs, random_state=42)
        aps_scores = aps_nonconformity(y_true, simple_probs, random_state=42)

        # Scores should be different (different formulas)
        assert not np.allclose(saps_scores, aps_scores)

    def test_saps_vs_raps_different_scores(self, simple_probs):
        """SAPS and RAPS should produce different scores."""
        from conformalpy.nonconformity.classification import (
            raps_nonconformity,
            saps_nonconformity,
        )

        y_true = np.array([0, 1, 2, 2])

        saps_scores = saps_nonconformity(y_true, simple_probs, random_state=42)
        raps_scores = raps_nonconformity(y_true, simple_probs, random_state=42)

        # Scores should be different
        assert not np.allclose(saps_scores, raps_scores)


# =============================================================================
# Test: Score Distribution Properties
# =============================================================================


class TestSapsScoreDistribution:
    """Tests for SAPS score distribution properties."""

    def test_scores_sorted_by_rank(self, multiclass_data):
        """Average SAPS score should increase with rank."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # Train model
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(multiclass_data["X_train"], multiclass_data["y_train"])

        # Get probabilities
        X_test = multiclass_data["X_test"]
        y_test = multiclass_data["y_test"]
        probs = rf.predict_proba(X_test)

        # Compute scores
        scores = saps_nonconformity(y_test, probs, lambda_reg=0.1, random_state=42)

        # Compute rank of true class for each sample
        ranks = []
        for i in range(len(y_test)):
            sorted_idx = np.argsort(probs[i])[::-1]
            rank = np.where(sorted_idx == y_test[i])[0][0] + 1
            ranks.append(rank)
        ranks = np.array(ranks)

        # Average score for rank 1 should be lower than rank > 1
        rank1_scores = scores[ranks == 1]
        rank_gt1_scores = scores[ranks > 1]

        if len(rank1_scores) > 0 and len(rank_gt1_scores) > 0:
            assert np.mean(rank1_scores) < np.mean(rank_gt1_scores)

    def test_calibration_quantile_computation(self, multiclass_data):
        """Calibration quantile should be computable from SAPS scores."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # Train model
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(multiclass_data["X_train"], multiclass_data["y_train"])

        # Get probabilities for calibration
        X_calib = multiclass_data["X_test"][:100]
        y_calib = multiclass_data["y_test"][:100]
        probs = rf.predict_proba(X_calib)

        # Compute SAPS scores
        scores = saps_nonconformity(y_calib, probs, lambda_reg=0.01, random_state=42)

        # Compute calibration quantile
        alpha = 0.1
        n = len(scores)
        quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
        quantile_level = min(quantile_level, 1.0)
        qhat = np.quantile(scores, quantile_level)

        # qhat should be a reasonable value
        assert 0 < qhat < 2.0  # SAPS scores are bounded
        assert np.mean(scores <= qhat) >= 1 - alpha - 0.05  # Approximate coverage


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestSapsEdgeCases:
    """Tests for edge cases."""

    def test_binary_classification(self):
        """SAPS should work for binary classification."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        y_prob = np.array(
            [
                [0.9, 0.1],
                [0.3, 0.7],
                [0.5, 0.5],
            ]
        )
        y_true = np.array([0, 1, 0])

        scores = saps_nonconformity(y_true, y_prob, random_state=42)

        assert len(scores) == 3
        assert np.all(scores >= 0)

    def test_many_classes(self):
        """SAPS should work with many classes."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        n_classes = 100
        n_samples = 50

        rng = np.random.default_rng(42)
        y_prob = rng.dirichlet(np.ones(n_classes), size=n_samples)
        y_true = rng.integers(0, n_classes, size=n_samples)

        scores = saps_nonconformity(y_true, y_prob, random_state=42)

        assert len(scores) == n_samples
        assert np.all(scores >= 0)

    def test_uniform_probabilities(self):
        """SAPS should handle uniform probability distribution."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # All classes have equal probability
        y_prob = np.array([[0.25, 0.25, 0.25, 0.25]])
        y_true = np.array([2])

        scores = saps_nonconformity(y_true, y_prob, random_state=42)

        assert len(scores) == 1
        assert scores[0] >= 0

    def test_highly_confident_prediction(self):
        """SAPS should handle near-deterministic predictions."""
        from conformalpy.nonconformity.classification import saps_nonconformity

        # Very high confidence in one class
        y_prob = np.array([[0.99, 0.005, 0.005]])
        y_true = np.array([0])  # Correct prediction

        scores = saps_nonconformity(y_true, y_prob, random_state=42)

        # Score should be small (true class is rank 1)
        assert scores[0] < 0.99
