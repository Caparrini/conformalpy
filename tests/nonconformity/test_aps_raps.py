"""
Tests for APS and RAPS nonconformity score functions.

These tests verify the implementation of Adaptive Prediction Sets (APS) and
Regularized Adaptive Prediction Sets (RAPS) nonconformity functions.
"""

import numpy as np
import pandas as pd
import pytest

from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    raps_nonconformity,
)


class TestAPSNonconformity:
    """Tests for aps_nonconformity function."""

    def test_basic_binary(self):
        """Test APS with binary classification."""
        y_true = np.array([0, 1])
        y_prob = np.array(
            [
                [0.8, 0.2],  # true class (0) is rank 1
                [0.3, 0.7],  # true class (1) is rank 1
            ]
        )

        scores = aps_nonconformity(y_true, y_prob, random_state=42)

        assert isinstance(scores, np.ndarray)
        assert scores.shape == (2,)
        # Both true classes are rank 1, so scores should be < 1.0
        assert np.all(scores < 1.0)
        assert np.all(scores >= 0.0)

    def test_multiclass(self):
        """Test APS with multiclass classification."""
        y_true = np.array([0, 1, 2])
        y_prob = np.array(
            [
                [0.7, 0.2, 0.1],  # true class (0) is rank 1
                [0.1, 0.6, 0.3],  # true class (1) is rank 1
                [0.5, 0.4, 0.1],  # true class (2) is rank 3
            ]
        )

        scores = aps_nonconformity(y_true, y_prob, random_state=42)

        assert scores.shape == (3,)
        # True class at rank 3 should have higher score than rank 1
        assert scores[2] > scores[0]
        assert scores[2] > scores[1]

    def test_score_ordering_by_rank(self):
        """Verify scores increase with true class rank."""
        # Design examples where true class has different ranks
        y_true = np.array([0, 0, 0])
        y_prob = np.array(
            [
                [0.9, 0.05, 0.05],  # true class rank 1
                [0.3, 0.6, 0.1],  # true class rank 2
                [0.1, 0.5, 0.4],  # true class rank 3
            ]
        )

        scores = aps_nonconformity(y_true, y_prob, random_state=42)

        # Higher rank should yield higher score
        assert scores[0] < scores[1] < scores[2]

    def test_reproducibility(self):
        """Test that random_state produces reproducible results."""
        y_true = np.array([0, 1, 2])
        y_prob = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.6, 0.3],
                [0.5, 0.4, 0.1],
            ]
        )

        scores1 = aps_nonconformity(y_true, y_prob, random_state=42)
        scores2 = aps_nonconformity(y_true, y_prob, random_state=42)
        scores3 = aps_nonconformity(y_true, y_prob, random_state=123)

        np.testing.assert_array_equal(scores1, scores2)
        assert not np.allclose(scores1, scores3)

    def test_randomization_effect(self):
        """Test that randomization produces variation."""
        y_true = np.array([0] * 100)
        y_prob = np.tile([0.5, 0.5], (100, 1))

        scores1 = aps_nonconformity(y_true, y_prob, random_state=1)
        scores2 = aps_nonconformity(y_true, y_prob, random_state=2)

        # With different seeds, scores should differ
        assert not np.allclose(scores1, scores2)

    def test_scores_bounded(self):
        """Test that APS scores are in valid range [0, 1]."""
        np.random.seed(42)
        y_true = np.random.randint(0, 5, size=100)
        y_prob = np.random.dirichlet([1] * 5, size=100)

        scores = aps_nonconformity(y_true, y_prob, random_state=42)

        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_pandas_input(self):
        """Test that pandas inputs work correctly."""
        y_true = pd.Series([0, 1, 2])
        y_prob = pd.DataFrame(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.6, 0.3],
                [0.5, 0.4, 0.1],
            ]
        )

        scores = aps_nonconformity(y_true, y_prob, random_state=42)

        assert isinstance(scores, np.ndarray)
        assert scores.shape == (3,)

    def test_invalid_y_prob_shape(self):
        """Test error on 1D y_prob."""
        y_true = [0, 1]
        y_prob = [0.3, 0.7]

        with pytest.raises(ValueError, match="`y_prob` must be a 2D array"):
            aps_nonconformity(y_true, y_prob)

    def test_shape_mismatch(self):
        """Test error when y_true and y_prob have different lengths."""
        y_true = [0, 1, 2]
        y_prob = np.array([[0.5, 0.5], [0.3, 0.7]])

        with pytest.raises(ValueError, match="Number of samples"):
            aps_nonconformity(y_true, y_prob)

    def test_invalid_class_label(self):
        """Test error when y_true contains invalid class index."""
        y_true = [0, 3]  # 3 is invalid for 2 classes
        y_prob = np.array([[0.5, 0.5], [0.3, 0.7]])

        with pytest.raises(ValueError, match="Values in `y_true` must be integers"):
            aps_nonconformity(y_true, y_prob)


class TestRAPSNonconformity:
    """Tests for raps_nonconformity function."""

    def test_basic_binary(self):
        """Test RAPS with binary classification."""
        y_true = np.array([0, 1])
        y_prob = np.array(
            [
                [0.8, 0.2],
                [0.3, 0.7],
            ]
        )

        scores = raps_nonconformity(y_true, y_prob, random_state=42)

        assert isinstance(scores, np.ndarray)
        assert scores.shape == (2,)

    def test_multiclass_with_penalty(self):
        """Test RAPS adds penalty for low-rank true classes."""
        y_true = np.array([0, 0, 0])
        y_prob = np.array(
            [
                [0.9, 0.05, 0.05],  # rank 1, no penalty
                [0.3, 0.6, 0.1],  # rank 2, penalty = 0.1 * (2-1) = 0.1
                [0.1, 0.5, 0.4],  # rank 3, penalty = 0.1 * (3-1) = 0.2
            ]
        )

        # With k_reg=1, lambda_reg=0.1
        scores = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=42)

        # Scores should increase more than APS due to penalty
        aps_scores = aps_nonconformity(y_true, y_prob, random_state=42)

        # Rank 1: no penalty, should be equal
        np.testing.assert_almost_equal(scores[0], aps_scores[0])
        # Rank 2 and 3: penalty applied
        assert scores[1] > aps_scores[1]
        assert scores[2] > aps_scores[2]

    def test_penalty_calculation(self):
        """Test exact penalty calculation."""
        y_true = np.array([2])  # Will be rank 3 with prob below
        y_prob = np.array([[0.5, 0.4, 0.1]])

        k_reg = 1
        lambda_reg = 0.5

        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=k_reg, lambda_reg=lambda_reg, random_state=42)
        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)

        # Rank is 3 (0-indexed: 2), penalty = 0.5 * (3 - 1) = 1.0
        expected_penalty = lambda_reg * (3 - k_reg)
        expected_diff = expected_penalty

        np.testing.assert_almost_equal(scores_raps[0] - scores_aps[0], expected_diff)

    def test_no_penalty_when_rank_below_kreg(self):
        """Test no penalty when rank <= k_reg."""
        y_true = np.array([0])
        y_prob = np.array([[0.9, 0.1]])  # rank 1

        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=2, lambda_reg=0.5, random_state=42)
        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)

        np.testing.assert_almost_equal(scores_raps[0], scores_aps[0])

    def test_kreg_equals_nclasses(self):
        """Test RAPS equals APS when k_reg >= n_classes."""
        y_true = np.array([0, 1, 2])
        y_prob = np.array(
            [
                [0.1, 0.5, 0.4],
                [0.3, 0.2, 0.5],
                [0.4, 0.4, 0.2],
            ]
        )

        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=3, lambda_reg=0.5, random_state=42)
        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)

        np.testing.assert_array_almost_equal(scores_raps, scores_aps)

    def test_lambda_zero_equals_aps(self):
        """Test RAPS equals APS when lambda_reg=0."""
        y_true = np.array([0, 1, 2])
        y_prob = np.array(
            [
                [0.1, 0.5, 0.4],
                [0.3, 0.2, 0.5],
                [0.4, 0.4, 0.2],
            ]
        )

        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.0, random_state=42)
        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)

        np.testing.assert_array_almost_equal(scores_raps, scores_aps)

    def test_reproducibility(self):
        """Test that random_state produces reproducible results."""
        y_true = np.array([0, 1, 2])
        y_prob = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.6, 0.3],
                [0.5, 0.4, 0.1],
            ]
        )

        scores1 = raps_nonconformity(y_true, y_prob, random_state=42)
        scores2 = raps_nonconformity(y_true, y_prob, random_state=42)

        np.testing.assert_array_equal(scores1, scores2)

    def test_invalid_kreg(self):
        """Test error when k_reg < 1."""
        y_true = np.array([0])
        y_prob = np.array([[0.5, 0.5]])

        with pytest.raises(ValueError, match="`k_reg` must be >= 1"):
            raps_nonconformity(y_true, y_prob, k_reg=0)

    def test_invalid_lambda(self):
        """Test error when lambda_reg < 0."""
        y_true = np.array([0])
        y_prob = np.array([[0.5, 0.5]])

        with pytest.raises(ValueError, match="`lambda_reg` must be >= 0"):
            raps_nonconformity(y_true, y_prob, lambda_reg=-0.1)

    def test_pandas_input(self):
        """Test that pandas inputs work correctly."""
        y_true = pd.Series([0, 1])
        y_prob = pd.DataFrame([[0.7, 0.3], [0.2, 0.8]])

        scores = raps_nonconformity(y_true, y_prob, random_state=42)

        assert isinstance(scores, np.ndarray)
        assert scores.shape == (2,)


class TestScoreFunctionComparison:
    """Tests comparing different score functions."""

    def test_lac_vs_aps_vs_raps_ordering(self):
        """Test that RAPS >= APS for samples with low-rank true class."""
        np.random.seed(42)
        n_samples = 100
        n_classes = 5

        y_true = np.random.randint(0, n_classes, size=n_samples)
        y_prob = np.random.dirichlet([1] * n_classes, size=n_samples)

        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)
        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=42)

        # RAPS should always be >= APS
        assert np.all(scores_raps >= scores_aps - 1e-10)

    def test_different_methods_different_results(self):
        """Test that different methods produce different score distributions."""
        from conformalpy.nonconformity.classification import (
            hinge_nonconformity,
        )

        np.random.seed(42)
        n_samples = 100
        n_classes = 3

        y_true = np.random.randint(0, n_classes, size=n_samples)
        y_prob = np.random.dirichlet([1] * n_classes, size=n_samples)

        scores_lac = hinge_nonconformity(y_true, y_prob)
        scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)
        scores_raps = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=42)

        # All three methods should produce different results
        assert not np.allclose(scores_lac, scores_aps)
        assert not np.allclose(scores_aps, scores_raps)
        assert not np.allclose(scores_lac, scores_raps)
