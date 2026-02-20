"""
Tests for the Hinge (margin-based) nonconformity score function.

The Hinge score is defined as: s(x, y) = max_{j != y} P(j | x) - P(y | x)

In binary classification, Hinge and LAC produce equivalent prediction sets
(monotonic transformation). In multiclass (K > 2), they differ.
"""

import numpy as np
import pandas as pd
import pytest

from conformalpy.nonconformity.classification import hinge_nonconformity


def test_hinge_nonconformity_binary_basic():
    """Basic binary classification test."""
    # Sample input (binary): 2 classes → shape (4, 2)
    y_true = [1, 0, 1, 0]
    y_prob = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.9, 0.1]])
    # Expected: max_{j!=y} P(j|x) - P(y|x)
    # Sample 0: y=1, P(1)=0.9, max_other=P(0)=0.1 → 0.1-0.9=-0.8
    # Sample 1: y=0, P(0)=0.8, max_other=P(1)=0.2 → 0.2-0.8=-0.6
    # Sample 2: y=1, P(1)=0.6, max_other=P(0)=0.4 → 0.4-0.6=-0.2
    # Sample 3: y=0, P(0)=0.9, max_other=P(1)=0.1 → 0.1-0.9=-0.8
    expected_scores = np.array([-0.8, -0.6, -0.2, -0.8])

    scores = hinge_nonconformity(y_true, y_prob)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (4,)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-5)


def test_hinge_nonconformity_multiclass():
    """Multiclass classification test — Hinge differs from LAC for K>2."""
    # Sample input: 3-class problem
    y_true = [0, 1, 2]
    y_prob = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.05, 0.15, 0.80]])
    # Expected: max_{j!=y} P(j|x) - P(y|x)
    # Sample 0: y=0, P(0)=0.7, max_other=max(0.2,0.1)=0.2 → 0.2-0.7=-0.5
    # Sample 1: y=1, P(1)=0.8, max_other=max(0.1,0.1)=0.1 → 0.1-0.8=-0.7
    # Sample 2: y=2, P(2)=0.8, max_other=max(0.05,0.15)=0.15 → 0.15-0.8=-0.65
    expected_scores = np.array([-0.5, -0.7, -0.65])

    scores = hinge_nonconformity(y_true, y_prob)

    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, expected_scores)


def test_hinge_nonconformity_input_series():
    """Test with pandas Series input."""
    # Inputs as pandas Series
    y_true = pd.Series([1, 0])
    y_prob = pd.DataFrame([[0.2, 0.8], [0.9, 0.1]])

    scores = hinge_nonconformity(y_true, y_prob)
    # Sample 0: y=1, P(1)=0.8, max_other=0.2 → 0.2-0.8=-0.6
    # Sample 1: y=0, P(0)=0.9, max_other=0.1 → 0.1-0.9=-0.8
    expected = np.array([-0.6, -0.8])
    np.testing.assert_allclose(scores, expected)


def test_hinge_nonconformity_invalid_shape():
    """Test error handling for invalid y_prob shape."""
    # y_prob is 1D — should raise ValueError
    y_true = [0, 1]
    y_prob = [0.3, 0.7]
    with pytest.raises(ValueError, match="`y_prob` must be a 2D array"):
        hinge_nonconformity(y_true, y_prob)


def test_hinge_nonconformity_shape_mismatch():
    """Test error handling for shape mismatch."""
    # y_true and y_prob don't have same number of samples
    y_true = [0, 1, 1]
    y_prob = np.array([[0.4, 0.6], [0.9, 0.1]])
    with pytest.raises(ValueError, match="Number of samples in `y_true` and `y_prob` must match"):
        hinge_nonconformity(y_true, y_prob)


def test_hinge_nonconformity_invalid_class_label():
    """Test error handling for invalid class labels."""
    # y_true contains a label outside the range
    y_true = [0, 2]
    y_prob = np.array([[0.5, 0.5], [0.7, 0.3]])  # only 2 classes

    with pytest.raises(ValueError, match="Values in `y_true` must be integers between 0 and 1"):
        hinge_nonconformity(y_true, y_prob)


def test_hinge_nonconformity_perfect_prediction():
    """Test with perfect predictions (probability = 1)."""
    y_true = [0, 1]
    y_prob = np.array([[1.0, 0.0], [0.0, 1.0]])
    # max_other=0.0, P(y)=1.0 → 0.0 - 1.0 = -1.0
    expected = np.array([-1.0, -1.0])

    scores = hinge_nonconformity(y_true, y_prob)
    np.testing.assert_allclose(scores, expected)


def test_hinge_nonconformity_uncertain_prediction():
    """Test with uncertain predictions (probability = 0.5)."""
    y_true = [0, 1]
    y_prob = np.array([[0.5, 0.5], [0.5, 0.5]])
    # max_other=0.5, P(y)=0.5 → 0.5 - 0.5 = 0.0
    expected = np.array([0.0, 0.0])

    scores = hinge_nonconformity(y_true, y_prob)
    np.testing.assert_allclose(scores, expected)


def test_hinge_differs_from_lac_multiclass():
    """Hinge and LAC produce different scores for K > 2."""
    from conformalpy.nonconformity.classification import lac_nonconformity

    y_true = np.array([0, 1, 2])
    y_prob = np.array(
        [
            [0.5, 0.3, 0.2],
            [0.1, 0.6, 0.3],
            [0.4, 0.4, 0.2],
        ]
    )

    scores_hinge = hinge_nonconformity(y_true, y_prob)
    scores_lac = lac_nonconformity(y_true, y_prob)

    # In multiclass, these should NOT be equal
    assert not np.allclose(scores_hinge, scores_lac), "Hinge and LAC should differ for multiclass (K>2)"

    # Verify hinge scores are margin-based
    # Sample 0: max_other=0.3, P(y=0)=0.5 → -0.2
    # Sample 1: max_other=0.3, P(y=1)=0.6 → -0.3
    # Sample 2: max_other=0.4, P(y=2)=0.2 → 0.2
    expected = np.array([-0.2, -0.3, 0.2])
    np.testing.assert_allclose(scores_hinge, expected)


def test_hinge_equivalent_to_lac_binary():
    """In binary classification, Hinge ordering matches LAC ordering."""
    from conformalpy.nonconformity.classification import lac_nonconformity

    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.4, 0.6],
            [0.5, 0.5],
        ]
    )

    scores_hinge = hinge_nonconformity(y_true, y_prob)
    scores_lac = lac_nonconformity(y_true, y_prob)

    # For binary: hinge = 1 - 2*P(y) is monotonically related to lac = 1 - P(y)
    # So ordering should be identical
    hinge_order = np.argsort(scores_hinge)
    lac_order = np.argsort(scores_lac)
    np.testing.assert_array_equal(hinge_order, lac_order)
