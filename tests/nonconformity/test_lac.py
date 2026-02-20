"""
Tests for the LAC (Least Ambiguous Classifier) nonconformity score function.

The LAC score is defined as: s(x, y) = 1 - P(y | x)

In binary classification, LAC and Hinge are mathematically equivalent.
"""

import numpy as np
import pandas as pd
import pytest

from conformalpy.nonconformity.classification import lac_nonconformity


def test_lac_nonconformity_binary_basic():
    """Basic binary classification test."""
    # Sample input (binary): 2 classes → shape (4, 2)
    y_true = [1, 0, 1, 0]
    y_prob = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.9, 0.1]])
    # Expected: 1 - P(y_true | x)
    expected_scores = np.array([0.1, 0.2, 0.4, 0.1])

    scores = lac_nonconformity(y_true, y_prob)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (4,)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-5)


def test_lac_nonconformity_multiclass():
    """Multiclass classification test."""
    # Sample input: 3-class problem
    y_true = [0, 1, 2]
    y_prob = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.05, 0.15, 0.80]])
    expected_scores = 1 - np.array([0.7, 0.8, 0.80])

    scores = lac_nonconformity(y_true, y_prob)

    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, expected_scores)


def test_lac_nonconformity_input_series():
    """Test with pandas Series input."""
    # Inputs as pandas Series
    y_true = pd.Series([1, 0])
    y_prob = pd.DataFrame([[0.2, 0.8], [0.9, 0.1]])

    scores = lac_nonconformity(y_true, y_prob)
    expected = np.array([0.2, 1 - 0.9])
    np.testing.assert_allclose(scores, expected)


def test_lac_nonconformity_invalid_shape():
    """Test error handling for invalid y_prob shape."""
    # y_prob is 1D — should raise ValueError
    y_true = [0, 1]
    y_prob = [0.3, 0.7]
    with pytest.raises(ValueError, match="`y_prob` must be a 2D array"):
        lac_nonconformity(y_true, y_prob)


def test_lac_nonconformity_shape_mismatch():
    """Test error handling for shape mismatch."""
    # y_true and y_prob don't have same number of samples
    y_true = [0, 1, 1]
    y_prob = np.array([[0.4, 0.6], [0.9, 0.1]])
    with pytest.raises(ValueError, match="Number of samples in `y_true` and `y_prob` must match"):
        lac_nonconformity(y_true, y_prob)


def test_lac_nonconformity_invalid_class_label():
    """Test error handling for invalid class labels."""
    # y_true contains a label outside the range
    y_true = [0, 2]
    y_prob = np.array([[0.5, 0.5], [0.7, 0.3]])  # only 2 classes

    with pytest.raises(ValueError, match="Values in `y_true` must be integers between 0 and 1"):
        lac_nonconformity(y_true, y_prob)


def test_lac_nonconformity_perfect_prediction():
    """Test with perfect predictions (probability = 1)."""
    y_true = [0, 1]
    y_prob = np.array([[1.0, 0.0], [0.0, 1.0]])
    expected = np.array([0.0, 0.0])

    scores = lac_nonconformity(y_true, y_prob)
    np.testing.assert_allclose(scores, expected)


def test_lac_nonconformity_uncertain_prediction():
    """Test with uncertain predictions (probability = 0.5)."""
    y_true = [0, 1]
    y_prob = np.array([[0.5, 0.5], [0.5, 0.5]])
    expected = np.array([0.5, 0.5])

    scores = lac_nonconformity(y_true, y_prob)
    np.testing.assert_allclose(scores, expected)


def test_hinge_is_distinct_from_lac():
    """Test that hinge_nonconformity is a separate function (not a LAC alias)."""
    from conformalpy.nonconformity.classification import hinge_nonconformity

    y_true = [0, 1, 2]
    y_prob = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.4, 0.4, 0.2]])

    scores_lac = lac_nonconformity(y_true, y_prob)
    scores_hinge = hinge_nonconformity(y_true, y_prob)

    # For multiclass, hinge and LAC differ
    assert not np.allclose(scores_lac, scores_hinge)


def test_inverse_probability_alias():
    """Test that inverse_probability_nonconformity works as an alias."""
    from conformalpy.nonconformity.classification import inverse_probability_nonconformity

    y_true = [0, 1]
    y_prob = np.array([[0.9, 0.1], [0.3, 0.7]])

    scores_lac = lac_nonconformity(y_true, y_prob)
    scores_alias = inverse_probability_nonconformity(y_true, y_prob)

    np.testing.assert_array_equal(scores_lac, scores_alias)


def test_prob_complement_alias():
    """Test that prob_complement_nonconformity still works as an alias."""
    from conformalpy.nonconformity.classification import prob_complement_nonconformity

    y_true = [0, 1]
    y_prob = np.array([[0.9, 0.1], [0.3, 0.7]])

    scores_lac = lac_nonconformity(y_true, y_prob)
    scores_alias = prob_complement_nonconformity(y_true, y_prob)

    np.testing.assert_array_equal(scores_lac, scores_alias)
