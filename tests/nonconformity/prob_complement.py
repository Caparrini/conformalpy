import numpy as np
import pandas as pd
import pytest
from conformalpy.nonconformity.classification import prob_complement_nonconformity


def test_prob_complement_nonconformity_binary_basic():
    # Sample input (binary): 2 classes → shape (4, 2)
    y_true = [1, 0, 1, 0]
    y_prob = np.array([
        [0.1, 0.9],
        [0.8, 0.2],
        [0.4, 0.6],
        [0.9, 0.1]
    ])
    # Expected: 1 - P(y_true | x)
    expected_scores = np.array([0.1, 0.2, 0.4, 0.1])

    scores = prob_complement_nonconformity(y_true, y_prob)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (4,)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-5)


def test_prob_complement_nonconformity_multiclass():
    # Sample input: 3-class problem
    y_true = [0, 1, 2]
    y_prob = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.05, 0.15, 0.80]
    ])
    expected_scores = 1 - np.array([0.7, 0.8, 0.80])

    scores = prob_complement_nonconformity(y_true, y_prob)

    assert scores.shape == (3,)
    np.testing.assert_allclose(scores, expected_scores)


def test_prob_complement_nonconformity_input_series():
    # Inputs as pandas Series
    y_true = pd.Series([1, 0])
    y_prob = pd.DataFrame([[0.2, 0.8], [0.9, 0.1]])

    scores = prob_complement_nonconformity(y_true, y_prob)
    expected = np.array([0.2, 1 - 0.9])
    np.testing.assert_allclose(scores, expected)


def test_prob_complement_nonconformity_invalid_shape():
    # y_prob is 1D — should raise ValueError
    y_true = [0, 1]
    y_prob = [0.3, 0.7]
    with pytest.raises(ValueError, match="`y_prob` must be a 2D array"):
        prob_complement_nonconformity(y_true, y_prob)


def test_prob_complement_nonconformity_shape_mismatch():
    # y_true and y_prob don't have same number of samples
    y_true = [0, 1, 1]
    y_prob = np.array([
        [0.4, 0.6],
        [0.9, 0.1]
    ])
    with pytest.raises(ValueError, match="Number of samples in `y_true` and `y_prob` must match"):
        prob_complement_nonconformity(y_true, y_prob)


def test_prob_complement_nonconformity_invalid_class_label():
    # y_true contains a label outside the range
    y_true = [0, 2]
    y_prob = np.array([
        [0.5, 0.5],
        [0.7, 0.3]
    ])  # only 2 classes

    with pytest.raises(ValueError, match="Values in `y_true` must be integers between 0 and 1"):
        prob_complement_nonconformity(y_true, y_prob)
