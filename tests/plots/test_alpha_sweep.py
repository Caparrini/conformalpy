"""Unit tests for the alpha sweep helper."""

from __future__ import annotations

import numpy as np
import pytest
import pandas as pd

from conformalpy.plots._alpha_sweep import sweep_alpha_build_outcomes
from conformalpy.plots._outcomes_taxonomy import BINARY_KEYS, MULTICLASS_KEYS


def test_sweep_alpha_build_outcomes_binary():
    """Test sweep_alpha_build_outcomes for binary classification."""
    # Simple synthetic data
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    probs_test = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    y_test = np.array([0, 0, 1, 1])  # First two are class 0, last two are class 1
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas)
    
    # Check that we have the expected columns
    expected_columns = ["alpha", "true_class", "outcome", "count", "fraction"]
    assert list(result.columns) == expected_columns
    
    # Check that alpha values are repeated
    assert set(result["alpha"].unique()) == set(alphas)
    
    # Check that true_class values are 0 and 1 (binary)
    assert set(result["true_class"].unique()) == {0, 1}
    
    # Check that outcomes are only from the canonical binary keys
    assert set(result["outcome"].unique()).issubset(set(BINARY_KEYS))
    
    # Check that for each (alpha, true_class) group, the fractions sum to 1.0 (or 0 if no samples)
    for alpha in alphas:
        for true_class in [0, 1]:
            mask = (result["alpha"] == alpha) & (result["true_class"] == true_class)
            if mask.any():
                total_fraction = result.loc[mask, "fraction"].sum()
                # Allow for small floating point errors
                assert abs(total_fraction - 1.0) < 1e-10 or total_fraction == 0.0
    
    # Check that counts are non-negative integers
    assert (result["count"] >= 0).all()
    assert result["count"].dtype in [np.int64, np.int32] or result["count"].apply(lambda x: x == int(x)).all()
    
    # Check that fractions are between 0 and 1
    assert (result["fraction"] >= 0).all()
    assert (result["fraction"] <= 1).all()


def test_sweep_alpha_build_outcomes_multiclass():
    """Test sweep_alpha_build_outcomes for multiclass classification."""
    # Simple synthetic data for 3 classes
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    probs_test = np.array([
        [0.8, 0.1, 0.1],  # Class 0
        [0.7, 0.2, 0.1],  # Class 0
        [0.2, 0.7, 0.1],  # Class 1
        [0.1, 0.6, 0.3],  # Class 1
        [0.1, 0.2, 0.7],  # Class 2
        [0.1, 0.1, 0.8],  # Class 2
    ])
    y_test = np.array([0, 0, 1, 1, 2, 2])
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas)
    
    # Check that we have the expected columns
    expected_columns = ["alpha", "true_class", "outcome", "count", "fraction"]
    assert list(result.columns) == expected_columns
    
    # Check that alpha values are repeated
    assert set(result["alpha"].unique()) == set(alphas)
    
    # Check that true_class values are 0, 1, 2 (3 classes)
    assert set(result["true_class"].unique()) == {0, 1, 2}
    
    # Check that outcomes are only from the canonical multiclass keys
    assert set(result["outcome"].unique()).issubset(set(MULTICLASS_KEYS))
    
    # Check that for each (alpha, true_class) group, the fractions sum to 1.0 (or 0 if no samples)
    for alpha in alphas:
        for true_class in [0, 1]:
            mask = (result["alpha"] == alpha) & (result["true_class"] == true_class)
            if mask.any():
                total_fraction = result.loc[mask, "fraction"].sum()
                # With the new implementation, fractions are relative to the number of samples 
                # for each true_class, so they should sum to 1.0 for each (alpha, true_class) group
                # that has samples
                n_samples_for_class = np.sum(y_test == true_class)
                if n_samples_for_class > 0:
                    # Allow for small floating point errors
                    assert abs(total_fraction - 1.0) < 1e-10
                else:
                    # If there are no samples for this class, there should be no rows (or rows with count=0)
                    # Actually, if there are no samples for a class, there should be no rows at all
                    # for that class in the result, so this case shouldn't happen
                    pass
    
    # Check that counts are non-negative integers
    assert (result["count"] >= 0).all()
    
    # Check that fractions are between 0 and 1
    assert (result["fraction"] >= 0).all()
    assert (result["fraction"] <= 1).all()


def test_sweep_alpha_build_outcomes_mondrian():
    """Test sweep_alpha_build_outcomes with mondrian=True."""
    # Simple synthetic data
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    probs_test = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    y_test = np.array([0, 0, 1, 1])
    y_calib = np.array([0, 0, 1, 1, 0, 1])  # Labels for calibration scores
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(
        calibration_scores, probs_test, y_test, alphas, mondrian=True, y_calib=y_calib
    )
    
    # Check that we have the expected columns
    expected_columns = ["alpha", "true_class", "outcome", "count", "fraction"]
    assert list(result.columns) == expected_columns
    
    # Check that alpha values are repeated
    assert set(result["alpha"].unique()) == set(alphas)
    
    # Check that true_class values are 0 and 1 (binary)
    assert set(result["true_class"].unique()) == {0, 1}
    
    # Check that outcomes are only from the canonical binary keys
    assert set(result["outcome"].unique()).issubset(set(BINARY_KEYS))
    
    # Check that for each (alpha, true_class) group, the fractions sum to 1.0 (or 0 if no samples)
    for alpha in alphas:
        for true_class in [0, 1]:
            mask = (result["alpha"] == alpha) & (result["true_class"] == true_class)
            if mask.any():
                total_fraction = result.loc[mask, "fraction"].sum()
                # Allow for small floating point errors
                assert abs(total_fraction - 1.0) < 1e-10 or total_fraction == 0.0


def test_sweep_alpha_build_outcomes_empty():
    """Test sweep_alpha_build_outcomes with empty test data."""
    calibration_scores = np.array([0.1, 0.2, 0.3])
    probs_test = np.array([]).reshape(0, 2)  # Empty test data
    y_test = np.array([])
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas)
    
    # Should return empty DataFrame with correct columns
    expected_columns = ["alpha", "true_class", "outcome", "count", "fraction"]
    assert list(result.columns) == expected_columns
    assert len(result) == 0


def test_sweep_alpha_build_outcomes_no_samples_for_class():
    """Test when there are no samples for a particular class in y_test."""
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    probs_test = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])  # All class 0
    y_test = np.array([0, 0, 0])  # No class 1 samples
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas)
    
    # Check that we have the expected columns
    expected_columns = ["alpha", "true_class", "outcome", "count", "fraction"]
    assert list(result.columns) == expected_columns
    
    # Check that true_class values are only 0 (since no class 1 samples)
    assert set(result["true_class"].unique()) == {0}
    
    # For true_class=1, there should be no rows (or rows with count=0)
    true_class_1_rows = result[result["true_class"] == 1]
    if len(true_class_1_rows) > 0:
        # If there are rows, they should have count=0
        assert (true_class_1_rows["count"] == 0).all()


def test_sweep_alpha_build_outcomes_per_alpha_true_class_sums_to_one():
    """Test that for each (alpha, true_class) combination, the fractions sum to 1.0."""
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    probs_test = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
    y_test = np.array([0, 0, 1, 1])
    alphas = np.array([0.1, 0.5])
    
    result = sweep_alpha_build_outcomes(calibration_scores, probs_test, y_test, alphas)
    
    # For each combination of alpha and true_class, the sum of fractions should be 1.0
    for alpha in alphas:
        for true_class in np.unique(y_test):
            mask = (result["alpha"] == alpha) & (result["true_class"] == true_class)
            if mask.any():
                total_fraction = result.loc[mask, "fraction"].sum()
                # Due to how we calculate fraction (count / n_samples), 
                # the sum should be exactly 1.0 when there are samples for this class
                n_samples_for_class = np.sum(y_test == true_class)
                if n_samples_for_class > 0:
                    assert abs(total_fraction - 1.0) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__])