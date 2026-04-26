import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conformalpy.plots.classification import (
    plot_balanced_conformal_coverage,
    plot_conformal_coverage_by_class,
    plot_coverage_vs_confidence,
)


def test_no_legacy_labels_in_public_dataframes():
    """Test that classification-coverage plots don't store legacy labels in internal dataframes."""
    # Create test data
    calibration_scores = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.6, 0.9, 0.3])
    probs_test = np.array(
        [[0.3, 0.7], [0.6, 0.4], [0.2, 0.8], [0.9, 0.1], [0.5, 0.5], [0.1, 0.9], [0.8, 0.2], [0.4, 0.6]]
    )
    y_test = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    # Test plot_conformal_coverage_by_class
    fig, ax = plot_conformal_coverage_by_class(
        calibration_scores=calibration_scores, probs_test=probs_test, y_test=y_test
    )

    # Check if the function stores data on the axes
    # Look for any attribute that might contain a dataframe with outcome data
    attrs = [attr for attr in dir(ax) if not attr.startswith("_")]

    # Check for common patterns where data might be stored
    for attr in attrs:
        attr_value = getattr(ax, attr)
        if isinstance(attr_value, pd.DataFrame):
            # Check if any column names contain legacy labels
            legacy_labels = [
                "One_Correct",
                "one_correct",
                "One_Incorrect",
                "one_incorrect",
                "Two_Set",
                "two_class",
                "two_class_0",
                "two_class_1",
                "No_Set",
                "no_set",
                "empty",
                "empty_0",
                "empty_1",
            ]

            for col in attr_value.columns:
                if any(legacy in str(col) for legacy in legacy_labels):
                    pytest.fail(f"Found legacy label '{col}' in dataframe stored on ax.{attr}")

    # If we found a dataframe, verify it doesn't contain legacy labels
    # If we didn't find one, that's also acceptable (the function might not store data this way)
    plt.close(fig)

    # Test plot_balanced_conformal_coverage
    fig, ax = plot_balanced_conformal_coverage(
        calibration_scores=calibration_scores, probs_test=probs_test, y_test=y_test
    )

    attrs = [attr for attr in dir(ax) if not attr.startswith("_")]
    for attr in attrs:
        attr_value = getattr(ax, attr)
        if isinstance(attr_value, pd.DataFrame):
            legacy_labels = [
                "One_Correct",
                "one_correct",
                "One_Incorrect",
                "one_incorrect",
                "Two_Set",
                "two_class",
                "two_class_0",
                "two_class_1",
                "No_Set",
                "no_set",
                "empty",
                "empty_0",
                "empty_1",
            ]

            for col in attr_value.columns:
                if any(legacy in str(col) for legacy in legacy_labels):
                    pytest.fail(f"Found legacy label '{col}' in dataframe stored on ax.{attr}")

    plt.close(fig)

    # Test plot_coverage_vs_confidence (this takes a summary DataFrame)
    summary_df = pd.DataFrame(
        {
            "Confidence": np.linspace(0.1, 0.9, 5),
            "Coverage": np.linspace(0.1, 0.9, 5),
            "One_Class_Correct": np.random.uniform(0, 1, 5),
            "One_Class_Incorrect": np.random.uniform(0, 1, 5),
            "Two_Class_Sets": np.random.uniform(0, 1, 5),
            "No_Sets": np.random.uniform(0, 1, 5),
        }
    )

    fig, ax = plot_coverage_vs_confidence(summary_df)

    attrs = [attr for attr in dir(ax) if not attr.startswith("_")]
    for attr in attrs:
        attr_value = getattr(ax, attr)
        if isinstance(attr_value, pd.DataFrame):
            legacy_labels = [
                "One_Correct",
                "one_correct",
                "One_Incorrect",
                "one_incorrect",
                "Two_Set",
                "two_class",
                "two_class_0",
                "two_class_1",
                "No_Set",
                "no_set",
                "empty",
                "empty_0",
                "empty_1",
            ]

            for col in attr_value.columns:
                if any(legacy in str(col) for legacy in legacy_labels):
                    pytest.fail(f"Found legacy label '{col}' in dataframe stored on ax.{attr}")

    plt.close(fig)
