import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # Non-interactive backend for testing

from conformalpy.plots.classification import (
    plot_balanced_conformal_coverage,
    plot_conformal_by_true_class,
    plot_conformal_coverage_by_class,
    plot_conformal_coverage_vs_confidence,
    plot_nonconformity_scores,
    plot_prediction_set_size_distribution,
    plot_set_size_vs_true_label,
    plot_prediction_set_profiles_by_feature,
    plot_prediction_set_profiles_by_category,
    plot_prediction_set_profiles_split_by_true,
    plot_prediction_profiles_by_feature_class,
    plot_singleton_confusion_matrix,
)


@pytest.fixture
def binary_classification_data():
    """Generate synthetic binary classification data for testing."""
    np.random.seed(42)
    n_samples = 100

    # Calibration data
    calibration_scores = np.random.uniform(0, 1, n_samples)
    y_calib = np.random.randint(0, 2, n_samples)

    # Test data
    probs_test = np.random.dirichlet([1, 1], n_samples)  # Random probabilities summing to 1
    y_test = np.random.randint(0, 2, n_samples)

    return {
        "calibration_scores": calibration_scores,
        "probs_test": probs_test,
        "y_test": y_test,
        "y_calib": y_calib,
    }


class TestUntestedClassificationPlots:
    """Smoke tests for the 6 currently untested classification plot functions."""

    def test_plot_coverage_vs_confidence(self, binary_classification_data):
        """plot_coverage_vs_confidence runs without error and returns (Figure, Axes)."""
        # Create a minimal summary DataFrame
        summary_df = pd.DataFrame({
            'Confidence': np.linspace(0.1, 0.9, 5),
            'Coverage': np.linspace(0.1, 0.9, 5),
            'One_Class_Correct': np.random.uniform(0, 1, 5),
            'One_Class_Incorrect': np.random.uniform(0, 1, 5),
            'Two_Class_Sets': np.random.uniform(0, 1, 5),
            'No_Sets': np.random.uniform(0, 1, 5),
        })
        fig, ax = plot_coverage_vs_confidence(summary_df)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_plot_prediction_set_size_distribution(self, binary_classification_data):
        """plot_prediction_set_size_distribution runs without error and returns (Figure, Axes)."""
        # Create mock prediction sets (list of lists/arrays)
        prediction_sets = [np.array([0]) for _ in range(20)]  # All predict class 0
        prediction_sets.extend([np.array([0, 1]) for _ in range(10)])  # Some predict both
        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_plot_set_size_vs_true_label(self, binary_classification_data):
        """plot_set_size_vs_true_label runs without error and returns (Figure, Axes)."""
        # Create mock prediction sets and true labels
        prediction_sets = [np.array([0]) for _ in range(15)]  # All predict class 0
        prediction_sets.extend([np.array([1]) for _ in range(10)])  # Some predict class 1
        y_test = [0] * 15 + [1] * 10  # Corresponding true labels
        fig, ax = plot_set_size_vs_true_label(prediction_sets, y_test)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_plot_nonconformity_scores(self, binary_classification_data):
        """plot_nonconformity_scores runs without error and returns (Figure, Axes)."""
        # Create mock data for the required parameters
        y_calib = binary_classification_data["y_calib"]
        scores_calib = binary_classification_data["calibration_scores"]
        y_test = binary_classification_data["y_test"]
        scores_test = np.random.uniform(0, 1, len(y_test))  # Mock test scores
        qhat = 0.5  # Mock threshold
        fig, ax = plot_nonconformity_scores(
            y_calib, scores_calib, y_test, scores_test, qhat
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_plot_conformal_coverage_vs_confidence(self, binary_classification_data):
        """plot_conformal_coverage_vs_confidence runs without error and returns (Figure, Axes)."""
        fig, ax = plot_conformal_coverage_vs_confidence(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_plot_singleton_confusion_matrix(self, binary_classification_data):
        """plot_singleton_confusion_matrix runs without error and returns (Figure, Axes)."""
        # Create mock singleton prediction sets (each set has exactly one element)
        prediction_sets = [np.array([0]) if i % 2 == 0 else np.array([1]) 
                          for i in range(30)]
        y_test = [0, 1] * 15  # Alternating true labels
        result = plot_singleton_confusion_matrix(prediction_sets, y_test)
        # This function returns a tuple of (figure, numpy_array_of_axes)
        assert isinstance(result, tuple)
        assert len(result) == 2
        fig, axes = result
        assert isinstance(fig, plt.Figure)
        # axes should be a numpy array of Axes objects
        assert hasattr(axes, '__len__')
        plt.close(fig)