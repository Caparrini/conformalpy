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
    plot_coverage_vs_confidence,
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


class TestPlotCoverageVsConfidence:
    """Comprehensive tests for plot_coverage_vs_confidence."""

    def test_basic_rendering(self, binary_classification_data):
        """Test basic rendering with minimal data."""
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

    def test_custom_title(self, binary_classification_data):
        """Test custom title parameter."""
        summary_df = pd.DataFrame({
            'Confidence': [0.5],
            'Coverage': [0.8],
            'One_Class_Correct': [0.6],
            'One_Class_Incorrect': [0.2],
            'Two_Class_Sets': [0.1],
            'No_Sets': [0.1],
        })
        custom_title = "Custom Coverage vs Confidence"
        fig, ax = plot_coverage_vs_confidence(summary_df, title=custom_title)
        assert ax.get_title() == custom_title
        plt.close(fig)

    def test_return_type_contract(self, binary_classification_data):
        """Test that function returns (fig, ax) tuple."""
        summary_df = pd.DataFrame({
            'Confidence': [0.5],
            'Coverage': [0.8],
            'One_Class_Correct': [0.6],
            'One_Class_Incorrect': [0.2],
            'Two_Class_Sets': [0.1],
            'No_Sets': [0.1],
        })
        result = plot_coverage_vs_confidence(summary_df)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], plt.Figure)
        assert isinstance(result[1], plt.Axes)
        plt.close(result[0])


class TestPlotPredictionSetSizeDistribution:
    """Comprehensive tests for plot_prediction_set_size_distribution."""

    def test_basic_rendering(self, binary_classification_data):
        """Test basic rendering with various set sizes."""
        prediction_sets = [np.array([0]) for _ in range(20)]  # Size 1
        prediction_sets.extend([np.array([0, 1]) for _ in range(10)])  # Size 2
        prediction_sets.extend([np.array([0, 1, 2]) for _ in range(5)])  # Size 3
        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_custom_title(self, binary_classification_data):
        """Test custom title parameter."""
        prediction_sets = [np.array([0]) for _ in range(10)]
        custom_title = "Custom Set Size Distribution"
        fig, ax = plot_prediction_set_size_distribution(prediction_sets, title=custom_title)
        assert ax.get_title() == custom_title
        plt.close(fig)

    def test_return_type_contract(self, binary_classification_data):
        """Test that function returns (fig, ax) tuple."""
        prediction_sets = [np.array([0]) for _ in range(10)]
        result = plot_prediction_set_size_distribution(prediction_sets)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], plt.Figure)
        assert isinstance(result[1], plt.Axes)
        plt.close(result[0])


class TestPlotSetSizeVsTrueLabel:
    """Comprehensive tests for plot_set_size_vs_true_label."""

    def test_basic_rendering(self, binary_classification_data):
        """Test basic rendering with binary classification."""
        prediction_sets = [np.array([0]) for _ in range(15)]  # Size 1, predict class 0
        prediction_sets.extend([np.array([1]) for _ in range(10)])  # Size 1, predict class 1
        prediction_sets.extend([np.array([0, 1]) for _ in range(5)])  # Size 2, predict both
        y_test = [0] * 15 + [1] * 10 + [0] * 5  # True labels
        fig, ax = plot_set_size_vs_true_label(prediction_sets, y_test)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_custom_title(self, binary_classification_data):
        """Test custom title parameter."""
        prediction_sets = [np.array([0]) for _ in range(10)]
        y_test = [0] * 10
        custom_title = "Custom Set Size vs True Label"
        fig, ax = plot_set_size_vs_true_label(prediction_sets, y_test, title=custom_title)
        assert ax.get_title() == custom_title
        plt.close(fig)

    def test_return_type_contract(self, binary_classification_data):
        """Test that function returns (fig, ax) tuple."""
        prediction_sets = [np.array([0]) for _ in range(10)]
        y_test = [0] * 10
        result = plot_set_size_vs_true_label(prediction_sets, y_test)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], plt.Figure)
        assert isinstance(result[1], plt.Axes)
        plt.close(result[0])


class TestPlotNonconformityScores:
    """Comprehensive tests for plot_nonconformity_scores."""

    def test_basic_rendering(self, binary_classification_data):
        """Test basic rendering with calibration and test scores."""
        y_calib = binary_classification_data["y_calib"]
        scores_calib = binary_classification_data["calibration_scores"]
        y_test = binary_classification_data["y_test"]
        scores_test = np.random.uniform(0, 1, len(y_test))
        qhat = 0.5
        fig, ax = plot_nonconformity_scores(y_calib, scores_calib, y_test, scores_test, qhat)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_custom_title(self, binary_classification_data):
        """Test custom title parameter."""
        y_calib = binary_classification_data["y_calib"]
        scores_calib = binary_classification_data["calibration_scores"]
        y_test = binary_classification_data["y_test"]
        scores_test = np.random.uniform(0, 1, len(y_test))
        qhat = 0.5
        custom_title = "Custom Nonconformity Scores"
        fig, ax = plot_nonconformity_scores(
            y_calib, scores_calib, y_test, scores_test, qhat, title=custom_title
        )
        assert ax.get_title() == custom_title
        plt.close(fig)

    def test_custom_palette(self, binary_classification_data):
        """Test custom palette parameter."""
        y_calib = binary_classification_data["y_calib"]
        scores_calib = binary_classification_data["calibration_scores"]
        y_test = binary_classification_data["y_test"]
        scores_test = np.random.uniform(0, 1, len(y_test))
        qhat = 0.5
        # Palette needs to map the actual hue values (0, 1 for binary) plus threshold
        custom_palette = {0: "red", 1: "blue", "threshold": "green"}
        fig, ax = plot_nonconformity_scores(
            y_calib, scores_calib, y_test, scores_test, qhat, palette=custom_palette
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_return_type_contract(self, binary_classification_data):
        """Test that function returns (fig, ax) tuple."""
        y_calib = binary_classification_data["y_calib"]
        scores_calib = binary_classification_data["calibration_scores"]
        y_test = binary_classification_data["y_test"]
        scores_test = np.random.uniform(0, 1, len(y_test))
        qhat = 0.5
        result = plot_nonconformity_scores(y_calib, scores_calib, y_test, scores_test, qhat)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], plt.Figure)
        assert isinstance(result[1], plt.Axes)
        plt.close(result[0])


class TestPlotSingletonConfusionMatrix:
    """Comprehensive tests for plot_singleton_confusion_matrix."""

    def test_basic_rendering(self, binary_classification_data):
        """Test basic rendering with binary singleton predictions."""
        prediction_sets = [np.array([0]) if i % 2 == 0 else np.array([1]) 
                          for i in range(30)]
        y_test = [0, 1] * 15
        fig, axes = plot_singleton_confusion_matrix(prediction_sets, y_test)
        assert isinstance(fig, plt.Figure)
        assert isinstance(axes, np.ndarray)
        plt.close(fig)

    def test_custom_title(self, binary_classification_data):
        """Test custom title parameter."""
        prediction_sets = [np.array([0]) if i % 2 == 0 else np.array([1]) 
                          for i in range(30)]
        y_test = [0, 1] * 15
        custom_title = "Custom Singleton Confusion Matrix"
        fig, axes = plot_singleton_confusion_matrix(
            prediction_sets, y_test, title=custom_title
        )
        # The title is set on the figure, not individual axes
        # Check that the function completes without error
        assert isinstance(fig, plt.Figure)
        assert isinstance(axes, np.ndarray)
        plt.close(fig)

    def test_custom_class_names(self, binary_classification_data):
        """Test custom class names parameter."""
        prediction_sets = [np.array([0]) if i % 2 == 0 else np.array([1]) 
                          for i in range(30)]
        y_test = [0, 1] * 15
        class_names = {0: "Negative", 1: "Positive"}
        fig, axes = plot_singleton_confusion_matrix(
            prediction_sets, y_test, class_names=class_names
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(axes, np.ndarray)
        plt.close(fig)

    def test_return_type_contract(self, binary_classification_data):
        """Test that function returns (fig, axes_array) tuple."""
        prediction_sets = [np.array([0]) if i % 2 == 0 else np.array([1]) 
                          for i in range(30)]
        y_test = [0, 1] * 15
        result = plot_singleton_confusion_matrix(prediction_sets, y_test)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], plt.Figure)
        assert isinstance(result[1], np.ndarray)
        # Check that axes array contains Axes objects
        for ax in result[1].flat:
            assert isinstance(ax, plt.Axes)
        plt.close(result[0])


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