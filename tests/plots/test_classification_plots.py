import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # Non-interactive backend for testing

from conformalpy.plots.classification import (
    plot_balanced_conformal_coverage,
    plot_conformal_by_true_class,
    plot_conformal_coverage_by_class,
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


class TestPlotConformalCoverageByClass:
    """Tests for plot_conformal_coverage_by_class function."""

    def test_runs_without_error(self, binary_classification_data):
        """Function should run without raising exceptions."""
        plot_conformal_coverage_by_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
        )

    def test_with_cutoff_confidence(self, binary_classification_data):
        """Function should handle cutoff_confidence parameter."""
        plot_conformal_coverage_by_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            cutoff_confidence=0.9,
        )

    def test_mondrian_mode(self, binary_classification_data):
        """Function should work with mondrian=True when y_calib is provided."""
        plot_conformal_coverage_by_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            mondrian=True,
            y_calib=binary_classification_data["y_calib"],
        )

    def test_mondrian_requires_y_calib(self, binary_classification_data):
        """Function should raise ValueError if mondrian=True but y_calib is None."""
        with pytest.raises(ValueError, match="y_calib is required"):
            plot_conformal_coverage_by_class(
                calibration_scores=binary_classification_data["calibration_scores"],
                probs_test=binary_classification_data["probs_test"],
                y_test=binary_classification_data["y_test"],
                mondrian=True,
                y_calib=None,
            )

    def test_default_alphas(self, binary_classification_data):
        """Function should use default alphas when not specified."""
        plot_conformal_coverage_by_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
        )


class TestPlotBalancedConformalCoverage:
    """Tests for plot_balanced_conformal_coverage function."""

    def test_runs_without_error(self, binary_classification_data):
        """Function should run without raising exceptions."""
        plot_balanced_conformal_coverage(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
        )

    def test_with_cutoff_confidence(self, binary_classification_data):
        """Function should handle cutoff_confidence parameter."""
        plot_balanced_conformal_coverage(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            cutoff_confidence=0.9,
        )

    def test_mondrian_mode(self, binary_classification_data):
        """Function should work with mondrian=True when y_calib is provided."""
        plot_balanced_conformal_coverage(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            mondrian=True,
            y_calib=binary_classification_data["y_calib"],
        )

    def test_mondrian_requires_y_calib(self, binary_classification_data):
        """Function should raise ValueError if mondrian=True but y_calib is None."""
        with pytest.raises(ValueError, match="y_calib is required"):
            plot_balanced_conformal_coverage(
                calibration_scores=binary_classification_data["calibration_scores"],
                probs_test=binary_classification_data["probs_test"],
                y_test=binary_classification_data["y_test"],
                mondrian=True,
                y_calib=None,
            )

    def test_requires_binary_classification(self, binary_classification_data):
        """Function should raise ValueError for non-binary classification."""
        # Create 3-class probability matrix
        probs_multiclass = np.random.dirichlet([1, 1, 1], 100)

        with pytest.raises(ValueError, match="binary classification"):
            plot_balanced_conformal_coverage(
                calibration_scores=binary_classification_data["calibration_scores"],
                probs_test=probs_multiclass,
                y_test=binary_classification_data["y_test"],
            )

    def test_default_alphas(self, binary_classification_data):
        """Function should use default alphas when not specified."""
        plot_balanced_conformal_coverage(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
        )

    def test_imbalanced_data(self):
        """Function should handle imbalanced class distribution."""
        np.random.seed(42)

        # 90% class 0, 10% class 1
        n_samples = 100
        y_test = np.array([0] * 90 + [1] * 10)
        calibration_scores = np.random.uniform(0, 1, n_samples)
        probs_test = np.random.dirichlet([1, 1], n_samples)

        plot_balanced_conformal_coverage(
            calibration_scores=calibration_scores,
            probs_test=probs_test,
            y_test=y_test,
            alphas=np.arange(0.1, 1.0, 0.2),
        )


class TestPlotConformalByTrueClass:
    """Tests for plot_conformal_by_true_class function."""

    def test_runs_without_error(self, binary_classification_data):
        """Function should run without raising exceptions."""
        plot_conformal_by_true_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
        )

    def test_with_cutoff_confidence(self, binary_classification_data):
        """Function should handle cutoff_confidence parameter."""
        plot_conformal_by_true_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            cutoff_confidence=0.9,
        )

    def test_mondrian_mode(self, binary_classification_data):
        """Function should work with mondrian=True when y_calib is provided."""
        plot_conformal_by_true_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            mondrian=True,
            y_calib=binary_classification_data["y_calib"],
        )

    def test_mondrian_requires_y_calib(self, binary_classification_data):
        """Function should raise ValueError if mondrian=True but y_calib is None."""
        with pytest.raises(ValueError, match="y_calib is required"):
            plot_conformal_by_true_class(
                calibration_scores=binary_classification_data["calibration_scores"],
                probs_test=binary_classification_data["probs_test"],
                y_test=binary_classification_data["y_test"],
                mondrian=True,
                y_calib=None,
            )

    def test_requires_binary_classification(self, binary_classification_data):
        """Function should raise ValueError for non-binary classification."""
        probs_multiclass = np.random.dirichlet([1, 1, 1], 100)

        with pytest.raises(ValueError, match="binary classification"):
            plot_conformal_by_true_class(
                calibration_scores=binary_classification_data["calibration_scores"],
                probs_test=probs_multiclass,
                y_test=binary_classification_data["y_test"],
            )

    def test_custom_class_names(self, binary_classification_data):
        """Function should accept custom class names."""
        plot_conformal_by_true_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
            alphas=np.arange(0.1, 1.0, 0.2),
            class_names=("Negative", "Positive"),
        )

    def test_default_alphas(self, binary_classification_data):
        """Function should use default alphas when not specified."""
        plot_conformal_by_true_class(
            calibration_scores=binary_classification_data["calibration_scores"],
            probs_test=binary_classification_data["probs_test"],
            y_test=binary_classification_data["y_test"],
        )
