"""Tests for accuracy-coverage curve functions."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from conformalpy.evaluation import (
    compute_accuracy_coverage_curve,
    compute_accuracy_coverage_from_sets,
    plot_accuracy_coverage_curve,
)


class TestComputeAccuracyCoverageCurve:
    """Tests for compute_accuracy_coverage_curve."""

    def test_basic_functionality(self):
        """Test basic computation with mock classifier."""
        # Create mock classifier
        mock_classifier = MagicMock()
        mock_classifier.alpha = 0.10
        mock_classifier.model = MagicMock()
        mock_classifier.model.predict = MagicMock(
            return_value=np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        )

        # Mock calibrate and predict
        def mock_predict(X):
            # Return singletons at higher alpha, more two-sets at lower alpha
            alpha = mock_classifier.alpha
            if alpha > 0.15:
                # More singletons
                return [{0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}, {0}, {1}]
            else:
                # More two-sets
                return [{0}, {0, 1}, {0}, {0, 1}, {0}, {0, 1}, {0}, {0, 1}, {0}, {0, 1}]

        mock_classifier.predict = mock_predict
        mock_classifier.calibrate = MagicMock()

        X_cal = np.random.rand(20, 5)
        y_cal = np.random.randint(0, 2, 20)
        X_test = np.random.rand(10, 5)
        y_test = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

        curve = compute_accuracy_coverage_curve(
            mock_classifier, X_cal, y_cal, X_test, y_test,
            alpha_range=(0.05, 0.25), n_points=5
        )

        # Check output structure
        assert "alpha" in curve
        assert "coverage" in curve
        assert "accuracy" in curve
        assert "n_singletons" in curve
        assert "baseline_accuracy" in curve
        assert "baseline_coverage" in curve
        assert "n_test_samples" in curve

        # Check lengths
        assert len(curve["alpha"]) == 5
        assert len(curve["coverage"]) == 5
        assert len(curve["accuracy"]) == 5
        assert len(curve["n_singletons"]) == 5

        # Check baseline
        assert curve["baseline_coverage"] == 1.0
        assert curve["n_test_samples"] == 10

    def test_alpha_restored(self):
        """Test that original alpha is restored after computation."""
        mock_classifier = MagicMock()
        mock_classifier.alpha = 0.15  # Original alpha
        mock_classifier.model = MagicMock()
        mock_classifier.model.predict = MagicMock(return_value=np.array([0, 0]))
        mock_classifier.calibrate = MagicMock()
        mock_classifier.predict = MagicMock(return_value=[{0}, {1}])

        compute_accuracy_coverage_curve(
            mock_classifier,
            np.random.rand(10, 2), np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1]),
            np.random.rand(2, 2), np.array([0, 1]),
            n_points=3
        )

        # Alpha should be restored
        assert mock_classifier.alpha == 0.15

    def test_coverage_range(self):
        """Test that coverage values are in [0, 1]."""
        mock_classifier = MagicMock()
        mock_classifier.alpha = 0.10
        mock_classifier.model = MagicMock()
        mock_classifier.model.predict = MagicMock(return_value=np.array([0, 1, 0, 1]))
        mock_classifier.calibrate = MagicMock()
        mock_classifier.predict = MagicMock(return_value=[{0}, {1}, {0, 1}, {1}])

        curve = compute_accuracy_coverage_curve(
            mock_classifier,
            np.random.rand(10, 2), np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1]),
            np.random.rand(4, 2), np.array([0, 1, 0, 1]),
            n_points=5
        )

        assert np.all(curve["coverage"] >= 0)
        assert np.all(curve["coverage"] <= 1)


class TestComputeAccuracyCoverageFromSets:
    """Tests for compute_accuracy_coverage_from_sets."""

    def test_basic_functionality(self):
        """Test basic computation from pre-computed sets."""
        # Alpha = 0.05: conservative, more two-sets
        sets_05 = [{0}, {0, 1}, {0, 1}, {1}, {0, 1}]
        # Alpha = 0.10: moderate
        sets_10 = [{0}, {1}, {0, 1}, {1}, {0}]
        # Alpha = 0.20: aggressive, more singletons
        sets_20 = [{0}, {1}, {0}, {1}, {0}]

        prediction_sets_by_alpha = [sets_05, sets_10, sets_20]
        y_test = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 0])
        alpha_values = np.array([0.05, 0.10, 0.20])

        curve = compute_accuracy_coverage_from_sets(
            prediction_sets_by_alpha, y_test, y_pred, alpha_values
        )

        # Check output structure
        assert "alpha" in curve
        assert "coverage" in curve
        assert "accuracy" in curve
        assert "n_singletons" in curve
        assert "baseline_accuracy" in curve

        # Check lengths
        assert len(curve["alpha"]) == 3
        assert len(curve["coverage"]) == 3

    def test_all_singletons_correct(self):
        """Test when all predictions are correct singletons."""
        sets = [{0}, {1}, {0}, {1}]
        y_test = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        assert curve["coverage"][0] == 1.0  # All singletons
        assert curve["accuracy"][0] == 1.0  # All correct
        assert curve["n_singletons"][0] == 4

    def test_all_singletons_wrong(self):
        """Test when all singletons are incorrect."""
        sets = [{1}, {0}, {1}, {0}]  # All wrong
        y_test = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])  # Point predictions are correct

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        assert curve["coverage"][0] == 1.0  # All singletons
        assert curve["accuracy"][0] == 0.0  # All wrong

    def test_mixed_singletons_and_two_sets(self):
        """Test with mix of singletons and two-sets."""
        # 3 singletons (2 correct, 1 wrong), 1 two-set
        sets = [{0}, {1}, {1}, {0, 1}]  # First 3 are singletons
        y_test = np.array([0, 1, 0, 1])  # Third singleton is wrong
        y_pred = np.array([0, 1, 0, 1])

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        assert curve["coverage"][0] == 0.75  # 3/4 are singletons
        assert curve["accuracy"][0] == pytest.approx(2/3)  # 2/3 correct among singletons
        assert curve["n_singletons"][0] == 3

    def test_no_singletons(self):
        """Test when no predictions are singletons."""
        sets = [{0, 1}, {0, 1}, {0, 1}]
        y_test = np.array([0, 1, 0])
        y_pred = np.array([0, 1, 0])

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        assert curve["coverage"][0] == 0.0  # No singletons
        assert np.isnan(curve["accuracy"][0])  # Undefined

    def test_empty_prediction_sets(self):
        """Test handling of empty prediction sets."""
        sets = [set(), {1}, {0}]
        y_test = np.array([0, 1, 0])
        y_pred = np.array([0, 1, 0])

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        # Only 2 singletons (the non-empty ones)
        assert curve["n_singletons"][0] == 2
        assert curve["coverage"][0] == pytest.approx(2/3)

    def test_baseline_accuracy(self):
        """Test baseline accuracy computation."""
        sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_test = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 0, 0, 1])  # 3/4 correct

        curve = compute_accuracy_coverage_from_sets(
            [sets], y_test, y_pred, [0.10]
        )

        assert curve["baseline_accuracy"] == 0.75
        assert curve["baseline_coverage"] == 1.0

    def test_increasing_coverage_with_alpha(self):
        """Test that coverage typically increases with alpha."""
        # More conservative (low alpha) = more two-sets
        sets_05 = [{0, 1}, {0, 1}, {0, 1}, {0, 1}]
        sets_10 = [{0}, {0, 1}, {0, 1}, {1}]
        sets_20 = [{0}, {1}, {0}, {1}]

        y_test = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])

        curve = compute_accuracy_coverage_from_sets(
            [sets_05, sets_10, sets_20], y_test, y_pred, [0.05, 0.10, 0.20]
        )

        # Coverage should increase (more singletons at higher alpha)
        assert curve["coverage"][0] <= curve["coverage"][1] <= curve["coverage"][2]


class TestPlotAccuracyCoverageCurve:
    """Tests for plot_accuracy_coverage_curve."""

    @pytest.fixture
    def sample_curve_data(self):
        """Create sample curve data for testing."""
        return {
            "alpha": np.array([0.05, 0.10, 0.15, 0.20, 0.25]),
            "coverage": np.array([0.3, 0.5, 0.7, 0.85, 0.95]),
            "accuracy": np.array([0.95, 0.90, 0.85, 0.82, 0.80]),
            "n_singletons": np.array([30, 50, 70, 85, 95]),
            "baseline_accuracy": 0.78,
            "baseline_coverage": 1.0,
            "n_test_samples": 100,
        }

    def test_returns_figure_and_axes(self, sample_curve_data):
        """Test that function returns figure and axes."""
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend

        fig, ax = plot_accuracy_coverage_curve(sample_curve_data)

        assert fig is not None
        assert ax is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_with_custom_axes(self, sample_curve_data):
        """Test plotting on provided axes."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        fig_ret, ax_ret = plot_accuracy_coverage_curve(sample_curve_data, ax=ax)

        assert ax_ret is ax
        plt.close(fig)

    def test_without_baseline(self, sample_curve_data):
        """Test plotting without baseline marker."""
        import matplotlib
        matplotlib.use('Agg')

        fig, ax = plot_accuracy_coverage_curve(
            sample_curve_data, show_baseline=False
        )

        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_without_alpha_labels(self, sample_curve_data):
        """Test plotting without alpha annotations."""
        import matplotlib
        matplotlib.use('Agg')

        fig, ax = plot_accuracy_coverage_curve(
            sample_curve_data, show_alpha_labels=False
        )

        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_custom_title_and_labels(self, sample_curve_data):
        """Test custom title and axis labels."""
        import matplotlib
        matplotlib.use('Agg')

        fig, ax = plot_accuracy_coverage_curve(
            sample_curve_data,
            title="Custom Title",
            xlabel="Custom X",
            ylabel="Custom Y",
        )

        assert ax.get_title() == "Custom Title"
        assert ax.get_xlabel() == "Custom X"
        assert ax.get_ylabel() == "Custom Y"
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_handles_nan_accuracy(self):
        """Test handling of NaN values in accuracy."""
        import matplotlib
        matplotlib.use('Agg')

        curve_data = {
            "alpha": np.array([0.05, 0.10, 0.15, 0.20]),
            "coverage": np.array([0.0, 0.3, 0.6, 0.9]),
            "accuracy": np.array([np.nan, 0.90, 0.85, 0.80]),  # First is NaN
            "n_singletons": np.array([0, 30, 60, 90]),
            "baseline_accuracy": 0.75,
            "baseline_coverage": 1.0,
            "n_test_samples": 100,
        }

        # Should not raise error
        fig, ax = plot_accuracy_coverage_curve(curve_data)

        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_empty_valid_data(self):
        """Test handling when all accuracy values are NaN."""
        import matplotlib
        matplotlib.use('Agg')

        curve_data = {
            "alpha": np.array([0.05, 0.10]),
            "coverage": np.array([0.0, 0.0]),
            "accuracy": np.array([np.nan, np.nan]),
            "n_singletons": np.array([0, 0]),
            "baseline_accuracy": 0.75,
            "baseline_coverage": 1.0,
            "n_test_samples": 100,
        }

        # Should not raise error
        fig, ax = plot_accuracy_coverage_curve(curve_data)

        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestIntegration:
    """Integration tests for accuracy-coverage curve workflow."""

    def test_end_to_end_with_from_sets(self):
        """Test full workflow using from_sets function."""
        # Simulate prediction sets at different alphas
        n_samples = 100
        np.random.seed(42)

        y_test = np.random.randint(0, 2, n_samples)
        y_pred = y_test.copy()
        # Add some errors
        error_idx = np.random.choice(n_samples, 15, replace=False)
        y_pred[error_idx] = 1 - y_pred[error_idx]

        # Create prediction sets
        sets_by_alpha = []
        for alpha in [0.05, 0.10, 0.15, 0.20]:
            sets = []
            for i in range(n_samples):
                # More two-sets at lower alpha
                if np.random.rand() < 0.5 - alpha:
                    sets.append({0, 1})
                else:
                    sets.append({y_pred[i]})
            sets_by_alpha.append(sets)

        curve = compute_accuracy_coverage_from_sets(
            sets_by_alpha, y_test, y_pred, [0.05, 0.10, 0.15, 0.20]
        )

        # Basic sanity checks
        assert len(curve["alpha"]) == 4
        assert curve["baseline_accuracy"] == pytest.approx(0.85, abs=0.01)

        # Plot should work
        import matplotlib
        matplotlib.use('Agg')

        fig, ax = plot_accuracy_coverage_curve(curve)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)
