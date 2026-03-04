"""Tests for prediction set profile plotting functions."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from conformalpy.plots import (
    plot_prediction_profiles_by_feature_class,
    plot_prediction_set_profiles_by_category,
    plot_prediction_set_profiles_by_feature,
    plot_prediction_set_profiles_split_by_true,
)


@pytest.fixture
def mock_data():
    """Create mock data for testing."""
    np.random.seed(42)
    n = 100
    y_true = np.random.randint(0, 2, n)
    prediction_sets = []
    for y in y_true:
        r = np.random.random()
        if r < 0.4:
            prediction_sets.append({y})  # correct
        elif r < 0.6:
            prediction_sets.append({1 - y})  # incorrect
        elif r < 0.9:
            prediction_sets.append({0, 1})  # two-class
        else:
            prediction_sets.append(set())  # empty
    categories = np.random.choice(["A", "B", "C", "D"], n)
    feature_values = np.random.randn(n)
    return {
        "y_true": y_true,
        "prediction_sets": prediction_sets,
        "categories": categories,
        "feature_values": feature_values,
    }


class TestPlotPredictionSetProfilesByCategory:
    """Tests for plot_prediction_set_profiles_by_category."""

    def test_runs_without_error(self, mock_data):
        """Basic smoke test."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
        )
        plt.close(fig)

    def test_with_top_n(self, mock_data):
        """Test top_n parameter."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            top_n=2,
        )
        plt.close(fig)

    def test_with_min_count(self, mock_data):
        """Test min_count parameter."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            min_count=10,
        )
        plt.close(fig)

    def test_stacked_style(self, mock_data):
        """Test stacked bar style."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            style="stacked",
        )
        plt.close(fig)

    def test_count_mode(self, mock_data):
        """Test y_mode='count'."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            y_mode="count",
        )
        plt.close(fig)

    def test_alpha_order(self, mock_data):
        """Test alphabetical ordering."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            category_order="alpha",
        )
        plt.close(fig)

    def test_invalid_y_mode_raises(self, mock_data):
        """Test that invalid y_mode raises ValueError."""
        with pytest.raises(ValueError):
            plot_prediction_set_profiles_by_category(
                mock_data["categories"],
                mock_data["prediction_sets"],
                mock_data["y_true"],
                y_mode="invalid",
            )


class TestPlotPredictionSetProfilesByFeature:
    """Tests for plot_prediction_set_profiles_by_feature."""

    def test_runs_without_error(self, mock_data):
        """Basic smoke test."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_feature(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
        )
        plt.close(fig)

    def test_with_custom_bins(self, mock_data):
        """Test custom number of bins."""
        fig, ax1, ax2 = plot_prediction_set_profiles_by_feature(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            bins=5,
        )
        plt.close(fig)

    def test_mismatched_lengths_raises(self, mock_data):
        """Test that mismatched lengths raise ValueError."""
        with pytest.raises(ValueError):
            plot_prediction_set_profiles_by_feature(
                mock_data["feature_values"][:50],
                mock_data["prediction_sets"],
                mock_data["y_true"],
            )


class TestPlotPredictionSetProfilesSplitByTrue:
    """Tests for plot_prediction_set_profiles_split_by_true."""

    def test_runs_without_error(self, mock_data):
        """Basic smoke test."""
        fig, axes = plot_prediction_set_profiles_split_by_true(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
        )
        plt.close(fig)

    def test_with_label_names(self, mock_data):
        """Test custom label names."""
        fig, axes = plot_prediction_set_profiles_split_by_true(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            label_names={0: "No Default", 1: "Default"},
        )
        plt.close(fig)

    def test_with_top_n(self, mock_data):
        """Test top_n parameter."""
        fig, axes = plot_prediction_set_profiles_split_by_true(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            top_n=2,
        )
        plt.close(fig)

    def test_stacked_style(self, mock_data):
        """Test stacked bar style."""
        fig, axes = plot_prediction_set_profiles_split_by_true(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            style="stacked",
        )
        plt.close(fig)

    def test_custom_ncols(self, mock_data):
        """Test custom number of columns."""
        fig, axes = plot_prediction_set_profiles_split_by_true(
            mock_data["categories"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            ncols=1,
        )
        plt.close(fig)


class TestPlotPredictionProfilesByFeatureClass:
    """Tests for plot_prediction_profiles_by_feature_class."""

    def test_runs_without_error(self, mock_data):
        """Basic smoke test with default parameters."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
        )
        plt.close(fig)

    def test_split_by_true(self, mock_data):
        """Test split_by='true' parameter."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            split_by="true",
        )
        plt.close(fig)

    def test_split_by_predicted(self, mock_data):
        """Test split_by='predicted' parameter."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            split_by="predicted",
        )
        plt.close(fig)

    def test_custom_bins(self, mock_data):
        """Test custom number of bins."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            bins=5,
        )
        plt.close(fig)

    def test_custom_title(self, mock_data):
        """Test custom title."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            title="Custom Title",
        )
        plt.close(fig)

    def test_no_histogram(self, mock_data):
        """Test without histogram background."""
        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
            show_histogram=False,
        )
        plt.close(fig)

    def test_invalid_split_by_raises(self, mock_data):
        """Test that invalid split_by raises ValueError."""
        with pytest.raises(ValueError):
            plot_prediction_profiles_by_feature_class(
                mock_data["feature_values"],
                mock_data["prediction_sets"],
                mock_data["y_true"],
                split_by="invalid",
            )

    def test_mismatched_lengths_raises(self, mock_data):
        """Test that mismatched lengths raise ValueError."""
        with pytest.raises(ValueError):
            plot_prediction_profiles_by_feature_class(
                mock_data["feature_values"][:50],
                mock_data["prediction_sets"],
                mock_data["y_true"],
            )

    def test_returns_figure_and_axes(self, mock_data):
        """Test that function returns figure and axes."""
        import matplotlib.pyplot as plt

        fig, axes = plot_prediction_profiles_by_feature_class(
            mock_data["feature_values"],
            mock_data["prediction_sets"],
            mock_data["y_true"],
        )
        assert fig is not None
        assert axes is not None
        assert len(axes.flatten()) == 2
        plt.close(fig)
