# File: tests/test_multiclass/test_plots_multiclass.py
"""
Tests for plotting functions with multiclass (K > 2) data.

These tests verify that visualization functions work correctly for multiclass
problems while maintaining backward compatibility with binary.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # Non-interactive backend for testing
import matplotlib.pyplot as plt

from conformalpy.plots import (
    plot_outcome_distribution_by_bins,
    plot_outcome_distribution_by_category,
    plot_prediction_set_size_distribution,
    plot_set_size_vs_true_label,
    plot_singleton_confusion_matrix,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def multiclass_data_5class():
    """Generate synthetic 5-class conformal prediction data for testing."""
    np.random.seed(42)
    n_samples = 300
    n_classes = 5

    # True labels
    y_true = np.random.randint(0, n_classes, n_samples)

    # Feature values
    feature_numeric = np.random.uniform(0, 100, n_samples)
    categories = np.random.choice(["A", "B", "C", "D"], n_samples)

    # Generate prediction sets with different outcomes
    prediction_sets = []
    for i in range(n_samples):
        prob = np.random.random()
        if prob < 0.4:
            # SC: singleton with correct class
            prediction_sets.append({y_true[i]})
        elif prob < 0.5:
            # SI: singleton with wrong class
            wrong = (y_true[i] + 1) % n_classes
            prediction_sets.append({wrong})
        elif prob < 0.7:
            # Multi-set (2-3 classes)
            size = np.random.choice([2, 3])
            classes = set(np.random.choice(n_classes, size, replace=False))
            prediction_sets.append(classes)
        elif prob < 0.9:
            # Larger multi-set (3-5 classes)
            size = np.random.choice([3, 4, 5])
            classes = set(np.random.choice(n_classes, size, replace=False))
            prediction_sets.append(classes)
        else:
            # Empty
            prediction_sets.append(set())

    return {
        "prediction_sets": prediction_sets,
        "y_true": y_true,
        "feature_numeric": feature_numeric,
        "categories": categories,
        "n_classes": n_classes,
    }


@pytest.fixture
def multiclass_data_10class():
    """Generate synthetic 10-class conformal prediction data."""
    np.random.seed(42)
    n_samples = 500
    n_classes = 10

    y_true = np.random.randint(0, n_classes, n_samples)
    feature_numeric = np.random.uniform(0, 100, n_samples)

    prediction_sets = []
    for _i in range(n_samples):
        size = np.random.randint(1, n_classes + 1)
        if size == 1:
            # Singleton
            prediction_sets.append({np.random.randint(0, n_classes)})
        else:
            classes = set(np.random.choice(n_classes, size, replace=False))
            prediction_sets.append(classes)

    return {
        "prediction_sets": prediction_sets,
        "y_true": y_true,
        "feature_numeric": feature_numeric,
        "n_classes": n_classes,
    }


# =============================================================================
# Test: Set Size Distribution Plots
# =============================================================================


class TestSetSizeDistributionMulticlass:
    """Tests for plot_prediction_set_size_distribution with multiclass data."""

    def test_basic_functionality(self, multiclass_data_5class):
        """Function should run without errors for 5-class data."""
        fig, ax = plot_prediction_set_size_distribution(
            multiclass_data_5class["prediction_sets"],
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_10class_data(self, multiclass_data_10class):
        """Function should handle 10-class data."""
        fig, ax = plot_prediction_set_size_distribution(
            multiclass_data_10class["prediction_sets"],
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_with_custom_title(self, multiclass_data_5class):
        """Function should accept custom title."""
        fig, ax = plot_prediction_set_size_distribution(
            multiclass_data_5class["prediction_sets"],
            title="Custom Title for 5-Class Data",
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)


class TestSetSizeVsTrueLabelMulticlass:
    """Tests for plot_set_size_vs_true_label with multiclass data."""

    def test_basic_functionality(self, multiclass_data_5class):
        """Function should run without errors for 5-class data."""
        plot_set_size_vs_true_label(
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
        )
        plt.close("all")

    def test_10class_data(self, multiclass_data_10class):
        """Function should handle 10-class data."""
        plot_set_size_vs_true_label(
            multiclass_data_10class["prediction_sets"],
            multiclass_data_10class["y_true"],
        )
        plt.close("all")


# =============================================================================
# Test: Singleton Confusion Matrix
# =============================================================================


class TestSingletonConfusionMatrixMulticlass:
    """Tests for plot_singleton_confusion_matrix with multiclass data."""

    def test_binary_functionality(self):
        """Function should work for binary classification."""
        np.random.seed(42)
        n_samples = 100
        y_true = np.random.randint(0, 2, n_samples)
        prediction_sets = []
        for y in y_true:
            if np.random.random() < 0.7:
                prediction_sets.append({y})  # SC
            else:
                prediction_sets.append({1 - y})  # SI

        fig, axes = plot_singleton_confusion_matrix(prediction_sets, y_true)
        assert fig is not None
        plt.close(fig)

    def test_returns_figure(self):
        """Function should return a figure."""
        prediction_sets = [{0}, {1}, {1}, {0}]
        y_true = np.array([0, 1, 0, 1])

        result = plot_singleton_confusion_matrix(prediction_sets, y_true)
        assert result is not None
        fig, axes = result
        assert fig is not None
        plt.close(fig)


# =============================================================================
# Test: Outcome Distribution Plots
# =============================================================================


class TestOutcomeDistributionByBinsMulticlass:
    """Tests for plot_outcome_distribution_by_bins with multiclass data."""

    def test_basic_functionality(self, multiclass_data_5class):
        """Function should run without errors for 5-class data."""
        fig, ax, stats = plot_outcome_distribution_by_bins(
            multiclass_data_5class["feature_numeric"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
        )
        assert fig is not None
        assert ax is not None
        assert isinstance(stats, pd.DataFrame)
        plt.close(fig)

    def test_with_custom_bins(self, multiclass_data_5class):
        """Function should accept custom number of bins."""
        fig, ax, stats = plot_outcome_distribution_by_bins(
            multiclass_data_5class["feature_numeric"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            n_bins=5,
        )
        assert fig is not None
        plt.close(fig)


class TestOutcomeDistributionByCategoryMulticlass:
    """Tests for plot_outcome_distribution_by_category with multiclass data."""

    def test_basic_functionality(self, multiclass_data_5class):
        """Function should run without errors for 5-class data."""
        fig, ax, stats = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
        )
        assert fig is not None
        assert ax is not None
        assert isinstance(stats, pd.DataFrame)
        plt.close(fig)

    def test_count_rotation(self, multiclass_data_5class):
        """count_rotation should rotate n= annotations and expand ylim."""
        fig, ax, _ = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            show_counts=True,
            count_rotation=90,
        )
        n_texts = [t for t in ax.texts if t.get_text().startswith("n=")]
        assert n_texts, "expected n= annotations when show_counts=True"
        assert all(t.get_rotation() == 90 for t in n_texts)
        assert ax.get_ylim()[1] >= 1.30 - 1e-9
        plt.close(fig)

    def test_legend_loc(self, multiclass_data_5class):
        """legend_loc should control legend placement."""
        fig, ax, _ = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            legend_loc="lower left",
        )
        assert ax.get_legend() is not None
        assert ax.get_legend().get_title().get_text() == "Outcome"
        plt.close(fig)

    def test_legend_bbox_to_anchor(self, multiclass_data_5class):
        """legend_bbox_to_anchor should place legend outside axes without error."""
        fig, ax, _ = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            legend_loc="upper left",
            legend_bbox_to_anchor=(1.02, 1.0),
        )
        assert ax.get_legend() is not None
        plt.close(fig)

    def test_show_title_false(self, multiclass_data_5class):
        """show_title=False should produce an empty axes title."""
        fig, ax, _ = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            show_title=False,
        )
        assert ax.get_title() == ""
        plt.close(fig)

    def test_show_legend_false(self, multiclass_data_5class):
        """show_legend=False should leave no legend on the axes."""
        fig, ax, _ = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            show_legend=False,
        )
        assert ax.get_legend() is None
        plt.close(fig)

    def test_category_order_applied(self, multiclass_data_5class):
        """category_order should override sort_by and reorder the index."""
        explicit_order = ["D", "B", "A", "C"]
        _, _, stats = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            category_order=explicit_order,
            sort_by="count",
        )
        assert list(stats.index) == explicit_order

    def test_category_order_unknown_items_ignored(self, multiclass_data_5class):
        """Items in category_order that are absent from data are skipped silently."""
        order_with_unknown = ["C", "A", "MISSING_CAT", "B", "D"]
        _, _, stats = plot_outcome_distribution_by_category(
            multiclass_data_5class["categories"],
            multiclass_data_5class["prediction_sets"],
            multiclass_data_5class["y_true"],
            category_order=order_with_unknown,
        )
        assert "MISSING_CAT" not in stats.index
        assert list(stats.index) == ["C", "A", "B", "D"]


# =============================================================================
# Test: Backward Compatibility with Binary
# =============================================================================


class TestPlotsBackwardCompatibilityBinary:
    """Tests ensuring binary classification plots still work."""

    @pytest.fixture
    def binary_data(self):
        """Generate binary classification data."""
        np.random.seed(42)
        n_samples = 100

        y_true = np.random.randint(0, 2, n_samples)
        feature = np.random.uniform(0, 100, n_samples)

        prediction_sets = []
        for y in y_true:
            if np.random.random() < 0.5:
                prediction_sets.append({y})  # SC
            else:
                prediction_sets.append({0, 1})  # TS

        return {
            "prediction_sets": prediction_sets,
            "y_true": y_true,
            "feature": feature,
        }

    def test_set_size_distribution_binary(self, binary_data):
        """Set size distribution should work for binary data."""
        fig, ax = plot_prediction_set_size_distribution(
            binary_data["prediction_sets"],
        )
        plt.close(fig)

    def test_set_size_vs_true_label_binary(self, binary_data):
        """Set size vs true label should work for binary data."""
        fig, ax = plot_set_size_vs_true_label(
            binary_data["prediction_sets"],
            binary_data["y_true"],
        )
        plt.close(fig)


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCasesPlots:
    """Tests for edge cases in plotting functions."""

    def test_all_singletons(self):
        """Should handle all singleton prediction sets."""
        prediction_sets = [{i % 5} for i in range(100)]
        np.arange(100) % 5

        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        plt.close(fig)

    def test_all_full_sets(self):
        """Should handle all full prediction sets."""
        full_set = {0, 1, 2, 3, 4}
        prediction_sets = [full_set.copy() for _ in range(100)]
        np.arange(100) % 5

        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        plt.close(fig)

    def test_empty_sets_only(self):
        """Should handle all empty prediction sets."""
        prediction_sets = [set() for _ in range(100)]
        np.arange(100) % 5

        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        plt.close(fig)

    def test_mixed_set_sizes(self):
        """Should handle varied set sizes."""
        prediction_sets = [
            set(),
            {0},
            {0, 1},
            {0, 1, 2},
            {0, 1, 2, 3},
            {0, 1, 2, 3, 4},
        ]
        y_true = np.array([0, 0, 0, 0, 0, 0])

        fig, ax = plot_prediction_set_size_distribution(prediction_sets)
        plt.close(fig)

        plot_set_size_vs_true_label(prediction_sets, y_true)
        plt.close("all")
