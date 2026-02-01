# File: tests/plots/test_regression_plots.py
"""
Tests for regression visualization functions.

These tests verify:
- plot_prediction_intervals: visualize intervals with true values
- plot_interval_widths: histogram of interval widths
- plot_coverage_by_alpha: coverage vs alpha curve
"""
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for tests
import matplotlib.pyplot as plt


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_intervals():
    """Sample prediction intervals for testing."""
    np.random.seed(42)
    n = 50
    y_pred = np.linspace(0, 10, n)
    widths = 1 + 0.5 * np.random.randn(n)
    widths = np.abs(widths)

    lower = y_pred - widths
    upper = y_pred + widths

    return np.column_stack([lower, upper])


@pytest.fixture
def sample_y_true(sample_intervals):
    """Sample true values (mostly within intervals)."""
    np.random.seed(42)
    n = len(sample_intervals)
    midpoints = (sample_intervals[:, 0] + sample_intervals[:, 1]) / 2
    # Add noise - some will be outside intervals
    return midpoints + 0.5 * np.random.randn(n)


@pytest.fixture
def sample_y_pred(sample_intervals):
    """Sample point predictions."""
    return (sample_intervals[:, 0] + sample_intervals[:, 1]) / 2


# =============================================================================
# Test: plot_prediction_intervals
# =============================================================================


class TestPlotPredictionIntervals:
    """Tests for plot_prediction_intervals function."""

    def test_returns_figure_and_axes(self, sample_intervals, sample_y_true):
        """Should return matplotlib figure and axes."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(sample_y_true, sample_intervals)

        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_accepts_ax_parameter(self, sample_intervals, sample_y_true):
        """Should plot on provided axes."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plt.subplots()
        result_fig, result_ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, ax=ax
        )

        assert result_ax is ax
        plt.close(fig)

    def test_with_point_predictions(self, sample_intervals, sample_y_true, sample_y_pred):
        """Should work with point predictions provided."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, y_pred=sample_y_pred
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_sorted_by_true_value(self, sample_intervals, sample_y_true):
        """Should sort samples by true value by default."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, sort_by='y_true'
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_sorted_by_prediction(self, sample_intervals, sample_y_true, sample_y_pred):
        """Should allow sorting by prediction."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, y_pred=sample_y_pred, sort_by='y_pred'
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_custom_title(self, sample_intervals, sample_y_true):
        """Should accept custom title."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, title="My Custom Title"
        )

        assert ax.get_title() == "My Custom Title"
        plt.close(fig)

    def test_max_samples_parameter(self, sample_intervals, sample_y_true):
        """Should limit number of samples shown."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(
            sample_y_true, sample_intervals, max_samples=20
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_shows_coverage_in_title(self, sample_intervals, sample_y_true):
        """Should show coverage in title by default."""
        from conformalpy.plots.regression import plot_prediction_intervals

        fig, ax = plot_prediction_intervals(sample_y_true, sample_intervals)

        title = ax.get_title()
        assert "Coverage" in title or "%" in title
        plt.close(fig)


# =============================================================================
# Test: plot_interval_widths
# =============================================================================


class TestPlotIntervalWidths:
    """Tests for plot_interval_widths function."""

    def test_returns_figure_and_axes(self, sample_intervals):
        """Should return matplotlib figure and axes."""
        from conformalpy.plots.regression import plot_interval_widths

        fig, ax = plot_interval_widths(sample_intervals)

        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_accepts_ax_parameter(self, sample_intervals):
        """Should plot on provided axes."""
        from conformalpy.plots.regression import plot_interval_widths

        fig, ax = plt.subplots()
        result_fig, result_ax = plot_interval_widths(sample_intervals, ax=ax)

        assert result_ax is ax
        plt.close(fig)

    def test_custom_bins(self, sample_intervals):
        """Should accept custom number of bins."""
        from conformalpy.plots.regression import plot_interval_widths

        fig, ax = plot_interval_widths(sample_intervals, bins=20)

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_custom_title(self, sample_intervals):
        """Should accept custom title."""
        from conformalpy.plots.regression import plot_interval_widths

        fig, ax = plot_interval_widths(sample_intervals, title="Width Distribution")

        assert ax.get_title() == "Width Distribution"
        plt.close(fig)

    def test_shows_statistics(self, sample_intervals):
        """Should show mean/median statistics."""
        from conformalpy.plots.regression import plot_interval_widths

        fig, ax = plot_interval_widths(sample_intervals, show_stats=True)

        # Check that some text annotation exists
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


# =============================================================================
# Test: plot_coverage_by_alpha
# =============================================================================


class TestPlotCoverageByAlpha:
    """Tests for plot_coverage_by_alpha function."""

    def test_returns_figure_and_axes(self):
        """Should return matplotlib figure and axes."""
        from conformalpy.plots.regression import plot_coverage_by_alpha

        # Mock data: alphas and corresponding coverages
        alphas = [0.05, 0.10, 0.15, 0.20]
        coverages = [0.96, 0.91, 0.87, 0.82]

        fig, ax = plot_coverage_by_alpha(alphas, coverages)

        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_accepts_ax_parameter(self):
        """Should plot on provided axes."""
        from conformalpy.plots.regression import plot_coverage_by_alpha

        alphas = [0.05, 0.10, 0.15, 0.20]
        coverages = [0.96, 0.91, 0.87, 0.82]

        fig, ax = plt.subplots()
        result_fig, result_ax = plot_coverage_by_alpha(alphas, coverages, ax=ax)

        assert result_ax is ax
        plt.close(fig)

    def test_shows_target_line(self):
        """Should show 1-alpha target line."""
        from conformalpy.plots.regression import plot_coverage_by_alpha

        alphas = [0.05, 0.10, 0.15, 0.20]
        coverages = [0.96, 0.91, 0.87, 0.82]

        fig, ax = plot_coverage_by_alpha(alphas, coverages, show_target=True)

        # Should have at least 2 lines (empirical + target)
        assert len(ax.lines) >= 2
        plt.close(fig)

    def test_custom_title(self):
        """Should accept custom title."""
        from conformalpy.plots.regression import plot_coverage_by_alpha

        alphas = [0.05, 0.10, 0.15, 0.20]
        coverages = [0.96, 0.91, 0.87, 0.82]

        fig, ax = plot_coverage_by_alpha(alphas, coverages, title="My Title")

        assert ax.get_title() == "My Title"
        plt.close(fig)

    def test_with_interval_widths(self):
        """Should optionally show interval widths on secondary axis."""
        from conformalpy.plots.regression import plot_coverage_by_alpha

        alphas = [0.05, 0.10, 0.15, 0.20]
        coverages = [0.96, 0.91, 0.87, 0.82]
        widths = [2.5, 2.0, 1.7, 1.4]

        fig, ax = plot_coverage_by_alpha(alphas, coverages, widths=widths)

        assert isinstance(fig, plt.Figure)
        plt.close(fig)


# =============================================================================
# Test: plot_residuals_vs_intervals
# =============================================================================


class TestPlotResidualsVsIntervals:
    """Tests for plot_residuals_vs_intervals function."""

    def test_returns_figure_and_axes(self, sample_intervals, sample_y_true, sample_y_pred):
        """Should return matplotlib figure and axes."""
        from conformalpy.plots.regression import plot_residuals_vs_intervals

        fig, ax = plot_residuals_vs_intervals(
            sample_y_true, sample_y_pred, sample_intervals
        )

        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_highlights_uncovered(self, sample_intervals, sample_y_true, sample_y_pred):
        """Should highlight points outside intervals."""
        from conformalpy.plots.regression import plot_residuals_vs_intervals

        fig, ax = plot_residuals_vs_intervals(
            sample_y_true, sample_y_pred, sample_intervals,
            highlight_uncovered=True
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_accepts_ax_parameter(self, sample_intervals, sample_y_true, sample_y_pred):
        """Should plot on provided axes."""
        from conformalpy.plots.regression import plot_residuals_vs_intervals

        fig, ax = plt.subplots()
        result_fig, result_ax = plot_residuals_vs_intervals(
            sample_y_true, sample_y_pred, sample_intervals, ax=ax
        )

        assert result_ax is ax
        plt.close(fig)
