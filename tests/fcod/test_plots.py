"""
Tests for FCOD visualization functions.
"""

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for testing

import matplotlib.pyplot as plt
import numpy as np
import pytest

from conformalpy.fcod.plots import (
    plot_fcod,
    plot_stacked_fcod,
)


@pytest.fixture
def sample_fcod_result():
    """Create a sample FCOD result for testing."""
    grid = np.linspace(0, 10, 50)
    return {
        "grid": grid,
        "SC": 0.5 + 0.2 * np.sin(grid / 2),
        "SI": 0.1 + 0.05 * np.cos(grid / 3),
        "TS0": 0.25 - 0.1 * np.sin(grid / 2),
        "TS1": 0.15 - 0.05 * np.cos(grid / 3),
        "Empty": np.zeros_like(grid),
        "feature_name": "test_feature",
    }


@pytest.fixture
def sample_feature_values():
    """Create sample feature values for density visualization."""
    rng = np.random.default_rng(42)
    # Normal distribution with some values at extremes
    values = rng.normal(5, 2, 1000)
    # Clip to range similar to grid
    return np.clip(values, 0, 10)


class TestPlotFcodDensity:
    """Tests for density visualization in plot_fcod."""

    def test_density_requires_feature_values(self, sample_fcod_result):
        """Test that show_density=True requires feature_values."""
        with pytest.raises(ValueError, match="feature_values must be provided"):
            plot_fcod(sample_fcod_result, show_density=True)
        plt.close("all")

    def test_density_rug_plot(self, sample_fcod_result, sample_feature_values):
        """Test rug plot density visualization."""
        ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return single axes for rug plot
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_histogram(self, sample_fcod_result, sample_feature_values):
        """Test histogram density visualization."""
        result = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # Should return tuple of (main_ax, density_ax) for histogram
        assert isinstance(result, tuple)
        assert len(result) == 2
        main_ax, density_ax = result
        assert isinstance(main_ax, plt.Axes)
        assert isinstance(density_ax, plt.Axes)
        plt.close("all")

    def test_density_histogram_shares_xaxis(self, sample_fcod_result, sample_feature_values):
        """Test that histogram subplot shares x-axis with main plot."""
        main_ax, density_ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # X-axis should be shared
        assert main_ax.get_xlim() == density_ax.get_xlim()
        plt.close("all")

    def test_density_rug_subsamples_large_data(self, sample_fcod_result):
        """Test that rug plot subsamples when data is large."""
        # Create large feature values
        large_values = np.random.randn(10000) * 2 + 5
        large_values = np.clip(large_values, 0, 10)

        ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=large_values,
        )
        # Should not crash and should return axes
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_custom_parameters(self, sample_fcod_result, sample_feature_values):
        """Test custom density visualization parameters."""
        main_ax, density_ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
            density_color="blue",
            density_alpha=0.7,
            density_height=0.2,
            n_density_bins=20,
        )
        assert isinstance(main_ax, plt.Axes)
        assert isinstance(density_ax, plt.Axes)
        plt.close("all")

    def test_no_density_returns_single_ax(self, sample_fcod_result):
        """Test that show_density=False returns single axes."""
        ax = plot_fcod(sample_fcod_result, show_density=False)
        assert isinstance(ax, plt.Axes)
        plt.close("all")


class TestPlotStackedFcodDensity:
    """Tests for density visualization in plot_stacked_fcod."""

    def test_density_requires_feature_values(self, sample_fcod_result):
        """Test that show_density=True requires feature_values."""
        with pytest.raises(ValueError, match="feature_values must be provided"):
            plot_stacked_fcod(sample_fcod_result, show_density=True)
        plt.close("all")

    def test_density_rug_plot(self, sample_fcod_result, sample_feature_values):
        """Test rug plot density visualization for stacked plot."""
        ax = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return single axes for rug plot
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_histogram(self, sample_fcod_result, sample_feature_values):
        """Test histogram density visualization for stacked plot."""
        result = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # Should return tuple of (main_ax, density_ax) for histogram
        assert isinstance(result, tuple)
        assert len(result) == 2
        main_ax, density_ax = result
        assert isinstance(main_ax, plt.Axes)
        assert isinstance(density_ax, plt.Axes)
        plt.close("all")

    def test_stacked_with_density_has_correct_ylim(self, sample_fcod_result, sample_feature_values):
        """Test that stacked plot maintains ylim 0-1 with density."""
        main_ax, _ = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        assert main_ax.get_ylim() == (0, 1)
        plt.close("all")

    def test_no_density_returns_single_ax(self, sample_fcod_result):
        """Test that show_density=False returns single axes."""
        ax = plot_stacked_fcod(sample_fcod_result, show_density=False)
        assert isinstance(ax, plt.Axes)
        plt.close("all")


@pytest.fixture
def multiclass_fcod_with_empty():
    """Multiclass FCOD result where Empty is non-zero."""
    grid = np.linspace(0, 10, 50)
    sc = 0.40 * np.ones(50)
    mc = 0.30 * np.ones(50)
    si = 0.10 * np.ones(50)
    mu = 0.10 * np.ones(50)
    empty = 0.10 * np.ones(50)
    return {"grid": grid, "SC": sc, "SI": si, "MC": mc, "MU": mu,
            "Empty": empty, "feature_name": "test_feature"}


class TestPlotStackedFcodEmpty:
    """Empty prediction sets must appear in stacked area."""

    def test_empty_included_by_default_multiclass(self, multiclass_fcod_with_empty):
        """plot_stacked_fcod auto-detection includes Empty for multiclass."""
        ax = plot_stacked_fcod(multiclass_fcod_with_empty)
        poly_collections = [c for c in ax.get_children()
                            if c.__class__.__name__ == "FillBetweenPolyCollection"]
        assert len(poly_collections) == 5  # SC, SI, MC, MU, Empty
        plt.close("all")

    def test_empty_not_added_when_absent(self, sample_fcod_result):
        """If Empty key is missing, stacked plot uses only present keys."""
        result_no_empty = {k: v for k, v in sample_fcod_result.items()
                           if k != "Empty"}
        ax = plot_stacked_fcod(result_no_empty)
        poly_collections = [c for c in ax.get_children()
                            if c.__class__.__name__ == "FillBetweenPolyCollection"]
        assert len(poly_collections) == 4  # SC, SI, TS0, TS1
        plt.close("all")


class TestDensityWithProvidedAxes:
    """Tests for density when axes are provided."""

    def test_rug_with_provided_ax(self, sample_fcod_result, sample_feature_values):
        """Test rug plot works with provided axes."""
        fig, ax = plt.subplots()
        result = plot_fcod(
            sample_fcod_result,
            ax=ax,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return same axes when provided
        assert result is ax
        plt.close("all")

    def test_histogram_with_provided_ax_no_subplot(self, sample_fcod_result, sample_feature_values):
        """Test histogram with provided axes doesn't create subplot."""
        fig, ax = plt.subplots()
        result = plot_fcod(
            sample_fcod_result,
            ax=ax,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # When ax is provided, histogram can't create subplot
        # Should still work but just return the provided ax
        # (density histogram is skipped when ax is provided)
        assert result is ax
        plt.close("all")
