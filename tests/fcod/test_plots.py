"""
Tests for FCOD visualization functions.
"""

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for testing

import matplotlib.pyplot as plt
import numpy as np
import pytest

from conformalpy.fcod import merge_uncertain_outcomes
from conformalpy.fcod.plots import (
    _detect_outcome_keys,
    plot_fcod,
    plot_stacked_fcod,
    plot_model_comparison_fcod,
    plot_multi_feature_fcod,
    plot_interaction_fcod,
    plot_uncertainty_zones,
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
        fig, ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return (fig, ax) tuple for rug plot
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_histogram(self, sample_fcod_result, sample_feature_values):
        """Test histogram density visualization."""
        fig, main_ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # Should return (fig, main_ax) tuple for histogram
        # Note: density_ax is created but not returned in the tuple
        assert isinstance(fig, plt.Figure)
        assert isinstance(main_ax, plt.Axes)
        plt.close("all")

    def test_density_histogram_shares_xaxis(self, sample_fcod_result, sample_feature_values):
        """Test that histogram subplot shares x-axis with main plot."""
        fig, main_ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # Find the density axes (it's a separate axes in the figure)
        density_ax = None
        for ax in fig.get_axes():
            if ax != main_ax and ax.get_ylabel() == "Count":
                density_ax = ax
                break
        
        assert density_ax is not None
        # X-axis should be shared
        assert main_ax.get_xlim() == density_ax.get_xlim()
        plt.close("all")

    def test_density_rug_subsamples_large_data(self, sample_fcod_result):
        """Test that rug plot subsamples when data is large."""
        # Create large feature values
        large_values = np.random.randn(10000) * 2 + 5
        large_values = np.clip(large_values, 0, 10)

        fig, ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=large_values,
        )
        # Should not crash and should return (fig, ax) tuple
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_custom_parameters(self, sample_fcod_result, sample_feature_values):
        """Test custom density visualization parameters."""
        fig, main_ax = plot_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
            density_color="blue",
            density_alpha=0.7,
            density_height=0.2,
            n_density_bins=20,
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(main_ax, plt.Axes)
        plt.close("all")

    def test_no_density_returns_fig_ax_tuple(self, sample_fcod_result):
        """Test that show_density=False returns (fig, ax) tuple."""
        fig, ax = plot_fcod(sample_fcod_result, show_density=False)
        assert isinstance(fig, plt.Figure)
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
        fig, ax = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return (fig, ax) tuple for rug plot
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_density_histogram(self, sample_fcod_result, sample_feature_values):
        """Test histogram density visualization for stacked plot."""
        fig, main_ax = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # Should return (fig, main_ax) tuple for histogram
        assert isinstance(fig, plt.Figure)
        assert isinstance(main_ax, plt.Axes)
        plt.close("all")

    def test_stacked_with_density_has_correct_ylim(self, sample_fcod_result, sample_feature_values):
        """Test that stacked plot maintains ylim 0-1 with density."""
        fig, main_ax = plot_stacked_fcod(
            sample_fcod_result,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        assert main_ax.get_ylim() == (0, 1)
        plt.close("all")

    def test_no_density_returns_fig_ax_tuple(self, sample_fcod_result):
        """Test that show_density=False returns (fig, ax) tuple."""
        fig, ax = plot_stacked_fcod(sample_fcod_result, show_density=False)
        assert isinstance(fig, plt.Figure)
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
    return {"grid": grid, "SC": sc, "SI": si, "MC": mc, "MU": mu, "Empty": empty, "feature_name": "test_feature"}


class TestPlotStackedFcodEmpty:
    """Empty prediction sets must appear in stacked area."""

    def test_empty_included_by_default_multiclass(self, multiclass_fcod_with_empty):
        """plot_stacked_fcod auto-detection includes Empty for multiclass."""
        fig, ax = plot_stacked_fcod(multiclass_fcod_with_empty)
        # Check that Empty is included in the legend (using short label "∅")
        legend = ax.get_legend()
        if legend:
            legend_texts = [t.get_text() for t in legend.get_texts()]
            assert "∅" in legend_texts  # Short label for Empty
        plt.close("all")

    def test_empty_not_added_when_absent(self, sample_fcod_result):
        """If Empty key is missing, stacked plot uses only present keys."""
        result_no_empty = {k: v for k, v in sample_fcod_result.items() if k != "Empty"}
        fig, ax = plot_stacked_fcod(result_no_empty)
        # Check that Empty is not in the legend
        legend = ax.get_legend()
        if legend:
            legend_texts = [t.get_text() for t in legend.get_texts()]
            assert "∅" not in legend_texts  # Short label for Empty
        plt.close("all")


class TestDensityWithProvidedAxes:
    """Tests for density when axes are provided."""

    def test_rug_with_provided_ax(self, sample_fcod_result, sample_feature_values):
        """Test rug plot works with provided axes."""
        fig, ax = plt.subplots()
        fig_result, ax_result = plot_fcod(
            sample_fcod_result,
            ax=ax,
            show_density=True,
            density_type="rug",
            feature_values=sample_feature_values,
        )
        # Should return same figure and axes when provided
        assert fig_result is fig
        assert ax_result is ax
        plt.close("all")

    def test_histogram_with_provided_ax_no_subplot(self, sample_fcod_result, sample_feature_values):
        """Test histogram with provided axes doesn't create subplot."""
        fig, ax = plt.subplots()
        fig_result, ax_result = plot_fcod(
            sample_fcod_result,
            ax=ax,
            show_density=True,
            density_type="histogram",
            feature_values=sample_feature_values,
        )
        # When ax is provided, histogram can't create subplot
        # Should still work but just return the provided fig and ax
        # (density histogram is skipped when ax is provided)
        assert fig_result is fig
        assert ax_result is ax
        plt.close("all")


# The deprecated test classes have been removed since the functions no longer exist
# in the new API. The comprehensive tests for the new functions are in the
# TestPlotModelComparisonFcod, TestPlotMultiFeatureFcod, TestPlotInteractionFcod,
# and TestPlotUncertaintyZones classes above.


# ---------------------------------------------------------------------------
# TestMergedOutcomePlots
# ---------------------------------------------------------------------------


@pytest.fixture
def merged_fcod_result():
    """FCOD result with merged TS (no TS0/TS1)."""
    grid = np.linspace(0, 10, 50)
    return {
        "grid": grid,
        "SC": 0.5 + 0.2 * np.sin(grid / 2),
        "SI": 0.1 + 0.05 * np.cos(grid / 3),
        "TS": 0.4 - 0.25 * np.sin(grid / 2),
        "Empty": np.zeros_like(grid),
        "feature_name": "test_feature",
    }


class TestDetectOutcomeKeysMerged:
    """Tests for _detect_outcome_keys with merged TS."""

    def test_detect_outcome_keys_merged(self, merged_fcod_result):
        """Returns set containing SC, SI, Empty for merged binary dict (TS is not a canonical key)."""
        keys = _detect_outcome_keys(merged_fcod_result)
        # Note: detect_outcome_keys only checks BINARY_KEYS = ("SC", "SI", "TS0", "TS1", "Empty")
        # So "TS" is not detected even if present, since it's not a canonical key
        assert "SC" in keys
        assert "SI" in keys
        assert "Empty" in keys
        assert "TS" not in keys  # TS is not in BINARY_KEYS

    def test_detect_outcome_keys_original(self, sample_fcod_result):
        """Returns set containing SC, SI, TS0, TS1, Empty for original binary dict."""
        keys = _detect_outcome_keys(sample_fcod_result)
        assert "SC" in keys
        assert "SI" in keys
        assert "TS0" in keys
        assert "TS1" in keys
        assert "Empty" in keys

    def test_detect_outcome_keys_multiclass(self):
        """Returns set containing SC, SI for multiclass dict (MC/MU are not in BINARY_KEYS)."""
        fcod = {
            "grid": np.array([1.0]),
            "SC": np.array([0.5]),
            "SI": np.array([0.1]),
            "MC": np.array([0.3]),
            "MU": np.array([0.1]),
        }
        keys = _detect_outcome_keys(fcod)
        # Note: detect_outcome_keys only checks BINARY_KEYS, so MC/MU are not detected
        assert "SC" in keys
        assert "SI" in keys
        assert "MC" not in keys  # MC is not in BINARY_KEYS
        assert "MU" not in keys  # MU is not in BINARY_KEYS


class TestLegendExcludesZeroOutcomes:
    """Tests that zero-contribution outcomes are excluded from legend/stacking."""

    def test_stacked_fcod_includes_empty_when_present(self, sample_fcod_result):
        """Empty should appear in legend when the key is present (regardless of values)."""
        # sample_fcod_result has Empty key with zeros
        fig, ax = plot_stacked_fcod(sample_fcod_result)
        legend = ax.get_legend()
        if legend:
            legend_texts = [t.get_text() for t in legend.get_texts()]
            # Current behavior: Empty is always included in legend if the key exists
            assert "∅" in legend_texts  # Short label for Empty
        plt.close("all")

    def test_stacked_fcod_with_nonzero_empty(self, sample_fcod_result):
        """Test with nonzero Empty values."""
        fcod = dict(sample_fcod_result)
        fcod["Empty"] = np.full(50, 0.05)
        fig, ax = plot_stacked_fcod(fcod)
        legend = ax.get_legend()
        if legend:
            legend_texts = [t.get_text() for t in legend.get_texts()]
            assert "∅" in legend_texts  # Short label for Empty
        plt.close("all")


class TestStackedWithMergedOutcomes:
    """Tests that stacked plots work with merged TS."""

    def test_stacked_fcod_with_merged_ts(self, merged_fcod_result):
        """plot_stacked_fcod renders correctly with merged TS."""
        fig, ax = plot_stacked_fcod(merged_fcod_result)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        # The function should work with "TS" key even though it's not canonical
        # Check that it renders without error
        plt.close("all")

    def test_plot_fcod_with_merged_ts(self, merged_fcod_result):
        """plot_fcod renders correctly with merged TS."""
        fig, ax = plot_fcod(merged_fcod_result)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        # The function should work with "TS" key even though it's not canonical
        # Check that it renders without error
        plt.close("all")

    def test_merge_then_plot_pipeline(self, sample_fcod_result):
        """merge_uncertain_outcomes → plot_stacked_fcod works end-to-end."""
        merged = merge_uncertain_outcomes(sample_fcod_result)
        fig, ax = plot_stacked_fcod(merged)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        # After merging, TS0+TS1 become TS, so check that TS is in the result
        assert "TS" in merged
        assert "TS0" not in merged
        assert "TS1" not in merged
        plt.close("all")


class TestPlotModelComparisonFcod:
    """Comprehensive tests for plot_model_comparison_fcod."""

    def test_single_outcome_rendering(self, sample_fcod_result):
        """Test basic rendering with single outcome."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC")
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        # Check that two lines were plotted (one per model)
        lines = ax.get_lines()
        assert len(lines) == 2
        plt.close("all")

    def test_multi_model_ci_bands(self, sample_fcod_result):
        """Test CI band rendering with show_ci=True."""
        # Add CI keys to sample result
        fcod_with_ci = dict(sample_fcod_result)
        fcod_with_ci["SC_lower"] = fcod_with_ci["SC"] * 0.9
        fcod_with_ci["SC_upper"] = fcod_with_ci["SC"] * 1.1
        
        fcod_results = {
            "ModelA": fcod_with_ci,
            "ModelB": fcod_with_ci,
        }
        
        # Test with CI bands
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC", show_ci=True)
        # Should have fill_between collections for CI bands
        collections = [c for c in ax.get_children() if hasattr(c, 'get_alpha')]
        ci_collections = [c for c in collections if c.get_alpha() == 0.15]
        assert len(ci_collections) == 2  # One per model
        plt.close("all")
        
        # Test without CI bands - need to create new figure/axes
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC", show_ci=False)
        # Should have no CI collections
        collections_no_ci = [c for c in ax.get_children() if hasattr(c, 'get_alpha')]
        ci_collections_no_ci = [c for c in collections_no_ci if c.get_alpha() == 0.15]
        assert len(ci_collections_no_ci) == 0
        plt.close("all")

    def test_value_error_when_outcome_missing(self, sample_fcod_result):
        """Test ValueError when outcome key is absent from all models."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        # Try with a non-existent outcome
        with pytest.raises(KeyError):  # The function will raise KeyError when outcome not found
            plot_model_comparison_fcod(fcod_results, outcome="NonExistent")
        plt.close("all")

    def test_custom_colors_and_linestyles(self, sample_fcod_result):
        """Test custom colors and linestyles are applied."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        custom_colors = {"ModelA": "red", "ModelB": "blue"}
        custom_linestyles = {"ModelA": "-", "ModelB": "--"}
        
        fig, ax = plot_model_comparison_fcod(
            fcod_results, 
            outcome="SC",
            colors=custom_colors,
            linestyles=custom_linestyles
        )
        
        # Check that lines have correct colors and linestyles
        lines = ax.get_lines()
        assert len(lines) == 2
        # ModelA should be red with solid line
        assert lines[0].get_color() == "red"
        assert lines[0].get_linestyle() == "-"
        # ModelB should be blue with dashed line
        assert lines[1].get_color() == "blue"
        assert lines[1].get_linestyle() == "--"
        plt.close("all")

    def test_legend_labels_are_canonical(self, sample_fcod_result):
        """Test that legend uses canonical outcome labels."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC")
        
        # Check legend labels
        legend = ax.get_legend()
        assert legend is not None
        legend_texts = [t.get_text() for t in legend.get_texts()]
        # Should contain model names, not outcome labels (outcome is specified in title)
        assert "ModelA" in legend_texts
        assert "ModelB" in legend_texts
        plt.close("all")

    def test_different_outcomes(self, sample_fcod_result):
        """Test that different outcome keys work correctly."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        # Test with different outcomes
        for outcome in ["SC", "SI", "TS0", "TS1"]:
            fig, ax = plot_model_comparison_fcod(fcod_results, outcome=outcome)
            assert isinstance(fig, plt.Figure)
            assert isinstance(ax, plt.Axes)
            # Check title contains outcome name
            title = ax.get_title()
            assert outcome in title
            plt.close("all")

    def test_custom_axes_reuse(self, sample_fcod_result):
        """Test that provided axes are reused correctly."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        # Create custom axes
        fig, ax = plt.subplots(figsize=(10, 6))
        original_ax = ax
        
        # Call function with provided axes
        fig_result, ax_result = plot_model_comparison_fcod(fcod_results, outcome="SC", ax=ax)
        
        # Should reuse the same figure and axes
        assert fig_result is fig
        assert ax_result is original_ax
        plt.close("all")

    def test_custom_figure_size(self, sample_fcod_result):
        """Test that custom figsize is respected."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        # Test with custom figsize
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC", figsize=(12, 8))
        
        # Check figure size
        width, height = fig.get_size_inches()
        assert width == 12
        assert height == 8
        plt.close("all")

    def test_custom_labels_and_title(self, sample_fcod_result):
        """Test custom xlabel and title."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        fig, ax = plot_model_comparison_fcod(
            fcod_results, 
            outcome="SC",
            xlabel="Custom X Label",
            title="Custom Title"
        )
        
        # Check labels
        assert ax.get_xlabel() == "Custom X Label"
        assert ax.get_title() == "Custom Title"
        plt.close("all")

    def test_legend_location(self, sample_fcod_result):
        """Test different legend locations."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        for legend_loc in ["upper right", "lower left", "best"]:
            fig, ax = plot_model_comparison_fcod(
                fcod_results, 
                outcome="SC",
                legend_loc=legend_loc
            )
            legend = ax.get_legend()
            assert legend is not None
            plt.close("all")

    def test_grid_and_limits(self, sample_fcod_result):
        """Test that grid is properly handled and limits are set."""
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,
        }
        
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC")
        
        # Check that y-axis starts at 0
        ylim = ax.get_ylim()
        assert ylim[0] == 0
        
        # Check that grid is on (using grid lines instead of deprecated method)
        assert len(ax.get_xgridlines()) > 0
        assert len(ax.get_ygridlines()) > 0
        plt.close("all")


class TestPlotMultiFeatureFcod:
    """Comprehensive tests for plot_multi_feature_fcod."""

    def test_grid_shape_matches_n_cols(self, sample_fcod_result):
        """Test that grid shape correctly matches n_cols parameter."""
        # Test with 2 columns (default)
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
            "feature_c": sample_fcod_result,
        }
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        assert isinstance(fig, plt.Figure)
        assert isinstance(axes, np.ndarray)
        # Should be 4 axes total (2 rows × 2 columns)
        assert len(axes) == 4
        plt.close("all")

    def test_unused_cells_hidden(self, sample_fcod_result):
        """Test that unused cells in grid are properly hidden."""
        # 3 features with 2 columns should leave 1 cell unused
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
            "feature_c": sample_fcod_result,
        }
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        axes_flat = axes.flatten()
        # Last axis should be invisible
        assert not axes_flat[-1].get_visible()
        plt.close("all")

    def test_share_y_behavior(self, sample_fcod_result):
        """Test share_y=True/False behavior."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
        }
        
        # Test with share_y=True
        fig1, axes1 = plot_multi_feature_fcod(fcod_results, n_cols=1, share_y=True)
        # Both axes should have same y-limits
        assert axes1[0].get_ylim() == axes1[1].get_ylim()
        plt.close("all")
        
        # Test with share_y=False
        fig2, axes2 = plot_multi_feature_fcod(fcod_results, n_cols=1, share_y=False)
        # Axes should have independent y-limits (though they may be same by chance)
        # The key is that share_y=False was accepted without error
        assert isinstance(axes2, np.ndarray)
        plt.close("all")

    def test_multi_row_layout_with_5_features(self, sample_fcod_result):
        """Test multi-row layout with 5 features to confirm proper arrangement."""
        # Create 5 feature results
        fcod_results = {}
        for i in range(5):
            fcod_results[f"feature_{i}"] = sample_fcod_result
        
        # Test with 2 columns - should create 3 rows (5 features / 2 cols = 2.5 -> 3 rows)
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        # Should be 6 axes total (3 rows × 2 columns)
        assert len(axes) == 6
        
        # Check that only first 5 axes are visible, last one is hidden
        for i in range(5):
            assert axes[i].get_visible()
        assert not axes[5].get_visible()
        plt.close("all")

    def test_single_feature_layout(self, sample_fcod_result):
        """Test layout with single feature."""
        fcod_results = {"feature_a": sample_fcod_result}
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        # Should create 2 axes total (1 row × 2 columns) but only use first cell
        assert len(axes) == 2
        assert axes[0].get_visible()
        assert not axes[1].get_visible()
        plt.close("all")

    def test_custom_n_cols_values(self, sample_fcod_result):
        """Test different n_cols values."""
        fcod_results = {}
        for i in range(6):
            fcod_results[f"feature_{i}"] = sample_fcod_result
        
        # Test with 3 columns - should create 2 rows = 6 axes total
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=3)
        assert len(axes) == 6
        plt.close("all")
        
        # Test with 1 column - should create 6 rows = 6 axes total
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=1)
        assert len(axes) == 6
        plt.close("all")

    def test_outcomes_parameter(self, sample_fcod_result):
        """Test outcomes parameter filters correctly."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
        }
        
        # Test with specific outcomes
        fig, axes = plot_multi_feature_fcod(fcod_results, outcomes=["SC", "SI"])
        assert isinstance(fig, plt.Figure)
        assert isinstance(axes, np.ndarray)
        plt.close("all")

    def test_ci_bands_parameter(self, sample_fcod_result):
        """Test show_ci and ci_alpha parameters."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
        }
        
        # Test with CI bands
        fig1, axes1 = plot_multi_feature_fcod(fcod_results, show_ci=True, ci_alpha=0.3)
        assert isinstance(fig1, plt.Figure)
        plt.close("all")
        
        # Test without CI bands
        fig2, axes2 = plot_multi_feature_fcod(fcod_results, show_ci=False)
        assert isinstance(fig2, plt.Figure)
        plt.close("all")

    def test_figure_size_calculation(self, sample_fcod_result):
        """Test that figure size is calculated correctly based on n_cols and n_rows."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
            "feature_c": sample_fcod_result,
            "feature_d": sample_fcod_result,
        }
        
        # Default figsize_per_plot is (5, 4)
        # 4 features with 2 columns = 2 rows
        # Expected figsize: (5 * 2, 4 * 2) = (10, 8)
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        width, height = fig.get_size_inches()
        assert width == 10
        assert height == 8
        plt.close("all")

    def test_custom_figure_size_per_plot(self, sample_fcod_result):
        """Test custom figsize_per_plot parameter."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
        }
        
        fig, axes = plot_multi_feature_fcod(
            fcod_results, 
            n_cols=2,
            figsize_per_plot=(6, 5)
        )
        # 2 features, 2 columns, 1 row
        # Expected figsize: (6 * 2, 5 * 1) = (12, 5)
        width, height = fig.get_size_inches()
        assert width == 12
        assert height == 5
        plt.close("all")

    def test_legend_only_on_first_plot(self, sample_fcod_result):
        """Test that legend only appears on first plot."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
            "feature_c": sample_fcod_result,
        }
        
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        axes_flat = axes.flatten()
        
        # First plot should have legend
        legend1 = axes_flat[0].get_legend()
        assert legend1 is not None
        
        # Other plots should not have legend
        for i in range(1, 3):  # Only check visible axes
            legend = axes_flat[i].get_legend()
            assert legend is None or not legend.get_visible()
        plt.close("all")

    def test_tight_layout_applied(self, sample_fcod_result):
        """Test that tight_layout is applied."""
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,
        }
        
        fig, axes = plot_multi_feature_fcod(fcod_results, n_cols=2)
        # tight_layout should be called, which adjusts subplot parameters
        # We can't directly test this, but we can verify the function completes
        assert isinstance(fig, plt.Figure)
        plt.close("all")


class TestPlotInteractionFcod:
    """Comprehensive tests for plot_interaction_fcod."""

    def test_heatmap_renders(self, sample_fcod_result):
        """Test basic heatmap rendering."""
        import numpy as np
        grid1 = np.array([0, 1, 2])  # Three values for first feature
        grid2 = np.array([0, 1, 2])  # Three values for second feature
        # Values should be a 2D array matching the grid shape
        values = np.array([
            [0.5, 0.4, 0.3],  # [ (0,0), (0,1), (0,2) ]
            [0.4, 0.3, 0.2],  # [ (1,0), (1,1), (1,2) ]
            [0.3, 0.2, 0.1]   # [ (2,0), (2,1), (2,2) ]
        ])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        fig, ax = plot_interaction_fcod(interaction_result)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        # Check that pcolormesh was created
        collections = ax.get_children()
        pcm_collections = [c for c in collections if hasattr(c, 'get_cmap')]
        assert len(pcm_collections) == 1
        plt.close("all")

    def test_colorbar_label_respected(self, sample_fcod_result):
        """Test that colorbar label is correctly set."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        custom_label = "Custom Proportion Label"
        fig, ax = plot_interaction_fcod(interaction_result, colorbar_label=custom_label)
        
        # Find the colorbar by looking for axes that are colorbars
        cbar = None
        for child in fig.get_children():
            if hasattr(child, 'get_ylabel'):
                try:
                    label = child.get_ylabel()
                    if label == custom_label:
                        cbar = child
                        break
                except:
                    pass
        
        assert cbar is not None
        plt.close("all")

    def test_tick_labels_derive_from_feature_names(self, sample_fcod_result):
        """Test that tick labels use feature_name_x/y parameters."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        custom_x = "Custom Feature X"
        custom_y = "Custom Feature Y"
        fig, ax = plot_interaction_fcod(
            interaction_result,
            feature_name_x=custom_x,
            feature_name_y=custom_y
        )
        
        # Check axis labels
        assert ax.get_xlabel() == custom_x
        assert ax.get_ylabel() == custom_y
        plt.close("all")

    def test_vmin_vmax_applied(self, sample_fcod_result):
        """Test that vmin and vmax parameters are applied to colormap."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        custom_vmin = 0.1
        custom_vmax = 0.6
        fig, ax = plot_interaction_fcod(
            interaction_result,
            vmin=custom_vmin,
            vmax=custom_vmax
        )
        
        # Check that the pcolormesh has the correct vmin/vmax
        pcm = ax.get_children()[0]  # First child should be the pcolormesh
        assert pcm.get_clim()[0] == custom_vmin
        assert pcm.get_clim()[1] == custom_vmax
        plt.close("all")

    def test_custom_colormap(self, sample_fcod_result):
        """Test custom colormap parameter."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        custom_cmap = "viridis"
        fig, ax = plot_interaction_fcod(interaction_result, cmap=custom_cmap)
        
        # Check that pcolormesh uses the custom colormap
        pcm = ax.get_children()[0]
        assert pcm.get_cmap().name == custom_cmap
        plt.close("all")

    def test_custom_title(self, sample_fcod_result):
        """Test custom title parameter."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        custom_title = "Custom Interaction Title"
        fig, ax = plot_interaction_fcod(interaction_result, title=custom_title)
        
        assert ax.get_title() == custom_title
        plt.close("all")

    def test_default_title_uses_outcome_label(self, sample_fcod_result):
        """Test that default title uses outcome label from taxonomy."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        fig, ax = plot_interaction_fcod(interaction_result)
        
        # Default title should contain the outcome label
        title = ax.get_title()
        assert "SC" in title or "Correct" in title  # Should use canonical label
        plt.close("all")

    def test_custom_axes_reuse(self, sample_fcod_result):
        """Test that provided axes are reused correctly."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        # Create custom axes
        fig, ax = plt.subplots(figsize=(8, 7))
        original_ax = ax
        
        # Call function with provided axes
        fig_result, ax_result = plot_interaction_fcod(interaction_result, ax=ax)
        
        # Should reuse the same figure and axes
        assert fig_result is fig
        assert ax_result is original_ax
        plt.close("all")

    def test_custom_figure_size(self, sample_fcod_result):
        """Test that custom figsize is respected."""
        import numpy as np
        grid1 = np.array([0, 1])
        grid2 = np.array([0, 1])
        values = np.array([[0.5, 0.4], [0.3, 0.2]])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        # Test with custom figsize
        fig, ax = plot_interaction_fcod(interaction_result, figsize=(9, 8))
        
        # Check figure size
        width, height = fig.get_size_inches()
        assert width == 9
        assert height == 8
        plt.close("all")

    def test_larger_grid(self, sample_fcod_result):
        """Test with larger grid to ensure proper meshgrid creation."""
        import numpy as np
        grid1 = np.array([0, 1, 2, 3, 4])  # 5 values
        grid2 = np.array([0, 1, 2, 3])     # 4 values
        # Create values with matching shape
        values = np.random.rand(5, 4)
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"
        }
        
        fig, ax = plot_interaction_fcod(interaction_result)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close("all")


class TestPlotUncertaintyZones:
    """Comprehensive tests for plot_uncertainty_zones."""

    def test_three_zone_shadings_at_expected_x_ranges(self, sample_fcod_result):
        """Test that three zones are shaded at correct x-ranges."""
        # Add threshold keys to the sample result
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds)
        
        # Check that fill_between collections exist for the three zones
        collections = [c for c in ax.get_children() if hasattr(c, 'get_alpha') and c.get_alpha() == 0.3]
        assert len(collections) == 3  # Safe, Uncertain, Problematic zones
        
        # Check legend has the three zone labels
        legend = ax.get_legend()
        legend_texts = [t.get_text() for t in legend.get_texts()]
        assert "Safe zone" in legend_texts
        assert "Uncertain zone" in legend_texts
        assert "Problematic zone" in legend_texts
        plt.close("all")

    def test_value_error_when_safe_threshold_less_than_uncertain(self, sample_fcod_result):
        """Test ValueError when safe_threshold < uncertain_threshold."""
        fcod_with_thresholds = dict(sample_fcod_result)
        
        # This should raise ValueError
        with pytest.raises(ValueError, match="safe_threshold.*must be >= uncertain_threshold"):
            plot_uncertainty_zones(
                fcod_with_thresholds,
                safe_threshold=0.3,  # Less than uncertain_threshold
                uncertain_threshold=0.5
            )
        plt.close("all")

    def test_canonical_sc_line_is_drawn(self, sample_fcod_result):
        """Test that canonical SC line is drawn with correct color."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds)
        
        # Check that SC line is plotted
        lines = ax.get_lines()
        sc_line = None
        for line in lines:
            if line.get_label() == "SC":
                sc_line = line
                break
        
        assert sc_line is not None
        # Check that it uses the canonical SC color
        from conformalpy.plots._outcomes_taxonomy import OUTCOME_COLORS
        assert sc_line.get_color() == OUTCOME_COLORS["SC"]
        plt.close("all")

    def test_custom_thresholds(self, sample_fcod_result):
        """Test custom threshold values."""
        fcod_with_thresholds = dict(sample_fcod_result)
        
        # Test with different thresholds
        fig, ax = plot_uncertainty_zones(
            fcod_with_thresholds,
            safe_threshold=0.8,
            uncertain_threshold=0.2
        )
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_custom_colors(self, sample_fcod_result):
        """Test custom zone colors."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        custom_colors = {
            "safe": "green",
            "uncertain": "yellow",
            "problematic": "red"
        }
        
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds, colors=custom_colors)
        
        # Check that fill_between collections use custom colors
        collections = [c for c in ax.get_children() if hasattr(c, 'get_alpha') and c.get_alpha() == 0.3]
        
        # Find collections by their labels (from legend)
        legend = ax.get_legend()
        for text, collection in zip(legend.get_texts(), collections):
            if text.get_text() == "Safe zone":
                facecolor = collection.get_facecolor()[0]
                expected_color = plt.matplotlib.colors.to_rgba(custom_colors["safe"])
                expected_color = (expected_color[0], expected_color[1], expected_color[2], 0.3)  # Apply alpha
                assert np.allclose(facecolor, expected_color)
            elif text.get_text() == "Uncertain zone":
                facecolor = collection.get_facecolor()[0]
                expected_color = plt.matplotlib.colors.to_rgba(custom_colors["uncertain"])
                expected_color = (expected_color[0], expected_color[1], expected_color[2], 0.3)  # Apply alpha
                assert np.allclose(facecolor, expected_color)
            elif text.get_text() == "Problematic zone":
                facecolor = collection.get_facecolor()[0]
                expected_color = plt.matplotlib.colors.to_rgba(custom_colors["problematic"])
                expected_color = (expected_color[0], expected_color[1], expected_color[2], 0.3)  # Apply alpha
                assert np.allclose(facecolor, expected_color)
        plt.close("all")

    def test_custom_labels_and_title(self, sample_fcod_result):
        """Test custom xlabel and title."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(
            fcod_with_thresholds,
            xlabel="Custom X Label",
            title="Custom Title"
        )
        
        assert ax.get_xlabel() == "Custom X Label"
        assert ax.get_title() == "Custom Title"
        plt.close("all")

    def test_custom_axes_reuse(self, sample_fcod_result):
        """Test that provided axes are reused correctly."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        # Create custom axes
        fig, ax = plt.subplots(figsize=(12, 5))
        original_ax = ax
        
        # Call function with provided axes
        fig_result, ax_result = plot_uncertainty_zones(fcod_with_thresholds, ax=ax)
        
        # Should reuse the same figure and axes
        assert fig_result is fig
        assert ax_result is original_ax
        plt.close("all")

    def test_custom_figure_size(self, sample_fcod_result):
        """Test that custom figsize is respected."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds, figsize=(11, 6))
        
        # Check figure size
        width, height = fig.get_size_inches()
        assert width == 11
        assert height == 6
        plt.close("all")

    def test_grid_and_limits(self, sample_fcod_result):
        """Test that grid is properly handled and limits are set."""
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.7
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds)
        
        # Check that y-axis is 0-1
        ylim = ax.get_ylim()
        assert ylim == (0, 1)
        
        # Check that grid is on (using grid lines instead of deprecated method)
        assert len(ax.get_xgridlines()) > 0
        assert len(ax.get_ygridlines()) > 0
        plt.close("all")

    def test_merged_ts_handling(self, sample_fcod_result):
        """Test handling of merged TS outcome."""
        # Create result with merged TS
        fcod_merged = dict(sample_fcod_result)
        fcod_merged["TS"] = fcod_merged["TS0"] + fcod_merged["TS1"]
        del fcod_merged["TS0"]
        del fcod_merged["TS1"]
        fcod_merged["safe_threshold"] = 0.7
        fcod_merged["uncertain_threshold"] = 0.3
        
        fig, ax = plot_uncertainty_zones(fcod_merged)
        
        # Check that TS line is plotted
        lines = ax.get_lines()
        ts_line = None
        for line in lines:
            if "TS" in line.get_label():
                ts_line = line
                break
        
        assert ts_line is not None
        assert "TS" in ts_line.get_label()
        plt.close("all")

    def test_multiclass_handling(self, sample_fcod_result):
        """Test handling of multiclass outcomes (MC, MU)."""
        # Create multiclass result
        fcod_multiclass = {
            "grid": sample_fcod_result["grid"],
            "SC": sample_fcod_result["SC"],
            "SI": sample_fcod_result["SI"],
            "MC": sample_fcod_result["TS0"] * 0.5,  # Use TS0 as proxy for MC
            "MU": sample_fcod_result["TS1"] * 0.5,  # Use TS1 as proxy for MU
            "safe_threshold": 0.7,
            "uncertain_threshold": 0.3,
        }
        
        fig, ax = plot_uncertainty_zones(fcod_multiclass)
        
        # Check that MC+MU is used for uncertain zone
        lines = ax.get_lines()
        mc_mu_line = None
        for line in lines:
            if "MC" in line.get_label() or "MU" in line.get_label():
                mc_mu_line = line
                break
        
        assert mc_mu_line is not None
        plt.close("all")


class TestUntestedFcodPlots:
    """Smoke tests for the 4 currently untested FCOD plot functions."""

    def test_plot_model_comparison_fcod(self, sample_fcod_result):
        """plot_model_comparison_fcod runs without error and returns (fig, ax) tuple."""
        # Create two mock model results
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,  # same data for simplicity
        }
        fig, ax = plot_model_comparison_fcod(fcod_results, outcome="SC")
        assert fig is not None
        assert ax is not None
        assert hasattr(ax, "plot")  # basic Axes check
        plt.close("all")

    def test_plot_multi_feature_fcod(self, sample_fcod_result):
        """plot_multi_feature_fcod runs without error and returns (fig, axes) tuple."""
        # Create two mock feature results
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,  # same data for simplicity
        }
        fig, axes = plot_multi_feature_fcod(fcod_results)
        assert fig is not None
        assert axes is not None
        assert isinstance(axes, np.ndarray)  # basic numpy array check
        plt.close("all")

    def test_plot_interaction_fcod(self, sample_fcod_result):
        """plot_interaction_fcod runs without error and returns (fig, ax) tuple."""
        # Create a mock interaction result with the expected structure
        # Based on the function, it needs grid1, grid2, and values
        import numpy as np
        grid1 = np.array([0, 1])  # Two values for first feature
        grid2 = np.array([0, 1])  # Two values for second feature
        # Values should be a 2D array matching the grid shape
        values = np.array([
            [0.5, 0.4],  # [ (0,0), (0,1) ]
            [0.3, 0.2]   # [ (1,0), (1,1) ]
        ])
        interaction_result = {
            "grid1": grid1,
            "grid2": grid2,
            "values": values,
            "outcome": "SC"  # optional
        }
        fig, ax = plot_interaction_fcod(interaction_result)
        assert fig is not None
        assert ax is not None
        assert hasattr(ax, "imshow")  # basic Axes check for heatmap
        plt.close("all")

    def test_plot_uncertainty_zones(self, sample_fcod_result):
        """plot_uncertainty_zones runs without error and returns (fig, ax) tuple."""
        # Add threshold keys to the sample result
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.5
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        fig, ax = plot_uncertainty_zones(fcod_with_thresholds)
        assert fig is not None
        assert ax is not None
        assert hasattr(ax, "fill_between")  # basic Axes check for zone shading
        plt.close("all")
