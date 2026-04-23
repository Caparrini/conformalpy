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
    plot_stacked_bars_by_class,
    plot_stacked_fcod,
    plot_stacked_fcod_by_class,
    plot_stacked_fcod_paired,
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
    return {"grid": grid, "SC": sc, "SI": si, "MC": mc, "MU": mu, "Empty": empty, "feature_name": "test_feature"}


class TestPlotStackedFcodEmpty:
    """Empty prediction sets must appear in stacked area."""

    def test_empty_included_by_default_multiclass(self, multiclass_fcod_with_empty):
        """plot_stacked_fcod auto-detection includes Empty for multiclass."""
        ax = plot_stacked_fcod(multiclass_fcod_with_empty)
        poly_collections = [c for c in ax.get_children() if c.__class__.__name__ == "FillBetweenPolyCollection"]
        assert len(poly_collections) == 5  # SC, SI, MC, MU, Empty
        plt.close("all")

    def test_empty_not_added_when_absent(self, sample_fcod_result):
        """If Empty key is missing, stacked plot uses only present keys."""
        result_no_empty = {k: v for k, v in sample_fcod_result.items() if k != "Empty"}
        ax = plot_stacked_fcod(result_no_empty)
        poly_collections = [c for c in ax.get_children() if c.__class__.__name__ == "FillBetweenPolyCollection"]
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


# ---------------------------------------------------------------------------
# Fixtures for paired / by-class tests
# ---------------------------------------------------------------------------


def _make_fcod_with_std(grid: np.ndarray) -> dict:
    """Build a minimal FCOD result dict that includes _std keys."""
    sc = 0.5 + 0.2 * np.sin(grid / 2)
    si = 0.1 + 0.05 * np.cos(grid / 3)
    ts0 = 0.25 - 0.1 * np.sin(grid / 2)
    ts1 = np.clip(1 - sc - si - ts0, 0, 1)
    return {
        "grid": grid,
        "SC": sc,
        "SI": si,
        "TS0": ts0,
        "TS1": ts1,
        "SC_std": 0.02 * np.ones_like(grid),
        "SI_std": 0.01 * np.ones_like(grid),
        "TS0_std": 0.015 * np.ones_like(grid),
        "TS1_std": 0.01 * np.ones_like(grid),
        "feature_name": "test_feature",
    }


@pytest.fixture
def two_class_fcod():
    """FCOD results for two classes (single feature)."""
    grid = np.linspace(0, 10, 50)
    return {0: _make_fcod_with_std(grid), 1: _make_fcod_with_std(grid)}


@pytest.fixture
def two_class_feature_values():
    """Feature values for two classes."""
    rng = np.random.default_rng(0)
    return {
        0: np.clip(rng.normal(4, 2, 300), 0, 10),
        1: np.clip(rng.normal(6, 2, 300), 0, 10),
    }


@pytest.fixture
def two_class_fcod_multi(two_class_fcod):
    """Multi-feature FCOD structure: {cls: {feature: fcod_result}}."""
    return {cls: {"feat_a": fcod, "feat_b": fcod} for cls, fcod in two_class_fcod.items()}


@pytest.fixture
def two_class_feature_values_multi(two_class_feature_values):
    """Multi-feature feature values structure."""
    return {cls: {"feat_a": fv, "feat_b": fv} for cls, fv in two_class_feature_values.items()}


# ---------------------------------------------------------------------------
# TestPlotStackedFcodPaired
# ---------------------------------------------------------------------------


class TestPlotStackedFcodPaired:
    """Tests for plot_stacked_fcod_paired."""

    def test_basic_rendering(self, two_class_fcod):
        """No density, no std → 2 axes (one main per class)."""
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            show_density=False,
            show_std=False,
        )
        assert len(fig.axes) == 2
        plt.close("all")

    def test_with_density(self, two_class_fcod, two_class_feature_values):
        """Density enabled → 4 axes (main + density per class)."""
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            feature_values_by_class=two_class_feature_values,
            show_density=True,
            show_std=False,
        )
        assert len(fig.axes) == 4
        plt.close("all")

    def test_with_std(self, two_class_fcod):
        """Std enabled → 4 axes (main + std per class)."""
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            show_density=False,
            show_std=True,
        )
        assert len(fig.axes) == 4
        plt.close("all")

    def test_with_density_and_std(self, two_class_fcod, two_class_feature_values):
        """Both density and std → 6 axes."""
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            feature_values_by_class=two_class_feature_values,
            show_density=True,
            show_std=True,
        )
        assert len(fig.axes) == 6
        plt.close("all")

    def test_shared_std_ylim(self, two_class_fcod):
        """std_ylim parameter is applied to all std axes."""
        ylim = (0.0, 0.05)
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            show_density=False,
            show_std=True,
            std_ylim=ylim,
        )
        # Axes order: [main_cls0, std_cls0, main_cls1, std_cls1]
        # Std axes are at odd indices (1, 3)
        std_axes = fig.axes[1::2]
        for ax in std_axes:
            assert ax.get_ylim() == pytest.approx(ylim)
        plt.close("all")

    def test_custom_class_names(self, two_class_fcod):
        """Custom class names appear in column titles."""
        names = {0: "Rejected", 1: "Accepted"}
        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            class_names=names,
            show_density=False,
            show_std=False,
        )
        titles = [ax.get_title() for ax in fig.axes]
        assert "Rejected" in titles
        assert "Accepted" in titles
        plt.close("all")

    def test_custom_colors_by_class(self, two_class_fcod):
        """Custom colors_by_class renders without error."""
        from conformalpy.fcod.plots import OUTCOME_COLORS_BY_CLASS

        fig = plot_stacked_fcod_paired(
            two_class_fcod,
            show_density=False,
            show_std=False,
            colors_by_class=OUTCOME_COLORS_BY_CLASS,
        )
        assert fig is not None
        plt.close("all")

    def test_density_requires_feature_values(self, two_class_fcod):
        """ValueError when show_density=True but feature_values_by_class is None."""
        with pytest.raises(ValueError, match="feature_values_by_class must be provided"):
            plot_stacked_fcod_paired(two_class_fcod, show_density=True)
        plt.close("all")


# ---------------------------------------------------------------------------
# TestPlotStackedFcodByClass
# ---------------------------------------------------------------------------


class TestPlotStackedFcodByClass:
    """Tests for plot_stacked_fcod_by_class."""

    def test_multi_feature_rendering(self, two_class_fcod_multi, two_class_feature_values_multi):
        """2 features × 2 classes, density + std → 2*3*2 = 12 axes."""
        fig = plot_stacked_fcod_by_class(
            two_class_fcod_multi,
            feature_values_by_class=two_class_feature_values_multi,
            show_density=True,
            show_std=True,
        )
        # 2 features × (main + density + std) subrows × 2 classes = 12
        assert len(fig.axes) == 12
        plt.close("all")

    def test_feature_names_displayed(self, two_class_fcod_multi):
        """Feature names appear as y-axis labels on the left column."""
        fig = plot_stacked_fcod_by_class(
            two_class_fcod_multi,
            show_density=False,
            show_std=False,
        )
        # Left-column main axes should have feature names as ylabel
        ylabels = [ax.get_ylabel() for ax in fig.axes]
        assert "feat_a" in ylabels
        assert "feat_b" in ylabels
        plt.close("all")

    def test_shared_std_ylim_across_features(self, two_class_fcod_multi):
        """std_ylim is applied to all std axes across features."""
        ylim = (0.0, 0.05)
        fig = plot_stacked_fcod_by_class(
            two_class_fcod_multi,
            show_density=False,
            show_std=True,
            std_ylim=ylim,
        )
        # axes layout per feature: [main_cls0, std_cls0, main_cls1, std_cls1]
        # Std axes are at odd indices across all 8 axes
        std_axes = fig.axes[1::2]
        for ax in std_axes:
            assert ax.get_ylim() == pytest.approx(ylim)
        plt.close("all")

    def test_density_requires_feature_values(self, two_class_fcod_multi):
        """show_density=True without feature_values_by_class raises ValueError."""
        with pytest.raises(ValueError, match="feature_values_by_class must be provided"):
            plot_stacked_fcod_by_class(two_class_fcod_multi, show_density=True)


# ---------------------------------------------------------------------------
# TestPlotStackedFcodClassSplit
# ---------------------------------------------------------------------------


class TestPlotStackedFcodClassSplit:
    """Tests for plot_stacked_fcod with fcod_by_class (class-split mode)."""

    def test_basic_rendering(self, two_class_fcod, sample_fcod_result):
        """fcod_by_class with 2 classes, no density/std → Figure with 2 axes."""
        fig = plot_stacked_fcod(
            sample_fcod_result,  # ignored when fcod_by_class provided
            fcod_by_class=two_class_fcod,
            show_density=False,
            show_std=False,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 2
        plt.close("all")

    def test_with_density(self, two_class_fcod, two_class_feature_values, sample_fcod_result):
        """Density enabled → 4 axes (main + density per class)."""
        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            feature_values_by_class=two_class_feature_values,
            show_density=True,
            show_std=False,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 4
        plt.close("all")

    def test_with_std(self, two_class_fcod, sample_fcod_result):
        """Std enabled → 4 axes (main + std per class)."""
        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            show_density=False,
            show_std=True,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 4
        plt.close("all")

    def test_with_density_and_std(self, two_class_fcod, two_class_feature_values, sample_fcod_result):
        """Both density and std → 6 axes."""
        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            feature_values_by_class=two_class_feature_values,
            show_density=True,
            show_std=True,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 6
        plt.close("all")

    def test_custom_class_names(self, two_class_fcod, sample_fcod_result):
        """Custom class names appear in column titles."""
        names = {0: "Rejected", 1: "Accepted"}
        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            class_names=names,
            show_density=False,
            show_std=False,
        )
        titles = [ax.get_title() for ax in fig.axes]
        assert "Rejected" in titles
        assert "Accepted" in titles
        plt.close("all")

    def test_custom_colors_by_class(self, two_class_fcod, sample_fcod_result):
        """Custom colors_by_class renders without error."""
        from conformalpy.fcod.plots import OUTCOME_COLORS_BY_CLASS

        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            colors_by_class=OUTCOME_COLORS_BY_CLASS,
            show_density=False,
            show_std=False,
        )
        assert fig is not None
        plt.close("all")

    def test_fcod_result_ignored_when_fcod_by_class_provided(self, two_class_fcod, sample_fcod_result):
        """When fcod_by_class is provided, fcod_result is ignored and returns Figure."""
        fig = plot_stacked_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            show_density=False,
            show_std=False,
        )
        assert isinstance(fig, plt.Figure)
        plt.close("all")

    def test_error_feature_values_by_class_without_fcod_by_class(self, sample_fcod_result):
        """feature_values_by_class without fcod_by_class raises ValueError."""
        with pytest.raises(ValueError, match="feature_values_by_class requires fcod_by_class"):
            plot_stacked_fcod(
                sample_fcod_result,
                feature_values_by_class={0: np.zeros(10)},
            )
        plt.close("all")

    def test_density_requires_feature_values_by_class(self, two_class_fcod, sample_fcod_result):
        """show_density=True with fcod_by_class but no feature_values_by_class raises ValueError."""
        with pytest.raises(ValueError, match="feature_values_by_class must be provided"):
            plot_stacked_fcod(
                sample_fcod_result,
                fcod_by_class=two_class_fcod,
                show_density=True,
            )
        plt.close("all")


# ---------------------------------------------------------------------------
# TestPlotFcodClassSplit
# ---------------------------------------------------------------------------


class TestPlotFcodClassSplit:
    """Tests for plot_fcod with fcod_by_class (class-split mode)."""

    def test_basic_rendering(self, two_class_fcod, sample_fcod_result):
        """fcod_by_class with 2 classes → Figure with 2 axes."""
        fig = plot_fcod(
            sample_fcod_result,  # ignored
            fcod_by_class=two_class_fcod,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 2
        plt.close("all")

    def test_with_density_histogram(self, two_class_fcod, two_class_feature_values, sample_fcod_result):
        """Density histogram → 4 axes (main + density per class)."""
        fig = plot_fcod(
            sample_fcod_result,
            fcod_by_class=two_class_fcod,
            show_density=True,
            density_type="histogram",
            feature_values_by_class=two_class_feature_values,
        )
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 4
        plt.close("all")

    def test_with_ci_bands(self, two_class_fcod, sample_fcod_result):
        """CI bands per class: show_ci=True renders without error."""
        # Add CI keys to two_class_fcod
        fcod_with_ci = {}
        for cls, fcod in two_class_fcod.items():
            fcod_ci = dict(fcod)
            for outcome in ["SC", "SI", "TS0", "TS1"]:
                if outcome in fcod_ci:
                    fcod_ci[f"{outcome}_lower"] = fcod_ci[outcome] * 0.9
                    fcod_ci[f"{outcome}_upper"] = fcod_ci[outcome] * 1.1
            fcod_with_ci[cls] = fcod_ci

        fig = plot_fcod(
            sample_fcod_result,
            fcod_by_class=fcod_with_ci,
            show_ci=True,
        )
        assert isinstance(fig, plt.Figure)
        plt.close("all")

    def test_density_requires_feature_values_by_class(self, two_class_fcod, sample_fcod_result):
        """show_density=True with fcod_by_class but no feature_values_by_class raises ValueError."""
        with pytest.raises(ValueError, match="feature_values_by_class must be provided"):
            plot_fcod(
                sample_fcod_result,
                fcod_by_class=two_class_fcod,
                show_density=True,
            )
        plt.close("all")


# ---------------------------------------------------------------------------
# TestDeprecationWarnings
# ---------------------------------------------------------------------------


class TestDeprecationWarnings:
    """Tests that deprecated functions emit DeprecationWarning."""

    def test_plot_stacked_fcod_paired_deprecation(self, two_class_fcod):
        """plot_stacked_fcod_paired emits DeprecationWarning."""
        with pytest.warns(DeprecationWarning, match="plot_stacked_fcod_paired is deprecated"):
            plot_stacked_fcod_paired(two_class_fcod, show_density=False, show_std=False)
        plt.close("all")

    def test_plot_stacked_fcod_by_class_deprecation(self, two_class_fcod_multi):
        """plot_stacked_fcod_by_class emits DeprecationWarning."""
        with pytest.warns(DeprecationWarning, match="plot_stacked_fcod_by_class is deprecated"):
            plot_stacked_fcod_by_class(two_class_fcod_multi, show_density=False, show_std=False)
        plt.close("all")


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
        """Returns ['SC', 'SI', 'TS'] for a merged binary dict."""
        keys = _detect_outcome_keys(merged_fcod_result)
        assert keys == ["SC", "SI", "TS"]

    def test_detect_outcome_keys_original(self, sample_fcod_result):
        """Returns ['SC', 'SI', 'TS0', 'TS1'] for original binary dict."""
        keys = _detect_outcome_keys(sample_fcod_result)
        assert keys == ["SC", "SI", "TS0", "TS1"]

    def test_detect_outcome_keys_multiclass(self):
        """Returns ['SC', 'SI', 'MC', 'MU'] for multiclass dict."""
        fcod = {
            "grid": np.array([1.0]),
            "SC": np.array([0.5]),
            "SI": np.array([0.1]),
            "MC": np.array([0.3]),
            "MU": np.array([0.1]),
        }
        keys = _detect_outcome_keys(fcod)
        assert keys == ["SC", "SI", "MC", "MU"]


class TestLegendExcludesZeroOutcomes:
    """Tests that zero-contribution outcomes are excluded from legend/stacking."""

    def test_stacked_fcod_excludes_empty_when_zero(self, sample_fcod_result):
        """Empty should not appear in stacked plot when all zeros."""
        # sample_fcod_result has Empty = zeros
        ax = plot_stacked_fcod(sample_fcod_result)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Empty" not in legend_texts
        plt.close("all")

    def test_stacked_fcod_includes_empty_when_nonzero(self, sample_fcod_result):
        """Empty should appear when it has nonzero values."""
        fcod = dict(sample_fcod_result)
        fcod["Empty"] = np.full(50, 0.05)
        ax = plot_stacked_fcod(fcod)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Empty" in legend_texts
        plt.close("all")


class TestStackedWithMergedOutcomes:
    """Tests that stacked plots work with merged TS."""

    def test_stacked_fcod_with_merged_ts(self, merged_fcod_result):
        """plot_stacked_fcod renders correctly with merged TS."""
        ax = plot_stacked_fcod(merged_fcod_result)
        assert isinstance(ax, plt.Axes)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "TS" in legend_texts
        assert "TS0" not in legend_texts
        assert "TS1" not in legend_texts
        plt.close("all")

    def test_plot_fcod_with_merged_ts(self, merged_fcod_result):
        """plot_fcod renders correctly with merged TS."""
        ax = plot_fcod(merged_fcod_result)
        assert isinstance(ax, plt.Axes)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "Uncertain (TS)" in legend_texts
        plt.close("all")

    def test_stacked_bars_by_class_with_merged_ts(self, merged_fcod_result):
        """plot_stacked_bars_by_class renders correctly with merged TS."""
        fcod_by_class = {0: merged_fcod_result, 1: merged_fcod_result}
        fig = plot_stacked_bars_by_class(fcod_by_class)
        assert isinstance(fig, plt.Figure)
        plt.close("all")

    def test_merge_then_plot_pipeline(self, sample_fcod_result):
        """merge_uncertain_outcomes → plot_stacked_fcod works end-to-end."""
        merged = merge_uncertain_outcomes(sample_fcod_result)
        ax = plot_stacked_fcod(merged)
        assert isinstance(ax, plt.Axes)
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "TS" in legend_texts
        assert "TS0" not in legend_texts
        plt.close("all")


class TestUntestedFcodPlots:
    """Smoke tests for the 4 currently untested FCOD plot functions."""

    def test_plot_model_comparison_fcod(self, sample_fcod_result):
        """plot_model_comparison_fcod runs without error and returns Axes."""
        # Create two mock model results
        fcod_results = {
            "ModelA": sample_fcod_result,
            "ModelB": sample_fcod_result,  # same data for simplicity
        }
        ax = plot_model_comparison_fcod(fcod_results, outcome="SC")
        assert ax is not None
        assert hasattr(ax, "plot")  # basic Axes check
        plt.close("all")

    def test_plot_multi_feature_fcod(self, sample_fcod_result):
        """plot_multi_feature_fcod runs without error and returns Figure."""
        # Create two mock feature results
        fcod_results = {
            "feature_a": sample_fcod_result,
            "feature_b": sample_fcod_result,  # same data for simplicity
        }
        fig = plot_multi_feature_fcod(fcod_results)
        assert fig is not None
        assert hasattr(fig, "axes")  # basic Figure check
        plt.close("all")

    def test_plot_interaction_fcod(self, sample_fcod_result):
        """plot_interaction_fcod runs without error and returns Axes."""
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
        ax = plot_interaction_fcod(interaction_result)
        assert ax is not None
        assert hasattr(ax, "imshow")  # basic Axes check for heatmap
        plt.close("all")

    def test_plot_uncertainty_zones(self, sample_fcod_result):
        """plot_uncertainty_zones runs without error and returns Axes."""
        # Add threshold keys to the sample result
        fcod_with_thresholds = dict(sample_fcod_result)
        fcod_with_thresholds["safe_threshold"] = 0.5
        fcod_with_thresholds["uncertain_threshold"] = 0.3
        ax = plot_uncertainty_zones(fcod_with_thresholds)
        assert ax is not None
        assert hasattr(ax, "fill_between")  # basic Axes check for zone shading
        plt.close("all")
