"""Tests for Feature-Conditioned Outcome Distribution computation functions."""

import numpy as np
import pytest

from conformalpy.fcod import (
    compute_fcod,
    compute_fcod_smoothed,
    compute_interaction_fcod,
    compute_multi_feature_fcod,
    merge_uncertain_outcomes,
)


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)
    n = 500

    # Feature with clear relationship to outcomes
    feature = np.random.randn(n)

    # Prediction sets: confident when feature > 0, uncertain otherwise
    prediction_sets = []
    for f in feature:
        if f > 0.5:
            prediction_sets.append({0})  # Confident predict 0
        elif f < -0.5:
            prediction_sets.append({1})  # Confident predict 1
        else:
            prediction_sets.append({0, 1})  # Uncertain

    # True labels: positive when feature > 0
    y_true = (feature > 0).astype(int)

    return feature, prediction_sets, y_true


class TestComputeFcod:
    """Tests for compute_fcod function."""

    def test_output_structure(self, sample_data):
        """Test that output has expected structure."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20)

        # Check required keys
        assert "grid" in result
        assert "SC" in result
        assert "SI" in result
        assert "TS0" in result
        assert "TS1" in result
        assert "Empty" in result
        assert "n_samples" in result
        assert "method" in result

    def test_grid_shape(self, sample_data):
        """Test that grid has correct shape."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=30)

        assert result["grid"].shape == (30,)
        assert result["SC"].shape == (30,)

    def test_custom_grid(self, sample_data):
        """Test with custom grid."""
        feature, pred_sets, y_true = sample_data
        custom_grid = np.linspace(-2, 2, 15)

        result = compute_fcod(feature, pred_sets, y_true, grid=custom_grid)

        np.testing.assert_array_equal(result["grid"], custom_grid)
        assert result["SC"].shape == (15,)

    def test_proportions_sum_to_one(self, sample_data):
        """Test that outcome proportions approximately sum to 1."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20)

        total = result["SC"] + result["SI"] + result["TS0"] + result["TS1"] + result["Empty"]

        # Allow small tolerance for numerical errors and empty bins
        assert np.all((total >= 0.9) | (result["n_samples"] < 5))

    def test_binned_method(self, sample_data):
        """Test binned method specifically."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, method="binned", n_grid=20)

        assert result["method"] == "binned"
        assert len(result["SC"]) == 20

    def test_kernel_method(self, sample_data):
        """Test kernel method specifically."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, method="kernel", n_grid=20)

        assert result["method"] == "kernel"
        assert len(result["SC"]) == 20

    def test_length_mismatch_raises_error(self, sample_data):
        """Test that mismatched lengths raise ValueError."""
        feature, pred_sets, y_true = sample_data

        with pytest.raises(ValueError, match="Length mismatch"):
            compute_fcod(feature[:-10], pred_sets, y_true)

    def test_monotonicity_of_outcomes(self, sample_data):
        """Test that outcomes follow expected pattern with synthetic data."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20, method="binned")

        # For our synthetic data:
        # - When feature < -0.5: SI should be high (predicting 1, true is 0)
        # - When feature > 0.5: SC should be high (predicting 0, true is 0)
        # - In the middle: TS should be high

        grid = result["grid"]
        mid_region = (grid >= -0.5) & (grid <= 0.5)

        # Check trend in middle region (uncertainty)
        if np.sum(mid_region) > 0:
            ts_in_mid = result["TS0"][mid_region].mean() + result["TS1"][mid_region].mean()
            assert ts_in_mid > 0.3  # Should have some uncertainty in middle

    def test_percentile_range_trims_grid(self, sample_data):
        """Test that percentile_range limits the grid to specified percentiles."""
        feature, pred_sets, y_true = sample_data

        # Full range
        result_full = compute_fcod(feature, pred_sets, y_true, n_grid=20)

        # Trimmed to 10th-90th percentile
        result_trimmed = compute_fcod(feature, pred_sets, y_true, n_grid=20, percentile_range=(10, 90))

        # Trimmed grid should be narrower
        assert result_trimmed["grid"].min() > result_full["grid"].min()
        assert result_trimmed["grid"].max() < result_full["grid"].max()

        # Trimmed grid should match percentiles
        expected_min = np.percentile(feature, 10)
        expected_max = np.percentile(feature, 90)
        np.testing.assert_almost_equal(result_trimmed["grid"].min(), expected_min)
        np.testing.assert_almost_equal(result_trimmed["grid"].max(), expected_max)

    def test_percentile_range_ignored_with_custom_grid(self, sample_data):
        """Test that percentile_range is ignored when custom grid is provided."""
        feature, pred_sets, y_true = sample_data
        custom_grid = np.linspace(-3, 3, 15)

        result = compute_fcod(
            feature,
            pred_sets,
            y_true,
            grid=custom_grid,
            percentile_range=(10, 90),  # Should be ignored
        )

        np.testing.assert_array_equal(result["grid"], custom_grid)


class TestComputeFcodSmoothed:
    """Tests for smoothed FCOD computation."""

    def test_output_structure(self, sample_data):
        """Test smoothed output structure."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)

        assert "grid" in result
        assert result["method"] == "smoothed"
        assert result["grid"].shape == (50,)

    def test_smoother_than_binned(self, sample_data):
        """Test that smoothed results are smoother."""
        feature, pred_sets, y_true = sample_data

        binned = compute_fcod(feature, pred_sets, y_true, n_grid=50, method="binned")
        smoothed = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)

        # Smoothed should have smaller second derivative (less jagged)
        # Use TS0 which typically has more variation than SC in synthetic data
        binned_diff = np.diff(np.diff(binned["TS0"]))
        smoothed_diff = np.diff(np.diff(smoothed["TS0"]))

        # Only compare if binned has non-zero variation (edge case: constant values)
        if np.std(binned_diff) > 0:
            assert np.std(smoothed_diff) <= np.std(binned_diff)

    def test_smoothed_proportions_sum_to_one(self, sample_data):
        """Test that smoothed outcome proportions sum to exactly 1.

        This is a critical test: after Gaussian smoothing, proportions must
        be renormalized to maintain the constraint that they sum to 1.
        Without normalization, stacked area plots would not reach 1.0.
        """
        feature, pred_sets, y_true = sample_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)

        total = result["SC"] + result["SI"] + result["TS0"] + result["TS1"] + result["Empty"]

        # Should sum to exactly 1 at every grid point (within floating point tolerance)
        np.testing.assert_allclose(total, 1.0, rtol=1e-10)

    def test_smoothed_with_custom_grid_sums_to_one(self, sample_data):
        """Test normalization is preserved when using custom grid with interpolation."""
        feature, pred_sets, y_true = sample_data
        custom_grid = np.linspace(-2, 2, 30)

        result = compute_fcod_smoothed(feature, pred_sets, y_true, grid=custom_grid)

        total = result["SC"] + result["SI"] + result["TS0"] + result["TS1"] + result["Empty"]

        # Should sum to exactly 1 after interpolation and renormalization
        np.testing.assert_allclose(total, 1.0, rtol=1e-10)

    def test_proportions_are_valid(self, sample_data):
        """Test that all proportions are between 0 and 1."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)

        for outcome in ["SC", "SI", "TS0", "TS1", "Empty"]:
            assert np.all(result[outcome] >= 0), f"{outcome} has negative values"
            assert np.all(result[outcome] <= 1), f"{outcome} has values > 1"

    def test_percentile_range_smoothed(self, sample_data):
        """Test that percentile_range works with smoothed FCOD."""
        feature, pred_sets, y_true = sample_data

        # Trimmed to 5th-95th percentile
        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50, percentile_range=(5, 95))

        # Grid should be within percentile bounds
        expected_min = np.percentile(feature, 5)
        expected_max = np.percentile(feature, 95)

        # Allow small tolerance due to smoothing/resampling
        assert result["grid"].min() >= expected_min - 0.1
        assert result["grid"].max() <= expected_max + 0.1

        # Proportions should still sum to 1
        total = result["SC"] + result["SI"] + result["TS0"] + result["TS1"] + result["Empty"]
        np.testing.assert_allclose(total, 1.0, rtol=1e-10)

    def test_percentile_range_reduces_extremes(self):
        """Test that percentile_range helps with sparse extremes."""
        np.random.seed(42)
        n = 1000

        # Feature with outliers
        feature = np.concatenate(
            [
                np.random.randn(n - 10),  # Main distribution
                np.array([-10, -9, -8, 8, 9, 10, 11, 12, -11, -12]),  # Outliers
            ]
        )
        pred_sets = [{0} if f > 0 else {0, 1} for f in feature]
        y_true = (feature > 0).astype(int)

        result_full = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)
        result_trimmed = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50, percentile_range=(5, 95))

        # Trimmed should have narrower range
        assert np.ptp(result_trimmed["grid"]) < np.ptp(result_full["grid"])

    def test_output_grid_is_uniform(self, sample_data):
        """Grid must be evenly spaced (integer subsampling produced non-uniform gaps)."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=50)
        grid = result["grid"]

        diffs = np.diff(grid)
        assert np.allclose(diffs, diffs[0], rtol=1e-9), (
            f"grid must be uniform; got min={diffs.min():.6g}, max={diffs.max():.6g}"
        )


class TestComputeMultiFeatureFcod:
    """Tests for multi-feature FCOD computation."""

    def test_multiple_features(self):
        """Test computing FCODs for multiple features."""
        np.random.seed(42)
        n = 200
        X = np.random.randn(n, 3)
        feature_names = ["F1", "F2", "F3"]

        pred_sets = [{0} if X[i, 0] > 0 else {0, 1} for i in range(n)]
        y_true = np.random.randint(0, 2, n)

        result = compute_multi_feature_fcod(X, feature_names, pred_sets, y_true, n_grid=20)

        assert "F1" in result
        assert "F2" in result
        assert "F3" in result
        assert result["F1"]["feature_name"] == "F1"

    def test_column_name_mismatch_raises_error(self):
        """Test that column/name mismatch raises error."""
        X = np.random.randn(100, 3)
        feature_names = ["F1", "F2"]  # Only 2 names for 3 columns

        with pytest.raises(ValueError):
            compute_multi_feature_fcod(X, feature_names, [{0}] * 100, np.zeros(100))


class TestComputeInteractionFcod:
    """Tests for 2D interaction FCOD."""

    def test_output_structure(self):
        """Test 2D FCOD output structure."""
        np.random.seed(42)
        n = 200
        f1 = np.random.randn(n)
        f2 = np.random.randn(n)
        pred_sets = [{0} if f1[i] > 0 else {0, 1} for i in range(n)]
        y_true = np.random.randint(0, 2, n)

        result = compute_interaction_fcod(f1, f2, pred_sets, y_true, n_grid1=10, n_grid2=10)

        assert "grid1" in result
        assert "grid2" in result
        assert "values" in result
        assert "counts" in result
        assert result["grid1"].shape == (10,)
        assert result["grid2"].shape == (10,)
        assert result["values"].shape == (10, 10)

    def test_different_outcomes(self):
        """Test computing for different outcomes."""
        np.random.seed(42)
        n = 200
        f1 = np.random.randn(n)
        f2 = np.random.randn(n)
        pred_sets = [{0} for _ in range(n)]
        y_true = np.random.randint(0, 2, n)

        result_sc = compute_interaction_fcod(f1, f2, pred_sets, y_true, outcome="SC")
        result_si = compute_interaction_fcod(f1, f2, pred_sets, y_true, outcome="SI")

        assert result_sc["outcome"] == "SC"
        assert result_si["outcome"] == "SI"

    def test_invalid_outcome_raises_error(self):
        """Test that invalid outcome raises error."""
        f1 = np.random.randn(50)
        f2 = np.random.randn(50)
        pred_sets = [{0}] * 50
        y_true = np.zeros(50, dtype=int)

        with pytest.raises(ValueError, match="Unknown outcome"):
            compute_interaction_fcod(f1, f2, pred_sets, y_true, outcome="INVALID")


# =============================================================================
# Tests: Multiclass FCOD
# =============================================================================


@pytest.fixture
def multiclass_data():
    """Generate multiclass sample data for testing."""
    np.random.seed(42)
    n = 500
    n_classes = 4

    feature = np.random.randn(n)

    prediction_sets = []
    for f in feature:
        if f > 0.5:
            prediction_sets.append({0})  # Confident singleton
        elif f < -0.5:
            prediction_sets.append({1, 2})  # Multi-set, may or may not cover
        else:
            prediction_sets.append({0, 1, 2, 3})  # Full set

    y_true = np.random.randint(0, n_classes, n)

    return feature, prediction_sets, y_true


class TestMulticlassFcod:
    """Tests for FCOD with multiclass data."""

    def test_multiclass_fcod_has_mc_mu_keys(self, multiclass_data):
        """Multiclass FCOD should have MC/MU keys, not TS0/TS1."""
        feature, pred_sets, y_true = multiclass_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20, n_classes=4)

        assert "MC" in result
        assert "MU" in result
        assert "TS0" not in result
        assert "TS1" not in result

    def test_multiclass_fcod_proportions_sum_to_one(self, multiclass_data):
        """Multiclass FCOD proportions should sum to ~1."""
        feature, pred_sets, y_true = multiclass_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20, n_classes=4)

        total = result["SC"] + result["SI"] + result["MC"] + result["MU"] + result["Empty"]

        assert np.all((total >= 0.9) | (result["n_samples"] < 5))

    def test_multiclass_smoothed_fcod_has_mc_mu(self, multiclass_data):
        """Smoothed multiclass FCOD should have MC/MU keys."""
        feature, pred_sets, y_true = multiclass_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=30, n_classes=4)

        assert "MC" in result
        assert "MU" in result
        assert "TS0" not in result

    def test_multiclass_smoothed_sums_to_one(self, multiclass_data):
        """Smoothed multiclass FCOD should sum to 1."""
        feature, pred_sets, y_true = multiclass_data

        result = compute_fcod_smoothed(feature, pred_sets, y_true, n_grid=30, n_classes=4)

        total = result["SC"] + result["SI"] + result["MC"] + result["MU"] + result["Empty"]

        np.testing.assert_allclose(total, 1.0, rtol=1e-10)

    def test_binary_fcod_still_has_ts_keys(self, sample_data):
        """Binary FCOD should still have TS0/TS1 keys (backward compat)."""
        feature, pred_sets, y_true = sample_data

        result = compute_fcod(feature, pred_sets, y_true, n_grid=20)

        assert "TS0" in result
        assert "TS1" in result
        assert "MC" not in result
        assert "MU" not in result

    def test_multiclass_interaction_fcod_with_mc(self, multiclass_data):
        """Interaction FCOD should accept MC as outcome for multiclass."""
        feature, pred_sets, y_true = multiclass_data
        f2 = np.random.randn(len(feature))

        result = compute_interaction_fcod(
            feature, f2, pred_sets, y_true, outcome="MC", n_grid1=10, n_grid2=10, n_classes=4
        )

        assert result["outcome"] == "MC"
        assert result["values"].shape == (10, 10)


class TestMergeUncertainOutcomes:
    """Tests for merge_uncertain_outcomes function."""

    @pytest.fixture
    def binary_fcod(self):
        """Simple binary FCOD result with TS0/TS1."""
        grid = np.linspace(0, 1, 10)
        return {
            "grid": grid,
            "SC": np.full(10, 0.5),
            "SI": np.full(10, 0.1),
            "TS0": np.full(10, 0.2),
            "TS1": np.full(10, 0.2),
            "Empty": np.zeros(10),
            "n_samples": np.full(10, 100.0),
            "feature_name": "test",
            "method": "smoothed",
        }

    @pytest.fixture
    def binary_fcod_with_ci(self, binary_fcod):
        """Binary FCOD with CI bounds."""
        fcod = dict(binary_fcod)
        fcod["TS0_lower"] = np.full(10, 0.1)
        fcod["TS0_upper"] = np.full(10, 0.3)
        fcod["TS1_lower"] = np.full(10, 0.1)
        fcod["TS1_upper"] = np.full(10, 0.3)
        return fcod

    @pytest.fixture
    def multiclass_fcod(self):
        """Multiclass FCOD result with MC/MU (no TS0/TS1)."""
        grid = np.linspace(0, 1, 10)
        return {
            "grid": grid,
            "SC": np.full(10, 0.4),
            "SI": np.full(10, 0.1),
            "MC": np.full(10, 0.3),
            "MU": np.full(10, 0.2),
            "Empty": np.zeros(10),
            "n_samples": np.full(10, 100.0),
            "feature_name": "test",
            "method": "smoothed",
        }

    def test_merge_uncertain_basic(self, binary_fcod):
        """TS = TS0 + TS1 and original keys are removed."""
        result = merge_uncertain_outcomes(binary_fcod)

        assert "TS" in result
        assert "TS0" not in result
        assert "TS1" not in result
        np.testing.assert_array_almost_equal(result["TS"], binary_fcod["TS0"] + binary_fcod["TS1"])

    def test_merge_uncertain_preserves_other_keys(self, binary_fcod):
        """Other keys like SC, SI, Empty, grid are unchanged."""
        result = merge_uncertain_outcomes(binary_fcod)

        for key in ["SC", "SI", "Empty", "grid", "n_samples", "feature_name", "method"]:
            assert key in result
            np.testing.assert_array_equal(result[key], binary_fcod[key])

    def test_merge_uncertain_non_destructive(self, binary_fcod):
        """Original dict is not modified."""
        original_keys = set(binary_fcod.keys())
        merge_uncertain_outcomes(binary_fcod)
        assert set(binary_fcod.keys()) == original_keys

    def test_merge_uncertain_with_ci(self, binary_fcod_with_ci):
        """CI bounds TS0_lower+TS1_lower → TS_lower, etc."""
        result = merge_uncertain_outcomes(binary_fcod_with_ci)

        assert "TS_lower" in result
        assert "TS_upper" in result
        assert "TS0_lower" not in result
        assert "TS0_upper" not in result
        assert "TS1_lower" not in result
        assert "TS1_upper" not in result

        np.testing.assert_array_almost_equal(
            result["TS_lower"],
            binary_fcod_with_ci["TS0_lower"] + binary_fcod_with_ci["TS1_lower"],
        )
        np.testing.assert_array_almost_equal(
            result["TS_upper"],
            binary_fcod_with_ci["TS0_upper"] + binary_fcod_with_ci["TS1_upper"],
        )

    def test_merge_uncertain_multiclass_noop(self, multiclass_fcod):
        """Multiclass result (MC/MU) is returned unchanged."""
        result = merge_uncertain_outcomes(multiclass_fcod)

        assert "MC" in result
        assert "MU" in result
        assert "TS" not in result
        assert "TS0" not in result

    def test_merge_uncertain_already_merged(self, binary_fcod):
        """If TS0/TS1 not present, return copy unchanged (idempotent)."""
        merged_once = merge_uncertain_outcomes(binary_fcod)
        merged_twice = merge_uncertain_outcomes(merged_once)

        assert "TS" in merged_twice
        assert "TS0" not in merged_twice
        np.testing.assert_array_equal(merged_once["TS"], merged_twice["TS"])
