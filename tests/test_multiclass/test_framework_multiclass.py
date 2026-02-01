# File: tests/test_multiclass/test_framework_multiclass.py
"""
Tests for framework module with multiclass (K > 2) data.

These tests verify that zone classification and decision rules work correctly
for multiclass problems while maintaining backward compatibility with binary.
"""
import numpy as np
import pytest

from conformalpy.framework.zones import (
    Zone,
    ZoneThresholds,
    classify_sample_zone,
    classify_zones,
    zone_counts,
    zone_proportions,
    get_zone_mask,
    zone_summary,
)


# =============================================================================
# Test: Single Sample Zone Classification for Multiclass
# =============================================================================


class TestClassifySampleZoneMulticlass:
    """Tests for classify_sample_zone with multiclass data."""

    def test_sc_any_class(self):
        """SC (singleton correct) should be SAFE for any class."""
        # Test for classes 0, 1, 2, 3, 4
        for y in range(5):
            prediction_set = {y}  # Singleton containing true class
            zone = classify_sample_zone(prediction_set, y)
            assert zone == Zone.SAFE, f"SC for class {y} should be SAFE"

    def test_si_any_class(self):
        """SI (singleton incorrect) should be PROBLEMATIC for any class."""
        # Test singleton with wrong class
        for y in range(5):
            wrong_class = (y + 1) % 5  # Different class
            prediction_set = {wrong_class}
            zone = classify_sample_zone(prediction_set, y)
            assert zone == Zone.PROBLEMATIC, f"SI for class {y} should be PROBLEMATIC"

    def test_multiset_covered_any_class(self):
        """Multi-set containing true class should be UNCERTAIN."""
        test_cases = [
            ({0, 1}, 0),
            ({1, 2}, 2),
            ({0, 2, 4}, 4),
            ({0, 1, 2, 3}, 3),
            ({0, 1, 2, 3, 4}, 2),  # Full set
        ]
        for pset, y in test_cases:
            zone = classify_sample_zone(pset, y)
            assert zone == Zone.UNCERTAIN, f"Covered multi-set {pset} with y={y} should be UNCERTAIN"

    def test_multiset_uncovered_any_class(self):
        """Multi-set NOT containing true class should be UNCERTAIN."""
        # Note: Even uncovered multi-sets are UNCERTAIN because they're hedged
        test_cases = [
            ({0, 1}, 2),
            ({1, 2}, 0),
            ({0, 2, 4}, 3),
        ]
        for pset, y in test_cases:
            zone = classify_sample_zone(pset, y)
            assert zone == Zone.UNCERTAIN, f"Uncovered multi-set {pset} with y={y} should be UNCERTAIN"

    def test_empty_set_multiclass(self):
        """Empty set should be UNCLASSIFIED regardless of true class."""
        for y in range(5):
            zone = classify_sample_zone(set(), y)
            assert zone == Zone.UNCLASSIFIED, f"Empty set with y={y} should be UNCLASSIFIED"

    def test_full_set_multiclass(self):
        """Full set (all classes) should be UNCERTAIN."""
        full_set = {0, 1, 2, 3, 4}
        for y in range(5):
            zone = classify_sample_zone(full_set, y)
            assert zone == Zone.UNCERTAIN, f"Full set with y={y} should be UNCERTAIN"


# =============================================================================
# Test: Batch Zone Classification for Multiclass
# =============================================================================


class TestClassifyZonesMulticlass:
    """Tests for classify_zones with multiclass data."""

    def test_classify_zones_5class(self):
        """Should classify zones correctly for 5-class problem."""
        prediction_sets = [
            {0},        # SC (y=0) → safe
            {1},        # SI (y=0) → problematic
            {0, 1},     # Multi-set (y=0) → uncertain
            {2, 3, 4},  # Multi-set (y=2) → uncertain
            set(),      # Empty → unclassified
        ]
        y_true = np.array([0, 0, 0, 2, 4])

        zones = classify_zones(prediction_sets, y_true)

        assert zones[0] == "safe"
        assert zones[1] == "problematic"
        assert zones[2] == "uncertain"
        assert zones[3] == "uncertain"
        assert zones[4] == "unclassified"

    def test_all_singletons_correct_multiclass(self):
        """All SC should give all SAFE zones."""
        prediction_sets = [{i} for i in range(5)]
        y_true = np.arange(5)

        zones = classify_zones(prediction_sets, y_true)

        assert all(z == "safe" for z in zones)

    def test_all_singletons_incorrect_multiclass(self):
        """All SI should give all PROBLEMATIC zones."""
        prediction_sets = [{(i + 1) % 5} for i in range(5)]  # Always wrong class
        y_true = np.arange(5)

        zones = classify_zones(prediction_sets, y_true)

        assert all(z == "problematic" for z in zones)

    def test_all_multisets_multiclass(self):
        """All multi-sets should give all UNCERTAIN zones."""
        prediction_sets = [{0, 1, 2}, {1, 2, 3}, {2, 3, 4}, {0, 3, 4}, {0, 1, 4}]
        y_true = np.arange(5)

        zones = classify_zones(prediction_sets, y_true)

        assert all(z == "uncertain" for z in zones)


# =============================================================================
# Test: Zone Counts and Proportions for Multiclass
# =============================================================================


class TestZoneCountsMulticlass:
    """Tests for zone_counts with multiclass data."""

    def test_counts_sum_to_n_samples(self):
        """Zone counts should sum to total samples."""
        prediction_sets = [
            {0}, {1}, {2},      # SC for y=0,1,2
            {4}, {3},           # SI for y=0,1
            {0, 1}, {2, 3, 4},  # Multi-sets
            set(),              # Empty
        ]
        y_true = np.array([0, 1, 2, 0, 1, 0, 2, 3])

        counts = zone_counts(prediction_sets, y_true)

        assert sum(counts.values()) == len(prediction_sets)

    def test_counts_include_all_zones(self):
        """Counts dict should include all zone types."""
        prediction_sets = [{0}]
        y_true = np.array([0])

        counts = zone_counts(prediction_sets, y_true)

        expected_keys = {"safe", "uncertain", "problematic", "unclassified"}
        assert set(counts.keys()) == expected_keys


class TestZoneProportionsMulticlass:
    """Tests for zone_proportions with multiclass data."""

    def test_proportions_sum_to_one(self):
        """Zone proportions should sum to 1.0."""
        prediction_sets = [
            {0}, {1},           # SC
            {4}, {3},           # SI
            {0, 1}, {2, 3, 4},  # Multi-sets
            set(), set(),       # Empty
        ]
        y_true = np.array([0, 1, 0, 1, 0, 2, 3, 4])

        proportions = zone_proportions(prediction_sets, y_true)

        assert abs(sum(proportions.values()) - 1.0) < 1e-10

    def test_proportions_match_counts(self):
        """Proportions should match counts / total."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}]  # 2 SC, 2 TS
        y_true = np.array([0, 1, 0, 1])

        counts = zone_counts(prediction_sets, y_true)
        proportions = zone_proportions(prediction_sets, y_true)

        total = sum(counts.values())
        for zone in counts:
            expected_prop = counts[zone] / total
            assert abs(proportions[zone] - expected_prop) < 1e-10


# =============================================================================
# Test: Zone Mask for Multiclass
# =============================================================================


class TestZoneMaskMulticlass:
    """Tests for get_zone_mask with multiclass data."""

    def test_mask_single_zone(self):
        """Should correctly mask a single zone."""
        prediction_sets = [
            {0},        # safe (y=0)
            {1},        # problematic (y=0)
            {0, 1},     # uncertain
            {2, 3},     # uncertain
        ]
        y_true = np.array([0, 0, 0, 3])

        safe_mask = get_zone_mask(prediction_sets, y_true, "safe")

        expected = np.array([True, False, False, False])
        np.testing.assert_array_equal(safe_mask, expected)

    def test_mask_multiple_zones(self):
        """Should correctly mask multiple zones."""
        prediction_sets = [
            {0},        # safe
            {1},        # problematic
            {0, 1},     # uncertain
            set(),      # unclassified
        ]
        y_true = np.array([0, 0, 0, 0])

        mask = get_zone_mask(prediction_sets, y_true, ["safe", "uncertain"])

        expected = np.array([True, False, True, False])
        np.testing.assert_array_equal(mask, expected)


# =============================================================================
# Test: Zone Summary for Multiclass
# =============================================================================


class TestZoneSummaryMulticlass:
    """Tests for zone_summary with multiclass data."""

    def test_summary_includes_all_fields(self):
        """Summary should include all expected fields."""
        prediction_sets = [{0}, {1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 0])

        summary = zone_summary(prediction_sets, y_true)

        assert "counts" in summary
        assert "proportions" in summary
        assert "coverage_per_zone" in summary

    def test_summary_with_predictions(self):
        """Summary should include accuracy when y_pred provided."""
        prediction_sets = [{0}, {1}, {0, 1}, {2}]
        y_true = np.array([0, 1, 0, 2])
        y_pred = np.array([0, 1, 0, 2])  # All correct

        summary = zone_summary(prediction_sets, y_true, y_pred=y_pred)

        assert "accuracy_per_zone" in summary

    def test_coverage_per_zone_multiclass(self):
        """Coverage per zone should be computed correctly."""
        prediction_sets = [
            {0},        # SC, covered
            {0},        # SC, covered
            {1},        # SI, not covered
            {0, 1},     # Multi, covered
            {2, 3},     # Multi, not covered
        ]
        y_true = np.array([0, 0, 0, 1, 0])

        summary = zone_summary(prediction_sets, y_true)

        # Safe zone (indices 0, 1): both covered → 1.0
        assert summary["coverage_per_zone"]["safe"] == 1.0
        # Problematic zone (index 2): not covered → 0.0
        assert summary["coverage_per_zone"]["problematic"] == 0.0
        # Uncertain zone (indices 3, 4): 1 covered, 1 not → 0.5
        assert summary["coverage_per_zone"]["uncertain"] == 0.5


# =============================================================================
# Test: Backward Compatibility with Binary
# =============================================================================


class TestZonesBackwardCompatibilityBinary:
    """Tests ensuring binary classification zone classification still works."""

    def test_binary_sc_safe(self):
        """SC in binary should be SAFE."""
        prediction_sets = [{0}, {1}]
        y_true = np.array([0, 1])

        zones = classify_zones(prediction_sets, y_true)

        assert zones[0] == "safe"
        assert zones[1] == "safe"

    def test_binary_si_problematic(self):
        """SI in binary should be PROBLEMATIC."""
        prediction_sets = [{1}, {0}]  # Wrong classes
        y_true = np.array([0, 1])

        zones = classify_zones(prediction_sets, y_true)

        assert zones[0] == "problematic"
        assert zones[1] == "problematic"

    def test_binary_ts_uncertain(self):
        """TS in binary should be UNCERTAIN."""
        prediction_sets = [{0, 1}, {0, 1}]
        y_true = np.array([0, 1])

        zones = classify_zones(prediction_sets, y_true)

        assert zones[0] == "uncertain"
        assert zones[1] == "uncertain"


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCasesZones:
    """Tests for edge cases in zone classification."""

    def test_single_sample(self):
        """Should handle single sample."""
        prediction_sets = [{0}]
        y_true = np.array([0])

        zones = classify_zones(prediction_sets, y_true)

        assert len(zones) == 1
        assert zones[0] == "safe"

    def test_many_classes(self):
        """Should handle many classes (10+)."""
        n_classes = 10
        prediction_sets = [{i} for i in range(n_classes)]
        y_true = np.arange(n_classes)

        zones = classify_zones(prediction_sets, y_true)

        assert all(z == "safe" for z in zones)

    def test_all_empty_sets(self):
        """Should handle all empty sets."""
        prediction_sets = [set(), set(), set()]
        y_true = np.array([0, 1, 2])

        zones = classify_zones(prediction_sets, y_true)

        assert all(z == "unclassified" for z in zones)

    def test_mixed_outcomes_large_dataset(self):
        """Should handle large dataset with mixed outcomes."""
        np.random.seed(42)
        n_samples = 1000
        n_classes = 5

        prediction_sets = []
        for _ in range(n_samples):
            size = np.random.randint(0, n_classes + 1)
            if size == 0:
                prediction_sets.append(set())
            else:
                prediction_sets.append(set(np.random.choice(n_classes, size, replace=False)))

        y_true = np.random.randint(0, n_classes, n_samples)

        zones = classify_zones(prediction_sets, y_true)

        # Should complete without error and have valid zone values
        assert len(zones) == n_samples
        valid_zones = {"safe", "uncertain", "problematic", "unclassified"}
        assert all(z in valid_zones for z in zones)
