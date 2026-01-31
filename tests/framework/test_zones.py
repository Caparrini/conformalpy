"""Tests for zone classification functions."""

import numpy as np
import pytest

from conformalpy.framework import (
    Zone,
    ZoneThresholds,
    classify_sample_zone,
    classify_zones,
    classify_zones_by_threshold,
    get_zone_mask,
    zone_counts,
    zone_proportions,
    zone_summary,
)


class TestClassifySampleZone:
    """Tests for single sample zone classification."""

    def test_sc_is_safe(self):
        """SC (singleton correct) should be safe."""
        zone = classify_sample_zone({0}, 0)
        assert zone == Zone.SAFE

    def test_si_is_problematic(self):
        """SI (singleton incorrect) should be problematic."""
        zone = classify_sample_zone({1}, 0)
        assert zone == Zone.PROBLEMATIC

    def test_ts_is_uncertain(self):
        """Two-set should be uncertain."""
        zone = classify_sample_zone({0, 1}, 0)
        assert zone == Zone.UNCERTAIN

        zone = classify_sample_zone({0, 1}, 1)
        assert zone == Zone.UNCERTAIN

    def test_empty_is_unclassified(self):
        """Empty set should be unclassified."""
        zone = classify_sample_zone(set(), 0)
        assert zone == Zone.UNCLASSIFIED


class TestClassifyZones:
    """Tests for batch zone classification."""

    def test_all_zones_present(self):
        """Test with all zone types present."""
        pred_sets = [{0}, {1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 0])

        zones = classify_zones(pred_sets, y_true)

        assert zones[0] == "safe"
        assert zones[1] == "problematic"
        assert zones[2] == "uncertain"
        assert zones[3] == "unclassified"

    def test_returns_string_array(self):
        """Test that result is string array."""
        pred_sets = [{0}, {0, 1}]
        y_true = np.array([0, 0])

        zones = classify_zones(pred_sets, y_true)

        assert zones.dtype.kind == "U"


class TestClassifyZonesByThreshold:
    """Tests for threshold-based zone classification."""

    def test_safe_threshold(self):
        """Test safe zone threshold."""
        outcome_probs = {
            "SC": np.array([0.8, 0.5, 0.2]),
            "SI": np.array([0.0, 0.1, 0.3]),
            "TS0": np.array([0.1, 0.2, 0.2]),
            "TS1": np.array([0.1, 0.2, 0.3]),
        }
        thresholds = ZoneThresholds(safe_sc_min=0.7)

        zones = classify_zones_by_threshold(outcome_probs, thresholds)

        assert zones[0] == "safe"  # SC=0.8 > 0.7

    def test_uncertain_threshold(self):
        """Test uncertain zone threshold."""
        outcome_probs = {
            "SC": np.array([0.3]),
            "SI": np.array([0.1]),
            "TS0": np.array([0.3]),
            "TS1": np.array([0.3]),
        }
        thresholds = ZoneThresholds(uncertain_ts_min=0.5)

        zones = classify_zones_by_threshold(outcome_probs, thresholds)

        assert zones[0] == "uncertain"  # TS0+TS1=0.6 > 0.5


class TestZoneThresholds:
    """Tests for ZoneThresholds dataclass."""

    def test_default_values(self):
        """Test default threshold values."""
        thresholds = ZoneThresholds()

        assert thresholds.safe_sc_min == 0.7
        assert thresholds.uncertain_ts_min == 0.3
        assert thresholds.problematic_si_min == 0.1

    def test_invalid_threshold_raises_error(self):
        """Test that invalid thresholds raise error."""
        with pytest.raises(ValueError):
            ZoneThresholds(safe_sc_min=1.5)

        with pytest.raises(ValueError):
            ZoneThresholds(uncertain_ts_min=-0.1)


class TestZoneCounts:
    """Tests for zone counting."""

    def test_counts_all_zones(self):
        """Test counting all zones."""
        pred_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        counts = zone_counts(pred_sets, y_true)

        assert counts["safe"] == 1
        assert counts["problematic"] == 1
        assert counts["uncertain"] == 2
        assert counts["unclassified"] == 1

    def test_sum_equals_total(self):
        """Test that counts sum to total."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        counts = zone_counts(pred_sets, y_true)

        assert sum(counts.values()) == 3


class TestZoneProportions:
    """Tests for zone proportions."""

    def test_proportions_sum_to_one(self):
        """Test that proportions sum to 1."""
        pred_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0, 1])

        props = zone_proportions(pred_sets, y_true)

        assert abs(sum(props.values()) - 1.0) < 1e-10


class TestGetZoneMask:
    """Tests for zone mask generation."""

    def test_single_zone_mask(self):
        """Test mask for single zone."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        mask = get_zone_mask(pred_sets, y_true, "safe")

        np.testing.assert_array_equal(mask, [True, False, False])

    def test_multiple_zone_mask(self):
        """Test mask for multiple zones."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        mask = get_zone_mask(pred_sets, y_true, ["safe", "uncertain"])

        np.testing.assert_array_equal(mask, [True, False, True])


class TestZoneSummary:
    """Tests for zone summary."""

    def test_summary_keys(self):
        """Test that summary has expected keys."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        summary = zone_summary(pred_sets, y_true)

        assert "counts" in summary
        assert "proportions" in summary
        assert "coverage_per_zone" in summary

    def test_with_y_pred(self):
        """Test summary with y_pred for accuracy."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])
        y_pred = np.array([0, 1, 0])

        summary = zone_summary(pred_sets, y_true, y_pred)

        assert "accuracy_per_zone" in summary

    def test_coverage_per_zone(self):
        """Test coverage calculation per zone."""
        # Safe zone: SC, so coverage = 1
        # Problematic: SI, so coverage = 0
        # Uncertain: TS, so coverage = 1
        pred_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        summary = zone_summary(pred_sets, y_true)

        assert summary["coverage_per_zone"]["safe"] == 1.0
        assert summary["coverage_per_zone"]["problematic"] == 0.0
        assert summary["coverage_per_zone"]["uncertain"] == 1.0
