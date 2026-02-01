# File: tests/framework/test_regression_zones.py
"""
Tests for regression operational framework.

Zone classification for regression intervals:
- Narrow: High confidence (small relative width)
- Medium: Moderate confidence
- Wide: Low confidence (large relative width)
"""
import numpy as np
import pytest


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_intervals():
    """Sample prediction intervals with varying widths."""
    # Create intervals with different widths
    predictions = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    widths = np.array([1.0, 4.0, 3.0, 10.0, 2.5])

    lower = predictions - widths / 2
    upper = predictions + widths / 2

    return np.column_stack([lower, upper])


@pytest.fixture
def sample_y_true():
    """Sample true values."""
    return np.array([10.5, 19.0, 35.0, 42.0, 50.0])


# =============================================================================
# Test: classify_regression_zones
# =============================================================================


class TestClassifyRegressionZones:
    """Tests for classify_regression_zones function."""

    def test_returns_array(self, sample_intervals):
        """Should return array of zone labels."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        zones = classify_regression_zones(sample_intervals)

        assert isinstance(zones, np.ndarray)
        assert len(zones) == len(sample_intervals)

    def test_default_thresholds(self, sample_intervals):
        """Should classify using default thresholds."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        zones = classify_regression_zones(sample_intervals)

        # Should have zone labels
        assert all(z in ['narrow', 'medium', 'wide'] for z in zones)

    def test_custom_thresholds(self, sample_intervals):
        """Should accept custom width thresholds."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        zones = classify_regression_zones(
            sample_intervals,
            narrow_threshold=2.0,
            wide_threshold=5.0
        )

        # With these thresholds on widths [1, 4, 3, 10, 2.5]:
        # narrow (<= 2): indices 0
        # wide (> 5): index 3
        # medium: indices 1, 2, 4
        assert zones[0] == 'narrow'
        assert zones[3] == 'wide'

    def test_relative_width_mode(self, sample_intervals):
        """Should support relative width mode (width / |prediction|)."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        zones = classify_regression_zones(
            sample_intervals,
            mode='relative',
            narrow_threshold=0.1,
            wide_threshold=0.2
        )

        assert isinstance(zones, np.ndarray)

    def test_percentile_mode(self, sample_intervals):
        """Should support percentile-based thresholds."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        zones = classify_regression_zones(
            sample_intervals,
            mode='percentile',
            narrow_threshold=33,  # Bottom 33% are narrow
            wide_threshold=67     # Top 33% are wide
        )

        # Should have roughly equal distribution
        assert 'narrow' in zones
        assert 'wide' in zones


# =============================================================================
# Test: regression_zone_summary
# =============================================================================


class TestRegressionZoneSummary:
    """Tests for regression_zone_summary function."""

    def test_returns_dict(self, sample_intervals, sample_y_true):
        """Should return dictionary with summary stats."""
        from conformalpy.framework.regression_zones import regression_zone_summary

        summary = regression_zone_summary(sample_intervals, sample_y_true)

        assert isinstance(summary, dict)

    def test_contains_proportions(self, sample_intervals, sample_y_true):
        """Should contain zone proportions."""
        from conformalpy.framework.regression_zones import regression_zone_summary

        summary = regression_zone_summary(sample_intervals, sample_y_true)

        assert 'proportions' in summary
        assert sum(summary['proportions'].values()) == pytest.approx(1.0)

    def test_contains_coverage_by_zone(self, sample_intervals, sample_y_true):
        """Should contain coverage for each zone."""
        from conformalpy.framework.regression_zones import regression_zone_summary

        summary = regression_zone_summary(sample_intervals, sample_y_true)

        assert 'coverage_by_zone' in summary

    def test_contains_avg_width_by_zone(self, sample_intervals, sample_y_true):
        """Should contain average width for each zone."""
        from conformalpy.framework.regression_zones import regression_zone_summary

        summary = regression_zone_summary(sample_intervals, sample_y_true)

        assert 'avg_width_by_zone' in summary

    def test_overall_stats(self, sample_intervals, sample_y_true):
        """Should contain overall statistics."""
        from conformalpy.framework.regression_zones import regression_zone_summary

        summary = regression_zone_summary(sample_intervals, sample_y_true)

        assert 'overall_coverage' in summary
        assert 'overall_avg_width' in summary
        assert 'n_samples' in summary


# =============================================================================
# Test: interval_confidence_score
# =============================================================================


class TestIntervalConfidenceScore:
    """Tests for interval_confidence_score function."""

    def test_returns_array(self, sample_intervals):
        """Should return confidence scores for each interval."""
        from conformalpy.framework.regression_zones import interval_confidence_score

        scores = interval_confidence_score(sample_intervals)

        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(sample_intervals)

    def test_narrow_intervals_higher_confidence(self, sample_intervals):
        """Narrower intervals should have higher confidence."""
        from conformalpy.framework.regression_zones import interval_confidence_score

        scores = interval_confidence_score(sample_intervals)

        widths = sample_intervals[:, 1] - sample_intervals[:, 0]
        # Narrowest (idx 0, width=1) should have highest confidence
        # Widest (idx 3, width=10) should have lowest confidence
        assert scores[0] > scores[3]

    def test_scores_bounded(self, sample_intervals):
        """Scores should be in [0, 1]."""
        from conformalpy.framework.regression_zones import interval_confidence_score

        scores = interval_confidence_score(sample_intervals)

        assert np.all(scores >= 0)
        assert np.all(scores <= 1)


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_sample(self):
        """Should handle single sample."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        intervals = np.array([[0.0, 2.0]])
        zones = classify_regression_zones(intervals)

        assert len(zones) == 1

    def test_all_same_width(self):
        """Should handle all same width intervals."""
        from conformalpy.framework.regression_zones import classify_regression_zones

        intervals = np.array([
            [0.0, 2.0],
            [1.0, 3.0],
            [2.0, 4.0],
        ])  # All width = 2

        zones = classify_regression_zones(intervals, mode='percentile')
        # Should still work (all in same zone)
        assert len(zones) == 3

    def test_zero_width_intervals(self):
        """Should handle zero-width intervals."""
        from conformalpy.framework.regression_zones import interval_confidence_score

        intervals = np.array([
            [1.0, 1.0],  # Zero width
            [0.0, 2.0],
        ])

        scores = interval_confidence_score(intervals)
        # Zero width should have maximum confidence
        assert scores[0] == 1.0
