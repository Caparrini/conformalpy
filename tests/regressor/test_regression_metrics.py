# File: tests/regressor/test_regression_metrics.py
"""
Tests for regression evaluation metrics.

These tests verify:
- interval_coverage_score: proportion of true values in intervals
- average_interval_width: mean interval width
- interval_width_score: alias for average_interval_width
- winkler_score: penalized interval scoring
"""

import numpy as np
import pytest

# =============================================================================
# Test: interval_coverage_score
# =============================================================================


class TestIntervalCoverageScore:
    """Tests for interval_coverage_score function."""

    def test_perfect_coverage(self):
        """All values within intervals should give 1.0."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        intervals = np.array(
            [
                [0.5, 1.5],
                [1.5, 2.5],
                [2.5, 3.5],
                [3.5, 4.5],
                [4.5, 5.5],
            ]
        )

        score = interval_coverage_score(y_true, intervals)
        assert score == 1.0

    def test_zero_coverage(self):
        """No values within intervals should give 0.0."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([0.0, 0.0, 0.0])
        intervals = np.array(
            [
                [10.0, 20.0],
                [10.0, 20.0],
                [10.0, 20.0],
            ]
        )

        score = interval_coverage_score(y_true, intervals)
        assert score == 0.0

    def test_partial_coverage(self):
        """Some values within intervals should give correct proportion."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0, 2.0, 10.0, 4.0])  # 3 of 4 covered
        intervals = np.array(
            [
                [0.5, 1.5],
                [1.5, 2.5],
                [0.5, 5.5],  # 10.0 is outside
                [3.5, 4.5],
            ]
        )

        score = interval_coverage_score(y_true, intervals)
        assert score == 0.75

    def test_boundary_values(self):
        """Values on interval boundaries should be covered."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0, 2.0])  # exactly on boundaries
        intervals = np.array(
            [
                [1.0, 2.0],  # lower bound
                [1.0, 2.0],  # upper bound
            ]
        )

        score = interval_coverage_score(y_true, intervals)
        assert score == 1.0

    def test_return_type(self):
        """Should return float."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0])
        intervals = np.array([[0.0, 2.0]])

        score = interval_coverage_score(y_true, intervals)
        assert isinstance(score, float)


# =============================================================================
# Test: average_interval_width
# =============================================================================


class TestAverageIntervalWidth:
    """Tests for average_interval_width function."""

    def test_uniform_widths(self):
        """All same width intervals should return that width."""
        from conformalpy.evaluation.regression_metrics import average_interval_width

        intervals = np.array(
            [
                [0.0, 2.0],
                [1.0, 3.0],
                [5.0, 7.0],
            ]
        )

        width = average_interval_width(intervals)
        assert width == 2.0

    def test_varying_widths(self):
        """Should return mean of widths."""
        from conformalpy.evaluation.regression_metrics import average_interval_width

        intervals = np.array(
            [
                [0.0, 1.0],  # width = 1
                [0.0, 3.0],  # width = 3
                [0.0, 2.0],  # width = 2
            ]
        )

        width = average_interval_width(intervals)
        assert width == 2.0  # (1 + 3 + 2) / 3

    def test_zero_width(self):
        """Zero-width intervals should contribute 0."""
        from conformalpy.evaluation.regression_metrics import average_interval_width

        intervals = np.array(
            [
                [1.0, 1.0],  # width = 0
                [0.0, 2.0],  # width = 2
            ]
        )

        width = average_interval_width(intervals)
        assert width == 1.0  # (0 + 2) / 2

    def test_return_type(self):
        """Should return float."""
        from conformalpy.evaluation.regression_metrics import average_interval_width

        intervals = np.array([[0.0, 1.0]])

        width = average_interval_width(intervals)
        assert isinstance(width, float)


# =============================================================================
# Test: interval_width_score alias
# =============================================================================


class TestIntervalWidthScore:
    """Tests for interval_width_score alias."""

    def test_alias_equals_average_interval_width(self):
        """interval_width_score should be alias for average_interval_width."""
        from conformalpy.evaluation.regression_metrics import (
            average_interval_width,
            interval_width_score,
        )

        intervals = np.array(
            [
                [0.0, 1.0],
                [0.0, 3.0],
                [0.0, 2.0],
            ]
        )

        assert interval_width_score(intervals) == average_interval_width(intervals)


# =============================================================================
# Test: winkler_score
# =============================================================================


class TestWinklerScore:
    """Tests for winkler_score function."""

    def test_all_covered_only_width_penalty(self):
        """When all covered, score equals mean width."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([1.0, 2.0, 3.0])
        intervals = np.array(
            [
                [0.0, 2.0],  # width = 2, covers 1.0
                [1.0, 3.0],  # width = 2, covers 2.0
                [2.0, 4.0],  # width = 2, covers 3.0
            ]
        )

        score = winkler_score(y_true, intervals, alpha=0.1)
        # When all covered: score = mean width = 2.0
        assert score == 2.0

    def test_below_interval_penalty(self):
        """Values below interval should incur penalty."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([0.0])  # below interval
        intervals = np.array([[1.0, 2.0]])  # width = 1

        # Penalty = (2/alpha) * (lower - y) = (2/0.1) * (1.0 - 0.0) = 20
        # Score = width + penalty = 1 + 20 = 21
        score = winkler_score(y_true, intervals, alpha=0.1)
        assert score == 21.0

    def test_above_interval_penalty(self):
        """Values above interval should incur penalty."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([3.0])  # above interval
        intervals = np.array([[0.0, 2.0]])  # width = 2

        # Penalty = (2/alpha) * (y - upper) = (2/0.1) * (3.0 - 2.0) = 20
        # Score = width + penalty = 2 + 20 = 22
        score = winkler_score(y_true, intervals, alpha=0.1)
        assert score == 22.0

    def test_alpha_affects_penalty(self):
        """Higher alpha should mean lower penalty."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([3.0])  # above interval
        intervals = np.array([[0.0, 2.0]])

        score_low_alpha = winkler_score(y_true, intervals, alpha=0.05)
        score_high_alpha = winkler_score(y_true, intervals, alpha=0.20)

        assert score_low_alpha > score_high_alpha

    def test_mixed_coverage(self):
        """Mixed covered and uncovered should compute correctly."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([1.5, 3.0])
        intervals = np.array(
            [
                [1.0, 2.0],  # width=1, covered
                [1.0, 2.0],  # width=1, above by 1.0
            ]
        )

        # Sample 1: 1 (just width)
        # Sample 2: 1 + (2/0.1)*1 = 1 + 20 = 21
        # Mean = (1 + 21) / 2 = 11
        score = winkler_score(y_true, intervals, alpha=0.1)
        assert score == 11.0

    def test_return_type(self):
        """Should return float."""
        from conformalpy.evaluation.regression_metrics import winkler_score

        y_true = np.array([1.0])
        intervals = np.array([[0.0, 2.0]])

        score = winkler_score(y_true, intervals, alpha=0.1)
        assert isinstance(score, float)


# =============================================================================
# Test: regression_summary
# =============================================================================


class TestRegressionSummary:
    """Tests for regression_summary function."""

    def test_returns_all_keys(self):
        """Should return dict with all expected keys."""
        from conformalpy.evaluation.regression_metrics import regression_summary

        y_true = np.array([1.0, 2.0, 3.0])
        intervals = np.array(
            [
                [0.5, 1.5],
                [1.5, 2.5],
                [2.5, 3.5],
            ]
        )

        summary = regression_summary(y_true, intervals, alpha=0.1)

        assert "coverage" in summary
        assert "avg_width" in summary
        assert "winkler" in summary
        assert "n_samples" in summary

    def test_correct_values(self):
        """Should compute correct metric values."""
        from conformalpy.evaluation.regression_metrics import regression_summary

        y_true = np.array([1.0, 2.0, 3.0])
        intervals = np.array(
            [
                [0.5, 1.5],  # width=1, covers 1.0
                [1.5, 2.5],  # width=1, covers 2.0
                [2.5, 3.5],  # width=1, covers 3.0
            ]
        )

        summary = regression_summary(y_true, intervals, alpha=0.1)

        assert summary["coverage"] == 1.0
        assert summary["avg_width"] == 1.0
        assert summary["winkler"] == 1.0  # all covered, width=1
        assert summary["n_samples"] == 3


# =============================================================================
# Test: Input validation
# =============================================================================


class TestInputValidation:
    """Tests for input validation."""

    def test_mismatched_lengths(self):
        """Should raise error for mismatched y and intervals."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0, 2.0, 3.0])
        intervals = np.array([[0.0, 2.0], [1.0, 3.0]])  # only 2 intervals

        with pytest.raises(ValueError):
            interval_coverage_score(y_true, intervals)

    def test_wrong_interval_shape(self):
        """Should raise error for intervals not (n, 2)."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = np.array([1.0, 2.0])
        intervals = np.array([[0.0, 1.0, 2.0]])  # 3 columns, not 2

        with pytest.raises(ValueError):
            interval_coverage_score(y_true, intervals)

    def test_accepts_lists(self):
        """Should accept lists and convert to arrays."""
        from conformalpy.evaluation.regression_metrics import interval_coverage_score

        y_true = [1.0, 2.0]
        intervals = [[0.5, 1.5], [1.5, 2.5]]

        score = interval_coverage_score(y_true, intervals)
        assert score == 1.0
