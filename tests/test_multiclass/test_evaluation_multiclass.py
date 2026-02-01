# File: tests/test_multiclass/test_evaluation_multiclass.py
"""
Tests for evaluation metrics with multiclass (K > 2) data.

These tests verify that evaluation metrics work correctly for multiclass
problems while maintaining backward compatibility with binary.
"""
import numpy as np
import pytest

from conformalpy.evaluation import (
    coverage_score,
    average_set_size,
    one_class_correct_score,
    one_class_incorrect_score,
    two_class_sets_score,
    empty_sets_score,
    class_conditional_coverage,
    worst_class_coverage,
    coverage_gap,
    class_conditional_set_size,
    size_stratified_coverage,
    conformal_classification_summary,
    conditional_coverage_summary,
    classification_coverage_report,
)


# =============================================================================
# Test: Basic Metrics Work for Multiclass
# =============================================================================


class TestCoverageScoreMulticlass:
    """Tests for coverage_score with multiclass data."""

    def test_coverage_all_correct_5class(self):
        """Coverage should be 1.0 when all sets contain true label."""
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        coverage = coverage_score(prediction_sets, y_true)

        assert coverage == 1.0

    def test_coverage_all_incorrect_5class(self):
        """Coverage should be 0.0 when no sets contain true label."""
        prediction_sets = [{1}, {0}, {0}, {0}, {0}]
        y_true = np.array([0, 1, 2, 3, 4])

        coverage = coverage_score(prediction_sets, y_true)

        assert coverage == 0.0

    def test_coverage_mixed_5class(self):
        """Coverage should be correct for mixed outcomes."""
        prediction_sets = [
            {0},        # Covered (y=0)
            {1, 2},     # Covered (y=1)
            {0, 1},     # Not covered (y=2)
            {3},        # Covered (y=3)
            {0, 4},     # Covered (y=4)
        ]
        y_true = np.array([0, 1, 2, 3, 4])

        coverage = coverage_score(prediction_sets, y_true)

        # 4 out of 5 covered
        assert coverage == 0.8

    def test_coverage_with_full_sets(self):
        """Full sets should always contribute to coverage."""
        full_set = {0, 1, 2, 3, 4}
        prediction_sets = [full_set.copy() for _ in range(5)]
        y_true = np.array([0, 1, 2, 3, 4])

        coverage = coverage_score(prediction_sets, y_true)

        assert coverage == 1.0

    def test_coverage_with_empty_sets(self):
        """Empty sets should not contribute to coverage."""
        prediction_sets = [set(), set(), set()]
        y_true = np.array([0, 1, 2])

        coverage = coverage_score(prediction_sets, y_true)

        assert coverage == 0.0


class TestAverageSetSizeMulticlass:
    """Tests for average_set_size with multiclass data."""

    def test_average_set_size_singletons(self):
        """Average size should be 1.0 for all singletons."""
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]

        avg_size = average_set_size(prediction_sets)

        assert avg_size == 1.0

    def test_average_set_size_mixed(self):
        """Average size should be correct for mixed set sizes."""
        prediction_sets = [
            {0},            # size 1
            {1, 2},         # size 2
            {0, 1, 2},      # size 3
            {0, 1, 2, 3},   # size 4
            {0, 1, 2, 3, 4}, # size 5
        ]

        avg_size = average_set_size(prediction_sets)

        # (1 + 2 + 3 + 4 + 5) / 5 = 3.0
        assert avg_size == 3.0

    def test_average_set_size_with_empty(self):
        """Average size should account for empty sets."""
        prediction_sets = [set(), {0}, {0, 1}]

        avg_size = average_set_size(prediction_sets)

        # (0 + 1 + 2) / 3 = 1.0
        assert avg_size == 1.0


class TestSetCompositionMetricsMulticlass:
    """Tests for set composition metrics with multiclass data."""

    def test_one_class_correct_multiclass(self):
        """SC rate should count only singletons with correct class."""
        prediction_sets = [
            {0},        # SC (y=0)
            {1},        # SC (y=1)
            {2},        # SI (y=3)
            {0, 1},     # Not singleton
            {4},        # SC (y=4)
        ]
        y_true = np.array([0, 1, 3, 2, 4])

        sc_rate = one_class_correct_score(prediction_sets, y_true)

        # 3 SC out of 5
        assert sc_rate == 0.6

    def test_one_class_incorrect_multiclass(self):
        """SI rate should count only singletons with wrong class."""
        prediction_sets = [
            {1},        # SI (y=0)
            {0},        # SI (y=1)
            {2},        # SC (y=2)
            {0, 1},     # Not singleton
            set(),      # Empty
        ]
        y_true = np.array([0, 1, 2, 3, 4])

        si_rate = one_class_incorrect_score(prediction_sets, y_true)

        # 2 SI out of 5
        assert si_rate == 0.4

    def test_empty_sets_multiclass(self):
        """Empty set rate should work for multiclass."""
        prediction_sets = [
            set(),      # Empty
            {1},        # Not empty
            set(),      # Empty
            {0, 1, 2},  # Not empty
            set(),      # Empty
        ]
        y_true = np.array([0, 1, 2, 3, 4])

        empty_rate = empty_sets_score(prediction_sets)

        # 3 empty out of 5
        assert empty_rate == 0.6

    def test_two_class_sets_multiclass(self):
        """Two-class set rate should count size-2 sets."""
        prediction_sets = [
            {0},            # size 1
            {1, 2},         # size 2
            {0, 3},         # size 2
            {0, 1, 2},      # size 3
            {4},            # size 1
        ]

        two_class_rate = two_class_sets_score(prediction_sets)

        # 2 two-class sets out of 5
        assert two_class_rate == 0.4


# =============================================================================
# Test: Class-Conditional Metrics for Multiclass
# =============================================================================


class TestClassConditionalCoverageMulticlass:
    """Tests for class_conditional_coverage with multiclass data."""

    def test_per_class_coverage_5class(self):
        """Should compute coverage per class for 5-class problem."""
        prediction_sets = [
            # Class 0 samples (indices 0, 1)
            {0},        # Covered
            {1},        # Not covered
            # Class 1 samples (indices 2, 3)
            {1},        # Covered
            {1, 2},     # Covered
            # Class 2 samples (indices 4, 5)
            {2},        # Covered
            {2},        # Covered
            # Class 3 samples (indices 6, 7)
            {0},        # Not covered
            {0},        # Not covered
            # Class 4 samples (indices 8, 9)
            {4},        # Covered
            {0, 4},     # Covered
        ]
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

        class_cov = class_conditional_coverage(prediction_sets, y_true)

        assert class_cov[0] == 0.5  # 1/2 for class 0
        assert class_cov[1] == 1.0  # 2/2 for class 1
        assert class_cov[2] == 1.0  # 2/2 for class 2
        assert class_cov[3] == 0.0  # 0/2 for class 3
        assert class_cov[4] == 1.0  # 2/2 for class 4

    def test_coverage_all_classes_present(self):
        """Should include all classes in output."""
        prediction_sets = [{0}, {1}, {2}]
        y_true = np.array([0, 1, 2])

        class_cov = class_conditional_coverage(prediction_sets, y_true)

        assert set(class_cov.keys()) == {0, 1, 2}


class TestWorstClassCoverageMulticlass:
    """Tests for worst_class_coverage with multiclass data."""

    def test_worst_class_5class(self):
        """Should return minimum coverage across all classes."""
        prediction_sets = [
            {0}, {0},     # Class 0: 2/2 = 1.0
            {1}, {0},     # Class 1: 1/2 = 0.5
            {2}, {2},     # Class 2: 2/2 = 1.0
            {0}, {3},     # Class 3: 1/2 = 0.5
            {4}, {4},     # Class 4: 2/2 = 1.0
        ]
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

        worst_cov = worst_class_coverage(prediction_sets, y_true)

        assert worst_cov == 0.5

    def test_worst_class_all_perfect(self):
        """Should return 1.0 when all classes have perfect coverage."""
        prediction_sets = [{i} for i in range(5)]
        y_true = np.array([0, 1, 2, 3, 4])

        worst_cov = worst_class_coverage(prediction_sets, y_true)

        assert worst_cov == 1.0


class TestCoverageGapMulticlass:
    """Tests for coverage_gap with multiclass data."""

    def test_coverage_gap_5class(self):
        """Should return max - min coverage."""
        prediction_sets = [
            {0}, {0},     # Class 0: 2/2 = 1.0
            {1}, {0},     # Class 1: 1/2 = 0.5
            {0}, {0},     # Class 2: 0/2 = 0.0 (worst)
            {3}, {3},     # Class 3: 2/2 = 1.0 (best)
            {4}, {0},     # Class 4: 1/2 = 0.5
        ]
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

        gap = coverage_gap(prediction_sets, y_true)

        # 1.0 - 0.0 = 1.0
        assert gap == 1.0

    def test_coverage_gap_all_equal(self):
        """Should return 0.0 when all classes have equal coverage."""
        prediction_sets = [{i} for i in range(5)]
        y_true = np.array([0, 1, 2, 3, 4])

        gap = coverage_gap(prediction_sets, y_true)

        assert gap == 0.0


class TestClassConditionalSetSizeMulticlass:
    """Tests for class_conditional_set_size with multiclass data."""

    def test_set_size_per_class(self):
        """Should compute average set size per class."""
        prediction_sets = [
            {0},            # Class 0: size 1
            {0, 1},         # Class 0: size 2
            {1},            # Class 1: size 1
            {1},            # Class 1: size 1
            {0, 1, 2, 3, 4}, # Class 2: size 5
        ]
        y_true = np.array([0, 0, 1, 1, 2])

        class_sizes = class_conditional_set_size(prediction_sets, y_true)

        assert class_sizes[0] == 1.5  # (1 + 2) / 2
        assert class_sizes[1] == 1.0  # (1 + 1) / 2
        assert class_sizes[2] == 5.0  # 5 / 1


class TestSizeStratifiedCoverageMulticlass:
    """Tests for size_stratified_coverage with multiclass data."""

    def test_coverage_by_set_size(self):
        """Should compute coverage stratified by set size."""
        prediction_sets = [
            {0},            # Size 1, covered (y=0)
            {1},            # Size 1, not covered (y=2)
            {0, 1},         # Size 2, covered (y=1)
            {2, 3},         # Size 2, covered (y=3)
            {0, 1, 2, 3, 4}, # Size 5, covered (y=4)
        ]
        y_true = np.array([0, 2, 1, 3, 4])

        size_cov = size_stratified_coverage(prediction_sets, y_true)

        assert size_cov[1] == 0.5  # 1/2 singletons covered
        assert size_cov[2] == 1.0  # 2/2 pairs covered
        assert size_cov[5] == 1.0  # 1/1 full sets covered


# =============================================================================
# Test: Summary Functions for Multiclass
# =============================================================================


class TestConformalClassificationSummaryMulticlass:
    """Tests for conformal_classification_summary with multiclass data."""

    def test_summary_contains_all_metrics(self):
        """Summary should include all standard metrics."""
        prediction_sets = [{0}, {1}, {0, 1}, {2, 3}, set()]
        y_true = np.array([0, 0, 0, 3, 4])

        summary = conformal_classification_summary(prediction_sets, y_true)

        assert "coverage" in summary
        assert "avg_set_size" in summary
        assert "one_class_correct" in summary
        assert "one_class_incorrect" in summary
        assert "two_class_sets" in summary
        assert "empty_sets" in summary

    def test_summary_with_class_coverage(self):
        """Summary should include class coverage when requested."""
        prediction_sets = [{0}, {1}, {2}]
        y_true = np.array([0, 1, 2])

        summary = conformal_classification_summary(
            prediction_sets, y_true, include_class_coverage=True
        )

        assert "class_coverage" in summary
        assert set(summary["class_coverage"].keys()) == {0, 1, 2}


class TestConditionalCoverageSummaryMulticlass:
    """Tests for conditional_coverage_summary with multiclass data."""

    def test_summary_contains_all_conditional_metrics(self):
        """Summary should include all conditional metrics."""
        prediction_sets = [{0}, {1}, {0, 1}, {2, 3}, set()]
        y_true = np.array([0, 0, 0, 3, 4])

        summary = conditional_coverage_summary(prediction_sets, y_true)

        assert "marginal_coverage" in summary
        assert "class_coverage" in summary
        assert "worst_class_coverage" in summary
        assert "coverage_gap" in summary
        assert "class_set_size" in summary
        assert "size_stratified_coverage" in summary


# =============================================================================
# Test: Coverage Report for Multiclass
# =============================================================================


class TestClassificationCoverageReportMulticlass:
    """Tests for classification_coverage_report with multiclass data."""

    def test_report_includes_all_classes(self):
        """Report should include all classes in output."""
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        report = classification_coverage_report(
            prediction_sets, y_true, output_dict=True
        )

        for i in range(5):
            assert f"class {i}" in report

    def test_report_dict_structure(self):
        """Report dict should have expected structure."""
        prediction_sets = [{0}, {1}, {2}]
        y_true = np.array([0, 1, 2])

        report = classification_coverage_report(
            prediction_sets, y_true, output_dict=True
        )

        # Check structure
        assert "class 0" in report
        assert "coverage" in report["class 0"]
        assert "n_samples" in report["class 0"]
        assert "deviation" in report["class 0"]

        # Check aggregate keys
        assert "macro avg" in report
        assert "weighted avg" in report
        assert "marginal" in report
        assert "target_coverage" in report
        assert "worst_class_coverage" in report

    def test_report_text_format(self):
        """Report string should be well-formatted."""
        prediction_sets = [{0}, {1}, {2}]
        y_true = np.array([0, 1, 2])

        report = classification_coverage_report(prediction_sets, y_true)

        assert isinstance(report, str)
        assert "coverage" in report
        assert "class 0" in report
        assert "macro avg" in report
        assert "target:" in report


# =============================================================================
# Test: Efficiency Score (New Multiclass Metric)
# =============================================================================


class TestEfficiencyScoreMulticlass:
    """Tests for efficiency_score metric (to be implemented)."""

    def test_efficiency_perfect_singletons(self):
        """Efficiency should be 1.0 for all singleton predictions."""
        try:
            from conformalpy.evaluation import efficiency_score
        except ImportError:
            pytest.skip("efficiency_score not yet implemented")

        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        n_classes = 5

        efficiency = efficiency_score(prediction_sets, n_classes=n_classes)

        assert efficiency == 1.0

    def test_efficiency_full_sets(self):
        """Efficiency should be 1/K for all full sets."""
        try:
            from conformalpy.evaluation import efficiency_score
        except ImportError:
            pytest.skip("efficiency_score not yet implemented")

        n_classes = 5
        full_set = set(range(n_classes))
        prediction_sets = [full_set.copy() for _ in range(10)]

        efficiency = efficiency_score(prediction_sets, n_classes=n_classes)

        # Efficiency = 1/K = 0.2
        assert efficiency == pytest.approx(1.0 / n_classes)

    def test_efficiency_mixed_sets(self):
        """Efficiency should be correct for mixed set sizes."""
        try:
            from conformalpy.evaluation import efficiency_score
        except ImportError:
            pytest.skip("efficiency_score not yet implemented")

        n_classes = 5
        prediction_sets = [
            {0},            # efficiency = 1.0
            {0, 1},         # efficiency = 1/2 = 0.5
            {0, 1, 2, 3, 4}, # efficiency = 1/5 = 0.2
        ]

        efficiency = efficiency_score(prediction_sets, n_classes=n_classes)

        # Average: (1.0 + 0.5 + 0.2) / 3 = 0.567
        expected = (1.0 + 0.5 + 0.2) / 3
        assert efficiency == pytest.approx(expected, rel=1e-3)


# =============================================================================
# Test: Backward Compatibility with Binary
# =============================================================================


class TestBackwardCompatibilityBinaryEvaluation:
    """Tests ensuring binary classification evaluation still works."""

    def test_coverage_score_binary(self):
        """Coverage should work for binary classification."""
        prediction_sets = [{0}, {1}, {0, 1}, set()]
        y_true = np.array([0, 0, 1, 0])

        coverage = coverage_score(prediction_sets, y_true)

        # {0} covers 0, {1} not cover 0, {0,1} covers 1, {} not cover 0
        # Covered: [True, False, True, False] = 2/4 = 0.5
        assert coverage == 0.5

    def test_binary_summary(self):
        """Summary should work for binary classification."""
        prediction_sets = [{0}, {1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1])

        summary = conformal_classification_summary(prediction_sets, y_true)

        assert summary["coverage"] == 0.5  # {0} and {0,1} cover their labels
        assert summary["one_class_correct"] == 0.25  # Only {0} is SC
        assert summary["one_class_incorrect"] == 0.25  # Only {1} is SI
        assert summary["two_class_sets"] == 0.25  # Only {0,1}
        assert summary["empty_sets"] == 0.25  # Only set()


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCasesEvaluation:
    """Tests for edge cases in evaluation metrics."""

    def test_single_sample_coverage(self):
        """Should handle single sample."""
        prediction_sets = [{0}]
        y_true = np.array([0])

        coverage = coverage_score(prediction_sets, y_true)

        assert coverage == 1.0

    def test_many_classes(self):
        """Should handle many classes (10+)."""
        n_classes = 10
        prediction_sets = [{i} for i in range(n_classes)]
        y_true = np.arange(n_classes)

        coverage = coverage_score(prediction_sets, y_true)
        class_cov = class_conditional_coverage(prediction_sets, y_true)

        assert coverage == 1.0
        assert len(class_cov) == n_classes

    def test_imbalanced_classes(self):
        """Should handle imbalanced class distribution."""
        # Class 0: 8 samples, Class 1: 2 samples
        prediction_sets = [{0}] * 8 + [{1}] * 2
        y_true = np.array([0] * 8 + [1] * 2)

        coverage = coverage_score(prediction_sets, y_true)
        class_cov = class_conditional_coverage(prediction_sets, y_true)

        assert coverage == 1.0
        assert class_cov[0] == 1.0
        assert class_cov[1] == 1.0

    def test_class_not_in_any_set(self):
        """Should handle class never appearing in prediction sets."""
        prediction_sets = [{0}, {0}, {0}]
        y_true = np.array([0, 1, 2])

        coverage = coverage_score(prediction_sets, y_true)

        # Only class 0 is covered
        assert coverage == pytest.approx(1/3)
