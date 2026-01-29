"""
Tests for class-conditional coverage metrics.

These tests verify the implementation of fairness-related metrics
for conformal prediction.
"""

import numpy as np
import pytest

from conformalpy.evaluation import (
    class_conditional_coverage,
    class_conditional_set_size,
    conditional_coverage_summary,
    coverage_gap,
    size_stratified_coverage,
    worst_class_coverage,
)


class TestClassConditionalCoverage:
    """Tests for class_conditional_coverage function."""

    def test_perfect_coverage_all_classes(self):
        """All classes have 100% coverage."""
        prediction_sets = [{0}, {1}, {2}, {0}, {1}, {2}]
        true_labels = [0, 1, 2, 0, 1, 2]

        result = class_conditional_coverage(prediction_sets, true_labels)

        assert result == {0: 1.0, 1: 1.0, 2: 1.0}

    def test_zero_coverage_one_class(self):
        """One class has 0% coverage."""
        prediction_sets = [{0}, {0}, {0}, {0}]  # Always predict class 0
        true_labels = [0, 0, 1, 1]  # Half are class 1

        result = class_conditional_coverage(prediction_sets, true_labels)

        assert result[0] == 1.0
        assert result[1] == 0.0

    def test_partial_coverage(self):
        """Classes have different partial coverage."""
        prediction_sets = [{0}, {1}, {0}, {0}]
        true_labels = [0, 1, 0, 1]  # Class 0: 100%, Class 1: 50%

        result = class_conditional_coverage(prediction_sets, true_labels)

        assert result[0] == 1.0
        assert result[1] == 0.5

    def test_binary_classification(self):
        """Binary classification scenario."""
        prediction_sets = [{0}, {1}, {0, 1}, {1}]
        true_labels = [0, 1, 0, 0]

        result = class_conditional_coverage(prediction_sets, true_labels)

        # Class 0: covered in positions 0, 2 (out of 0, 2, 3) = 2/3
        assert result[0] == pytest.approx(2 / 3)
        # Class 1: covered in position 1 (out of 1) = 1/1
        assert result[1] == 1.0

    def test_custom_classes(self):
        """Only compute for specified classes."""
        prediction_sets = [{0}, {1}, {2}]
        true_labels = [0, 1, 2]

        result = class_conditional_coverage(prediction_sets, true_labels, classes=[0, 2])

        assert 0 in result
        assert 2 in result
        assert 1 not in result

    def test_empty_class(self):
        """Class with no samples is skipped."""
        prediction_sets = [{0}, {0}]
        true_labels = [0, 0]

        result = class_conditional_coverage(prediction_sets, true_labels, classes=[0, 1])

        assert 0 in result
        assert 1 not in result


class TestWorstClassCoverage:
    """Tests for worst_class_coverage function."""

    def test_all_classes_same_coverage(self):
        """All classes have same coverage."""
        prediction_sets = [{0}, {1}, {2}]
        true_labels = [0, 1, 2]

        result = worst_class_coverage(prediction_sets, true_labels)

        assert result == 1.0

    def test_one_class_undercovered(self):
        """One class has lower coverage."""
        prediction_sets = [{0}, {0}, {1}, {1}]
        true_labels = [0, 0, 1, 0]  # Class 0: 2/3, Class 1: 1/1

        result = worst_class_coverage(prediction_sets, true_labels)

        assert result == pytest.approx(2 / 3)

    def test_severe_undercoverage(self):
        """Severe undercoverage scenario."""
        # Class 0: 100% coverage, Class 1: 0% coverage
        prediction_sets = [{0}] * 10
        true_labels = [0] * 5 + [1] * 5

        result = worst_class_coverage(prediction_sets, true_labels)

        assert result == 0.0

    def test_multiclass(self):
        """Multiple classes with varying coverage."""
        prediction_sets = [{0}, {1}, {2}, {0}, {1}, {0}]
        true_labels = [0, 1, 0, 0, 1, 2]  # Class 0: 2/3, Class 1: 2/2, Class 2: 0/1

        result = worst_class_coverage(prediction_sets, true_labels)

        assert result == 0.0  # Class 2 has 0% coverage


class TestCoverageGap:
    """Tests for coverage_gap function."""

    def test_no_gap(self):
        """All classes have same coverage."""
        prediction_sets = [{0}, {1}, {2}]
        true_labels = [0, 1, 2]

        result = coverage_gap(prediction_sets, true_labels)

        assert result == 0.0

    def test_maximum_gap(self):
        """Maximum possible gap (100% vs 0%)."""
        prediction_sets = [{0}] * 4
        true_labels = [0, 0, 1, 1]

        result = coverage_gap(prediction_sets, true_labels)

        assert result == 1.0

    def test_partial_gap(self):
        """Partial coverage gap."""
        # Class 0: 100%, Class 1: 50%
        prediction_sets = [{0}, {1}, {0}, {0}]
        true_labels = [0, 1, 0, 1]

        result = coverage_gap(prediction_sets, true_labels)

        assert result == 0.5

    def test_three_classes_gap(self):
        """Three classes with different coverages."""
        # Class 0: 100%, Class 1: 50%, Class 2: 0%
        prediction_sets = [{0}, {0}, {1}, {1}, {0}, {0}]
        true_labels = [0, 0, 1, 2, 2, 2]

        result = coverage_gap(prediction_sets, true_labels)

        # Max: 100%, Min: 0%
        assert result == 1.0


class TestSizeStratifiedCoverage:
    """Tests for size_stratified_coverage function."""

    def test_all_singletons(self):
        """All prediction sets are singletons."""
        prediction_sets = [{0}, {1}, {0}]
        true_labels = [0, 1, 1]

        result = size_stratified_coverage(prediction_sets, true_labels)

        assert result == {1: pytest.approx(2 / 3)}

    def test_mixed_sizes(self):
        """Mix of singleton and pair sets."""
        prediction_sets = [{0}, {0}, {0, 1}, {0, 1}]
        true_labels = [0, 1, 0, 1]

        result = size_stratified_coverage(prediction_sets, true_labels)

        assert result[1] == 0.5  # Singletons: 1/2 covered
        assert result[2] == 1.0  # Pairs: 2/2 covered

    def test_empty_sets_included(self):
        """Empty sets have 0% coverage by definition."""
        prediction_sets = [set(), set(), {0}]
        true_labels = [0, 1, 0]

        result = size_stratified_coverage(prediction_sets, true_labels)

        assert result[0] == 0.0  # Empty sets never cover
        assert result[1] == 1.0

    def test_various_sizes(self):
        """Various set sizes."""
        prediction_sets = [{0}, {0, 1}, {0, 1, 2}, set()]
        true_labels = [0, 1, 2, 0]

        result = size_stratified_coverage(prediction_sets, true_labels)

        assert 0 in result
        assert 1 in result
        assert 2 in result
        assert 3 in result


class TestClassConditionalSetSize:
    """Tests for class_conditional_set_size function."""

    def test_equal_set_sizes(self):
        """All classes have same average set size."""
        prediction_sets = [{0}, {1}, {0}, {1}]
        true_labels = [0, 1, 0, 1]

        result = class_conditional_set_size(prediction_sets, true_labels)

        assert result[0] == 1.0
        assert result[1] == 1.0

    def test_different_set_sizes(self):
        """Different classes have different set sizes."""
        prediction_sets = [{0}, {0, 1}, {0}, {0, 1}]
        true_labels = [0, 1, 0, 1]

        result = class_conditional_set_size(prediction_sets, true_labels)

        assert result[0] == 1.0  # Class 0 samples have singleton sets
        assert result[1] == 2.0  # Class 1 samples have pair sets

    def test_multiclass(self):
        """Multiclass with varying set sizes."""
        prediction_sets = [{0}, {0, 1}, {0, 1, 2}]
        true_labels = [0, 1, 2]

        result = class_conditional_set_size(prediction_sets, true_labels)

        assert result[0] == 1.0
        assert result[1] == 2.0
        assert result[2] == 3.0


class TestConditionalCoverageSummary:
    """Tests for conditional_coverage_summary function."""

    def test_summary_keys(self):
        """Summary contains all expected keys."""
        prediction_sets = [{0}, {1}, {0, 1}]
        true_labels = [0, 1, 0]

        result = conditional_coverage_summary(prediction_sets, true_labels)

        expected_keys = {
            "marginal_coverage",
            "class_coverage",
            "worst_class_coverage",
            "coverage_gap",
            "class_set_size",
            "size_stratified_coverage",
        }
        assert expected_keys == set(result.keys())

    def test_summary_values_types(self):
        """Summary values have correct types."""
        prediction_sets = [{0}, {1}, {0, 1}]
        true_labels = [0, 1, 0]

        result = conditional_coverage_summary(prediction_sets, true_labels)

        assert isinstance(result["marginal_coverage"], float)
        assert isinstance(result["class_coverage"], dict)
        assert isinstance(result["worst_class_coverage"], float)
        assert isinstance(result["coverage_gap"], float)
        assert isinstance(result["class_set_size"], dict)
        assert isinstance(result["size_stratified_coverage"], dict)

    def test_summary_consistency(self):
        """Summary values are consistent with individual functions."""
        prediction_sets = [{0}, {1}, {0, 1}, {0}]
        true_labels = [0, 1, 0, 1]

        summary = conditional_coverage_summary(prediction_sets, true_labels)

        assert summary["worst_class_coverage"] == worst_class_coverage(
            prediction_sets, true_labels
        )
        assert summary["coverage_gap"] == coverage_gap(prediction_sets, true_labels)
        assert summary["class_coverage"] == class_conditional_coverage(
            prediction_sets, true_labels
        )


class TestEdgeCases:
    """Edge case tests for all conditional metrics."""

    def test_single_sample(self):
        """Single sample case."""
        prediction_sets = [{0}]
        true_labels = [0]

        cov = class_conditional_coverage(prediction_sets, true_labels)
        worst = worst_class_coverage(prediction_sets, true_labels)
        gap = coverage_gap(prediction_sets, true_labels)

        assert cov == {0: 1.0}
        assert worst == 1.0
        assert gap == 0.0

    def test_numpy_arrays(self):
        """Works with numpy arrays."""
        prediction_sets = [{0}, {1}, {0}]
        true_labels = np.array([0, 1, 1])

        result = class_conditional_coverage(prediction_sets, true_labels)

        assert 0 in result
        assert 1 in result

    def test_large_number_of_classes(self):
        """Many classes scenario."""
        n_classes = 100
        prediction_sets = [{i} for i in range(n_classes)]
        true_labels = list(range(n_classes))

        result = class_conditional_coverage(prediction_sets, true_labels)

        assert len(result) == n_classes
        assert all(cov == 1.0 for cov in result.values())
