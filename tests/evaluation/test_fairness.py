"""Tests for fairness evaluation metrics."""

import numpy as np
import pytest

from conformalpy.evaluation.fairness import (
    coverage_disparity,
    coverage_parity_test,
    equalized_coverage_score,
    fairness_coverage_report,
    group_conditional_coverage,
    group_conditional_set_size,
    worst_group_coverage,
)


# ============================================================================
# group_conditional_coverage
# ============================================================================


class TestGroupConditionalCoverage:
    """Tests for group_conditional_coverage."""

    def test_basic_two_groups(self):
        """Test basic coverage with two groups."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert result["A"] == 1.0  # Both covered
        assert result["B"] == 0.5  # 1 of 2 covered

    def test_returns_dict_with_group_labels(self):
        """Test that result keys match group labels."""
        prediction_sets = [[0], [1], [0]]
        y_true = np.array([0, 1, 0])
        groups = np.array(["X", "Y", "X"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert set(result.keys()) == {"X", "Y"}

    def test_all_covered_returns_ones(self):
        """Test perfect coverage returns 1.0 for all groups."""
        prediction_sets = [[0], [1], [0, 1], [1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert result["A"] == 1.0
        assert result["B"] == 1.0

    def test_none_covered_returns_zeros(self):
        """Test zero coverage."""
        prediction_sets = [[1], [0], [1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert result["A"] == 0.0
        assert result["B"] == 0.0

    def test_string_group_labels(self):
        """Test with string group labels."""
        prediction_sets = [[0], [1], [0]]
        y_true = np.array([0, 1, 0])
        groups = np.array(["male", "female", "male"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert "male" in result
        assert "female" in result

    def test_integer_group_labels(self):
        """Test with integer group labels."""
        prediction_sets = [[0], [1], [0]]
        y_true = np.array([0, 1, 0])
        groups = np.array([1, 2, 1])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert 1 in result
        assert 2 in result

    def test_three_groups(self):
        """Test with three groups."""
        prediction_sets = [[0], [1], [0, 1], [0], [1], [0]]
        y_true = np.array([0, 1, 0, 1, 1, 0])
        groups = np.array(["A", "A", "B", "B", "C", "C"])

        result = group_conditional_coverage(prediction_sets, y_true, groups)

        assert len(result) == 3
        assert result["A"] == 1.0
        assert result["B"] == 0.5
        assert result["C"] == 1.0


# ============================================================================
# worst_group_coverage
# ============================================================================


class TestWorstGroupCoverage:
    """Tests for worst_group_coverage."""

    def test_returns_minimum(self):
        """Test that it returns the minimum coverage."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = worst_group_coverage(prediction_sets, y_true, groups)

        assert result == 0.5

    def test_equal_groups_equal_coverage(self):
        """Test when all groups have equal coverage."""
        prediction_sets = [[0], [1], [0], [1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = worst_group_coverage(prediction_sets, y_true, groups)

        assert result == 1.0


# ============================================================================
# coverage_disparity
# ============================================================================


class TestCoverageDisparity:
    """Tests for coverage_disparity."""

    def test_equal_coverage_zero_disparity(self):
        """Test zero disparity when coverage is equal."""
        prediction_sets = [[0], [1], [0], [1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = coverage_disparity(prediction_sets, y_true, groups)

        assert result == 0.0

    def test_unequal_coverage_positive_disparity(self):
        """Test positive disparity when coverage differs."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = coverage_disparity(prediction_sets, y_true, groups)

        assert result == 0.5

    def test_maximum_disparity(self):
        """Test maximum possible disparity."""
        prediction_sets = [[0], [0], [1], [1]]
        y_true = np.array([0, 0, 0, 0])
        groups = np.array(["A", "A", "B", "B"])

        result = coverage_disparity(prediction_sets, y_true, groups)

        # Group A: 100% covered, Group B: 0% covered
        assert result == 1.0


# ============================================================================
# equalized_coverage_score
# ============================================================================


class TestEqualizedCoverageScore:
    """Tests for equalized_coverage_score."""

    def test_perfect_equality_returns_one(self):
        """Test perfect equality returns 1.0."""
        prediction_sets = [[0], [1], [0], [1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = equalized_coverage_score(prediction_sets, y_true, groups)

        assert result == 1.0

    def test_maximum_disparity_returns_zero(self):
        """Test maximum disparity returns 0.0."""
        prediction_sets = [[0], [0], [1], [1]]
        y_true = np.array([0, 0, 0, 0])
        groups = np.array(["A", "A", "B", "B"])

        result = equalized_coverage_score(prediction_sets, y_true, groups)

        assert result == 0.0

    def test_intermediate_value(self):
        """Test intermediate equality score."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = equalized_coverage_score(prediction_sets, y_true, groups)

        # Disparity is 0.5, so score is 0.5
        assert result == 0.5


# ============================================================================
# group_conditional_set_size
# ============================================================================


class TestGroupConditionalSetSize:
    """Tests for group_conditional_set_size."""

    def test_basic(self):
        """Test basic set size computation."""
        prediction_sets = [[0], [0, 1], [0], [0, 1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = group_conditional_set_size(prediction_sets, y_true, groups)

        assert result["A"] == 1.5
        assert result["B"] == 1.5

    def test_unequal_sizes(self):
        """Test when groups have different set sizes."""
        prediction_sets = [[0], [0], [0, 1], [0, 1]]
        y_true = np.array([0, 0, 0, 0])
        groups = np.array(["A", "A", "B", "B"])

        result = group_conditional_set_size(prediction_sets, y_true, groups)

        assert result["A"] == 1.0
        assert result["B"] == 2.0


# ============================================================================
# fairness_coverage_report
# ============================================================================


class TestFairnessCoverageReport:
    """Tests for fairness_coverage_report."""

    def test_returns_string_by_default(self):
        """Test that default output is a string."""
        prediction_sets = [[0], [1], [0, 1], [0], [1], [0, 1]]
        y_true = np.array([0, 1, 0, 0, 1, 1])
        groups = np.array(["A", "A", "A", "B", "B", "B"])

        result = fairness_coverage_report(prediction_sets, y_true, groups)

        assert isinstance(result, str)

    def test_output_dict_returns_dict(self):
        """Test that output_dict=True returns a dict."""
        prediction_sets = [[0], [1], [0, 1], [0], [1], [0, 1]]
        y_true = np.array([0, 1, 0, 0, 1, 1])
        groups = np.array(["A", "A", "A", "B", "B", "B"])

        result = fairness_coverage_report(
            prediction_sets, y_true, groups, output_dict=True
        )

        assert isinstance(result, dict)
        assert "A" in result
        assert "B" in result
        assert "overall" in result

    def test_report_contains_all_groups(self):
        """Test that report mentions all groups."""
        prediction_sets = [[0], [1], [0], [1], [0], [1]]
        y_true = np.array([0, 1, 0, 1, 0, 1])
        groups = np.array(["X", "X", "Y", "Y", "Z", "Z"])

        result = fairness_coverage_report(prediction_sets, y_true, groups)

        assert "X" in result
        assert "Y" in result
        assert "Z" in result

    def test_digits_parameter(self):
        """Test that digits parameter affects formatting."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result_2 = fairness_coverage_report(
            prediction_sets, y_true, groups, digits=2
        )
        result_4 = fairness_coverage_report(
            prediction_sets, y_true, groups, digits=4
        )

        # Different digit counts produce different report lengths
        assert len(result_4) > len(result_2)

    def test_dict_contains_expected_keys(self):
        """Test that dict output has expected keys per group."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = fairness_coverage_report(
            prediction_sets, y_true, groups, output_dict=True
        )

        assert "coverage" in result["A"]
        assert "set_size" in result["A"]
        assert "n_samples" in result["A"]
        assert "deviation" in result["A"]
        assert "marginal_coverage" in result["overall"]
        assert "worst_group_coverage" in result["overall"]
        assert "coverage_disparity" in result["overall"]


# ============================================================================
# coverage_parity_test
# ============================================================================


class TestCoverageParityTest:
    """Tests for coverage_parity_test."""

    def test_returns_expected_keys(self):
        """Test that result contains expected keys."""
        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = coverage_parity_test(prediction_sets, y_true, groups)

        assert "statistic" in result
        assert "p_value" in result
        assert "rejected" in result
        assert "method" in result
        assert "per_group_coverage" in result

    def test_equal_coverage_not_rejected(self):
        """Test that equal coverage is not rejected."""
        rng = np.random.RandomState(42)
        n = 200
        y_true = rng.randint(0, 2, n)
        groups = np.array(["A"] * 100 + ["B"] * 100)
        # All covered
        prediction_sets = [[y_true[i]] for i in range(n)]

        result = coverage_parity_test(prediction_sets, y_true, groups)

        # With perfect coverage for both groups, should not be rejected
        assert result["rejected"] is False

    def test_unequal_coverage_rejected(self):
        """Test that large coverage difference is detected."""
        # Group A: 100% coverage, Group B: 0% coverage
        n = 200
        y_true = np.zeros(n, dtype=int)
        groups = np.array(["A"] * 100 + ["B"] * 100)
        prediction_sets = [[0]] * 100 + [[1]] * 100

        result = coverage_parity_test(prediction_sets, y_true, groups)

        assert result["rejected"]
        assert result["p_value"] < 0.05

    def test_single_group_raises(self):
        """Test that single group raises ValueError."""
        prediction_sets = [[0], [1]]
        y_true = np.array([0, 1])
        groups = np.array(["A", "A"])

        with pytest.raises(ValueError, match="At least 2 groups"):
            coverage_parity_test(prediction_sets, y_true, groups)

    def test_unsupported_method_raises(self):
        """Test that unsupported method raises ValueError."""
        prediction_sets = [[0], [1]]
        y_true = np.array([0, 1])
        groups = np.array(["A", "B"])

        with pytest.raises(ValueError, match="Unsupported method"):
            coverage_parity_test(
                prediction_sets, y_true, groups, method="fisher"
            )

    def test_method_field_matches_input(self):
        """Test that method field in result matches input."""
        prediction_sets = [[0], [1], [0], [1]]
        y_true = np.array([0, 1, 0, 1])
        groups = np.array(["A", "A", "B", "B"])

        result = coverage_parity_test(prediction_sets, y_true, groups)

        assert result["method"] == "chi2"
