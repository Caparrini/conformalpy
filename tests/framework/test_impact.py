"""Tests for impact analysis functions."""

import numpy as np
import pytest

from conformalpy.framework import (
    CostMatrix,
    automation_accuracy_tradeoff,
    compute_decision_accuracy,
    compute_expected_cost,
    compute_impact_summary,
    find_optimal_threshold,
)


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    pred_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    y_pred = np.array([0, 1, 0, 1, 0])
    y_true = np.array([0, 0, 0, 1, 1])  # Mixed outcomes
    return pred_sets, y_pred, y_true


class TestCostMatrix:
    """Tests for CostMatrix dataclass."""

    def test_default_values(self):
        """Test default cost values."""
        costs = CostMatrix()

        assert costs.true_positive_cost == 0.0
        assert costs.true_negative_cost == 0.0
        assert costs.manual_review_cost == 0.0

    def test_custom_values(self):
        """Test custom cost values."""
        costs = CostMatrix(
            true_negative_cost=-100,
            false_negative_cost=1000,
            manual_review_cost=50,
        )

        assert costs.true_negative_cost == -100
        assert costs.false_negative_cost == 1000
        assert costs.manual_review_cost == 50


class TestComputeDecisionAccuracy:
    """Tests for decision accuracy computation."""

    def test_accuracy_per_decision(self, sample_data):
        """Test accuracy calculation per decision type."""
        pred_sets, y_pred, y_true = sample_data

        accuracy = compute_decision_accuracy(pred_sets, y_pred, y_true)

        assert "auto_approve" in accuracy
        assert "auto_reject" in accuracy
        assert "manual_review" in accuracy

    def test_perfect_accuracy(self):
        """Test with perfect predictions."""
        pred_sets = [{0}, {1}]
        y_pred = np.array([0, 1])
        y_true = np.array([0, 1])

        accuracy = compute_decision_accuracy(pred_sets, y_pred, y_true)

        assert accuracy["auto_approve"] == 1.0
        assert accuracy["auto_reject"] == 1.0


class TestComputeExpectedCost:
    """Tests for expected cost computation."""

    def test_cost_calculation(self, sample_data):
        """Test basic cost calculation."""
        pred_sets, y_pred, y_true = sample_data
        costs = CostMatrix(
            true_negative_cost=-100,
            false_negative_cost=1000,
            manual_review_cost=50,
        )

        result = compute_expected_cost(pred_sets, y_pred, y_true, costs)

        assert "total_cost" in result
        assert "cost_per_sample" in result
        assert "cost_breakdown" in result
        assert "n_samples" in result

    def test_zero_cost_matrix(self, sample_data):
        """Test with zero costs."""
        pred_sets, y_pred, y_true = sample_data
        costs = CostMatrix()

        result = compute_expected_cost(pred_sets, y_pred, y_true, costs)

        assert result["total_cost"] == 0.0

    def test_manual_review_cost(self):
        """Test manual review cost accumulation."""
        pred_sets = [{0, 1}, {0, 1}]  # All go to manual review
        y_pred = np.array([0, 0])
        y_true = np.array([0, 0])
        costs = CostMatrix(manual_review_cost=50)

        result = compute_expected_cost(pred_sets, y_pred, y_true, costs)

        assert result["total_cost"] == 100.0  # 2 * 50


class TestAutomationAccuracyTradeoff:
    """Tests for automation-accuracy tradeoff."""

    def test_tradeoff_structure(self):
        """Test tradeoff result structure."""
        # Different prediction sets for different alpha values
        pred_sets_list = [
            [{0, 1}, {0, 1}, {0, 1}],  # All uncertain (low alpha)
            [{0}, {1}, {0, 1}],  # Mixed (medium alpha)
            [{0}, {1}, {0}],  # All confident (high alpha)
        ]
        y_pred = np.array([0, 1, 0])
        y_true = np.array([0, 1, 0])
        alpha_values = [0.05, 0.10, 0.20]

        result = automation_accuracy_tradeoff(
            pred_sets_list, y_pred, y_true, alpha_values
        )

        assert "alpha" in result
        assert "automation_rate" in result
        assert "accuracy" in result
        assert "manual_rate" in result
        assert len(result["alpha"]) == 3

    def test_automation_increases_with_alpha(self):
        """Test that automation typically increases with alpha."""
        # Larger alpha = smaller sets = more confident = more automation
        pred_sets_list = [
            [{0, 1}, {0, 1}],  # Low alpha: all uncertain
            [{0}, {0, 1}],  # Medium alpha: some confident
            [{0}, {1}],  # High alpha: all confident
        ]
        y_pred = np.array([0, 1])
        y_true = np.array([0, 1])

        result = automation_accuracy_tradeoff(
            pred_sets_list, y_pred, y_true, [0.05, 0.10, 0.20]
        )

        # Automation should be non-decreasing
        assert result["automation_rate"][0] <= result["automation_rate"][1]
        assert result["automation_rate"][1] <= result["automation_rate"][2]


class TestComputeImpactSummary:
    """Tests for comprehensive impact summary."""

    def test_summary_keys(self, sample_data):
        """Test that summary has all expected keys."""
        pred_sets, y_pred, y_true = sample_data

        summary = compute_impact_summary(pred_sets, y_pred, y_true)

        assert "n_samples" in summary
        assert "decision_proportions" in summary
        assert "automation_rate" in summary
        assert "accuracy_per_decision" in summary
        assert "zone_summary" in summary
        assert "overall_accuracy" in summary
        assert "automated_accuracy" in summary

    def test_with_costs(self, sample_data):
        """Test summary with cost analysis."""
        pred_sets, y_pred, y_true = sample_data
        costs = CostMatrix(manual_review_cost=50)

        summary = compute_impact_summary(pred_sets, y_pred, y_true, costs)

        assert "cost_analysis" in summary


class TestFindOptimalThreshold:
    """Tests for optimal threshold finding."""

    def test_finds_optimal(self):
        """Test finding optimal threshold."""
        pred_sets_list = [
            [{0, 1}, {0, 1}, {0, 1}],
            [{0}, {0, 1}, {0, 1}],
            [{0}, {0}, {0}],
        ]
        y_pred = np.array([0, 0, 0])
        y_true = np.array([0, 0, 0])
        alpha_values = [0.05, 0.10, 0.20]

        result = find_optimal_threshold(
            pred_sets_list, y_pred, y_true, alpha_values, min_accuracy=0.9
        )

        assert "optimal_alpha" in result
        assert "optimal_idx" in result
        assert "automation_rate" in result
        assert "accuracy" in result
        assert result["optimal_alpha"] in alpha_values

    def test_respects_accuracy_constraint(self):
        """Test that accuracy constraint is respected."""
        # All have 100% accuracy, so should pick highest automation
        pred_sets_list = [
            [{0, 1}, {0, 1}],  # 0% automation
            [{0}, {0}],  # 100% automation
        ]
        y_pred = np.array([0, 0])
        y_true = np.array([0, 0])
        alpha_values = [0.05, 0.20]

        result = find_optimal_threshold(
            pred_sets_list, y_pred, y_true, alpha_values, min_accuracy=0.95
        )

        # Should pick the one with highest automation (index 1)
        assert result["optimal_idx"] == 1
        assert result["automation_rate"] == 1.0
