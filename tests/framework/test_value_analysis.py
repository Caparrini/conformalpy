"""Tests for CP value analysis functions."""

import numpy as np
import pytest

from conformalpy.framework import (
    CostMatrix,
    CPValueScenario,
    compute_baseline_scenario,
    compute_breakeven_accuracy,
    compute_cp_perfect_review_scenario,
    compute_cp_realistic_review_scenario,
    compute_cp_value_analysis,
    compute_human_accuracy_sensitivity,
    cp_value_report,
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    # Prediction sets: 3 singletons (2 correct, 1 wrong), 2 two-sets
    prediction_sets = [
        {0},  # SC: pred=0, true=0 (TN)
        {1},  # SC: pred=1, true=1 (TP)
        {1},  # SI: pred=1, true=0 (FP)
        {0, 1},  # TS0: true=0
        {0, 1},  # TS1: true=1
    ]
    y_true = np.array([0, 1, 0, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])  # Point predictions
    return prediction_sets, y_true, y_pred


@pytest.fixture
def cost_matrix():
    """Create a cost matrix for testing."""
    return CostMatrix(
        true_negative_cost=0,  # No cost for correct approvals
        true_positive_cost=0,  # No cost for correct rejections
        false_negative_cost=1000,  # Cost of approved default
        false_positive_cost=100,  # Opportunity cost
        manual_review_cost=50,  # Review cost per sample
    )


class TestComputeBaselineScenario:
    """Tests for compute_baseline_scenario function."""

    def test_automation_rate_is_one(self, sample_data, cost_matrix):
        """Baseline scenario should have 100% automation."""
        _, y_true, y_pred = sample_data
        scenario = compute_baseline_scenario(y_true, y_pred, cost_matrix)
        assert scenario.automation_rate == 1.0

    def test_accuracy_calculation(self, sample_data, cost_matrix):
        """Test accuracy is computed correctly."""
        _, y_true, y_pred = sample_data
        # y_pred = [0, 1, 1, 0, 1], y_true = [0, 1, 0, 0, 1]
        # Correct: indices 0, 1, 3, 4 (4 out of 5)
        scenario = compute_baseline_scenario(y_true, y_pred, cost_matrix)
        assert scenario.accuracy == 0.8

    def test_confusion_counts(self, sample_data, cost_matrix):
        """Test confusion matrix counts."""
        _, y_true, y_pred = sample_data
        scenario = compute_baseline_scenario(y_true, y_pred, cost_matrix)

        # TN: pred=0, true=0 -> indices 0, 3 -> 2
        # TP: pred=1, true=1 -> indices 1, 4 -> 2
        # FP: pred=1, true=0 -> index 2 -> 1
        # FN: pred=0, true=1 -> none -> 0
        assert scenario.cost_breakdown["tn_count"] == 2
        assert scenario.cost_breakdown["tp_count"] == 2
        assert scenario.cost_breakdown["fp_count"] == 1
        assert scenario.cost_breakdown["fn_count"] == 0

    def test_total_cost(self, sample_data, cost_matrix):
        """Test total cost calculation."""
        _, y_true, y_pred = sample_data
        scenario = compute_baseline_scenario(y_true, y_pred, cost_matrix)

        # Expected: 1 FP * 100 = 100
        expected_cost = 1 * cost_matrix.false_positive_cost
        assert scenario.total_cost == expected_cost

    def test_fn_fp_counts(self, sample_data, cost_matrix):
        """Test FN and FP counts in scenario."""
        _, y_true, y_pred = sample_data
        scenario = compute_baseline_scenario(y_true, y_pred, cost_matrix)

        assert scenario.fn_count == 0
        assert scenario.fp_count == 1


class TestComputeCPPerfectReviewScenario:
    """Tests for compute_cp_perfect_review_scenario function."""

    def test_automation_rate(self, sample_data, cost_matrix):
        """Test automation rate equals singleton proportion."""
        prediction_sets, y_true, y_pred = sample_data
        scenario = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, cost_matrix)
        # 3 singletons out of 5
        assert scenario.automation_rate == 0.6

    def test_perfect_review_accuracy(self, sample_data, cost_matrix):
        """With perfect review, only SI errors remain."""
        prediction_sets, y_true, y_pred = sample_data
        scenario = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, cost_matrix)

        # Singletons: 2 correct (TN, TP), 1 wrong (FP)
        # Two-sets: 2 perfect reviews (no errors)
        # Total: 4 correct out of 5
        assert scenario.accuracy == 0.8

    def test_only_singleton_errors(self, sample_data, cost_matrix):
        """Only singleton predictions can have errors with perfect review."""
        prediction_sets, y_true, y_pred = sample_data
        scenario = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, cost_matrix)

        # Only the SI (FP) from singletons
        assert scenario.fn_count == 0
        assert scenario.fp_count == 1

    def test_review_cost_included(self, sample_data, cost_matrix):
        """Review cost should be included for two-sets."""
        prediction_sets, y_true, y_pred = sample_data
        scenario = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, cost_matrix)

        # 2 two-sets * 50 review cost = 100
        assert scenario.cost_breakdown["review_cost"] == 100


class TestComputeCPRealisticReviewScenario:
    """Tests for compute_cp_realistic_review_scenario function."""

    def test_perfect_accuracy_matches_perfect_scenario(self, sample_data, cost_matrix):
        """With 100% human accuracy, should match perfect scenario."""
        prediction_sets, y_true, y_pred = sample_data

        perfect = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, cost_matrix)
        realistic = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=1.0,
        )

        assert realistic.accuracy == pytest.approx(perfect.accuracy)
        assert realistic.total_cost == pytest.approx(perfect.total_cost)

    def test_lower_accuracy_more_errors(self, sample_data, cost_matrix):
        """Lower human accuracy should produce more errors."""
        prediction_sets, y_true, y_pred = sample_data

        high_acc = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=0.95,
        )
        low_acc = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=0.70,
        )

        assert low_acc.fn_count + low_acc.fp_count >= high_acc.fn_count + high_acc.fp_count

    def test_human_accuracy_stored(self, sample_data, cost_matrix):
        """Human accuracy should be stored in breakdown."""
        prediction_sets, y_true, y_pred = sample_data
        scenario = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=0.85,
        )

        assert scenario.cost_breakdown["human_accuracy"] == 0.85

    def test_custom_review_cost(self, sample_data, cost_matrix):
        """Custom review cost should override CostMatrix."""
        prediction_sets, y_true, y_pred = sample_data

        default = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=0.85,
        )
        custom = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            human_accuracy=0.85,
            review_cost_per_sample=100,  # 2x default
        )

        assert custom.cost_breakdown["review_cost"] == 2 * default.cost_breakdown["review_cost"]


class TestComputeCPValueAnalysis:
    """Tests for compute_cp_value_analysis function."""

    def test_returns_three_scenarios(self, sample_data, cost_matrix):
        """Analysis should return three scenarios."""
        prediction_sets, y_true, y_pred = sample_data
        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        assert len(analysis["scenarios"]) == 3
        assert "baseline" in analysis
        assert "perfect_review" in analysis
        assert "realistic_review" in analysis

    def test_delta_cost_calculation(self, sample_data, cost_matrix):
        """Delta cost should be baseline - realistic."""
        prediction_sets, y_true, y_pred = sample_data
        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        expected_delta = analysis["baseline"].total_cost - analysis["realistic_review"].total_cost
        assert analysis["delta_cost"] == pytest.approx(expected_delta)

    def test_errors_avoided(self, sample_data, cost_matrix):
        """Errors avoided should be baseline - realistic."""
        prediction_sets, y_true, y_pred = sample_data
        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        expected_fn_avoided = analysis["baseline"].fn_count - analysis["realistic_review"].fn_count
        assert analysis["errors_avoided_fn"] == expected_fn_avoided

    def test_breakeven_accuracy_in_range(self, sample_data, cost_matrix):
        """Breakeven accuracy should be between 0.5 and 1.0."""
        prediction_sets, y_true, y_pred = sample_data
        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        assert 0.5 <= analysis["breakeven_accuracy"] <= 1.0


class TestComputeBreakevenAccuracy:
    """Tests for compute_breakeven_accuracy function."""

    def test_returns_valid_accuracy(self, sample_data, cost_matrix):
        """Should return accuracy between 0.5 and 1.0."""
        prediction_sets, y_true, y_pred = sample_data
        breakeven = compute_breakeven_accuracy(prediction_sets, y_true, y_pred, cost_matrix)

        assert 0.5 <= breakeven <= 1.0

    def test_at_breakeven_costs_equal(self):
        """At breakeven, CP cost should approximately equal baseline."""
        # Use data where there's a meaningful breakeven point
        # (not always profitable, not never profitable)
        prediction_sets = [
            {0},  # SC: pred=0, true=0 (TN)
            {1},  # SC: pred=1, true=1 (TP)
            {0},  # SI: pred=0, true=1 (FN - costly!)
            {0, 1},  # TS0: true=0 - review cost but no FN avoided
            {0, 1},  # TS0: true=0 - review cost but no FN avoided
            {0, 1},  # TS0: true=0 - review cost but no FN avoided
        ]
        y_true = np.array([0, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 1, 0, 0, 0, 0])

        # Moderate costs where breakeven is in the middle
        cost_matrix = CostMatrix(
            false_negative_cost=200,  # Lower FN cost
            false_positive_cost=50,
            manual_review_cost=30,  # Higher review cost relative to errors
        )

        baseline = compute_baseline_scenario(y_true, y_pred, cost_matrix)
        breakeven = compute_breakeven_accuracy(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            baseline_cost=baseline.total_cost,
        )

        # If breakeven is at boundaries, test the boundary condition instead
        if breakeven >= 0.99:
            # CP never profitable - verify cost at 100% is still higher than baseline
            cp_perfect = compute_cp_realistic_review_scenario(
                prediction_sets,
                y_true,
                y_pred,
                cost_matrix,
                human_accuracy=1.0,
            )
            assert cp_perfect.total_cost >= baseline.total_cost
        elif breakeven <= 0.51:
            # CP always profitable - verify cost at 50% is still lower than baseline
            cp_worst = compute_cp_realistic_review_scenario(
                prediction_sets,
                y_true,
                y_pred,
                cost_matrix,
                human_accuracy=0.5,
            )
            assert cp_worst.total_cost <= baseline.total_cost
        else:
            # True breakeven - verify costs are approximately equal
            cp_at_breakeven = compute_cp_realistic_review_scenario(
                prediction_sets,
                y_true,
                y_pred,
                cost_matrix,
                human_accuracy=breakeven,
            )
            assert abs(cp_at_breakeven.total_cost - baseline.total_cost) < baseline.total_cost * 0.15


class TestComputeHumanAccuracySensitivity:
    """Tests for compute_human_accuracy_sensitivity function."""

    def test_returns_arrays(self, sample_data, cost_matrix):
        """Should return arrays of correct length."""
        prediction_sets, y_true, y_pred = sample_data
        sensitivity = compute_human_accuracy_sensitivity(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            n_points=10,
        )

        assert len(sensitivity["accuracy"]) == 10
        assert len(sensitivity["total_cost"]) == 10
        assert len(sensitivity["fn_count"]) == 10

    def test_cost_decreases_with_accuracy(self, sample_data, cost_matrix):
        """Higher accuracy should generally mean lower or equal cost."""
        prediction_sets, y_true, y_pred = sample_data
        sensitivity = compute_human_accuracy_sensitivity(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
            n_points=20,
        )

        # Cost should be monotonically non-increasing with accuracy
        # (allowing for small variations due to discrete errors)
        costs = sensitivity["total_cost"]
        for i in range(len(costs) - 1):
            # Allow small increases due to rounding
            assert costs[i] >= costs[i + 1] - 1

    def test_baseline_cost_included(self, sample_data, cost_matrix):
        """Should include baseline cost in results."""
        prediction_sets, y_true, y_pred = sample_data
        sensitivity = compute_human_accuracy_sensitivity(
            prediction_sets,
            y_true,
            y_pred,
            cost_matrix,
        )

        assert "baseline_cost" in sensitivity
        assert sensitivity["baseline_cost"] > 0 or sensitivity["baseline_cost"] == 0


class TestCPValueReport:
    """Tests for cp_value_report function."""

    def test_returns_string(self, sample_data, cost_matrix):
        """Report should return a string."""
        prediction_sets, y_true, y_pred = sample_data
        report = cp_value_report(prediction_sets, y_true, y_pred, cost_matrix)

        assert isinstance(report, str)

    def test_contains_scenarios(self, sample_data, cost_matrix):
        """Report should contain all three scenarios."""
        prediction_sets, y_true, y_pred = sample_data
        report = cp_value_report(prediction_sets, y_true, y_pred, cost_matrix)

        assert "Baseline" in report
        assert "Perfect Review" in report
        assert "Realistic Review" in report

    def test_contains_value_metrics(self, sample_data, cost_matrix):
        """Report should contain value metrics."""
        prediction_sets, y_true, y_pred = sample_data
        report = cp_value_report(prediction_sets, y_true, y_pred, cost_matrix)

        assert "Cost reduction" in report
        assert "Breakeven" in report


class TestCPValueScenarioDataclass:
    """Tests for CPValueScenario dataclass."""

    def test_dataclass_creation(self):
        """Can create scenario dataclass."""
        scenario = CPValueScenario(
            name="Test",
            automation_rate=0.8,
            accuracy=0.9,
            fn_count=5,
            fp_count=3,
            total_cost=1000,
            cost_per_sample=10,
            cost_breakdown={"fn_cost": 500},
        )

        assert scenario.name == "Test"
        assert scenario.automation_rate == 0.8
        assert scenario.fn_count == 5

    def test_default_cost_breakdown(self):
        """Cost breakdown should default to empty dict."""
        scenario = CPValueScenario(
            name="Test",
            automation_rate=0.8,
            accuracy=0.9,
            fn_count=5,
            fp_count=3,
            total_cost=1000,
            cost_per_sample=10,
        )

        assert scenario.cost_breakdown == {}


class TestEdgeCases:
    """Tests for edge cases."""

    def test_all_singletons(self, cost_matrix):
        """Test when all predictions are singletons."""
        prediction_sets = [{0}, {1}, {0}]
        y_true = np.array([0, 1, 1])
        y_pred = np.array([0, 1, 0])

        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        # All singletons means 100% automation
        assert analysis["realistic_review"].automation_rate == 1.0

    def test_all_twosets(self, cost_matrix):
        """Test when all predictions are two-sets."""
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 1, 0])
        y_pred = np.array([0, 1, 0])

        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        # All two-sets means 0% automation
        assert analysis["realistic_review"].automation_rate == 0.0

    def test_empty_prediction_sets(self, cost_matrix):
        """Test handling of empty prediction sets."""
        prediction_sets = [set(), {0}, {0, 1}]
        y_true = np.array([0, 0, 1])
        y_pred = np.array([0, 0, 1])

        # Should not raise
        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, cost_matrix)

        assert "scenarios" in analysis

    def test_zero_costs(self):
        """Test with zero cost matrix."""
        costs = CostMatrix()  # All defaults to 0

        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])
        y_pred = np.array([0, 1, 0])

        analysis = compute_cp_value_analysis(prediction_sets, y_true, y_pred, costs)

        assert analysis["baseline"].total_cost == 0
        assert analysis["delta_cost"] == 0
