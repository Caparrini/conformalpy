"""Tests for decision rules functions."""

import numpy as np
import pytest

from conformalpy.framework import (
    Decision,
    DecisionFramework,
    apply_simple_rules,
    automation_rate,
    create_lending_framework,
    decision_counts,
    decision_proportions,
)


class TestApplySimpleRules:
    """Tests for simple rule application."""

    def test_auto_approve(self):
        """Test auto-approve for SC with pred=0."""
        pred_sets = [{0}]
        y_pred = np.array([0])

        decisions = apply_simple_rules(pred_sets, y_pred)

        assert decisions[0] == Decision.AUTO_APPROVE.value

    def test_auto_reject(self):
        """Test auto-reject for SC with pred=1."""
        pred_sets = [{1}]
        y_pred = np.array([1])

        decisions = apply_simple_rules(pred_sets, y_pred)

        assert decisions[0] == Decision.AUTO_REJECT.value

    def test_manual_review_for_ts(self):
        """Test manual review for two-set."""
        pred_sets = [{0, 1}]
        y_pred = np.array([0])

        decisions = apply_simple_rules(pred_sets, y_pred)

        assert decisions[0] == Decision.MANUAL_REVIEW.value

    def test_manual_review_for_empty(self):
        """Test manual review for empty set."""
        pred_sets = [set()]
        y_pred = np.array([0])

        decisions = apply_simple_rules(pred_sets, y_pred)

        assert decisions[0] == Decision.MANUAL_REVIEW.value

    def test_mixed_decisions(self):
        """Test batch with mixed decisions."""
        pred_sets = [{0}, {1}, {0, 1}, set()]
        y_pred = np.array([0, 1, 0, 0])

        decisions = apply_simple_rules(pred_sets, y_pred)

        assert decisions[0] == Decision.AUTO_APPROVE.value
        assert decisions[1] == Decision.AUTO_REJECT.value
        assert decisions[2] == Decision.MANUAL_REVIEW.value
        assert decisions[3] == Decision.MANUAL_REVIEW.value


class TestCreateLendingFramework:
    """Tests for lending framework creation."""

    def test_default_framework(self):
        """Test default framework creation."""
        framework = create_lending_framework()

        assert isinstance(framework, DecisionFramework)
        assert len(framework.rules) > 0

    def test_framework_apply(self):
        """Test framework application."""
        framework = create_lending_framework()
        pred_sets = [{0}, {1}, {0, 1}]
        y_pred = np.array([0, 1, 0])

        decisions = framework.apply(pred_sets, y_pred)

        assert decisions[0] == Decision.AUTO_APPROVE.value
        assert decisions[1] == Decision.AUTO_REJECT.value
        assert decisions[2] == Decision.MANUAL_REVIEW.value

    def test_audit_on_si(self):
        """Test that SI triggers audit when y_true is known."""
        framework = create_lending_framework()
        pred_sets = [{0}]
        y_pred = np.array([0])
        y_true = np.array([1])  # Wrong prediction

        decisions = framework.apply(pred_sets, y_pred, y_true)

        assert decisions[0] == Decision.AUDIT.value

    def test_disable_auto_approve(self):
        """Test disabling auto-approve."""
        framework = create_lending_framework(auto_approve_on_sc_no_default=False)
        pred_sets = [{0}]
        y_pred = np.array([0])

        decisions = framework.apply(pred_sets, y_pred)

        # Should not auto-approve, goes to default
        assert decisions[0] != Decision.AUTO_APPROVE.value


class TestDecisionCounts:
    """Tests for decision counting."""

    def test_counts_all_decisions(self):
        """Test counting all decision types."""
        pred_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_pred = np.array([0, 1, 0, 1])

        counts = decision_counts(pred_sets, y_pred)

        assert counts[Decision.AUTO_APPROVE.value] == 1
        assert counts[Decision.AUTO_REJECT.value] == 1
        assert counts[Decision.MANUAL_REVIEW.value] == 2

    def test_sum_equals_total(self):
        """Test that counts sum to total."""
        pred_sets = [{0}, {1}, {0, 1}]
        y_pred = np.array([0, 1, 0])

        counts = decision_counts(pred_sets, y_pred)

        assert sum(counts.values()) == 3


class TestDecisionProportions:
    """Tests for decision proportions."""

    def test_proportions_sum_to_one(self):
        """Test that proportions sum to 1."""
        pred_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_pred = np.array([0, 1, 0, 1])

        props = decision_proportions(pred_sets, y_pred)

        assert abs(sum(props.values()) - 1.0) < 1e-10

    def test_correct_proportions(self):
        """Test correct proportion values."""
        pred_sets = [{0}, {0}, {0, 1}, {0, 1}]
        y_pred = np.array([0, 0, 0, 0])

        props = decision_proportions(pred_sets, y_pred)

        assert props[Decision.AUTO_APPROVE.value] == 0.5  # 2/4
        assert props[Decision.MANUAL_REVIEW.value] == 0.5  # 2/4


class TestAutomationRate:
    """Tests for automation rate calculation."""

    def test_full_automation(self):
        """Test 100% automation."""
        pred_sets = [{0}, {1}]
        y_pred = np.array([0, 1])

        rate = automation_rate(pred_sets, y_pred)

        assert rate == 1.0

    def test_no_automation(self):
        """Test 0% automation."""
        pred_sets = [{0, 1}, {0, 1}]
        y_pred = np.array([0, 1])

        rate = automation_rate(pred_sets, y_pred)

        assert rate == 0.0

    def test_partial_automation(self):
        """Test partial automation."""
        pred_sets = [{0}, {0, 1}]
        y_pred = np.array([0, 0])

        rate = automation_rate(pred_sets, y_pred)

        assert rate == 0.5
