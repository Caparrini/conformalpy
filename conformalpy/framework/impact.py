"""
Impact and trade-off analysis for operational frameworks.

This module provides tools to analyze the business impact of conformal
prediction-based decision frameworks:

- Cost-benefit analysis of different decision strategies
- Trade-off curves between automation and accuracy
- Sensitivity analysis across confidence levels

.. note::

    This is a library-specific contribution that builds on the conformal
    prediction sets from Vovk et al. (2005). The cost-benefit and
    trade-off analysis framework is original to conformalpy.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .decision_rules import (
    Decision,
    DecisionFramework,
    apply_simple_rules,
    automation_rate,
    decision_proportions,
)
from .zones import zone_summary


@dataclass
class CostMatrix:
    """
    Cost matrix for P2P lending decisions.

    Parameters
    ----------
    true_positive_cost : float
        Cost of correctly rejecting a default (usually 0 or small positive).
    true_negative_cost : float
        Cost of correctly approving a good loan (usually 0 or negative = profit).
    false_positive_cost : float
        Cost of wrongly rejecting a good loan (opportunity cost).
    false_negative_cost : float
        Cost of wrongly approving a default (principal loss).
    manual_review_cost : float
        Cost of manual review (labor cost).
    audit_cost : float
        Cost of audit/investigation.

    Examples
    --------
    >>> costs = CostMatrix(
    ...     true_negative_cost=-100,  # Profit from good loan
    ...     false_negative_cost=1000,  # Loss from default
    ...     manual_review_cost=50,
    ... )
    """

    true_positive_cost: float = 0.0  # Correctly reject default
    true_negative_cost: float = 0.0  # Correctly approve good loan
    false_positive_cost: float = 0.0  # Wrongly reject good loan
    false_negative_cost: float = 0.0  # Wrongly approve default
    manual_review_cost: float = 0.0  # Cost of manual review
    audit_cost: float = 0.0  # Cost of audit


def compute_decision_accuracy(
    prediction_sets: list,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    framework: Optional[DecisionFramework] = None,
) -> dict[str, float]:
    """
    Compute accuracy for each decision type.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    y_true : array-like
        True labels.
    framework : DecisionFramework, optional
        Decision framework to use.

    Returns
    -------
    accuracy : dict
        Accuracy for each decision type.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    if framework is not None:
        decisions = framework.apply(prediction_sets, y_pred)
    else:
        decisions = apply_simple_rules(prediction_sets, y_pred)

    accuracy = {}
    for decision in [d.value for d in Decision]:
        mask = decisions == decision
        if mask.sum() > 0:
            accuracy[decision] = np.mean(y_pred[mask] == y_true[mask])
        else:
            accuracy[decision] = np.nan

    return accuracy


def compute_expected_cost(
    prediction_sets: list,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    costs: CostMatrix,
    framework: Optional[DecisionFramework] = None,
) -> dict:
    """
    Compute expected cost of the decision framework.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    y_true : array-like
        True labels.
    costs : CostMatrix
        Cost matrix for different outcomes.
    framework : DecisionFramework, optional
        Decision framework to use.

    Returns
    -------
    result : dict
        Dictionary with:
            - total_cost: Total expected cost
            - cost_per_sample: Average cost per sample
            - cost_breakdown: Cost by decision type
            - cost_by_outcome: Cost by prediction outcome
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if framework is not None:
        decisions = framework.apply(prediction_sets, y_pred)
    else:
        decisions = apply_simple_rules(prediction_sets, y_pred)

    # Compute costs
    total_cost = 0.0
    cost_breakdown = {}

    for i in range(n_samples):
        decision = decisions[i]
        pred = y_pred[i]
        true = y_true[i]

        if decision in [Decision.AUTO_APPROVE.value, Decision.AUTO_REJECT.value]:
            # Automated decision - use prediction outcome costs
            if pred == 0 and true == 0:
                sample_cost = costs.true_negative_cost
            elif pred == 1 and true == 1:
                sample_cost = costs.true_positive_cost
            elif pred == 0 and true == 1:
                sample_cost = costs.false_negative_cost
            else:  # pred == 1 and true == 0
                sample_cost = costs.false_positive_cost
        elif decision == Decision.MANUAL_REVIEW.value:
            sample_cost = costs.manual_review_cost
        elif decision == Decision.AUDIT.value:
            sample_cost = costs.audit_cost
        else:
            sample_cost = 0.0

        total_cost += sample_cost
        cost_breakdown[decision] = cost_breakdown.get(decision, 0) + sample_cost

    # Cost by outcome type (TP, TN, FP, FN)
    auto_mask = np.isin(decisions, [Decision.AUTO_APPROVE.value, Decision.AUTO_REJECT.value])
    cost_by_outcome = {
        "true_positive": np.sum((y_pred == 1) & (y_true == 1) & auto_mask) * costs.true_positive_cost,
        "true_negative": np.sum((y_pred == 0) & (y_true == 0) & auto_mask) * costs.true_negative_cost,
        "false_positive": np.sum((y_pred == 1) & (y_true == 0) & auto_mask) * costs.false_positive_cost,
        "false_negative": np.sum((y_pred == 0) & (y_true == 1) & auto_mask) * costs.false_negative_cost,
        "manual_review": np.sum(decisions == Decision.MANUAL_REVIEW.value) * costs.manual_review_cost,
        "audit": np.sum(decisions == Decision.AUDIT.value) * costs.audit_cost,
    }

    return {
        "total_cost": total_cost,
        "cost_per_sample": total_cost / n_samples if n_samples > 0 else 0,
        "cost_breakdown": cost_breakdown,
        "cost_by_outcome": cost_by_outcome,
        "n_samples": n_samples,
    }


def automation_accuracy_tradeoff(
    prediction_sets_list: list[list],
    y_pred: np.ndarray,
    y_true: np.ndarray,
    alpha_values: Optional[list[float]] = None,
) -> dict:
    """
    Compute automation vs accuracy trade-off across confidence levels.

    Parameters
    ----------
    prediction_sets_list : list of list
        List of prediction set lists, one per alpha value.
    y_pred : array-like
        Point predictions (same for all alpha).
    y_true : array-like
        True labels.
    alpha_values : list of float, optional
        Alpha values corresponding to prediction_sets_list.

    Returns
    -------
    result : dict
        Dictionary with:
            - alpha: Array of alpha values
            - automation_rate: Automation rate per alpha
            - accuracy: Accuracy on automated decisions per alpha
            - manual_rate: Manual review rate per alpha

    Notes
    -----
    As alpha increases (lower confidence), prediction sets get smaller,
    leading to higher automation but potentially lower accuracy.
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    if alpha_values is None:
        alpha_values = [0.05 * i for i in range(1, len(prediction_sets_list) + 1)]

    auto_rates = []
    accuracies = []
    manual_rates = []

    for pred_sets in prediction_sets_list:
        decisions = apply_simple_rules(pred_sets, y_pred)

        # Automation rate
        auto_mask = np.isin(decisions, [Decision.AUTO_APPROVE.value, Decision.AUTO_REJECT.value])
        auto_rates.append(auto_mask.mean())

        # Accuracy on automated decisions
        if auto_mask.sum() > 0:
            accuracies.append(np.mean(y_pred[auto_mask] == y_true[auto_mask]))
        else:
            accuracies.append(np.nan)

        # Manual review rate
        manual_mask = decisions == Decision.MANUAL_REVIEW.value
        manual_rates.append(manual_mask.mean())

    return {
        "alpha": np.array(alpha_values),
        "automation_rate": np.array(auto_rates),
        "accuracy": np.array(accuracies),
        "manual_rate": np.array(manual_rates),
    }


def compute_impact_summary(
    prediction_sets: list,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    costs: Optional[CostMatrix] = None,
    framework: Optional[DecisionFramework] = None,
) -> dict:
    """
    Compute comprehensive impact summary.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    y_true : array-like
        True labels.
    costs : CostMatrix, optional
        Cost matrix. If None, only computes non-cost metrics.
    framework : DecisionFramework, optional
        Decision framework.

    Returns
    -------
    summary : dict
        Comprehensive summary with:
            - decision_proportions: Proportion per decision type
            - automation_rate: Rate of automated decisions
            - accuracy_per_decision: Accuracy by decision type
            - zone_summary: Zone-based summary
            - cost_analysis: Cost analysis (if costs provided)
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    summary = {
        "n_samples": len(prediction_sets),
        "decision_proportions": decision_proportions(prediction_sets, y_pred, framework),
        "automation_rate": automation_rate(prediction_sets, y_pred, framework),
        "accuracy_per_decision": compute_decision_accuracy(prediction_sets, y_pred, y_true, framework),
        "zone_summary": zone_summary(prediction_sets, y_true, y_pred),
    }

    # Overall accuracy
    summary["overall_accuracy"] = np.mean(y_pred == y_true)

    # Accuracy on automated decisions
    decisions = framework.apply(prediction_sets, y_pred) if framework else apply_simple_rules(prediction_sets, y_pred)
    auto_mask = np.isin(decisions, [Decision.AUTO_APPROVE.value, Decision.AUTO_REJECT.value])
    if auto_mask.sum() > 0:
        summary["automated_accuracy"] = np.mean(y_pred[auto_mask] == y_true[auto_mask])
    else:
        summary["automated_accuracy"] = np.nan

    # Cost analysis
    if costs is not None:
        summary["cost_analysis"] = compute_expected_cost(prediction_sets, y_pred, y_true, costs, framework)

    return summary


def find_optimal_threshold(
    prediction_sets_list: list[list],
    y_pred: np.ndarray,
    y_true: np.ndarray,
    alpha_values: list[float],
    min_accuracy: float = 0.95,
    costs: Optional[CostMatrix] = None,
) -> dict:
    """
    Find optimal confidence threshold balancing automation and accuracy.

    Parameters
    ----------
    prediction_sets_list : list of list
        Prediction sets for different alpha values.
    y_pred : array-like
        Point predictions.
    y_true : array-like
        True labels.
    alpha_values : list of float
        Alpha values.
    min_accuracy : float, default=0.95
        Minimum required accuracy on automated decisions.
    costs : CostMatrix, optional
        If provided, optimizes for cost instead of automation rate.

    Returns
    -------
    result : dict
        Dictionary with:
            - optimal_alpha: Best alpha value
            - optimal_idx: Index of best alpha
            - automation_rate: Automation rate at optimal alpha
            - accuracy: Accuracy at optimal alpha
            - all_metrics: Metrics for all alpha values
    """
    tradeoff = automation_accuracy_tradeoff(prediction_sets_list, y_pred, y_true, alpha_values)

    # Find alphas meeting accuracy constraint
    valid_mask = tradeoff["accuracy"] >= min_accuracy

    if not np.any(valid_mask):
        # No alpha meets constraint, return the one with highest accuracy
        best_idx = np.nanargmax(tradeoff["accuracy"])
    elif costs is not None:
        # Optimize for cost among valid options
        best_cost = np.inf
        best_idx = 0
        for i, (valid, pred_sets) in enumerate(zip(valid_mask, prediction_sets_list)):
            if valid:
                cost_result = compute_expected_cost(pred_sets, y_pred, y_true, costs)
                if cost_result["total_cost"] < best_cost:
                    best_cost = cost_result["total_cost"]
                    best_idx = i
    else:
        # Maximize automation among valid options
        valid_auto = np.where(valid_mask, tradeoff["automation_rate"], -np.inf)
        best_idx = np.argmax(valid_auto)

    return {
        "optimal_alpha": alpha_values[best_idx],
        "optimal_idx": best_idx,
        "automation_rate": tradeoff["automation_rate"][best_idx],
        "accuracy": tradeoff["accuracy"][best_idx],
        "manual_rate": tradeoff["manual_rate"][best_idx],
        "all_metrics": tradeoff,
    }
