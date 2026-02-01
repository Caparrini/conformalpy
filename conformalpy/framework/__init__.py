"""
Operational framework for conformal prediction-based decisions.

This module provides tools to operationalize conformal predictions
in real-world decision systems like P2P lending platforms:

**Zone Classification:**
- :func:`classify_zones`: Classify samples into safe/uncertain/problematic
- :func:`zone_summary`: Comprehensive zone statistics

**Decision Rules:**
- :class:`DecisionFramework`: Configurable decision rules
- :func:`create_lending_framework`: Pre-configured P2P lending rules
- :func:`apply_simple_rules`: Simple rule application

**Impact Analysis:**
- :func:`compute_impact_summary`: Comprehensive impact metrics
- :func:`compute_expected_cost`: Cost-benefit analysis
- :func:`automation_accuracy_tradeoff`: Trade-off curves
- :func:`find_optimal_threshold`: Optimal alpha selection

**CP Value Analysis:**
- :func:`compute_cp_value_analysis`: Compare CP scenarios vs baseline
- :func:`compute_baseline_scenario`: Full automation without CP
- :func:`compute_cp_perfect_review_scenario`: CP with perfect human review
- :func:`compute_cp_realistic_review_scenario`: CP with realistic human review
- :func:`compute_human_accuracy_sensitivity`: Sensitivity analysis
- :func:`cp_value_report`: Formatted text report

Example
-------
>>> from conformalpy.framework import (
...     classify_zones, zone_summary,
...     create_lending_framework, compute_impact_summary,
...     CostMatrix
... )
>>>
>>> # Classify samples into decision zones
>>> zones = classify_zones(pred_sets, y_true)
>>>
>>> # Apply lending decision rules
>>> framework = create_lending_framework()
>>> decisions = framework.apply(pred_sets, y_pred)
>>>
>>> # Analyze business impact
>>> costs = CostMatrix(
...     true_negative_cost=-100,  # Profit from good loan
...     false_negative_cost=1000,  # Loss from default
...     manual_review_cost=50,
... )
>>> impact = compute_impact_summary(pred_sets, y_pred, y_true, costs)
>>>
>>> # Compare CP vs baseline
>>> from conformalpy.framework import compute_cp_value_analysis
>>> analysis = compute_cp_value_analysis(pred_sets, y_true, y_pred, costs)
>>> print(f"Cost reduction: ${analysis['delta_cost']:.0f}")
"""

from .decision_rules import (
    Decision,
    DecisionFramework,
    DecisionRule,
    apply_simple_rules,
    automation_rate,
    create_lending_framework,
    decision_counts,
    decision_proportions,
)
from .impact import (
    CostMatrix,
    automation_accuracy_tradeoff,
    compute_decision_accuracy,
    compute_expected_cost,
    compute_impact_summary,
    find_optimal_threshold,
)
from .value_analysis import (
    CPValueScenario,
    compute_baseline_scenario,
    compute_breakeven_accuracy,
    compute_cp_perfect_review_scenario,
    compute_cp_realistic_review_scenario,
    compute_cp_value_analysis,
    compute_human_accuracy_sensitivity,
    cp_value_report,
    plot_cp_value_comparison,
    plot_human_accuracy_sensitivity,
)
from .zones import (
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
from .regression_zones import (
    classify_regression_zones,
    regression_zone_summary,
    interval_confidence_score,
)

__all__ = [
    # Zones
    "Zone",
    "ZoneThresholds",
    "classify_sample_zone",
    "classify_zones",
    "classify_zones_by_threshold",
    "get_zone_mask",
    "zone_counts",
    "zone_proportions",
    "zone_summary",
    # Decision Rules
    "Decision",
    "DecisionRule",
    "DecisionFramework",
    "create_lending_framework",
    "apply_simple_rules",
    "decision_counts",
    "decision_proportions",
    "automation_rate",
    # Impact Analysis
    "CostMatrix",
    "compute_decision_accuracy",
    "compute_expected_cost",
    "automation_accuracy_tradeoff",
    "compute_impact_summary",
    "find_optimal_threshold",
    # CP Value Analysis
    "CPValueScenario",
    "compute_baseline_scenario",
    "compute_cp_perfect_review_scenario",
    "compute_cp_realistic_review_scenario",
    "compute_cp_value_analysis",
    "compute_breakeven_accuracy",
    "compute_human_accuracy_sensitivity",
    "cp_value_report",
    "plot_cp_value_comparison",
    "plot_human_accuracy_sensitivity",
    # Regression Zones
    "classify_regression_zones",
    "regression_zone_summary",
    "interval_confidence_score",
]
