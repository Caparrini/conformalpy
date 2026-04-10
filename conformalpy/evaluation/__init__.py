"""
Evaluation metrics for conformal prediction.

This module provides metrics for evaluating conformal prediction sets and intervals.

**Classification Metrics:**

*Marginal Metrics:*
- `coverage_score`: Proportion of sets containing the true label
- `average_set_size`: Mean size of prediction sets
- `efficiency_score`: Average efficiency (1/set_size), useful for multiclass
- `conformal_classification_summary`: All marginal metrics

*Class-Conditional Metrics (Fairness):*
- `class_conditional_coverage`: Coverage per class
- `worst_class_coverage`: Minimum coverage across classes
- `coverage_gap`: Disparity between best and worst class
- `class_conditional_set_size`: Set size per class
- `conditional_coverage_summary`: All conditional metrics

*Coverage Report:*
- `classification_coverage_report`: Text report of per-class coverage

*Set Composition Metrics:*
- `one_class_correct_score`: Single correct predictions
- `one_class_incorrect_score`: Single incorrect predictions
- `empty_sets_score`: Empty prediction sets

*Selective Prediction / Accuracy-Coverage Curve:*
- `compute_accuracy_coverage_curve`: Accuracy vs coverage at varying alpha
- `compute_accuracy_coverage_from_sets`: From pre-computed prediction sets
- `compute_accuracy_coverage_from_scores`: Vectorized computation from raw scores
- `plot_accuracy_coverage_curve`: Visualize the accuracy-coverage trade-off

*Method Comparison:*
- `compare_prediction_methods`: Compare prediction sets from two methods

**Group Fairness Metrics:**

- `group_conditional_coverage`: Coverage per arbitrary sensitive group
- `worst_group_coverage`: Minimum coverage across groups
- `coverage_disparity`: Max - min coverage across groups
- `equalized_coverage_score`: Equality score (1 = perfect parity)
- `group_conditional_set_size`: Average set size per group
- `fairness_coverage_report`: Text report of per-group fairness metrics
- `coverage_parity_test`: Statistical test for equal coverage across groups

**Regression Metrics:**

- `interval_coverage_score`: Proportion of true values within intervals
- `average_interval_width`: Mean width of prediction intervals
- `interval_width_score`: Alias for average_interval_width
- `winkler_score`: Penalized interval scoring rule
- `regression_summary`: Combined regression summary statistics
"""

from .classification_metrics import (
    average_set_size,
    class_conditional_coverage,
    class_conditional_set_size,
    classification_coverage_report,
    compute_accuracy_coverage_curve,
    compute_accuracy_coverage_from_scores,
    compute_accuracy_coverage_from_sets,
    conditional_coverage_summary,
    conformal_classification_summary,
    coverage_gap,
    coverage_score,
    efficiency_score,
    empty_sets_score,
    ks_statistic,
    one_class_correct_score,
    one_class_incorrect_score,
    plot_accuracy_coverage_curve,
    size_stratified_coverage,
    two_class_sets_score,
    worst_class_coverage,
)
from .fairness import (
    coverage_disparity,
    coverage_parity_test,
    equalized_coverage_score,
    fairness_coverage_report,
    group_conditional_coverage,
    group_conditional_set_size,
    worst_group_coverage,
)
from .regression_metrics import (
    average_interval_width,
    interval_coverage_score,
    interval_width_score,
    regression_summary,
    winkler_score,
)
from .set_comparison import compare_prediction_methods

__all__ = [
    # Marginal metrics
    "coverage_score",
    "average_set_size",
    "efficiency_score",
    "conformal_classification_summary",
    # Class-conditional metrics
    "class_conditional_coverage",
    "worst_class_coverage",
    "coverage_gap",
    "class_conditional_set_size",
    "size_stratified_coverage",
    "conditional_coverage_summary",
    # Coverage report
    "classification_coverage_report",
    # Set composition metrics
    "one_class_correct_score",
    "one_class_incorrect_score",
    "two_class_sets_score",
    "empty_sets_score",
    # Selective prediction / accuracy-coverage curve
    "compute_accuracy_coverage_curve",
    "compute_accuracy_coverage_from_sets",
    "compute_accuracy_coverage_from_scores",
    "plot_accuracy_coverage_curve",
    # Statistical tests
    "ks_statistic",
    # Method comparison
    "compare_prediction_methods",
    # Group fairness metrics
    "group_conditional_coverage",
    "worst_group_coverage",
    "coverage_disparity",
    "equalized_coverage_score",
    "group_conditional_set_size",
    "fairness_coverage_report",
    "coverage_parity_test",
    # Regression metrics
    "interval_coverage_score",
    "average_interval_width",
    "interval_width_score",
    "winkler_score",
    "regression_summary",
]
