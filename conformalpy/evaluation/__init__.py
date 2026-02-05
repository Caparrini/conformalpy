"""
Evaluation metrics for conformal prediction.

This module provides metrics for evaluating conformal prediction sets and intervals.

**Classification Metrics:**

*Marginal Metrics:*
- :func:`coverage_score`: Proportion of sets containing the true label
- :func:`average_set_size`: Mean size of prediction sets
- :func:`efficiency_score`: Average efficiency (1/set_size), useful for multiclass
- :func:`conformal_classification_summary`: All marginal metrics

*Class-Conditional Metrics (Fairness):*
- :func:`class_conditional_coverage`: Coverage per class
- :func:`worst_class_coverage`: Minimum coverage across classes
- :func:`coverage_gap`: Disparity between best and worst class
- :func:`class_conditional_set_size`: Set size per class
- :func:`conditional_coverage_summary`: All conditional metrics

*Coverage Report:*
- :func:`classification_coverage_report`: Text report of per-class coverage

*Set Composition Metrics:*
- :func:`one_class_correct_score`: Single correct predictions
- :func:`one_class_incorrect_score`: Single incorrect predictions
- :func:`empty_sets_score`: Empty prediction sets

*Selective Prediction / Accuracy-Coverage Curve:*
- :func:`compute_accuracy_coverage_curve`: Accuracy vs coverage at varying alpha
- :func:`compute_accuracy_coverage_from_sets`: From pre-computed prediction sets
- :func:`compute_accuracy_coverage_from_scores`: Vectorized computation from raw scores
- :func:`plot_accuracy_coverage_curve`: Visualize the accuracy-coverage trade-off

*Method Comparison:*
- :func:`compare_prediction_methods`: Compare prediction sets from two methods

**Group Fairness Metrics:**

- :func:`group_conditional_coverage`: Coverage per arbitrary sensitive group
- :func:`worst_group_coverage`: Minimum coverage across groups
- :func:`coverage_disparity`: Max - min coverage across groups
- :func:`equalized_coverage_score`: Equality score (1 = perfect parity)
- :func:`group_conditional_set_size`: Average set size per group
- :func:`fairness_coverage_report`: Text report of per-group fairness metrics
- :func:`coverage_parity_test`: Statistical test for equal coverage across groups

**Regression Metrics:**

- :func:`interval_coverage_score`: Proportion of true values within intervals
- :func:`average_interval_width`: Mean width of prediction intervals
- :func:`interval_width_score`: Alias for average_interval_width
- :func:`winkler_score`: Penalized interval scoring rule
- :func:`regression_summary`: Combined regression summary statistics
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
from .regression_metrics import (
    average_interval_width,
    interval_coverage_score,
    interval_width_score,
    regression_summary,
    winkler_score,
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
