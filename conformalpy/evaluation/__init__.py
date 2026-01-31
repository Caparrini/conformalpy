"""
Evaluation metrics for conformal prediction.

This module provides metrics for evaluating conformal prediction sets:

**Marginal Metrics:**
- :func:`coverage_score`: Proportion of sets containing the true label
- :func:`average_set_size`: Mean size of prediction sets
- :func:`conformal_classification_summary`: All marginal metrics

**Class-Conditional Metrics (Fairness):**
- :func:`class_conditional_coverage`: Coverage per class
- :func:`worst_class_coverage`: Minimum coverage across classes
- :func:`coverage_gap`: Disparity between best and worst class
- :func:`class_conditional_set_size`: Set size per class
- :func:`conditional_coverage_summary`: All conditional metrics

**Coverage Report:**
- :func:`classification_coverage_report`: Text report of per-class coverage

**Set Composition Metrics:**
- :func:`one_class_correct_score`: Single correct predictions
- :func:`one_class_incorrect_score`: Single incorrect predictions
- :func:`empty_sets_score`: Empty prediction sets

**Method Comparison:**
- :func:`compare_prediction_methods`: Compare prediction sets from two methods
"""

from .classification_metrics import (
    average_set_size,
    class_conditional_coverage,
    class_conditional_set_size,
    classification_coverage_report,
    conditional_coverage_summary,
    conformal_classification_summary,
    coverage_gap,
    coverage_score,
    empty_sets_score,
    ks_statistic,
    one_class_correct_score,
    one_class_incorrect_score,
    size_stratified_coverage,
    two_class_sets_score,
    worst_class_coverage,
)
from .set_comparison import compare_prediction_methods

__all__ = [
    # Marginal metrics
    "coverage_score",
    "average_set_size",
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
    # Statistical tests
    "ks_statistic",
    # Method comparison
    "compare_prediction_methods",
]
