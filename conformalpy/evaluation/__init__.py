"""
Evaluation metrics for conformal prediction.

This module provides metrics for evaluating conformal prediction sets:

- :func:`coverage_score`: Proportion of sets containing the true label
- :func:`average_set_size`: Mean size of prediction sets
- :func:`conformal_classification_summary`: All metrics at once
"""

from .classification_metrics import (
    average_set_size,
    conformal_classification_summary,
    coverage_score,
    empty_sets_score,
    one_class_correct_score,
    one_class_incorrect_score,
    two_class_sets_score,
)

__all__ = [
    "coverage_score",
    "average_set_size",
    "one_class_correct_score",
    "one_class_incorrect_score",
    "two_class_sets_score",
    "empty_sets_score",
    "conformal_classification_summary",
]
