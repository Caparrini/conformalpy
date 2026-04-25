"""Visualization utilities for conformal prediction analysis.

This package groups plotting helpers for:

- Classification coverage and prediction-set behavior.
- Outcome-distribution and profile diagnostics.
- Regression interval quality and calibration checks.

All public plotting functions are re-exported through this module for a
single import surface in the API reference.
"""

# Re-export items from _outcomes_taxonomy for public API
from ._outcomes_taxonomy import (
    BINARY_KEYS,
    CLASS_HATCH_PATTERNS,
    MULTICLASS_KEYS,
    OUTCOME_COLORS,
    OUTCOME_COLORS_BY_CLASS,
    OUTCOME_LABELS,
    OUTCOME_LABELS_SHORT,
    classify_prediction_set,
)
from .classification import (
    plot_balanced_conformal_coverage,
    plot_conformal_by_true_class,
    plot_conformal_coverage_by_class,
    plot_conformal_coverage_vs_confidence,
    plot_coverage_vs_confidence,
    plot_nonconformity_scores,
    plot_prediction_profiles_by_feature_class,
    plot_prediction_set_profiles_by_category,
    plot_prediction_set_profiles_by_feature,
    plot_prediction_set_profiles_split_by_true,
    plot_prediction_set_size_distribution,
    plot_set_size_vs_true_label,
    plot_singleton_confusion_matrix,
)
from .outcomes import (
    plot_outcome_distribution_by_bins,
    plot_outcome_distribution_by_category,
)
from .regression import (
    plot_coverage_by_alpha,
    plot_interval_widths,
    plot_prediction_intervals,
    plot_residuals_vs_intervals,
)

__all__ = [
    # Classification/coverage plots
    "plot_coverage_vs_confidence",
    "plot_prediction_set_size_distribution",
    "plot_set_size_vs_true_label",
    "plot_nonconformity_scores",
    "plot_conformal_coverage_vs_confidence",
    "plot_conformal_coverage_by_class",
    "plot_balanced_conformal_coverage",
    "plot_conformal_by_true_class",
    # Prediction set profile plots
    "plot_prediction_set_profiles_by_feature",
    "plot_prediction_set_profiles_by_category",
    "plot_prediction_set_profiles_split_by_true",
    "plot_prediction_profiles_by_feature_class",
    # Singleton confusion matrix
    "plot_singleton_confusion_matrix",
    # Outcome distribution plots
    "plot_outcome_distribution_by_bins",
    "plot_outcome_distribution_by_category",
    # Regression plots
    "plot_prediction_intervals",
    "plot_interval_widths",
    "plot_coverage_by_alpha",
    "plot_residuals_vs_intervals",
    # Taxonomy and helpers (public API)
    "OUTCOME_COLORS",
    "OUTCOME_COLORS_BY_CLASS",
    "OUTCOME_LABELS",
    "OUTCOME_LABELS_SHORT",
    "CLASS_HATCH_PATTERNS",
    "classify_prediction_set",
    "BINARY_KEYS",
    "MULTICLASS_KEYS",
]
