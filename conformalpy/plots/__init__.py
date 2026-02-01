from .cap import plot_cap_basic, plot_cap_summary_beeswarm, plot_cap_distribution
from .cap_categorical import (
    plot_cap_by_category,
    plot_cap_distribution_by_category,
    plot_category_bucket_distribution,
    plot_reliability_by_category,
)
from .classification import (
    plot_coverage_vs_confidence,
    plot_prediction_set_size_distribution,
    plot_set_size_vs_true_label,
    plot_nonconformity_scores,
    plot_conformal_coverage_vs_confidence,
    plot_conformal_coverage_by_class,
    plot_balanced_conformal_coverage,
    plot_conformal_by_true_class,
    plot_prediction_set_profiles_by_feature,
    plot_prediction_set_profiles_by_category,
    plot_prediction_set_profiles_split_by_true,
    plot_prediction_profiles_by_feature_class,
    plot_singleton_confusion_matrix,
)
from .outcomes import (
    plot_outcome_distribution_by_bins,
    plot_outcome_distribution_by_category,
)

__all__ = [
    # CAP plots
    "plot_cap_basic",
    "plot_cap_summary_beeswarm",
    "plot_cap_distribution",
    # CAP categorical plots
    "plot_cap_by_category",
    "plot_reliability_by_category",
    "plot_category_bucket_distribution",
    "plot_cap_distribution_by_category",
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
]
