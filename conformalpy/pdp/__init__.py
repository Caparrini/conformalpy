"""
Deprecated: Use ``conformalpy.fcod`` instead.

The ``pdp`` module has been renamed to ``fcod`` (Feature-Conditioned Outcome
Distribution). This shim provides backward compatibility and will be removed
in v0.5.0.
"""

import warnings

warnings.warn(
    "The 'pdp' module has been renamed to 'fcod'. "
    "Import from 'conformalpy.fcod' instead. "
    "The 'pdp' module will be removed in v0.5.0.",
    DeprecationWarning,
    stacklevel=2,
)

from ..fcod import (  # noqa: E402
    OUTCOME_COLORS,
    OUTCOME_LABELS,
    OUTCOME_LABELS_SHORT,
    plot_uncertainty_zones,
    pointwise_binomial_ci,
)
from ..fcod import bootstrap_fcod_ci as bootstrap_pdp_ci  # noqa: E402
from ..fcod import compute_fcod as compute_outcome_pdp  # noqa: E402
from ..fcod import compute_fcod_smoothed as compute_outcome_pdp_smoothed  # noqa: E402
from ..fcod import compute_fcod_with_ci as compute_pdp_with_ci  # noqa: E402
from ..fcod import compute_interaction_fcod as compute_interaction_pdp  # noqa: E402
from ..fcod import compute_multi_feature_fcod as compute_multi_feature_pdp  # noqa: E402
from ..fcod import multi_feature_fcod_with_ci as multi_feature_pdp_with_ci  # noqa: E402
from ..fcod import plot_fcod as plot_outcome_pdp  # noqa: E402
from ..fcod import plot_interaction_fcod as plot_interaction_pdp  # noqa: E402
from ..fcod import plot_model_comparison_fcod as plot_model_comparison_pdp  # noqa: E402
from ..fcod import plot_multi_feature_fcod as plot_multi_feature_pdp  # noqa: E402
from ..fcod import plot_stacked_fcod as plot_stacked_outcome_pdp  # noqa: E402

__all__ = [
    # Core PDP computation (deprecated names)
    "compute_outcome_pdp",
    "compute_outcome_pdp_smoothed",
    "compute_multi_feature_pdp",
    "compute_interaction_pdp",
    # Confidence intervals
    "bootstrap_pdp_ci",
    "pointwise_binomial_ci",
    "compute_pdp_with_ci",
    "multi_feature_pdp_with_ci",
    # Visualization
    "plot_outcome_pdp",
    "plot_stacked_outcome_pdp",
    "plot_model_comparison_pdp",
    "plot_multi_feature_pdp",
    "plot_interaction_pdp",
    "plot_uncertainty_zones",
    # Constants
    "OUTCOME_COLORS",
    "OUTCOME_LABELS",
    "OUTCOME_LABELS_SHORT",
]
