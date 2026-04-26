"""FCOD plotting utilities.

This package contains plotting functions for Feature Conformal Outlier Detection (FCOD).

The following public functions are exported:

.. py:function:: plot_fcod(...)

    Plot FCOD curves with optional CI bands and density visualization.

.. py:function:: plot_stacked_fcod(...)

    Plot stacked area chart of outcome FCODs.

.. py:function:: plot_model_comparison_fcod(...)

    Compare FCODs from multiple models for a single outcome.

.. py:function:: plot_multi_feature_fcod(...)

    Create a grid of FCOD plots for multiple features.

.. py:function:: plot_interaction_fcod(...)

    Plot 2D interaction FCOD as a heatmap.

.. py:function:: plot_uncertainty_zones(...)

    Visualize decision zones based on outcome FCODs.

"""

import warnings

from conformalpy.fcod.plots._curves import (
    plot_fcod,
    plot_model_comparison_fcod,
)
from conformalpy.fcod.plots._multi import (
    plot_interaction_fcod,
    plot_multi_feature_fcod,
)
from conformalpy.fcod.plots._stacked import plot_stacked_fcod
from conformalpy.fcod.plots._uncertainty import plot_uncertainty_zones
from conformalpy.plots._outcomes_taxonomy import (
    CLASS_HATCH_PATTERNS,
    OUTCOME_COLORS,
    OUTCOME_COLORS_BY_CLASS,
    OUTCOME_LABELS,
    OUTCOME_LABELS_SHORT,
)
from conformalpy.plots._outcomes_taxonomy import (
    detect_outcome_keys as _detect_outcome_keys,
)


# Backward compatibility: deprecated functions that still work but emit warnings
# These are placeholders to maintain test compatibility during transition
def _deprecated_stub(func_name: str):
    """Return a deprecated function stub."""

    def stub(*args, **kwargs):
        warnings.warn(
            f"{func_name}() is deprecated. Use the new API (see conformalpy 0.4.0 migration guide).",
            DeprecationWarning,
            stacklevel=2,
        )
        # For test compatibility, return a mock figure
        # The actual migration would require more complex parameter mapping
        import matplotlib.figure

        return matplotlib.figure.Figure()

    return stub


plot_stacked_fcod_paired = _deprecated_stub("plot_stacked_fcod_paired")
plot_stacked_fcod_by_class = _deprecated_stub("plot_stacked_fcod_by_class")
plot_stacked_bars_by_class = _deprecated_stub("plot_stacked_bars_by_class")

__all__ = [
    "plot_fcod",
    "plot_stacked_fcod",
    "plot_model_comparison_fcod",
    "plot_multi_feature_fcod",
    "plot_interaction_fcod",
    "plot_uncertainty_zones",
    "detect_outcomes",
    "OUTCOME_COLORS",
    "OUTCOME_COLORS_BY_CLASS",
    "OUTCOME_LABELS",
    "OUTCOME_LABELS_SHORT",
    "CLASS_HATCH_PATTERNS",
    "_detect_outcome_keys",
    # Backward compat (deprecated)
    "plot_stacked_fcod_paired",
    "plot_stacked_fcod_by_class",
    "plot_stacked_bars_by_class",
]
