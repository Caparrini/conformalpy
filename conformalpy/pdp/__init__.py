"""
Partial Dependence Plots for conformal prediction outcomes.

This module provides tools for computing and visualizing Partial Dependence
Plots (PDPs) that show how the proportion of each conformal outcome
(SC, SI, TS0, TS1) varies with feature values.

**Core PDP Computation:**
- :func:`compute_outcome_pdp`: Basic PDP computation
- :func:`compute_outcome_pdp_smoothed`: Smoothed PDPs for publication
- :func:`compute_multi_feature_pdp`: PDPs for multiple features
- :func:`compute_interaction_pdp`: 2D interaction PDPs

**Confidence Intervals:**
- :func:`bootstrap_pdp_ci`: Bootstrap-based confidence intervals
- :func:`pointwise_binomial_ci`: Analytical binomial intervals
- :func:`compute_pdp_with_ci`: Convenience wrapper
- :func:`multi_feature_pdp_with_ci`: Multiple features with CI

**Visualization:**
- :func:`plot_outcome_pdp`: Plot PDP curves with CI bands
- :func:`plot_stacked_outcome_pdp`: Stacked area chart
- :func:`plot_model_comparison_pdp`: Compare models
- :func:`plot_multi_feature_pdp`: Grid of feature PDPs
- :func:`plot_interaction_pdp`: 2D interaction heatmap
- :func:`plot_uncertainty_zones`: Decision zone visualization

Example
-------
>>> import numpy as np
>>> from conformalpy.pdp import compute_pdp_with_ci, plot_outcome_pdp
>>>
>>> # Compute PDP with bootstrap confidence intervals
>>> feature = np.random.randn(1000)
>>> pred_sets = [{0} if f > 0 else {0, 1} for f in feature]
>>> y_true = np.random.randint(0, 2, 1000)
>>>
>>> pdp = compute_pdp_with_ci(feature, pred_sets, y_true, n_bootstrap=100)
>>> ax = plot_outcome_pdp(pdp, xlabel="Feature X")
>>> plt.show()
"""

from .confidence_intervals import (
    bootstrap_pdp_ci,
    compute_pdp_with_ci,
    multi_feature_pdp_with_ci,
    pointwise_binomial_ci,
)
from .partial_dependence import (
    compute_interaction_pdp,
    compute_multi_feature_pdp,
    compute_outcome_pdp,
    compute_outcome_pdp_smoothed,
)
from .plots import (
    OUTCOME_COLORS,
    OUTCOME_LABELS,
    OUTCOME_LABELS_SHORT,
    plot_interaction_pdp,
    plot_model_comparison_pdp,
    plot_multi_feature_pdp,
    plot_outcome_pdp,
    plot_stacked_outcome_pdp,
    plot_uncertainty_zones,
)

__all__ = [
    # Core PDP computation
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
