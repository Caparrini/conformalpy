"""
Nonconformity score functions for conformal prediction.

**Classification:**

- :func:`lac_nonconformity` (LAC): Smallest sets, may be empty
- :func:`aps_nonconformity` (APS): Adaptive, no empty sets
- :func:`raps_nonconformity` (RAPS): Regularized APS, smaller sets
- :func:`saps_nonconformity` (SAPS): Sorted APS, robust to miscalibration

Note: ``hinge_nonconformity`` is equivalent to LAC in binary classification
but differs in multiclass (it uses the margin between the top competing class
and the true class).

**Regression:**

- :func:`absolute_residual`: ``|y - y_pred|`` (standard, symmetric)
- :func:`signed_residual`: ``y - y_pred`` (for asymmetric intervals)
- :func:`normalized_residual`: ``|y - y_pred| / sigma`` (adaptive)
- :func:`gamma_residual`: ``|y - y_pred| / |y_pred|`` (proportional)
- :func:`compute_conformal_quantile`: quantile with finite-sample correction

Example
-------
>>> from conformalpy.nonconformity.classification import lac_nonconformity
>>> from conformalpy.nonconformity.regression import absolute_residual
"""

from .classification import (
    aps_nonconformity,
    hinge_nonconformity,  # Equivalent to LAC for binary; distinct for multiclass
    inverse_probability_nonconformity,
    lac_nonconformity,
    prob_complement_nonconformity,  # Deprecated alias
    raps_nonconformity,
    saps_nonconformity,
)
from .regression import (
    absolute_residual,
    compute_conformal_quantile,
    gamma_residual,
    normalized_residual,
    signed_residual,
)

__all__ = [
    # Classification
    "lac_nonconformity",
    "hinge_nonconformity",  # Equivalent to LAC for binary; distinct for multiclass
    "inverse_probability_nonconformity",
    "prob_complement_nonconformity",  # Deprecated alias
    "aps_nonconformity",
    "raps_nonconformity",
    "saps_nonconformity",
    # Regression
    "absolute_residual",
    "signed_residual",
    "normalized_residual",
    "gamma_residual",
    "compute_conformal_quantile",
]
