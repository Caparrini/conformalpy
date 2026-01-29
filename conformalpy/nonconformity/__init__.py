"""
Nonconformity score functions for conformal prediction.

This module provides different nonconformity measures for classification:

- :func:`hinge_nonconformity` (Hinge/Inverse Probability): Smallest sets, may be empty
- :func:`aps_nonconformity` (APS): Adaptive, no empty sets
- :func:`raps_nonconformity` (RAPS): Regularized APS, smaller sets

Example
-------
>>> from conformalpy.nonconformity.classification import (
...     hinge_nonconformity,
...     aps_nonconformity,
...     raps_nonconformity,
... )
"""

from .classification import (
    aps_nonconformity,
    hinge_nonconformity,
    inverse_probability_nonconformity,
    prob_complement_nonconformity,  # Deprecated alias
    raps_nonconformity,
)

__all__ = [
    "hinge_nonconformity",
    "inverse_probability_nonconformity",
    "prob_complement_nonconformity",  # Deprecated alias for backward compatibility
    "aps_nonconformity",
    "raps_nonconformity",
]
