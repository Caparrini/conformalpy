"""
Nonconformity score functions for conformal prediction.

This module provides different nonconformity measures for classification:

- :func:`prob_complement_nonconformity` (LAC): Simple, smallest sets, may be empty
- :func:`aps_nonconformity` (APS): Adaptive, no empty sets
- :func:`raps_nonconformity` (RAPS): Regularized APS, smaller sets

Example
-------
>>> from conformalpy.nonconformity.classification import (
...     prob_complement_nonconformity,
...     aps_nonconformity,
...     raps_nonconformity,
... )
"""

from .classification import (
    aps_nonconformity,
    prob_complement_nonconformity,
    raps_nonconformity,
)

__all__ = [
    "prob_complement_nonconformity",
    "aps_nonconformity",
    "raps_nonconformity",
]
