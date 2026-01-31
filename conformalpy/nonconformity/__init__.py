"""
Nonconformity score functions for conformal prediction.

This module provides different nonconformity measures for classification:

- :func:`lac_nonconformity` (LAC): Smallest sets, may be empty
- :func:`aps_nonconformity` (APS): Adaptive, no empty sets
- :func:`raps_nonconformity` (RAPS): Regularized APS, smaller sets

Note: In binary classification, LAC and Hinge are mathematically equivalent.
``hinge_nonconformity`` is provided as an alias for backward compatibility.

Example
-------
>>> from conformalpy.nonconformity.classification import (
...     lac_nonconformity,
...     aps_nonconformity,
...     raps_nonconformity,
... )
"""

from .classification import (
    aps_nonconformity,
    hinge_nonconformity,  # Alias for lac_nonconformity (backward compatibility)
    inverse_probability_nonconformity,
    lac_nonconformity,
    prob_complement_nonconformity,  # Deprecated alias
    raps_nonconformity,
)

__all__ = [
    "lac_nonconformity",
    "hinge_nonconformity",  # Alias for backward compatibility
    "inverse_probability_nonconformity",
    "prob_complement_nonconformity",  # Deprecated alias
    "aps_nonconformity",
    "raps_nonconformity",
]
