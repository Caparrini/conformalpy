"""
Time Series and Online Conformal Prediction.

This module provides conformal prediction methods for temporal data and
non-exchangeable sequences, with online learning and adaptive coverage.

The main class is :class:`AdaptiveConformalClassifier` which implements
Adaptive Conformal Inference (ACI) for classification tasks with potential
distribution shift.

Provided classes
----------------
AdaptiveConformalClassifier
    Online classifier with adaptive alpha (ACI) for non-exchangeable data.
AdaptiveConformalRegressor
    Online regressor with adaptive alpha (ACI) for non-exchangeable data.

References
----------
.. [1] Gibbs, I., & Candès, E. (2021).
       "Adaptive Conformal Inference Under Distribution Shift."
       Advances in Neural Information Processing Systems (NeurIPS).
"""

from .adaptive_conformal import AdaptiveConformalClassifier
from .adaptive_conformal_regressor import AdaptiveConformalRegressor

__all__ = [
    "AdaptiveConformalClassifier",
    "AdaptiveConformalRegressor",
]
