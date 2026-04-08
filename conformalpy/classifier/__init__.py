"""Conformal classification algorithms.

This package exposes classification-oriented conformal predictors that return
set-valued predictions with finite-sample coverage guarantees.

Provided classes
----------------
ConformalClassifier
    Base class for multiclass conformal prediction.
CVPlusClassifier
    Cross-validation-plus conformal classifier.
JackknifePlusClassifier
    Jackknife+ variant for conformal classification.
ClusteredConformalClassifier
    Cluster-aware conformal classifier for grouped settings.
WeightedConformalClassifier
    Weighted conformal classifier for distribution shift scenarios.
GroupBalancedConformalClassifier
    Fairness-aware group-balanced conformal classifier.
SplitConformalClassifier
    Lightweight split-conformal classification wrapper.
"""

from .clustered_conformal import ClusteredConformalClassifier
from .conformal_classifier import ConformalClassifier
from .cv_plus import CVPlusClassifier
from .fair_conformal import GroupBalancedConformalClassifier
from .jackknife_plus import JackknifePlusClassifier
from .split_conformal import SplitConformalClassifier
from .weighted_conformal import WeightedConformalClassifier

__all__ = [
    "ConformalClassifier",
    "CVPlusClassifier",
    "JackknifePlusClassifier",
    "ClusteredConformalClassifier",
    "WeightedConformalClassifier",
    "GroupBalancedConformalClassifier",
    "SplitConformalClassifier",
]
