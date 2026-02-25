# File: conformalpy/regressor/__init__.py
"""
Conformal Regressor module.

This module provides conformal prediction for regression tasks,
producing prediction intervals with coverage guarantees.

Provided classes
----------------
ConformalRegressor
    Split conformal prediction with fixed-width intervals.
CQR
    Conformalized Quantile Regression with adaptive intervals.
NormalizedConformalRegressor
    Normalized conformal prediction with adaptive intervals.
JackknifePlusRegressor
    Jackknife+ (LOO/CV+) conformal prediction.
MultiOutputConformalRegressor
    Multi-output conformal prediction with joint coverage.
"""

from conformalpy.regressor.conformal_predictive import (
    ConformalPredictiveDistribution,
    PredictiveDistribution,
)
from conformalpy.regressor.conformal_regressor import ConformalRegressor
from conformalpy.regressor.cqr import CQR
from conformalpy.regressor.jackknife_plus import JackknifePlusRegressor
from conformalpy.regressor.multi_output import MultiOutputConformalRegressor
from conformalpy.regressor.normalized_conformal import NormalizedConformalRegressor
from conformalpy.regressor.split_conformal import SplitConformalRegressor

__all__ = [
    "ConformalRegressor",
    "CQR",
    "JackknifePlusRegressor",
    "NormalizedConformalRegressor",
    "ConformalPredictiveDistribution",
    "PredictiveDistribution",
    "MultiOutputConformalRegressor",
    "SplitConformalRegressor",
]
