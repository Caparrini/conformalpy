# File: conformalpy/regressor/__init__.py
"""
Conformal Regressor module.

This module provides conformal prediction for regression tasks,
producing prediction intervals with coverage guarantees.

Classes
-------
ConformalRegressor
    Split conformal prediction with fixed-width intervals.
CQR
    Conformalized Quantile Regression with adaptive intervals.
NormalizedConformalRegressor
    Normalized conformal prediction with adaptive intervals.
"""

from conformalpy.regressor.conformal_regressor import ConformalRegressor
from conformalpy.regressor.cqr import CQR
from conformalpy.regressor.normalized_conformal import NormalizedConformalRegressor

__all__ = ["ConformalRegressor", "CQR", "NormalizedConformalRegressor"]
