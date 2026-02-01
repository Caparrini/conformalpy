# File: conformalpy/regressor/__init__.py
"""
Conformal Regressor module.

This module provides conformal prediction for regression tasks,
producing prediction intervals with coverage guarantees.
"""

from conformalpy.regressor.conformal_regressor import ConformalRegressor

__all__ = ["ConformalRegressor"]
