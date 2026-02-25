"""Edge case tests for ConformalRegressor.

Tests for empty calibration sets and small sample warnings.
"""

import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from conformalpy.regressor.conformal_regressor import ConformalRegressor


@pytest.fixture
def fitted_model():
    """Return a fitted regression model."""
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    model = Ridge()
    model.fit(X, y)
    return model


class TestEmptyCalibrationSet:
    """Tests for empty calibration sets."""

    def test_empty_calibration_raises(self, fitted_model):
        """Empty calibration set should raise ValueError."""
        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        with pytest.raises(ValueError, match="empty"):
            cr.calibrate(np.empty((0, 5)), np.array([]))


class TestSmallCalibrationSetWarning:
    """Tests for small calibration set warnings."""

    def test_small_calibration_warns(self, fitted_model):
        """Calibration set with < 10 samples should warn."""
        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        X_small = np.random.randn(5, 5)
        y_small = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cr.calibrate(X_small, y_small)
            assert any("only 5 samples" in str(warning.message) for warning in w)

    def test_normal_calibration_no_warning(self, fitted_model):
        """Normal-sized calibration set should not warn."""
        cr = ConformalRegressor(model=fitted_model, alpha=0.1)
        X_calib = np.random.randn(50, 5)
        y_calib = X_calib @ np.array([1, 2, 3, 4, 5])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cr.calibrate(X_calib, y_calib)
            coverage_warnings = [
                warning for warning in w if "samples" in str(warning.message) and "conservative" in str(warning.message)
            ]
            assert len(coverage_warnings) == 0
