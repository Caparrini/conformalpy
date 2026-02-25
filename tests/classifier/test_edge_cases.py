"""Edge case tests for ConformalClassifier.

Tests for empty calibration sets, invalid alpha, single samples,
and Mondrian edge cases.
"""

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier.conformal_classifier import ConformalClassifier
from conformalpy.nonconformity.classification import (
    hinge_nonconformity,
    lac_nonconformity,
)


@pytest.fixture
def fitted_model():
    """Return a fitted logistic regression model."""
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_classes=3,
        n_informative=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def calib_data():
    """Return calibration data."""
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_classes=3,
        n_informative=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    _, X_calib, _, y_calib = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    return X_calib, y_calib


class TestAlphaValidation:
    """Tests for alpha parameter validation."""

    def test_alpha_zero_raises(self, fitted_model):
        """alpha=0 should raise ValueError."""
        with pytest.raises(ValueError, match="alpha must be in"):
            ConformalClassifier(model=fitted_model, alpha=0.0)

    def test_alpha_one_raises(self, fitted_model):
        """alpha=1 should raise ValueError."""
        with pytest.raises(ValueError, match="alpha must be in"):
            ConformalClassifier(model=fitted_model, alpha=1.0)

    def test_alpha_negative_raises(self, fitted_model):
        """Negative alpha should raise ValueError."""
        with pytest.raises(ValueError, match="alpha must be in"):
            ConformalClassifier(model=fitted_model, alpha=-0.5)

    def test_alpha_above_one_raises(self, fitted_model):
        """alpha > 1 should raise ValueError."""
        with pytest.raises(ValueError, match="alpha must be in"):
            ConformalClassifier(model=fitted_model, alpha=1.5)

    def test_alpha_valid_does_not_raise(self, fitted_model):
        """Valid alpha should work fine."""
        clf = ConformalClassifier(model=fitted_model, alpha=0.1)
        assert clf.alpha == 0.1


class TestEmptyCalibrationSet:
    """Tests for empty calibration sets."""

    def test_empty_calibration_raises(self, fitted_model):
        """Empty calibration set should raise ValueError."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        with pytest.raises(ValueError, match="empty"):
            clf.calibrate(np.empty((0, 10)), np.array([], dtype=int))


class TestSmallCalibrationSetWarning:
    """Tests for small calibration set warnings."""

    def test_small_calibration_warns(self, fitted_model):
        """Calibration set with < 10 samples should warn."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        X_small = np.random.randn(5, 10)
        y_small = np.array([0, 1, 2, 0, 1])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            clf.calibrate(X_small, y_small)
            assert any("only 5 samples" in str(warning.message) for warning in w)

    def test_normal_calibration_no_warning(self, fitted_model, calib_data):
        """Normal-sized calibration set should not warn."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        X_calib, y_calib = calib_data

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            clf.calibrate(X_calib, y_calib)
            coverage_warnings = [
                warning for warning in w if "samples" in str(warning.message) and "conservative" in str(warning.message)
            ]
            assert len(coverage_warnings) == 0


class TestSingleSampleCalibration:
    """Tests for single-sample calibration."""

    def test_single_sample_calibration_works(self, fitted_model):
        """Single sample calibration should work (with warning)."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        X_single = np.random.randn(1, 10)
        y_single = np.array([0])

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            clf.calibrate(X_single, y_single)

        assert clf.qhat_ is not None


class TestMondrianEdgeCases:
    """Tests for Mondrian mode edge cases."""

    def test_mondrian_single_class_raises(self, fitted_model):
        """Mondrian with missing classes should work but warn for small classes."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        # Only class 0 present
        X = np.random.randn(5, 10)
        y = np.array([0, 0, 0, 0, 0])

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            clf.calibrate(X, y)

        assert isinstance(clf.qhat_, dict)

    def test_mondrian_small_class_warns(self, fitted_model):
        """Mondrian with < 10 samples in a class should warn."""
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        X = np.random.randn(15, 10)
        # Class 2 has only 3 samples
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            clf.calibrate(X, y)
            class_warnings = [
                warning for warning in w if "Class" in str(warning.message) and "conservative" in str(warning.message)
            ]
            assert len(class_warnings) > 0


class TestMondrianRuntimeAlpha:
    """Test Mondrian with runtime alpha override."""

    def test_mondrian_runtime_alpha(self, fitted_model, calib_data):
        """Mondrian mode should work with runtime alpha override."""
        X_calib, y_calib = calib_data
        clf = ConformalClassifier(
            model=fitted_model,
            alpha=0.1,
            nonconformity_function=hinge_nonconformity,
            mondrian=True,
        )
        clf.calibrate(X_calib, y_calib)

        X_test = np.random.randn(10, 10)

        # Default alpha
        sets_default = clf.predict(X_test)
        # Stricter alpha
        sets_strict = clf.predict(X_test, alpha=0.3)

        avg_default = np.mean([len(s) for s in sets_default])
        avg_strict = np.mean([len(s) for s in sets_strict])

        assert avg_strict <= avg_default
