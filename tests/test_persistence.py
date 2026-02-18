# File: tests/test_persistence.py
"""
Tests for model persistence (save/load calibrated models).

Conformal predictors need to save both the base model and
calibration state (qhat_, calibration_scores_, etc.).
"""

import os
import tempfile

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def classification_data():
    """Generate classification data."""
    np.random.seed(42)
    X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
    }


@pytest.fixture
def regression_data():
    """Generate regression data."""
    np.random.seed(42)
    X, y = make_regression(n_samples=500, n_features=10, noise=10, random_state=42)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calib": X_calib,
        "y_calib": y_calib,
        "X_test": X_test,
        "y_test": y_test,
    }


# =============================================================================
# Test: Classification Save/Load
# =============================================================================


class TestConformalClassifierPersistence:
    """Tests for ConformalClassifier save/load."""

    def test_save_load_roundtrip(self, classification_data):
        """Should save and load correctly."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.persistence import load_conformal_model, save_conformal_model

        # Create and calibrate
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(classification_data["X_train"], classification_data["y_train"])

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(classification_data["X_calib"], classification_data["y_calib"])

        # Get predictions before save
        pred_sets_before = cc.predict(classification_data["X_test"])

        # Save and load
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cc, filepath)
            cc_loaded = load_conformal_model(filepath)

            # Get predictions after load
            pred_sets_after = cc_loaded.predict(classification_data["X_test"])

            # Predictions should be identical
            assert pred_sets_before == pred_sets_after
        finally:
            os.unlink(filepath)

    def test_preserves_qhat(self, classification_data):
        """qhat_ should be preserved after load."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.persistence import load_conformal_model, save_conformal_model

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(classification_data["X_train"], classification_data["y_train"])

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(classification_data["X_calib"], classification_data["y_calib"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cc, filepath)
            cc_loaded = load_conformal_model(filepath)

            assert cc_loaded.qhat_ == cc.qhat_
        finally:
            os.unlink(filepath)

    def test_preserves_alpha(self, classification_data):
        """alpha should be preserved after load."""
        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.persistence import load_conformal_model, save_conformal_model

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(classification_data["X_train"], classification_data["y_train"])

        cc = ConformalClassifier(
            model=model,
            alpha=0.15,  # Non-default alpha
            nonconformity_function=lac_nonconformity,
        )
        cc.calibrate(classification_data["X_calib"], classification_data["y_calib"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cc, filepath)
            cc_loaded = load_conformal_model(filepath)

            assert cc_loaded.alpha == 0.15
        finally:
            os.unlink(filepath)


# =============================================================================
# Test: Regression Save/Load
# =============================================================================


class TestConformalRegressorPersistence:
    """Tests for ConformalRegressor save/load."""

    def test_save_load_roundtrip(self, regression_data):
        """Should save and load correctly."""
        from conformalpy.persistence import load_conformal_model, save_conformal_model
        from conformalpy.regressor import ConformalRegressor

        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(regression_data["X_train"], regression_data["y_train"])

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        # Get intervals before save
        intervals_before = cr.predict_interval(regression_data["X_test"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cr, filepath)
            cr_loaded = load_conformal_model(filepath)

            # Get intervals after load
            intervals_after = cr_loaded.predict_interval(regression_data["X_test"])

            # Intervals should be identical
            np.testing.assert_array_almost_equal(intervals_before, intervals_after)
        finally:
            os.unlink(filepath)

    def test_preserves_qhat(self, regression_data):
        """qhat_ should be preserved after load."""
        from conformalpy.persistence import load_conformal_model, save_conformal_model
        from conformalpy.regressor import ConformalRegressor

        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(regression_data["X_train"], regression_data["y_train"])

        cr = ConformalRegressor(model=model, alpha=0.1)
        cr.calibrate(regression_data["X_calib"], regression_data["y_calib"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cr, filepath)
            cr_loaded = load_conformal_model(filepath)

            assert cr_loaded.qhat_ == cr.qhat_
        finally:
            os.unlink(filepath)


# =============================================================================
# Test: CV+ Persistence
# =============================================================================


class TestCVPlusPersistence:
    """Tests for CVPlusClassifier persistence."""

    def test_save_load_roundtrip(self, classification_data):
        """Should save and load CVPlusClassifier correctly."""
        from sklearn.linear_model import LogisticRegression

        from conformalpy.classifier import CVPlusClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.persistence import load_conformal_model, save_conformal_model

        cvp = CVPlusClassifier(
            base_estimator=LogisticRegression(),
            alpha=0.1,
            n_splits=5,
            nonconformity_function=lac_nonconformity,
        )
        cvp.fit(classification_data["X_calib"], classification_data["y_calib"])

        pred_sets_before = cvp.predict(classification_data["X_test"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(cvp, filepath)
            cvp_loaded = load_conformal_model(filepath)

            pred_sets_after = cvp_loaded.predict(classification_data["X_test"])
            assert pred_sets_before == pred_sets_after
        finally:
            os.unlink(filepath)


# =============================================================================
# Test: Jackknife+ Persistence
# =============================================================================


class TestJackknifePlusPersistence:
    """Tests for JackknifePlusRegressor persistence."""

    def test_save_load_roundtrip(self, regression_data):
        """Should save and load JackknifePlusRegressor correctly."""
        from sklearn.linear_model import Ridge

        from conformalpy.persistence import load_conformal_model, save_conformal_model
        from conformalpy.regressor import JackknifePlusRegressor

        jp = JackknifePlusRegressor(
            base_estimator=Ridge(),
            alpha=0.1,
            cv=5,  # Use CV mode for speed
        )
        jp.fit(regression_data["X_calib"], regression_data["y_calib"])

        intervals_before = jp.predict_interval(regression_data["X_test"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            save_conformal_model(jp, filepath)
            jp_loaded = load_conformal_model(filepath)

            intervals_after = jp_loaded.predict_interval(regression_data["X_test"])
            np.testing.assert_array_almost_equal(intervals_before, intervals_after)
        finally:
            os.unlink(filepath)


# =============================================================================
# Test: Error Handling
# =============================================================================


class TestPersistenceErrors:
    """Tests for error handling."""

    def test_load_nonexistent_file_raises(self):
        """Loading nonexistent file should raise error."""
        from conformalpy.persistence import load_conformal_model

        with pytest.raises(FileNotFoundError):
            load_conformal_model("/nonexistent/path.pkl")

    def test_save_uncalibrated_warns(self, classification_data):
        """Saving uncalibrated model should warn."""
        import warnings

        from conformalpy.classifier import ConformalClassifier
        from conformalpy.nonconformity.classification import lac_nonconformity
        from conformalpy.persistence import save_conformal_model

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(classification_data["X_train"], classification_data["y_train"])

        cc = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        # NOT calibrated

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            filepath = f.name

        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                save_conformal_model(cc, filepath)
                # Should have warned about uncalibrated model
                assert any("calibrat" in str(warning.message).lower() for warning in w)
        finally:
            os.unlink(filepath)
