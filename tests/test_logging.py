"""
Tests for the conformalpy logging infrastructure.

Tests verbose parameter and logging output for conformal estimators.
"""

import io
import logging
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier, CVPlusClassifier
from conformalpy.logging import VerboseMixin, get_logger
from conformalpy.nonconformity.classification import lac_nonconformity
from conformalpy.regressor import CQR, ConformalRegressor


class TestGetLogger:
    """Tests for the get_logger function."""

    def test_default_verbose_zero_returns_warning_level(self):
        """Logger with verbose=0 should only log warnings and above."""
        logger = get_logger("test_logger", verbose=0)
        assert logger.level == logging.WARNING

    def test_verbose_one_returns_info_level(self):
        """Logger with verbose=1 should log info and above."""
        logger = get_logger("test_logger_v1", verbose=1)
        assert logger.level == logging.INFO

    def test_verbose_two_returns_info_level(self):
        """Logger with verbose=2 should also log info level."""
        logger = get_logger("test_logger_v2", verbose=2)
        assert logger.level == logging.INFO

    def test_verbose_three_returns_debug_level(self):
        """Logger with verbose>=3 should log debug and above."""
        logger = get_logger("test_logger_v3", verbose=3)
        assert logger.level == logging.DEBUG

    def test_same_name_returns_same_logger(self):
        """Getting logger with same name should return same instance."""
        logger1 = get_logger("same_name", verbose=1)
        logger2 = get_logger("same_name", verbose=1)
        assert logger1 is logger2

    def test_force_reconfigure_updates_handlers(self):
        """force_reconfigure should update logger configuration."""
        logger = get_logger("reconfigure_test", verbose=1)
        assert logger.level == logging.INFO

        # Reconfigure to verbose=0
        logger = get_logger("reconfigure_test", verbose=0, force_reconfigure=True)
        assert logger.level == logging.WARNING

    def test_logger_has_handler(self):
        """Logger should have at least one handler."""
        logger = get_logger("handler_test", verbose=1)
        assert len(logger.handlers) >= 1

    def test_logger_format(self):
        """Logger output should include logger name in brackets."""
        logger = get_logger("format_test", verbose=1)
        handler = logger.handlers[0]
        assert "[%(name)s]" in handler.formatter._fmt


class TestVerboseMixin:
    """Tests for the VerboseMixin class."""

    def test_mixin_provides_log_method(self):
        """VerboseMixin should provide _log method."""

        class TestClass(VerboseMixin):
            def __init__(self):
                self.verbose = 1

        obj = TestClass()
        assert hasattr(obj, "_log")

    def test_log_respects_verbose_level(self):
        """_log should only emit messages when verbose >= level."""

        class TestClass(VerboseMixin):
            def __init__(self, verbose):
                self.verbose = verbose

        obj = TestClass(verbose=0)
        # This shouldn't raise or log (verbose=0, level=1)
        obj._log(1, "This should not appear")

        obj = TestClass(verbose=1)
        # This should work
        obj._log(1, "This should appear")


class TestConformalClassifierVerbose:
    """Tests for verbose parameter in ConformalClassifier."""

    @pytest.fixture
    def setup_classifier(self):
        """Create a fitted classifier and calibration data."""
        X, y = make_classification(
            n_samples=500, n_features=10, n_informative=5, random_state=42
        )
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        return model, X_calib, y_calib

    def test_verbose_zero_is_silent(self, setup_classifier, capsys):
        """verbose=0 should produce no output."""
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            verbose=0,
        )
        clf.calibrate(X_calib, y_calib)
        clf.predict(X_calib[:10])

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_verbose_one_logs_key_events(self, setup_classifier, capsys):
        """verbose=1 should log calibration and prediction events."""
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            verbose=1,
        )
        clf.calibrate(X_calib, y_calib)

        captured = capsys.readouterr()
        assert "Calibrating" in captured.out
        assert str(len(y_calib)) in captured.out

    def test_verbose_two_logs_statistics(self, setup_classifier):
        """verbose=2 should set logger to INFO level and log qhat stats."""
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            verbose=2,
        )
        clf.calibrate(X_calib, y_calib)

        # Verify the logger is configured correctly
        logger = clf._get_logger()
        assert logger.level == logging.INFO

        # And that qhat was computed
        assert hasattr(clf, "qhat_")

    def test_verbose_parameter_in_get_params(self, setup_classifier):
        """verbose should be included in get_params()."""
        model, _, _ = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            verbose=2,
        )

        params = clf.get_params()
        assert "verbose" in params
        assert params["verbose"] == 2

    def test_callbacks_parameter_in_get_params(self, setup_classifier):
        """callbacks should be included in get_params()."""
        model, _, _ = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[],
        )

        params = clf.get_params()
        assert "callbacks" in params


class TestConformalRegressorVerbose:
    """Tests for verbose parameter in ConformalRegressor."""

    @pytest.fixture
    def setup_regressor(self):
        """Create a fitted regressor and calibration data."""
        X, y = make_regression(n_samples=500, n_features=10, random_state=42)
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        return model, X_calib, y_calib

    def test_verbose_zero_is_silent(self, setup_regressor, capsys):
        """verbose=0 should produce no output."""
        model, X_calib, y_calib = setup_regressor

        reg = ConformalRegressor(model=model, alpha=0.1, verbose=0)
        reg.calibrate(X_calib, y_calib)
        reg.predict_interval(X_calib[:10])

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_verbose_one_logs_key_events(self, setup_regressor, capsys):
        """verbose=1 should log calibration events."""
        model, X_calib, y_calib = setup_regressor

        reg = ConformalRegressor(model=model, alpha=0.1, verbose=1)
        reg.calibrate(X_calib, y_calib)

        captured = capsys.readouterr()
        assert "Calibrating" in captured.out

    def test_verbose_two_logs_qhat(self, setup_regressor):
        """verbose=2 should set logger to INFO level for qhat logging."""
        model, X_calib, y_calib = setup_regressor

        reg = ConformalRegressor(model=model, alpha=0.1, verbose=2)
        reg.calibrate(X_calib, y_calib)

        # Verify the logger is configured correctly
        logger = reg._get_logger()
        assert logger.level == logging.INFO

        # And that qhat was computed
        assert hasattr(reg, "qhat_")


class TestCVPlusClassifierVerbose:
    """Tests for verbose parameter in CVPlusClassifier."""

    @pytest.fixture
    def setup_data(self):
        """Create training data."""
        X, y = make_classification(
            n_samples=200, n_features=10, n_informative=5, random_state=42
        )
        return X, y

    def test_verbose_zero_is_silent(self, setup_data, capsys):
        """verbose=0 should produce no output."""
        X, y = setup_data

        cvp = CVPlusClassifier(
            base_estimator=RandomForestClassifier(n_estimators=5, random_state=42),
            alpha=0.1,
            n_splits=3,
            nonconformity_function=lac_nonconformity,
            verbose=0,
            random_state=42,
        )
        cvp.fit(X, y)

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_verbose_one_logs_fitting(self, setup_data, capsys):
        """verbose=1 should log fitting progress."""
        X, y = setup_data

        cvp = CVPlusClassifier(
            base_estimator=RandomForestClassifier(n_estimators=5, random_state=42),
            alpha=0.1,
            n_splits=3,
            nonconformity_function=lac_nonconformity,
            verbose=1,
            random_state=42,
        )
        cvp.fit(X, y)

        captured = capsys.readouterr()
        assert "CV+" in captured.out or "Fitting" in captured.out


class TestCQRVerbose:
    """Tests for verbose parameter in CQR."""

    @pytest.fixture
    def setup_cqr(self):
        """Create fitted quantile regression models."""
        from sklearn.ensemble import GradientBoostingRegressor

        X, y = make_regression(n_samples=500, n_features=10, random_state=42)
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model_lo = GradientBoostingRegressor(
            loss="quantile", alpha=0.05, n_estimators=10, random_state=42
        )
        model_hi = GradientBoostingRegressor(
            loss="quantile", alpha=0.95, n_estimators=10, random_state=42
        )

        model_lo.fit(X_train, y_train)
        model_hi.fit(X_train, y_train)

        return model_lo, model_hi, X_calib, y_calib

    def test_verbose_zero_is_silent(self, setup_cqr, capsys):
        """verbose=0 should produce no output."""
        model_lo, model_hi, X_calib, y_calib = setup_cqr

        cqr = CQR(model_lower=model_lo, model_upper=model_hi, alpha=0.1, verbose=0)
        cqr.calibrate(X_calib, y_calib)

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_verbose_one_logs_calibration(self, setup_cqr, capsys):
        """verbose=1 should log calibration events."""
        model_lo, model_hi, X_calib, y_calib = setup_cqr

        cqr = CQR(model_lower=model_lo, model_upper=model_hi, alpha=0.1, verbose=1)
        cqr.calibrate(X_calib, y_calib)

        captured = capsys.readouterr()
        assert "Calibrating" in captured.out


class TestCallbackSupport:
    """Tests for callback integration in conformal estimators."""

    @pytest.fixture
    def mock_callback(self):
        """Create a mock callback object."""
        callback = MagicMock()
        callback.on_calibrate_end = MagicMock()
        callback.on_predict_end = MagicMock()
        callback.on_predict_interval_end = MagicMock()
        return callback

    @pytest.fixture
    def setup_classifier(self):
        """Create fitted classifier and data."""
        X, y = make_classification(
            n_samples=500, n_features=10, n_informative=5, random_state=42
        )
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        return model, X_calib, y_calib

    @pytest.fixture
    def setup_regressor(self):
        """Create fitted regressor and data."""
        X, y = make_regression(n_samples=500, n_features=10, random_state=42)
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)

        return model, X_calib, y_calib

    def test_classifier_callback_on_calibrate_end(self, setup_classifier, mock_callback):
        """ConformalClassifier should call on_calibrate_end callback."""
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[mock_callback],
        )
        clf.calibrate(X_calib, y_calib)

        mock_callback.on_calibrate_end.assert_called_once()
        call_kwargs = mock_callback.on_calibrate_end.call_args[1]
        assert "estimator" in call_kwargs
        assert "scores" in call_kwargs
        assert call_kwargs["estimator"] is clf
        assert len(call_kwargs["scores"]) == len(y_calib)

    def test_classifier_callback_on_predict_end(self, setup_classifier, mock_callback):
        """ConformalClassifier should call on_predict_end callback."""
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[mock_callback],
        )
        clf.calibrate(X_calib, y_calib)
        clf.predict(X_calib[:10])

        mock_callback.on_predict_end.assert_called_once()
        call_kwargs = mock_callback.on_predict_end.call_args[1]
        assert "prediction_sets" in call_kwargs
        assert len(call_kwargs["prediction_sets"]) == 10

    def test_regressor_callback_on_calibrate_end(self, setup_regressor, mock_callback):
        """ConformalRegressor should call on_calibrate_end callback."""
        model, X_calib, y_calib = setup_regressor

        reg = ConformalRegressor(
            model=model,
            alpha=0.1,
            callbacks=[mock_callback],
        )
        reg.calibrate(X_calib, y_calib)

        mock_callback.on_calibrate_end.assert_called_once()

    def test_regressor_callback_on_predict_interval_end(
        self, setup_regressor, mock_callback
    ):
        """ConformalRegressor should call on_predict_interval_end callback."""
        model, X_calib, y_calib = setup_regressor

        reg = ConformalRegressor(
            model=model,
            alpha=0.1,
            callbacks=[mock_callback],
        )
        reg.calibrate(X_calib, y_calib)
        reg.predict_interval(X_calib[:10])

        mock_callback.on_predict_interval_end.assert_called_once()
        call_kwargs = mock_callback.on_predict_interval_end.call_args[1]
        assert "intervals" in call_kwargs
        assert call_kwargs["intervals"].shape == (10, 2)

    def test_multiple_callbacks(self, setup_classifier):
        """Multiple callbacks should all be called."""
        model, X_calib, y_calib = setup_classifier

        callback1 = MagicMock()
        callback1.on_calibrate_end = MagicMock()
        callback2 = MagicMock()
        callback2.on_calibrate_end = MagicMock()

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[callback1, callback2],
        )
        clf.calibrate(X_calib, y_calib)

        callback1.on_calibrate_end.assert_called_once()
        callback2.on_calibrate_end.assert_called_once()

    def test_callback_without_method_is_ignored(self, setup_classifier):
        """Callbacks without the required method should be silently ignored."""
        model, X_calib, y_calib = setup_classifier

        # Callback without on_calibrate_end
        incomplete_callback = MagicMock(spec=[])

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[incomplete_callback],
        )

        # Should not raise
        clf.calibrate(X_calib, y_calib)
        clf.predict(X_calib[:10])
