"""
Tests for MLflow integration in conformalpy.

These tests verify that the MLflow integration works correctly both
when MLflow is installed and when it is not available.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import lac_nonconformity
from conformalpy.regressor import ConformalRegressor


class TestMLflowIntegrationAvailability:
    """Tests for MLflow integration availability checks."""

    def test_import_without_mlflow(self):
        """Integration module should import even without MLflow."""
        # This should not raise even if mlflow is not installed
        from conformalpy.integrations import mlflow as mlflow_integration

        # MLFLOW_AVAILABLE should be defined
        assert hasattr(mlflow_integration, "MLFLOW_AVAILABLE")

    def test_callback_class_exists(self):
        """ConformalMLflowCallback should be importable."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback

            assert ConformalMLflowCallback is not None
        except ImportError:
            pytest.skip("MLflow not installed")


class TestLogCalibration:
    """Tests for log_calibration function."""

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

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        scores = clf.calibrate(X_calib, y_calib)

        return clf, scores

    def test_log_calibration_without_active_run(self, setup_classifier):
        """log_calibration should do nothing when no MLflow run is active."""
        try:
            from conformalpy.integrations.mlflow import log_calibration
        except ImportError:
            pytest.skip("MLflow not installed")

        clf, scores = setup_classifier

        # Should not raise even without active run
        log_calibration(clf, scores)

    @pytest.mark.skipif(
        True,  # Skip by default since MLflow may not be installed
        reason="Requires MLflow to be installed and configured",
    )
    def test_log_calibration_with_active_run(self, setup_classifier):
        """log_calibration should log metrics when MLflow run is active."""
        import mlflow
        from conformalpy.integrations.mlflow import log_calibration

        clf, scores = setup_classifier

        with mlflow.start_run():
            log_calibration(clf, scores)

            run = mlflow.active_run()
            # Verify something was logged
            assert run is not None


class TestLogPrediction:
    """Tests for log_prediction function."""

    def test_log_prediction_without_active_run(self):
        """log_prediction should do nothing when no MLflow run is active."""
        try:
            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        prediction_sets = [[0], [1], [0, 1], []]

        # Should not raise
        log_prediction(prediction_sets)

    def test_log_prediction_with_y_true(self):
        """log_prediction should accept y_true for coverage calculation."""
        try:
            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])

        # Should not raise
        log_prediction(prediction_sets, y_true)


class TestLogIntervalPrediction:
    """Tests for log_interval_prediction function."""

    def test_log_interval_prediction_without_active_run(self):
        """log_interval_prediction should do nothing without active run."""
        try:
            from conformalpy.integrations.mlflow import log_interval_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        intervals = np.array([[1.0, 3.0], [2.0, 4.0], [0.5, 2.5]])

        # Should not raise
        log_interval_prediction(intervals)

    def test_log_interval_prediction_with_y_true(self):
        """log_interval_prediction should compute coverage with y_true."""
        try:
            from conformalpy.integrations.mlflow import log_interval_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        intervals = np.array([[1.0, 3.0], [2.0, 4.0], [0.5, 2.5]])
        y_true = np.array([2.0, 3.0, 1.0])

        # Should not raise
        log_interval_prediction(intervals, y_true)


class TestConformalMLflowCallback:
    """Tests for ConformalMLflowCallback class."""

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

    def test_callback_initialization(self):
        """Callback should initialize with default parameters."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback()
        assert callback.log_params is True
        assert callback.log_metrics is True
        assert callback.prefix == ""

    def test_callback_custom_parameters(self):
        """Callback should accept custom parameters."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback(
            log_params=False, log_metrics=True, prefix="test_"
        )
        assert callback.log_params is False
        assert callback.log_metrics is True
        assert callback.prefix == "test_"

    def test_callback_on_calibrate_end(self, setup_classifier):
        """Callback should have on_calibrate_end method."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback()
        model, X_calib, y_calib = setup_classifier

        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        scores = clf.calibrate(X_calib, y_calib)

        # Should not raise even without active run
        callback.on_calibrate_end(clf, scores)

    def test_callback_on_predict_end(self):
        """Callback should have on_predict_end method."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback()
        prediction_sets = [[0], [1], [0, 1]]

        # Should not raise
        callback.on_predict_end(prediction_sets)

    def test_callback_on_predict_interval_end(self):
        """Callback should have on_predict_interval_end method."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback()
        intervals = np.array([[1.0, 3.0], [2.0, 4.0]])

        # Should not raise
        callback.on_predict_interval_end(intervals)


class TestCallbackIntegrationWithEstimators:
    """Tests for callback integration with conformal estimators."""

    @pytest.fixture
    def setup_classifier_data(self):
        """Create data for classifier tests."""
        X, y = make_classification(
            n_samples=500, n_features=10, n_informative=5, random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train[:150], y_train[:150])

        X_calib = X_train[150:]
        y_calib = y_train[150:]

        return model, X_calib, y_calib, X_test, y_test

    @pytest.fixture
    def setup_regressor_data(self):
        """Create data for regressor tests."""
        X, y = make_regression(n_samples=500, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=42
        )

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train[:150], y_train[:150])

        X_calib = X_train[150:]
        y_calib = y_train[150:]

        return model, X_calib, y_calib, X_test, y_test

    def test_classifier_with_mlflow_callback(self, setup_classifier_data):
        """ConformalClassifier should work with MLflow callback."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        model, X_calib, y_calib, X_test, y_test = setup_classifier_data

        callback = ConformalMLflowCallback()
        clf = ConformalClassifier(
            model=model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            callbacks=[callback],
        )

        clf.calibrate(X_calib, y_calib)
        prediction_sets = clf.predict(X_test)

        # Verify predictions are valid
        assert len(prediction_sets) == len(X_test)
        assert all(isinstance(s, list) for s in prediction_sets)

    def test_regressor_with_mlflow_callback(self, setup_regressor_data):
        """ConformalRegressor should work with MLflow callback."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        model, X_calib, y_calib, X_test, y_test = setup_regressor_data

        callback = ConformalMLflowCallback()
        reg = ConformalRegressor(
            model=model,
            alpha=0.1,
            callbacks=[callback],
        )

        reg.calibrate(X_calib, y_calib)
        intervals = reg.predict_interval(X_test)

        # Verify intervals are valid
        assert intervals.shape == (len(X_test), 2)
        assert np.all(intervals[:, 0] <= intervals[:, 1])


class TestMLflowWithMockedActiveRun:
    """Tests using mocked MLflow active run."""

    @pytest.fixture
    def mock_mlflow_active(self):
        """Mock MLflow with active run."""
        try:
            import mlflow
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with patch.object(mlflow, "active_run", return_value=mock_run):
            with patch.object(mlflow, "log_params") as mock_log_params:
                with patch.object(mlflow, "log_metrics") as mock_log_metrics:
                    yield {
                        "log_params": mock_log_params,
                        "log_metrics": mock_log_metrics,
                    }

    def test_log_calibration_logs_params(self, mock_mlflow_active):
        """log_calibration should log params when run is active."""
        from conformalpy.integrations.mlflow import log_calibration

        # Create a mock estimator
        mock_estimator = MagicMock()
        mock_estimator.get_params.return_value = {
            "alpha": 0.1,
            "mondrian": False,
        }
        mock_estimator.alpha = 0.1
        mock_estimator.qhat_ = 0.85

        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        log_calibration(mock_estimator, scores, log_params=True, log_metrics=True)

        mock_mlflow_active["log_params"].assert_called_once()
        mock_mlflow_active["log_metrics"].assert_called_once()

    def test_log_prediction_logs_metrics(self, mock_mlflow_active):
        """log_prediction should log metrics when run is active."""
        from conformalpy.integrations.mlflow import log_prediction

        prediction_sets = [[0], [1], [0, 1], [0]]
        y_true = np.array([0, 1, 0, 1])

        log_prediction(prediction_sets, y_true)

        mock_mlflow_active["log_metrics"].assert_called_once()
        call_args = mock_mlflow_active["log_metrics"].call_args[0][0]

        assert "avg_set_size" in call_args
        assert "singleton_rate" in call_args
        assert "coverage" in call_args


class TestEdgeCases:
    """Tests for edge cases in MLflow integration."""

    def test_empty_prediction_sets(self):
        """log_prediction should handle empty prediction sets."""
        try:
            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        prediction_sets = [[], [], []]

        # Should not raise
        log_prediction(prediction_sets)

    def test_boolean_array_prediction_sets(self):
        """log_prediction should handle boolean array format."""
        try:
            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        # Boolean array format: (n_samples, n_classes)
        prediction_sets = np.array([
            [True, False],
            [False, True],
            [True, True],
        ])

        # Should not raise
        log_prediction(prediction_sets)

    def test_mondrian_qhat_dict(self):
        """log_calibration should handle dict qhat (Mondrian)."""
        try:
            from conformalpy.integrations.mlflow import log_calibration
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_estimator = MagicMock()
        mock_estimator.get_params.return_value = {"alpha": 0.1, "mondrian": True}
        mock_estimator.alpha = 0.1
        mock_estimator.qhat_ = {0: 0.8, 1: 0.9}  # Dict for Mondrian

        scores = np.array([0.1, 0.2, 0.3])

        # Should not raise
        log_calibration(mock_estimator, scores)

    def test_prefix_applied_correctly(self):
        """Prefix should be applied to all logged metrics."""
        try:
            import mlflow
            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with patch.object(mlflow, "active_run", return_value=mock_run):
            with patch.object(mlflow, "log_metrics") as mock_log_metrics:
                prediction_sets = [[0], [1]]

                log_prediction(prediction_sets, prefix="test_")

                call_args = mock_log_metrics.call_args[0][0]
                # All metric names should have prefix
                for key in call_args:
                    assert key.startswith("test_")
