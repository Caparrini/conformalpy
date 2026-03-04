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
        X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
        X_train, X_calib, y_train, y_calib = train_test_split(X, y, test_size=0.4, random_state=42)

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
        X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
        X_train, X_calib, y_train, y_calib = train_test_split(X, y, test_size=0.4, random_state=42)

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
        assert callback.calibration_prefix == "cal_"
        assert callback.prediction_prefix == "test_"

    def test_callback_custom_parameters(self):
        """Callback should accept custom parameters."""
        try:
            from conformalpy.integrations.mlflow import ConformalMLflowCallback
        except ImportError:
            pytest.skip("MLflow not installed")

        callback = ConformalMLflowCallback(
            log_params=False,
            log_metrics=True,
            calibration_prefix="cal_custom_",
            prediction_prefix="pred_custom_"
        )
        assert callback.log_params is False
        assert callback.log_metrics is True
        assert callback.calibration_prefix == "cal_custom_"
        assert callback.prediction_prefix == "pred_custom_"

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
        X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train[:150], y_train[:150])

        X_calib = X_train[150:]
        y_calib = y_train[150:]

        return model, X_calib, y_calib, X_test, y_test

    @pytest.fixture
    def setup_regressor_data(self):
        """Create data for regressor tests."""
        X, y = make_regression(n_samples=500, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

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
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_params") as mock_log_params,
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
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
        prediction_sets = np.array(
            [
                [True, False],
                [False, True],
                [True, True],
            ]
        )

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
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            prediction_sets = [[0], [1]]

            log_prediction(prediction_sets, prefix="test_")

            call_args = mock_log_metrics.call_args[0][0]
            # All metric names should have prefix
            for key in call_args:
                assert key.startswith("test_")


class TestNewMetrics:
    """Tests for new metrics: n_samples, coverage_gap, per-class coverage, SI composition."""

    def test_n_samples_logged(self):
        """n_samples should be logged."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            prediction_sets = [[0], [1], [0, 1], [0]]

            log_prediction(prediction_sets, prefix="test_")

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_n_samples" in call_args
            assert call_args["test_n_samples"] == 4

    def test_coverage_gap_logged(self):
        """coverage_gap should be logged when alpha is provided."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # idx 0: pred={0}, true=0 -> covered
            # idx 1: pred={1}, true=1 -> covered
            # idx 2: pred={0,1}, true=0 -> covered
            # idx 3: pred={0}, true=1 -> NOT covered
            prediction_sets = [[0], [1], [0, 1], [0]]
            y_true = np.array([0, 1, 0, 1])

            log_prediction(prediction_sets, y_true, prefix="test_", alpha=0.1)

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_coverage_gap" in call_args
            # Coverage = 3/4 = 0.75, target = 0.9, gap = 0.75 - 0.9 = -0.15
            expected_gap = 0.75 - 0.9
            assert abs(call_args["test_coverage_gap"] - expected_gap) < 0.01

    def test_per_class_coverage_binary(self):
        """Per-class coverage should be logged for binary classification."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # Class 0: covered in samples 0, 2; Class 1: covered in samples 1, 3
            prediction_sets = [[0], [1], [0, 1], [0, 1]]
            y_true = np.array([0, 1, 0, 1])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=2)

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_coverage_class_0" in call_args
            assert "test_coverage_class_1" in call_args

            # Class 0 appears at indices 0, 2: covered at 0 (yes), 2 (yes) = 100%
            assert call_args["test_coverage_class_0"] == 1.0
            # Class 1 appears at indices 1, 3: covered at 1 (yes), 3 (yes) = 100%
            assert call_args["test_coverage_class_1"] == 1.0

    def test_per_class_coverage_multiclass(self):
        """Per-class coverage should be logged for multiclass classification."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # Class 0 at idx 0,3; Class 1 at idx 1,4; Class 2 at idx 2,5
            prediction_sets = [[0], [1], [2], [0, 1], [1], [1, 2]]
            y_true = np.array([0, 1, 2, 0, 1, 2])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=3)

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_coverage_class_0" in call_args
            assert "test_coverage_class_1" in call_args
            assert "test_coverage_class_2" in call_args

            # Class 0: idx 0 (covered), 3 (covered) = 100%
            assert call_args["test_coverage_class_0"] == 1.0
            # Class 1: idx 1 (covered), 4 (covered) = 100%
            assert call_args["test_coverage_class_1"] == 1.0
            # Class 2: idx 2 (covered), 5 (covered) = 100%
            assert call_args["test_coverage_class_2"] == 1.0

    def test_si_composition_binary(self):
        """SI composition (FP/FN rates) should be logged for binary classification."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # SI cases: singleton incorrect
            # idx 0: pred={0}, true=1 -> FN
            # idx 1: pred={1}, true=0 -> FP
            # idx 2: pred={0}, true=1 -> FN
            # idx 3: pred={1}, true=0 -> FP
            prediction_sets = [[0], [1], [0], [1]]
            y_true = np.array([1, 0, 1, 0])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=2)

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_si_fp_rate" in call_args
            assert "test_si_fn_rate" in call_args

            # 2 FP, 2 FN out of 4 SI total
            assert call_args["test_si_fp_rate"] == 0.5
            assert call_args["test_si_fn_rate"] == 0.5

    def test_si_composition_multiclass(self):
        """SI composition (over/under prediction) should be logged for multiclass."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # SI cases: singleton incorrect
            # idx 0: pred={2}, true=0 -> overprediction (2 > 0)
            # idx 1: pred={0}, true=2 -> underprediction (0 < 2)
            # idx 2: pred={2}, true=1 -> overprediction (2 > 1)
            # idx 3: pred={1}, true=2 -> underprediction (1 < 2)
            prediction_sets = [[2], [0], [2], [1]]
            y_true = np.array([0, 2, 1, 2])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=3)

            call_args = mock_log_metrics.call_args[0][0]
            assert "test_si_overpred_rate" in call_args
            assert "test_si_underpred_rate" in call_args

            # 2 overpredictions, 2 underpredictions out of 4 SI total
            assert call_args["test_si_overpred_rate"] == 0.5
            assert call_args["test_si_underpred_rate"] == 0.5

    def test_no_si_cases(self):
        """Should handle case with no SI outcomes gracefully."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # All correct or uncertain
            prediction_sets = [[0], [1], [0, 1], [0, 1]]
            y_true = np.array([0, 1, 0, 1])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=2)

            call_args = mock_log_metrics.call_args[0][0]
            # SI metrics should not be present when there are no SI outcomes
            assert "test_si_fp_rate" not in call_args
            assert "test_si_fn_rate" not in call_args

    def test_boolean_array_format_with_new_metrics(self):
        """New metrics should work with boolean array format."""
        try:
            import mlflow

            from conformalpy.integrations.mlflow import log_prediction
        except ImportError:
            pytest.skip("MLflow not installed")

        mock_run = MagicMock()
        with (
            patch.object(mlflow, "active_run", return_value=mock_run),
            patch.object(mlflow, "log_metrics") as mock_log_metrics,
        ):
            # Boolean array: (n_samples, n_classes)
            # idx 0: pred={0}, true=0 -> class 0 covered
            # idx 1: pred={1}, true=1 -> class 1 covered
            # idx 2: pred={0,1}, true=0 -> class 0 covered
            # idx 3: pred={0}, true=1 -> class 1 NOT covered
            prediction_sets = np.array(
                [
                    [True, False],   # 0
                    [False, True],   # 1
                    [True, True],    # 0,1
                    [True, False],   # 0
                ]
            )
            y_true = np.array([0, 1, 0, 1])

            log_prediction(prediction_sets, y_true, prefix="test_", n_classes=2, alpha=0.1)

            call_args = mock_log_metrics.call_args[0][0]

            # Basic metrics
            assert "test_n_samples" in call_args
            assert call_args["test_n_samples"] == 4

            # Coverage gap
            assert "test_coverage_gap" in call_args

            # Per-class coverage
            assert "test_coverage_class_0" in call_args
            assert "test_coverage_class_1" in call_args

            # Coverage for class 0: samples at idx 0,2 -> both have class 0 in pred set = 100%
            assert call_args["test_coverage_class_0"] == 1.0
            # Coverage for class 1: samples at idx 1,3 -> idx 1 has class 1 (yes), idx 3 NO = 50%
            assert call_args["test_coverage_class_1"] == 0.5


