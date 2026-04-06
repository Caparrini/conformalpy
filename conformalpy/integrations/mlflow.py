"""
Optional MLflow integration for conformalpy.

This module provides experiment tracking capabilities for conformal prediction
using MLflow. It logs calibration parameters, nonconformity score statistics,
and prediction metrics to the active MLflow run.

The integration is optional and requires MLflow to be installed:

    pip install conformalpy[mlflow]

Or directly:

    pip install mlflow>=2.0

Examples
--------
Basic verbose output (no MLflow):

>>> clf = ConformalClassifier(model, alpha=0.1, verbose=2)
>>> clf.calibrate(X_calib, y_calib)
[conformalpy] Calibrating on 10000 samples, alpha=0.1
[conformalpy] qhat=0.8234, score_mean=0.4521, score_std=0.2103

With MLflow integration:

>>> import mlflow
>>> from conformalpy.integrations.mlflow import ConformalMLflowCallback
>>>
>>> mlflow.set_experiment("conformal_lending_club")
>>>
>>> with mlflow.start_run():
...     clf = ConformalClassifier(
...         model,
...         alpha=0.1,
...         callbacks=[ConformalMLflowCallback()]
...     )
...     clf.calibrate(X_calib, y_calib)
...     preds = clf.predict(X_test)
...     # All params and metrics auto-logged to MLflow

Works with mlflow.autolog():

>>> mlflow.autolog()  # sklearn autolog captures get_params()
>>> clf = ConformalClassifier(model, alpha=0.1)
>>> clf.calibrate(X_calib, y_calib)
>>> # MLflow captures: alpha, mondrian, nonconformity_function, etc.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass

# Check if mlflow is available
try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore
    MLFLOW_AVAILABLE = False


def _is_active_run() -> bool:
    """Check if there's an active MLflow run."""
    if not MLFLOW_AVAILABLE or mlflow is None:
        return False
    return mlflow.active_run() is not None


def log_calibration(
    estimator: Any,
    scores: np.ndarray,
    *,
    log_params: bool = True,
    log_metrics: bool = True,
    prefix: str = "",
) -> None:
    """
    Log calibration metrics to active MLflow run.

    Parameters
    ----------
    estimator : ConformalClassifier or ConformalRegressor
        The calibrated conformal estimator. Must have `get_params()` method.
    scores : np.ndarray
        Nonconformity scores from calibration.
    log_params : bool, default=True
        Whether to log estimator parameters.
    log_metrics : bool, default=True
        Whether to log calibration metrics.
    prefix : str, default=""
        Prefix for metric names (e.g., "train_" for "train_qhat").

    Notes
    -----
    Logged parameters (if log_params=True):
        - All parameters from `estimator.get_params(deep=False)`

    Logged metrics (if log_metrics=True):
        - `{prefix}alpha`: Significance level
        - `{prefix}qhat`: Calibrated quantile threshold
        - `{prefix}calib_n_samples`: Number of calibration samples
        - `{prefix}score_mean`: Mean nonconformity score
        - `{prefix}score_std`: Std of nonconformity scores
        - `{prefix}score_min`: Minimum score
        - `{prefix}score_max`: Maximum score
        - `{prefix}score_median`: Median score

    Examples
    --------
    >>> from conformalpy.integrations.mlflow import log_calibration
    >>> import mlflow
    >>>
    >>> with mlflow.start_run():
    ...     clf.calibrate(X_calib, y_calib)
    ...     log_calibration(clf, clf._calibration_scores)
    """
    if not _is_active_run():
        return

    # Log parameters
    if log_params:
        try:
            params = estimator.get_params(deep=False)
            # Filter out non-serializable params (like the model itself)
            serializable_params = {}
            for key, value in params.items():
                if isinstance(value, (bool, int, float, str, type(None))):
                    serializable_params[key] = value
                elif hasattr(value, "__name__"):
                    # Function/callable: log the name
                    serializable_params[key] = value.__name__
                elif hasattr(value, "__class__"):
                    # Object: log the class name
                    serializable_params[key] = value.__class__.__name__
            mlflow.log_params(serializable_params)
        except Exception:
            # Don't fail calibration if param logging fails
            pass

    # Log metrics
    if log_metrics:
        metrics = {}

        # Alpha
        alpha = getattr(estimator, "alpha", None)
        if alpha is not None:
            metrics[f"{prefix}alpha"] = float(alpha)

        # qhat
        qhat = getattr(estimator, "qhat_", None)
        if qhat is not None:
            if isinstance(qhat, (int, float, np.floating)):
                metrics[f"{prefix}qhat"] = float(qhat)
            elif isinstance(qhat, dict):
                # Mondrian: log per-class qhat
                for cls, qhat_val in qhat.items():
                    metrics[f"{prefix}qhat_class_{cls}"] = float(qhat_val)

        # Score statistics
        if len(scores) > 0:
            metrics[f"{prefix}calib_n_samples"] = len(scores)
            metrics[f"{prefix}score_mean"] = float(np.mean(scores))
            metrics[f"{prefix}score_std"] = float(np.std(scores))
            metrics[f"{prefix}score_min"] = float(np.min(scores))
            metrics[f"{prefix}score_max"] = float(np.max(scores))
            metrics[f"{prefix}score_median"] = float(np.median(scores))

        with contextlib.suppress(Exception):
            mlflow.log_metrics(metrics)


def log_prediction(
    prediction_sets: list[list[int]] | np.ndarray,
    y_true: np.ndarray | None = None,
    *,
    prefix: str = "",
    n_classes: int | None = None,
    alpha: float | None = None,
) -> None:
    """
    Log prediction metrics to active MLflow run.

    Parameters
    ----------
    prediction_sets : list of list of int, or np.ndarray
        Prediction sets for each sample. Can be:
        - List of lists (classification)
        - Boolean array of shape (n_samples, n_classes) or (n_samples, n_classes, n_alphas)
    y_true : np.ndarray, optional
        True labels for computing coverage. If None, only set size metrics
        are logged.
    prefix : str, default=""
        Prefix for metric names (e.g., "test_" for "test_coverage").
    n_classes : int, optional
        Number of classes (for computing relative set size). Inferred from
        prediction_sets if not provided.
    alpha : float, optional
        Significance level. If provided, computes coverage gap.

    Notes
    -----
    Logged metrics:
        - `{prefix}n_samples`: Number of test samples
        - `{prefix}avg_set_size`: Mean prediction set size
        - `{prefix}singleton_rate`: Proportion of single-class predictions
        - `{prefix}empty_rate`: Proportion of empty prediction sets
        - `{prefix}coverage`: Coverage (if y_true provided)
        - `{prefix}coverage_gap`: coverage - (1 - alpha) (if y_true and alpha provided)
        - `{prefix}coverage_class_{i}`: Per-class coverage for Mondrian (if y_true provided)
        - `{prefix}si_fp_rate`: False approval rate within SI outcomes (if y_true provided)
        - `{prefix}si_fn_rate`: False rejection rate within SI outcomes (if y_true provided)

    Examples
    --------
    >>> from conformalpy.integrations.mlflow import log_prediction
    >>> import mlflow
    >>>
    >>> with mlflow.start_run():
    ...     pred_sets = clf.predict(X_test)
    ...     log_prediction(pred_sets, y_test, prefix="test_", alpha=0.1)
    """
    if not _is_active_run():
        return

    metrics = {}

    # Handle different input formats
    if isinstance(prediction_sets, np.ndarray):
        # Boolean array format
        if prediction_sets.ndim == 2:
            # (n_samples, n_classes)
            set_sizes = prediction_sets.sum(axis=1)
        elif prediction_sets.ndim == 3:
            # (n_samples, n_classes, n_alphas) - use first alpha
            set_sizes = prediction_sets[:, :, 0].sum(axis=1)
        else:
            return
        n_samples = len(set_sizes)
        if n_classes is None:
            n_classes = prediction_sets.shape[1] if prediction_sets.ndim >= 2 else 2
    else:
        # List of lists format
        set_sizes = np.array([len(s) for s in prediction_sets])
        n_samples = len(set_sizes)
        if n_classes is None:
            n_classes = max((max(s) if s else 0 for s in prediction_sets), default=0) + 1

    # Basic metrics
    metrics[f"{prefix}n_samples"] = n_samples

    # Set size metrics
    metrics[f"{prefix}avg_set_size"] = float(np.mean(set_sizes))
    metrics[f"{prefix}singleton_rate"] = float(np.mean(set_sizes == 1))
    metrics[f"{prefix}empty_rate"] = float(np.mean(set_sizes == 0))
    if n_classes > 0:
        metrics[f"{prefix}avg_set_size_relative"] = float(np.mean(set_sizes) / n_classes)

    # Coverage (if y_true provided)
    if y_true is not None:
        y_true = np.asarray(y_true)
        if isinstance(prediction_sets, np.ndarray):
            # Boolean array: coverage = prediction_sets[i, y_true[i]]
            if prediction_sets.ndim == 2:
                covered = prediction_sets[np.arange(n_samples), y_true.astype(int)]
            else:
                covered = prediction_sets[np.arange(n_samples), y_true.astype(int), 0]
        else:
            # List of lists
            covered = np.array([y_true[i] in prediction_sets[i] for i in range(n_samples)])

        coverage = float(np.mean(covered))
        metrics[f"{prefix}coverage"] = coverage

        # Coverage gap (if alpha provided)
        if alpha is not None:
            coverage_gap = coverage - (1.0 - alpha)
            metrics[f"{prefix}coverage_gap"] = float(coverage_gap)

        # Per-class coverage (Mondrian CP)
        # This is crucial for understanding class-conditional coverage
        for class_idx in range(n_classes):
            class_mask = y_true == class_idx
            if np.sum(class_mask) > 0:
                if isinstance(prediction_sets, np.ndarray):
                    if prediction_sets.ndim == 2:
                        class_covered = prediction_sets[class_mask, class_idx]
                    else:
                        class_covered = prediction_sets[class_mask, class_idx, 0]
                else:
                    class_covered = np.array([class_idx in prediction_sets[i] for i in np.where(class_mask)[0]])
                metrics[f"{prefix}coverage_class_{class_idx}"] = float(np.mean(class_covered))

        # Outcome metrics (if y_true provided)
        # SI composition: within singleton incorrect (SI), what's the breakdown?
        from conformalpy.outcomes import outcome_summary

        stats = outcome_summary(prediction_sets, y_true, n_classes=n_classes)

        metrics[f"{prefix}sc_rate"] = stats["proportions"]["SC"]
        metrics[f"{prefix}si_rate"] = stats["proportions"]["SI"]
        metrics[f"{prefix}uncertainty_rate"] = stats["uncertainty_rate"]
        metrics[f"{prefix}confidence_rate"] = stats["confidence_rate"]
        if not np.isnan(stats["accuracy_when_confident"]):
            metrics[f"{prefix}accuracy_when_confident"] = stats["accuracy_when_confident"]

        # SI composition: false approval vs false rejection
        # SI = singleton incorrect = model predicted one class confidently, but was wrong
        # - False approval (FP): predicted positive, was actually negative
        # - False rejection (FN): predicted negative, was actually positive
        # For multiclass: we consider "positive" as the predicted class
        si_count = stats["counts"]["SI"]
        if si_count > 0:
            # Get SI mask
            from conformalpy.outcomes import get_outcome_mask

            si_mask = get_outcome_mask(prediction_sets, y_true, "SI", n_classes=n_classes)

            # For each SI sample, get predicted class (the singleton)
            if isinstance(prediction_sets, np.ndarray):
                # Boolean array format
                if prediction_sets.ndim == 2:
                    pred_sets_arr = prediction_sets
                else:
                    pred_sets_arr = prediction_sets[:, :, 0]
                # For SI, there's exactly one True value per row
                predicted_classes = np.argmax(pred_sets_arr[si_mask], axis=1)
            else:
                # List format
                si_indices = np.where(si_mask)[0]
                predicted_classes = np.array([list(prediction_sets[i])[0] for i in si_indices])

            y_true_si = y_true[si_mask]

            # For binary: FP = predicted 1, was 0; FN = predicted 0, was 1
            # For multiclass: we generalize as "predicted class > true class" vs "<"
            # A better approach: count per-class errors
            if n_classes == 2:
                # Classic FP/FN for binary
                fp_count = np.sum((predicted_classes == 1) & (y_true_si == 0))
                fn_count = np.sum((predicted_classes == 0) & (y_true_si == 1))
                metrics[f"{prefix}si_fp_rate"] = float(fp_count / si_count)
                metrics[f"{prefix}si_fn_rate"] = float(fn_count / si_count)
            else:
                # For multiclass: just track the distribution
                # "False approval" = predicted higher class than true
                # "False rejection" = predicted lower class than true
                # This is domain-specific, so we'll just log both directions
                fp_count = np.sum(predicted_classes > y_true_si)
                fn_count = np.sum(predicted_classes < y_true_si)
                metrics[f"{prefix}si_overpred_rate"] = float(fp_count / si_count)  # predicted higher
                metrics[f"{prefix}si_underpred_rate"] = float(fn_count / si_count)  # predicted lower

    with contextlib.suppress(Exception):
        mlflow.log_metrics(metrics)


def log_interval_prediction(
    intervals: np.ndarray,
    y_true: np.ndarray | None = None,
    *,
    prefix: str = "",
) -> None:
    """
    Log regression interval metrics to active MLflow run.

    Parameters
    ----------
    intervals : np.ndarray of shape (n_samples, 2)
        Prediction intervals. Column 0 is lower bound, column 1 is upper bound.
    y_true : np.ndarray, optional
        True values for computing coverage.
    prefix : str, default=""
        Prefix for metric names.

    Notes
    -----
    Logged metrics:
        - `{prefix}avg_interval_width`: Mean interval width
        - `{prefix}interval_width_std`: Std of interval widths
        - `{prefix}interval_coverage`: Coverage (if y_true provided)
    """
    if not _is_active_run():
        return

    metrics = {}

    # Interval width statistics
    widths = intervals[:, 1] - intervals[:, 0]
    metrics[f"{prefix}avg_interval_width"] = float(np.mean(widths))
    metrics[f"{prefix}interval_width_std"] = float(np.std(widths))
    metrics[f"{prefix}interval_width_min"] = float(np.min(widths))
    metrics[f"{prefix}interval_width_max"] = float(np.max(widths))

    # Coverage
    if y_true is not None:
        y_true = np.asarray(y_true)
        covered = (y_true >= intervals[:, 0]) & (y_true <= intervals[:, 1])
        metrics[f"{prefix}interval_coverage"] = float(np.mean(covered))

    with contextlib.suppress(Exception):
        mlflow.log_metrics(metrics)


class ConformalMLflowCallback:
    """
    Callback for automatic MLflow logging during conformal prediction.

    This callback automatically logs parameters and metrics to the active
    MLflow run when calibration and prediction methods are called.

    Parameters
    ----------
    log_params : bool, default=True
        Whether to log estimator parameters after calibration.
    log_metrics : bool, default=True
        Whether to log metrics after calibration and prediction.
    prefix : str, default=""
        Prefix for all logged metrics (e.g., "cv_fold_1_").

    Attributes
    ----------
    _calibration_logged : bool
        Whether calibration has been logged (to avoid duplicate logs).

    Examples
    --------
    >>> import mlflow
    >>> from conformalpy.integrations.mlflow import ConformalMLflowCallback
    >>>
    >>> mlflow.set_experiment("conformal_lending_club")
    >>>
    >>> with mlflow.start_run():
    ...     clf = ConformalClassifier(
    ...         model,
    ...         alpha=0.1,
    ...         callbacks=[ConformalMLflowCallback()]
    ...     )
    ...     clf.calibrate(X_calib, y_calib)
    ...     preds = clf.predict(X_test)

    With custom prefixes for multiple models:

    >>> with mlflow.start_run():
    ...     clf_90 = ConformalClassifier(
    ...         model,
    ...         alpha=0.1,
    ...         callbacks=[
    ...             ConformalMLflowCallback(
    ...                 calibration_prefix="alpha_90_cal_",
    ...                 prediction_prefix="alpha_90_test_",
    ...             )
    ...         ],
    ...     )
    ...     clf_95 = ConformalClassifier(
    ...         model,
    ...         alpha=0.05,
    ...         callbacks=[
    ...             ConformalMLflowCallback(
    ...                 calibration_prefix="alpha_95_cal_",
    ...                 prediction_prefix="alpha_95_test_",
    ...             )
    ...         ],
    ...     )

    See Also
    --------
    log_calibration : Standalone function for logging calibration.
    log_prediction : Standalone function for logging prediction.
    """

    def __init__(
        self,
        log_params: bool = True,
        log_metrics: bool = True,
        log_model: bool = True,
        calibration_prefix: str = "cal_",
        prediction_prefix: str = "test_",
    ):
        self.log_params = log_params
        self.log_metrics = log_metrics
        self.log_model = log_model
        self.calibration_prefix = calibration_prefix
        self.prediction_prefix = prediction_prefix
        self._calibration_logged = False
        self._model_logged = False

    def on_calibrate_end(
        self,
        estimator: Any,
        scores: np.ndarray,
    ) -> None:
        """
        Called after calibration completes.

        Parameters
        ----------
        estimator : estimator
            The calibrated conformal estimator.
        scores : np.ndarray
            Nonconformity scores from calibration.
        """
        if not MLFLOW_AVAILABLE:
            return

        # Only log params on first calibration
        log_params = self.log_params and not self._calibration_logged

        log_calibration(
            estimator,
            scores,
            log_params=log_params,
            log_metrics=self.log_metrics,
            prefix=self.calibration_prefix,
        )
        self._calibration_logged = True

        # Log the conformal model as artifact
        if self.log_model and not self._model_logged:
            with contextlib.suppress(Exception):
                import mlflow.sklearn

                mlflow.sklearn.log_model(estimator, artifact_path="conformal_model")
                self._model_logged = True

    def on_predict_end(
        self,
        prediction_sets: list[list[int]] | np.ndarray,
        y_true: np.ndarray | None = None,
        *,
        n_classes: int | None = None,
    ) -> None:
        """
        Called after prediction completes.

        Parameters
        ----------
        prediction_sets : list of list of int, or np.ndarray
            Prediction sets for each sample.
        y_true : np.ndarray, optional
            True labels for computing coverage.
        n_classes : int, optional
            Number of classes.
        """
        if not MLFLOW_AVAILABLE:
            return

        if not self.log_metrics:
            return

        log_prediction(
            prediction_sets,
            y_true,
            prefix=self.prediction_prefix,
            n_classes=n_classes,
        )

    def on_predict_interval_end(
        self,
        intervals: np.ndarray,
        y_true: np.ndarray | None = None,
    ) -> None:
        """
        Called after interval prediction completes (regression).

        Parameters
        ----------
        intervals : np.ndarray of shape (n_samples, 2)
            Prediction intervals.
        y_true : np.ndarray, optional
            True values for computing coverage.
        """
        if not MLFLOW_AVAILABLE:
            return

        if not self.log_metrics:
            return

        log_interval_prediction(
            intervals,
            y_true,
            prefix=self.prediction_prefix,
        )

    def on_score_end(self, prediction_sets, y_true=None, **kwargs):
        if not MLFLOW_AVAILABLE or not self.log_metrics:
            return

        log_prediction(
            prediction_sets,
            y_true,
            prefix=self.prediction_prefix,
            n_classes=kwargs.get("n_classes"),
        )
