"""
Integrations with external logging and experiment tracking tools.

This module provides optional integrations with popular ML experiment
tracking tools. All integrations are opt-in and require installing
the corresponding optional dependencies.

Available Integrations
----------------------
mlflow : MLflow experiment tracking
    Install with: pip install conformalpy[mlflow]

Examples
--------
>>> from conformalpy.integrations.mlflow import ConformalMLflowCallback
>>> callback = ConformalMLflowCallback()
>>> clf = ConformalClassifier(model, alpha=0.1, callbacks=[callback])
"""

# Lazy imports to avoid requiring optional dependencies at module load time
__all__ = []

try:
    from .mlflow import (  # noqa: F401
        MLFLOW_AVAILABLE,
        ConformalMLflowCallback,
        log_calibration,
        log_prediction,
    )

    __all__.extend(
        [
            "MLFLOW_AVAILABLE",
            "ConformalMLflowCallback",
            "log_calibration",
            "log_prediction",
        ]
    )
except ImportError:
    # MLflow not installed
    MLFLOW_AVAILABLE = False
