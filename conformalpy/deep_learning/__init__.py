"""
Deep Learning Integration for Conformal Prediction.

This module provides wrappers to use PyTorch and Keras/TensorFlow models
with conformal prediction. Both are optional dependencies.

Classes
-------
TorchClassifierWrapper
    Wraps PyTorch classifiers for use with ConformalClassifier.
TorchRegressorWrapper
    Wraps PyTorch regressors for use with ConformalRegressor.
KerasClassifierWrapper
    Wraps Keras classifiers for use with ConformalClassifier.
KerasRegressorWrapper
    Wraps Keras regressors for use with ConformalRegressor.

Functions
---------
is_torch_available
    Check if PyTorch is installed.
is_keras_available
    Check if Keras/TensorFlow is installed.

Installation
------------
PyTorch:
    pip install torch

Keras/TensorFlow:
    pip install tensorflow
    # or
    pip install keras

Examples
--------
>>> from conformalpy.deep_learning import TorchClassifierWrapper
>>> from conformalpy.classifier import ConformalClassifier
>>>
>>> # Wrap your PyTorch model
>>> wrapped_model = TorchClassifierWrapper(pytorch_model)
>>>
>>> # Use with conformal prediction
>>> cc = ConformalClassifier(model=wrapped_model, alpha=0.1)
>>> cc.calibrate(X_calib, y_calib)
>>> pred_sets = cc.predict(X_test)
"""

from .utils import is_torch_available, is_keras_available

# Lazy imports to avoid requiring PyTorch/Keras
__all__ = [
    "is_torch_available",
    "is_keras_available",
]

# Import wrappers only if available
def __getattr__(name):
    """Lazy import of wrapper classes."""
    if name in ("TorchClassifierWrapper", "TorchRegressorWrapper"):
        if not is_torch_available():
            raise ImportError(
                f"{name} requires PyTorch. Install with: pip install torch"
            )
        from .torch_wrapper import TorchClassifierWrapper, TorchRegressorWrapper
        if name == "TorchClassifierWrapper":
            return TorchClassifierWrapper
        return TorchRegressorWrapper

    if name in ("KerasClassifierWrapper", "KerasRegressorWrapper"):
        if not is_keras_available():
            raise ImportError(
                f"{name} requires Keras/TensorFlow. Install with: pip install tensorflow"
            )
        from .keras_wrapper import KerasClassifierWrapper, KerasRegressorWrapper
        if name == "KerasClassifierWrapper":
            return KerasClassifierWrapper
        return KerasRegressorWrapper

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
