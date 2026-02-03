# File: conformalpy/deep_learning/torch_wrapper.py
"""
PyTorch model wrappers for conformal prediction.

These wrappers adapt PyTorch models to work with conformalpy's
sklearn-like interface.
"""

from typing import Any, Optional, Union

import numpy as np

from .utils import get_torch_device

# Import torch at module level (this file only loaded when torch available)
import torch
import torch.nn as nn


class TorchClassifierWrapper:
    """
    Wrapper for PyTorch classification models.

    Adapts a PyTorch model to provide the sklearn-like interface
    expected by ConformalClassifier (predict_proba method).

    Parameters
    ----------
    model : torch.nn.Module
        Trained PyTorch classification model.
    device : str or torch.device, optional
        Device for inference. If None, uses CUDA if available.
    batch_size : int, default=256
        Batch size for inference.
    output_activation : str, default="softmax"
        Activation to apply to model outputs:
        - "softmax": Apply softmax (for logits output)
        - "sigmoid": Apply sigmoid (for binary classification logits)
        - "none": No activation (model already outputs probabilities)

    Attributes
    ----------
    model : torch.nn.Module
        The wrapped PyTorch model.
    device : torch.device
        Device used for inference.
    classes_ : ndarray
        Unique class labels (set after first predict_proba call).
    n_classes_ : int
        Number of classes.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from conformalpy.deep_learning import TorchClassifierWrapper
    >>> from conformalpy.classifier import ConformalClassifier
    >>>
    >>> # Your trained PyTorch model
    >>> class MyModel(nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.fc = nn.Linear(10, 3)
    ...     def forward(self, x):
    ...         return self.fc(x)  # Returns logits
    >>>
    >>> model = MyModel()
    >>> model.load_state_dict(torch.load("model.pt"))
    >>>
    >>> # Wrap for conformal prediction
    >>> wrapped = TorchClassifierWrapper(model, output_activation="softmax")
    >>>
    >>> # Use with ConformalClassifier
    >>> cc = ConformalClassifier(model=wrapped, alpha=0.1)
    >>> cc.calibrate(X_calib, y_calib)

    Notes
    -----
    The wrapper automatically:
    - Converts NumPy arrays to PyTorch tensors
    - Handles batching for large datasets
    - Applies the specified activation function
    - Converts outputs back to NumPy arrays
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        batch_size: int = 256,
        output_activation: str = "softmax",
    ):
        self.model = model
        self.device = get_torch_device(device)
        self.batch_size = batch_size
        self.output_activation = output_activation

        # Move model to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()

        # Will be set on first prediction
        self.classes_ = None
        self.n_classes_ = None

        self._validate_activation()

    def _validate_activation(self) -> None:
        """Validate activation parameter."""
        valid = ("softmax", "sigmoid", "none")
        if self.output_activation not in valid:
            raise ValueError(
                f"output_activation must be one of {valid}, "
                f"got {self.output_activation!r}"
            )

    def _apply_activation(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply activation function to model outputs."""
        if self.output_activation == "softmax":
            return torch.softmax(logits, dim=-1)
        elif self.output_activation == "sigmoid":
            return torch.sigmoid(logits)
        else:  # none
            return logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        probas : ndarray of shape (n_samples, n_classes)
            Predicted class probabilities.
        """
        X = np.asarray(X, dtype=np.float32)

        all_probas = []

        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch = X[i:i + self.batch_size]
                batch_tensor = torch.from_numpy(batch).to(self.device)

                outputs = self.model(batch_tensor)
                probas = self._apply_activation(outputs)

                all_probas.append(probas.cpu().numpy())

        result = np.vstack(all_probas)

        # Set classes on first call
        if self.classes_ is None:
            self.n_classes_ = result.shape[1]
            self.classes_ = np.arange(self.n_classes_)

        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)

    def __sklearn_is_fitted__(self) -> bool:
        """Return True to pass sklearn's fitted check."""
        return True


class TorchRegressorWrapper:
    """
    Wrapper for PyTorch regression models.

    Adapts a PyTorch model to provide the sklearn-like interface
    expected by ConformalRegressor (predict method).

    Parameters
    ----------
    model : torch.nn.Module
        Trained PyTorch regression model.
    device : str or torch.device, optional
        Device for inference. If None, uses CUDA if available.
    batch_size : int, default=256
        Batch size for inference.

    Examples
    --------
    >>> import torch.nn as nn
    >>> from conformalpy.deep_learning import TorchRegressorWrapper
    >>> from conformalpy.regressor import ConformalRegressor
    >>>
    >>> # Your trained PyTorch model
    >>> class MyRegressor(nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.fc = nn.Linear(10, 1)
    ...     def forward(self, x):
    ...         return self.fc(x)
    >>>
    >>> model = MyRegressor()
    >>> wrapped = TorchRegressorWrapper(model)
    >>>
    >>> # Use with ConformalRegressor
    >>> cr = ConformalRegressor(model=wrapped, alpha=0.1)
    >>> cr.calibrate(X_calib, y_calib)
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        batch_size: int = 256,
    ):
        self.model = model
        self.device = get_torch_device(device)
        self.batch_size = batch_size

        # Move model to device and set to eval mode
        self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predicted values.
        """
        X = np.asarray(X, dtype=np.float32)

        all_preds = []

        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch = X[i:i + self.batch_size]
                batch_tensor = torch.from_numpy(batch).to(self.device)

                outputs = self.model(batch_tensor)

                # Handle different output shapes
                if outputs.dim() > 1 and outputs.shape[1] == 1:
                    outputs = outputs.squeeze(-1)

                all_preds.append(outputs.cpu().numpy())

        return np.concatenate(all_preds)

    def __sklearn_is_fitted__(self) -> bool:
        """Return True to pass sklearn's fitted check."""
        return True


class TorchQuantileRegressorWrapper:
    """
    Wrapper for PyTorch quantile regression models (for CQR).

    Wraps a model that outputs lower and upper quantile predictions.

    Parameters
    ----------
    model_lower : torch.nn.Module
        Model trained for lower quantile.
    model_upper : torch.nn.Module
        Model trained for upper quantile.
    device : str or torch.device, optional
        Device for inference.
    batch_size : int, default=256
        Batch size for inference.

    Examples
    --------
    >>> from conformalpy.deep_learning import TorchQuantileRegressorWrapper
    >>> from conformalpy.regressor import CQR
    >>>
    >>> wrapped = TorchQuantileRegressorWrapper(model_lo, model_hi)
    >>> cqr = CQR(model_lower=wrapped, model_upper=wrapped, alpha=0.1)
    """

    def __init__(
        self,
        model_lower: nn.Module,
        model_upper: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        batch_size: int = 256,
    ):
        self.model_lower = model_lower
        self.model_upper = model_upper
        self.device = get_torch_device(device)
        self.batch_size = batch_size

        # Move models to device
        self.model_lower = self.model_lower.to(self.device)
        self.model_upper = self.model_upper.to(self.device)
        self.model_lower.eval()
        self.model_upper.eval()

    def predict_lower(self, X: np.ndarray) -> np.ndarray:
        """Predict lower quantile."""
        return self._predict_with_model(self.model_lower, X)

    def predict_upper(self, X: np.ndarray) -> np.ndarray:
        """Predict upper quantile."""
        return self._predict_with_model(self.model_upper, X)

    def _predict_with_model(self, model: nn.Module, X: np.ndarray) -> np.ndarray:
        """Predict with a specific model."""
        X = np.asarray(X, dtype=np.float32)
        all_preds = []

        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch = X[i:i + self.batch_size]
                batch_tensor = torch.from_numpy(batch).to(self.device)
                outputs = model(batch_tensor)
                if outputs.dim() > 1 and outputs.shape[1] == 1:
                    outputs = outputs.squeeze(-1)
                all_preds.append(outputs.cpu().numpy())

        return np.concatenate(all_preds)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict (returns mean of lower and upper)."""
        lower = self.predict_lower(X)
        upper = self.predict_upper(X)
        return (lower + upper) / 2

    def __sklearn_is_fitted__(self) -> bool:
        """Return True to pass sklearn's fitted check."""
        return True
