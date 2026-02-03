# File: conformalpy/deep_learning/keras_wrapper.py
"""
Keras/TensorFlow model wrappers for conformal prediction.

These wrappers adapt Keras models to work with conformalpy's
sklearn-like interface.
"""

from typing import Any, Optional

import numpy as np

# Try to import keras (standalone or from tensorflow)
try:
    import keras
except ImportError:
    from tensorflow import keras


class KerasClassifierWrapper:
    """
    Wrapper for Keras classification models.

    Adapts a Keras model to provide the sklearn-like interface
    expected by ConformalClassifier (predict_proba method).

    Parameters
    ----------
    model : keras.Model
        Trained Keras classification model.
    batch_size : int, default=256
        Batch size for inference.
    output_activation : str, default="auto"
        How to interpret model outputs:
        - "auto": Detect from model's final layer
        - "softmax": Outputs are probabilities (softmax applied)
        - "sigmoid": Apply sigmoid to outputs
        - "none": No transformation

    Attributes
    ----------
    model : keras.Model
        The wrapped Keras model.
    classes_ : ndarray
        Unique class labels.
    n_classes_ : int
        Number of classes.

    Examples
    --------
    >>> from keras.models import Sequential
    >>> from keras.layers import Dense
    >>> from conformalpy.deep_learning import KerasClassifierWrapper
    >>> from conformalpy.classifier import ConformalClassifier
    >>>
    >>> # Your trained Keras model
    >>> model = Sequential([
    ...     Dense(64, activation='relu', input_shape=(10,)),
    ...     Dense(3, activation='softmax')
    ... ])
    >>> model.load_weights("model.h5")
    >>>
    >>> # Wrap for conformal prediction
    >>> wrapped = KerasClassifierWrapper(model)
    >>>
    >>> # Use with ConformalClassifier
    >>> cc = ConformalClassifier(model=wrapped, alpha=0.1)
    >>> cc.calibrate(X_calib, y_calib)

    Notes
    -----
    The wrapper automatically:
    - Handles batching for large datasets
    - Detects output activation from model architecture
    - Converts outputs to proper probability format
    """

    def __init__(
        self,
        model: Any,
        batch_size: int = 256,
        output_activation: str = "auto",
    ):
        self.model = model
        self.batch_size = batch_size
        self.output_activation = output_activation

        # Detect activation if auto
        if output_activation == "auto":
            self._detected_activation = self._detect_activation()
        else:
            self._detected_activation = output_activation

        # Will be set on first prediction
        self.classes_ = None
        self.n_classes_ = None

    def _detect_activation(self) -> str:
        """Detect output activation from model architecture."""
        try:
            # Get last layer
            last_layer = self.model.layers[-1]

            # Check activation
            if hasattr(last_layer, "activation"):
                activation_name = last_layer.activation.__name__
                if activation_name == "softmax":
                    return "softmax"
                elif activation_name == "sigmoid":
                    return "sigmoid"
        except Exception:
            pass

        # Default to assuming probabilities
        return "none"

    def _apply_activation(self, outputs: np.ndarray) -> np.ndarray:
        """Apply activation function if needed."""
        if self._detected_activation == "sigmoid":
            # Binary classification with sigmoid
            probs = 1 / (1 + np.exp(-outputs))
            if probs.ndim == 1 or probs.shape[1] == 1:
                probs = probs.flatten()
                return np.column_stack([1 - probs, probs])
            return probs
        elif self._detected_activation == "softmax":
            # Already probabilities
            return outputs
        else:
            # Assume already probabilities
            return outputs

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

        # Use Keras predict with batching
        outputs = self.model.predict(
            X,
            batch_size=self.batch_size,
            verbose=0,
        )

        probas = self._apply_activation(outputs)

        # Ensure 2D
        if probas.ndim == 1:
            probas = np.column_stack([1 - probas, probas])

        # Set classes on first call
        if self.classes_ is None:
            self.n_classes_ = probas.shape[1]
            self.classes_ = np.arange(self.n_classes_)

        return probas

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


class KerasRegressorWrapper:
    """
    Wrapper for Keras regression models.

    Adapts a Keras model to provide the sklearn-like interface
    expected by ConformalRegressor (predict method).

    Parameters
    ----------
    model : keras.Model
        Trained Keras regression model.
    batch_size : int, default=256
        Batch size for inference.

    Examples
    --------
    >>> from keras.models import Sequential
    >>> from keras.layers import Dense
    >>> from conformalpy.deep_learning import KerasRegressorWrapper
    >>> from conformalpy.regressor import ConformalRegressor
    >>>
    >>> model = Sequential([
    ...     Dense(64, activation='relu', input_shape=(10,)),
    ...     Dense(1)
    ... ])
    >>> model.load_weights("regressor.h5")
    >>>
    >>> wrapped = KerasRegressorWrapper(model)
    >>> cr = ConformalRegressor(model=wrapped, alpha=0.1)
    >>> cr.calibrate(X_calib, y_calib)
    """

    def __init__(
        self,
        model: Any,
        batch_size: int = 256,
    ):
        self.model = model
        self.batch_size = batch_size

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

        outputs = self.model.predict(
            X,
            batch_size=self.batch_size,
            verbose=0,
        )

        # Flatten if needed
        if outputs.ndim > 1:
            outputs = outputs.flatten()

        return outputs

    def __sklearn_is_fitted__(self) -> bool:
        """Return True to pass sklearn's fitted check."""
        return True


class KerasQuantileRegressorWrapper:
    """
    Wrapper for Keras quantile regression models (for CQR).

    Parameters
    ----------
    model_lower : keras.Model
        Model trained for lower quantile.
    model_upper : keras.Model
        Model trained for upper quantile.
    batch_size : int, default=256
        Batch size for inference.

    Examples
    --------
    >>> from conformalpy.deep_learning import KerasQuantileRegressorWrapper
    >>> from conformalpy.regressor import CQR
    >>>
    >>> wrapped = KerasQuantileRegressorWrapper(model_lo, model_hi)
    >>> cqr = CQR(model_lower=wrapped, model_upper=wrapped, alpha=0.1)
    """

    def __init__(
        self,
        model_lower: Any,
        model_upper: Any,
        batch_size: int = 256,
    ):
        self.model_lower = model_lower
        self.model_upper = model_upper
        self.batch_size = batch_size

    def predict_lower(self, X: np.ndarray) -> np.ndarray:
        """Predict lower quantile."""
        return self._predict_with_model(self.model_lower, X)

    def predict_upper(self, X: np.ndarray) -> np.ndarray:
        """Predict upper quantile."""
        return self._predict_with_model(self.model_upper, X)

    def _predict_with_model(self, model: Any, X: np.ndarray) -> np.ndarray:
        """Predict with a specific model."""
        X = np.asarray(X, dtype=np.float32)
        outputs = model.predict(X, batch_size=self.batch_size, verbose=0)
        if outputs.ndim > 1:
            outputs = outputs.flatten()
        return outputs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict (returns mean of lower and upper)."""
        lower = self.predict_lower(X)
        upper = self.predict_upper(X)
        return (lower + upper) / 2

    def __sklearn_is_fitted__(self) -> bool:
        """Return True to pass sklearn's fitted check."""
        return True
