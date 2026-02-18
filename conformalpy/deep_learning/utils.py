# File: conformalpy/deep_learning/utils.py
"""
Utility functions for deep learning integration.
"""

from typing import Any


def is_torch_available() -> bool:
    """
    Check if PyTorch is installed and available.

    Returns
    -------
    bool
        True if PyTorch can be imported.

    Examples
    --------
    >>> from conformalpy.deep_learning import is_torch_available
    >>> if is_torch_available():
    ...     from conformalpy.deep_learning import TorchClassifierWrapper
    """
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def is_keras_available() -> bool:
    """
    Check if Keras/TensorFlow is installed and available.

    Returns
    -------
    bool
        True if Keras can be imported.

    Examples
    --------
    >>> from conformalpy.deep_learning import is_keras_available
    >>> if is_keras_available():
    ...     from conformalpy.deep_learning import KerasClassifierWrapper
    """
    try:
        import keras  # noqa: F401

        return True
    except ImportError:
        # Try TensorFlow's Keras
        try:
            from tensorflow import keras  # noqa: F401

            return True
        except ImportError:
            return False


def get_torch_device(device: Any = None) -> Any:
    """
    Get PyTorch device.

    Parameters
    ----------
    device : str or torch.device, optional
        Device specification. If None, uses CUDA if available.

    Returns
    -------
    torch.device
        The device to use.
    """
    import torch

    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        return torch.device(device)
    return device
