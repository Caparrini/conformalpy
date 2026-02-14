# File: conformalpy/backends/array_backend.py
"""
Array backend abstraction for CPU/GPU computation.

Provides a unified interface that automatically uses CuPy (GPU) when
available and falls back to NumPy (CPU) otherwise.
"""

from typing import Any, Literal, Optional, Union
import warnings

import numpy as np

# Try to import CuPy
_CUPY_AVAILABLE = False
_cupy = None

try:
    import cupy as _cupy
    # Verify it's a real cupy module, not a mock (e.g., from sphinx autodoc_mock_imports)
    if hasattr(_cupy, 'ndarray') and isinstance(_cupy.ndarray, type):
        _CUPY_AVAILABLE = True
    else:
        _cupy = None
except ImportError:
    pass


# Backend configuration
_BACKEND_CONFIG = {
    "mode": "auto",  # "auto", "cpu", or "gpu"
}


def is_gpu_available() -> bool:
    """
    Check if GPU acceleration is available.

    Returns
    -------
    bool
        True if CuPy is installed and a GPU is accessible.

    Examples
    --------
    >>> from conformalpy.backends import is_gpu_available
    >>> if is_gpu_available():
    ...     print("GPU acceleration available!")
    """
    if not _CUPY_AVAILABLE:
        return False

    try:
        # Try to access GPU
        _cupy.cuda.Device(0).compute_capability
        return True
    except Exception:
        return False


def get_device_info() -> dict[str, Any]:
    """
    Get information about available compute devices.

    Returns
    -------
    dict
        Dictionary with device information:
        - "gpu_available": bool
        - "cupy_installed": bool
        - "gpu_name": str or None
        - "gpu_memory": int or None (bytes)
        - "cuda_version": str or None

    Examples
    --------
    >>> from conformalpy.backends import get_device_info
    >>> info = get_device_info()
    >>> print(f"GPU available: {info['gpu_available']}")
    """
    info = {
        "gpu_available": False,
        "cupy_installed": _CUPY_AVAILABLE,
        "gpu_name": None,
        "gpu_memory": None,
        "cuda_version": None,
        "n_gpus": 0,
    }

    if not _CUPY_AVAILABLE:
        return info

    try:
        info["n_gpus"] = _cupy.cuda.runtime.getDeviceCount()
        if info["n_gpus"] > 0:
            info["gpu_available"] = True
            device = _cupy.cuda.Device(0)
            props = _cupy.cuda.runtime.getDeviceProperties(0)
            info["gpu_name"] = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
            info["gpu_memory"] = device.mem_info[1]  # Total memory
            info["cuda_version"] = ".".join(map(str, _cupy.cuda.runtime.runtimeGetVersion()))
    except Exception:
        pass

    return info


def set_backend(mode: Literal["auto", "cpu", "gpu"]) -> None:
    """
    Set the computation backend.

    Parameters
    ----------
    mode : {"auto", "cpu", "gpu"}
        - "auto": Use GPU if available, otherwise CPU (default)
        - "cpu": Force CPU (NumPy)
        - "gpu": Force GPU (CuPy), raises error if unavailable

    Raises
    ------
    ValueError
        If mode is "gpu" but GPU is not available.

    Examples
    --------
    >>> from conformalpy.backends import set_backend, get_backend
    >>> set_backend("cpu")  # Force CPU usage
    >>> print(get_backend())
    'cpu'
    """
    if mode not in ("auto", "cpu", "gpu"):
        raise ValueError(f"mode must be 'auto', 'cpu', or 'gpu', got {mode!r}")

    if mode == "gpu" and not is_gpu_available():
        raise ValueError(
            "GPU backend requested but not available. "
            "Install CuPy with: pip install cupy-cuda12x (or cupy-cuda11x)"
        )

    _BACKEND_CONFIG["mode"] = mode


def get_backend() -> str:
    """
    Get the current backend mode.

    Returns
    -------
    str
        Current backend: "cpu", "gpu", or "auto".

    Examples
    --------
    >>> from conformalpy.backends import get_backend
    >>> print(get_backend())
    'auto'
    """
    return _BACKEND_CONFIG["mode"]


def get_array_module(array: Optional[np.ndarray] = None) -> Any:
    """
    Get the array module (numpy or cupy) based on configuration.

    If an array is provided, returns the module that matches the array's type.
    Otherwise, returns the module based on backend configuration.

    Parameters
    ----------
    array : ndarray, optional
        If provided, returns the module matching this array's type.

    Returns
    -------
    module
        Either numpy or cupy module.

    Examples
    --------
    >>> from conformalpy.backends import get_array_module
    >>> xp = get_array_module()
    >>> arr = xp.array([1, 2, 3])
    >>> result = xp.sum(arr)
    """
    # If array provided, match its type
    if array is not None:
        if _CUPY_AVAILABLE:
            try:
                if isinstance(array, _cupy.ndarray):
                    return _cupy
            except TypeError:
                # Handle case where _cupy.ndarray is not a valid type
                # (e.g., sphinx autodoc_mock_imports)
                pass
        return np

    # Use configuration
    mode = _BACKEND_CONFIG["mode"]

    if mode == "cpu":
        return np
    elif mode == "gpu":
        if not is_gpu_available():
            warnings.warn(
                "GPU backend requested but not available, falling back to CPU",
                RuntimeWarning,
            )
            return np
        return _cupy
    else:  # auto
        if is_gpu_available():
            return _cupy
        return np


def to_numpy(array: Any) -> np.ndarray:
    """
    Convert array to NumPy array.

    Works with both NumPy and CuPy arrays.

    Parameters
    ----------
    array : array-like
        Input array (NumPy, CuPy, or list).

    Returns
    -------
    ndarray
        NumPy array.

    Examples
    --------
    >>> from conformalpy.backends import to_numpy, get_array_module
    >>> xp = get_array_module()
    >>> arr = xp.array([1, 2, 3])
    >>> np_arr = to_numpy(arr)  # Always numpy
    >>> type(np_arr)
    <class 'numpy.ndarray'>
    """
    if _CUPY_AVAILABLE:
        try:
            if isinstance(array, _cupy.ndarray):
                return _cupy.asnumpy(array)
        except TypeError:
            # Handle case where _cupy.ndarray is not a valid type
            # (e.g., sphinx autodoc_mock_imports)
            pass
    return np.asarray(array)


def to_device(array: np.ndarray, device: Optional[str] = None) -> Any:
    """
    Move array to specified device.

    Parameters
    ----------
    array : ndarray
        Input array.
    device : str, optional
        Target device: "cpu" or "gpu". If None, uses current backend.

    Returns
    -------
    array
        Array on the specified device.

    Examples
    --------
    >>> from conformalpy.backends import to_device
    >>> import numpy as np
    >>> arr = np.array([1, 2, 3])
    >>> gpu_arr = to_device(arr, "gpu")  # Move to GPU if available
    """
    if device is None:
        xp = get_array_module()
    elif device == "cpu":
        return np.asarray(array) if not isinstance(array, np.ndarray) else array
    elif device == "gpu":
        if not is_gpu_available():
            warnings.warn("GPU not available, keeping array on CPU", RuntimeWarning)
            return np.asarray(array)
        xp = _cupy
    else:
        raise ValueError(f"device must be 'cpu' or 'gpu', got {device!r}")

    # Convert to target device
    if xp is np:
        return to_numpy(array)
    else:
        try:
            if isinstance(array, _cupy.ndarray):
                return array
        except TypeError:
            # Handle case where _cupy.ndarray is not a valid type
            # (e.g., sphinx autodoc_mock_imports)
            pass
        return _cupy.asarray(array)


# GPU-accelerated operations
class GPUAccelerator:
    """
    GPU-accelerated operations for conformal prediction.

    This class provides optimized implementations of common operations
    that benefit from GPU acceleration.

    Examples
    --------
    >>> from conformalpy.backends.array_backend import GPUAccelerator
    >>> accel = GPUAccelerator()
    >>> scores = accel.compute_nonconformity_scores(y_true, probas)
    """

    def __init__(self, use_gpu: bool = True):
        """
        Initialize accelerator.

        Parameters
        ----------
        use_gpu : bool, default=True
            Whether to use GPU if available.
        """
        self.use_gpu = use_gpu and is_gpu_available()
        self.xp = _cupy if self.use_gpu else np

    def compute_lac_scores(
        self,
        y_true: np.ndarray,
        probas: np.ndarray,
    ) -> np.ndarray:
        """
        Compute LAC nonconformity scores on GPU.

        Parameters
        ----------
        y_true : ndarray of shape (n_samples,)
            True class labels.
        probas : ndarray of shape (n_samples, n_classes)
            Predicted probabilities.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Nonconformity scores (1 - p_true_class).
        """
        xp = self.xp

        # Move to device
        y = xp.asarray(y_true)
        p = xp.asarray(probas)

        # Get probability of true class
        n_samples = len(y)
        true_probs = p[xp.arange(n_samples), y]

        # LAC score = 1 - p_true
        scores = 1.0 - true_probs

        return to_numpy(scores)

    def compute_quantile(
        self,
        scores: np.ndarray,
        alpha: float,
    ) -> float:
        """
        Compute conformal quantile with finite-sample correction.

        Parameters
        ----------
        scores : ndarray of shape (n_samples,)
            Calibration scores.
        alpha : float
            Significance level.

        Returns
        -------
        float
            Quantile threshold.
        """
        xp = self.xp
        s = xp.asarray(scores)

        n = len(s)
        level = xp.ceil((n + 1) * (1 - alpha)) / n
        level = min(float(level), 1.0)

        q = float(xp.quantile(s, level))

        return q

    def predict_sets_batch(
        self,
        probas: np.ndarray,
        qhat: float,
    ) -> list[list[int]]:
        """
        Generate prediction sets for a batch on GPU.

        Parameters
        ----------
        probas : ndarray of shape (n_samples, n_classes)
            Predicted probabilities.
        qhat : float
            Quantile threshold.

        Returns
        -------
        prediction_sets : list of list of int
            Prediction sets for each sample.
        """
        xp = self.xp
        p = xp.asarray(probas)

        # Nonconformity scores for all classes
        scores = 1.0 - p

        # Classes with score <= qhat are in the set
        in_set = scores <= qhat

        # Convert to CPU for list construction
        in_set_cpu = to_numpy(in_set)

        # Build prediction sets
        n_samples = in_set_cpu.shape[0]
        prediction_sets = [
            np.where(in_set_cpu[i])[0].tolist()
            for i in range(n_samples)
        ]

        return prediction_sets

    def compute_intervals_batch(
        self,
        predictions: np.ndarray,
        qhat: float,
    ) -> np.ndarray:
        """
        Compute prediction intervals for a batch on GPU.

        Parameters
        ----------
        predictions : ndarray of shape (n_samples,)
            Point predictions.
        qhat : float
            Quantile threshold (interval half-width).

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Prediction intervals [lower, upper].
        """
        xp = self.xp
        preds = xp.asarray(predictions)

        lower = preds - qhat
        upper = preds + qhat

        intervals = xp.column_stack([lower, upper])

        return to_numpy(intervals)
