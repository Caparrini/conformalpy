# File: conformalpy/persistence.py
"""
Model persistence for conformal predictors.

Functions to save and load calibrated conformal models,
preserving both the base model and calibration state.

Examples
--------
>>> from conformalpy.persistence import save_conformal_model, load_conformal_model
>>>
>>> # Save calibrated model
>>> save_conformal_model(conformal_classifier, "model.pkl")
>>>
>>> # Load in production
>>> loaded_model = load_conformal_model("model.pkl")
>>> pred_sets = loaded_model.predict(X_new)
"""
import pickle
import warnings
from pathlib import Path
from typing import Any, Union


def save_conformal_model(
    model: Any,
    filepath: Union[str, Path],
    *,
    protocol: int = pickle.HIGHEST_PROTOCOL,
) -> None:
    """
    Save a calibrated conformal model to disk.

    Parameters
    ----------
    model : ConformalClassifier, ConformalRegressor, CVPlusClassifier, etc.
        A calibrated conformal predictor.
    filepath : str or Path
        Path to save the model (typically .pkl extension).
    protocol : int, default=pickle.HIGHEST_PROTOCOL
        Pickle protocol version to use.

    Raises
    ------
    ValueError
        If model is None.

    Warns
    -----
    UserWarning
        If model appears to be uncalibrated (missing qhat_).

    Examples
    --------
    >>> from conformalpy.persistence import save_conformal_model
    >>> save_conformal_model(cc, "my_model.pkl")
    """
    if model is None:
        raise ValueError("Cannot save None model.")

    # Check if model is calibrated
    is_calibrated = False
    if hasattr(model, "qhat_") and model.qhat_ is not None:
        is_calibrated = True
    elif hasattr(model, "_qhat") and model._qhat is not None:
        is_calibrated = True
    elif hasattr(model, "model_"):  # CV+/Jackknife+ style
        is_calibrated = True

    if not is_calibrated:
        warnings.warn(
            "Model does not appear to be calibrated (no qhat_ attribute). "
            "Make sure to call calibrate() or fit() before saving.",
            UserWarning,
        )

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "wb") as f:
        pickle.dump(model, f, protocol=protocol)


def load_conformal_model(filepath: Union[str, Path]) -> Any:
    """
    Load a calibrated conformal model from disk.

    Parameters
    ----------
    filepath : str or Path
        Path to the saved model file.

    Returns
    -------
    model : ConformalClassifier, ConformalRegressor, etc.
        The loaded conformal predictor with calibration state restored.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.

    Examples
    --------
    >>> from conformalpy.persistence import load_conformal_model
    >>> cc = load_conformal_model("my_model.pkl")
    >>> pred_sets = cc.predict(X_new)
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")

    with open(filepath, "rb") as f:
        model = pickle.load(f)

    return model
