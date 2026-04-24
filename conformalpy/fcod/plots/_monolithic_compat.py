"""Backward compatibility shim for the monolithic plots module.

This module provides a bridge to the old monolithic plots.py for deprecated
functions like plot_stacked_fcod_paired, plot_stacked_fcod_by_class, etc.
"""

import warnings
from typing import Any


def _get_monolithic_func(name: str) -> Any:
    """Import and return a function from the monolithic plots.py."""
    # Import dynamically to avoid circular imports

    # Reload the plots.py module (not the package)
    import importlib

    plots_module = importlib.import_module("conformalpy.fcod.plots", package="conformalpy.fcod")
    func = getattr(plots_module, name)
    warnings.warn(
        f"{name}() is deprecated. "
        f"Use the new modular API: plot_stacked_fcod(fcod_by_class=...) or "
        f"plot_fcod_class_split() instead. "
        f"This function will be removed in a future release.",
        DeprecationWarning,
        stacklevel=4,
    )
    return func


def plot_stacked_fcod_paired(*args: Any, **kwargs: Any) -> Any:
    """Deprecated: see plot_fcod_class_split()."""
    func = _get_monolithic_func("plot_stacked_fcod_paired")
    return func(*args, **kwargs)


def plot_stacked_fcod_by_class(*args: Any, **kwargs: Any) -> Any:
    """Deprecated: see plot_stacked_fcod()."""
    func = _get_monolithic_func("plot_stacked_fcod_by_class")
    return func(*args, **kwargs)


def plot_interaction_fcod(*args: Any, **kwargs: Any) -> Any:
    """Import from monolithic plots.py."""
    func = _get_monolithic_func("plot_interaction_fcod")
    return func(*args, **kwargs)


def plot_multi_feature_fcod(*args: Any, **kwargs: Any) -> Any:
    """Import from monolithic plots.py."""
    func = _get_monolithic_func("plot_multi_feature_fcod")
    return func(*args, **kwargs)


def plot_stacked_bars_by_class(*args: Any, **kwargs: Any) -> Any:
    """Import from monolithic plots.py."""
    func = _get_monolithic_func("plot_stacked_bars_by_class")
    return func(*args, **kwargs)


def plot_uncertainty_zones(*args: Any, **kwargs: Any) -> Any:
    """Import from monolithic plots.py."""
    func = _get_monolithic_func("plot_uncertainty_zones")
    return func(*args, **kwargs)
