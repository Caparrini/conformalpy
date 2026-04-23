"""Canonical outcome taxonomy for conformal prediction plots.

This module defines the single source of truth for outcome categorization,
color palettes, labels, and hatch patterns used across all plotting functions
in conformalpy.fcod and conformalpy.plots.
"""

from __future__ import annotations

import numpy as np
from typing import Literal, Tuple, Dict, List

# Locked hex palette for the canonical outcome taxonomy
OUTCOME_COLORS: Dict[str, str] = {
    "SC": "#2ecc71",  # Single Correct
    "SI": "#e74c3c",  # Single Incorrect
    "TS0": "#3498db",  # Two-Set with true class 0 (binary)
    "TS1": "#9b59b6",  # Two-Set with true class 1 (binary)
    "MC": "#1abc9c",  # Multi-Correct (multiclass only)
    "MU": "#d6604d",  # Multi-Uncertain (multiclass only)
    "Empty": "#95a5a6",  # Empty prediction set
}

# Outcome colors by class for binary classification (for backward compatibility)
OUTCOME_COLORS_BY_CLASS: Dict[int, Dict[str, str]] = {
    0: {"SC": "#2ecc71", "SI": "#e74c3c", "TS0": "#3498db", "TS1": "#9b59b6", "Empty": "#95a5a6"},
    1: {"SC": "#2ecc71", "SI": "#e74c3c", "TS0": "#9b59b6", "TS1": "#3498db", "Empty": "#95a5a6"},
}

# Outcome labels for legends and axis titles
OUTCOME_LABELS: Dict[str, str] = {
    "SC": "Single Correct",
    "SI": "Single Incorrect",
    "TS0": "Two-Set (True Class 0)",
    "TS1": "Two-Set (True Class 1)",
    "MC": "Multi-Correct",
    "MU": "Multi-Uncertain",
    "Empty": "Empty",
}

# Short outcome labels for space-constrained layouts
OUTCOME_LABELS_SHORT: Dict[str, str] = {
    "SC": "SC",
    "SI": "SI",
    "TS0": "TS0",
    "TS1": "TS1",
    "MC": "MC",
    "MU": "MU",
    "Empty": "∅",
}

# Hatch patterns for black-and-white printing or colorblind accessibility
CLASS_HATCH_PATTERNS: Dict[str, str] = {
    "SC": "/",
    "SI": "\\",
    "TS0": "x",
    "TS1": "+",
    "MC": "o",
    "MU": "*",
    "Empty": ".",
}

# Binary and multiclass outcome keys
BINARY_KEYS: Tuple[str, ...] = ("SC", "SI", "TS0", "TS1", "Empty")
MULTICLASS_KEYS: Tuple[str, ...] = ("SC", "SI", "MC", "MU", "Empty")


def classify_prediction_set(
    pset: set[int] | list[int] | np.ndarray,
    y_true: int,
    n_classes: int,
) -> str:
    """Classify a prediction set into one of the canonical outcome categories.

    Parameters
    ----------
    pset : set[int] | list[int] | np.ndarray
        The prediction set as a collection of class indices.
    y_true : int
        The true class label.
    n_classes : int
        Total number of classes in the problem.

    Returns
    -------
    outcome : str
        One of the canonical outcome keys: "SC", "SI", "TS0", "TS1", "MC", "MU", or "Empty".

    Notes
    -----
    - For binary classification (n_classes == 2):
        * If pset == {y_true} -> "SC"
        * If pset == {1 - y_true} -> "SI"
        * If pset == {0, 1} -> "TS{y_true}" (i.e., TS0 or TS1)
        * If pset == set() -> "Empty"
        * Note: MC and MU are not possible in binary classification.
    - For multiclass classification (n_classes > 2):
        * If len(pset) == 1 and y_true in pset -> "SC"
        * If len(pset) == 1 and y_true not in pset -> "SI"
        * If len(pset) == 2 and y_true in pset -> "TS{y_true}" (but note: we only use TS0/TS1 for binary;
          for multiclass with two elements we still classify as MC/MU/Empty based on correctness and size)
        * If len(pset) > 2 and y_true in pset -> "MC"
        * If len(pset) > 2 and y_true not in pset -> "MU"
        * If len(pset) == 0 -> "Empty"
    """
    # Convert to set for consistent handling
    if isinstance(pset, (list, np.ndarray)):
        pset = set(pset)
    elif not isinstance(pset, set):
        pset = set(pset)

    # Empty prediction set
    if len(pset) == 0:
        return "Empty"

    # Binary classification
    if n_classes == 2:
        if pset == {y_true}:
            return "SC"
        elif pset == {1 - y_true}:
            return "SI"
        elif pset == {0, 1}:
            return f"TS{y_true}"
        else:
            # This should not happen for binary, but fallback to Empty
            return "Empty"

    # Multiclass classification
    # Single element prediction set
    if len(pset) == 1:
        if y_true in pset:
            return "SC"
        else:
            return "SI"
    # Two element prediction set (not used in canonical taxonomy for multiclass, but we handle)
    elif len(pset) == 2:
        if y_true in pset:
            # In multiclass, two-element set with true class is still considered MC? 
            # But according to the taxonomy, we only have TS0/TS1 for binary.
            # For multiclass, we treat two-element sets as MC if correct, MU if not.
            # However, the taxonomy definition says TS<k> is only for binary.
            # Let's follow the spec: TS<k> only for binary, so for multiclass we use MC/MU.
            return "MC"  # Simplified: any correct multi-element set is MC
        else:
            return "MU"
    # Three or more element prediction set
    else:
        if y_true in pset:
            return "MC"
        else:
            return "MU"


def detect_outcome_keys(fcod_result: dict) -> set[str]:
    """Detect which outcome keys are present in an FCOD result dictionary.

    Parameters
    ----------
    fcod_result : dict
        The output from an FCOD constructor or method, expected to contain
        outcome arrays under keys like 'SC', 'SI', etc.

    Returns
    -------
    present_keys : set[str]
        Subset of the canonical outcome keys that have non-zero counts in the result.
    """
    present = set()
    for key in BINARY_KEYS:  # Binary keys cover all possible outcomes
        if key in fcod_result and len(fcod_result[key]) > 0:
            present.add(key)
    return present