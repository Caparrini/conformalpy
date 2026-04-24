"""FCOD outcome definitions, labels, and auto-detection utilities.

This module defines FCOD outcome key structures, labels, colors, and utilities
for auto-detecting outcome types from result dictionaries.
"""

# Single-feature outcome keys
OUTCOMES_SINGLE = ["SC", "SI", "TS0", "TS1"]

# Single-feature outcome keys with merged uncertain
OUTCOMES_SINGLE_MERGED = ["SC", "SI", "TS"]

# Multiclass outcome keys
OUTCOMES_MULTICLASS = ["SC", "SI", "MC", "MU"]

# Default outcome colors
OUTCOME_COLORS = {
    "SC": "#2ecc71",
    "SI": "#e74c3c",
    "TS0": "#f7dc6f",
    "TS1": "#f39c12",
    "TS": "#f1c40f",
    "MC": "#e67e22",
    "MU": "#c0392b",
}

# Outcome labels for legend
OUTCOME_LABELS = {
    "SC": "Single Correct",
    "SI": "Single Incorrect",
    "TS0": "Uncertain (TS0)",
    "TS1": "Uncertain (TS1)",
    "TS": "Uncertain (TS)",
    "MC": "Multi Covered",
    "MU": "Multi Uncovered",
}

OUTCOME_LABELS_SHORT = {
    "SC": "SC",
    "SI": "SI",
    "TS0": "TS0",
    "TS1": "TS1",
    "TS": "TS",
    "MC": "MC",
    "MU": "MU",
}


def detect_outcomes(fcod_result: dict[str, object]) -> list[str]:
    """Detect outcome keys from an FCOD result dict."""
    if "MC" in fcod_result or "MU" in fcod_result:
        return list(OUTCOMES_MULTICLASS)
    if "TS" in fcod_result:
        return list(OUTCOMES_SINGLE_MERGED)
    return list(OUTCOMES_SINGLE)
