"""Legacy outcome taxonomy helpers for backward compatibility.

This module provides functions to map legacy outcome labels to the canonical
taxonomy, emitting DeprecationWarning to guide users toward the new API.
"""

from __future__ import annotations

import warnings
from typing import Dict


def to_canonical_outcome(legacy: str) -> str:
    """Map a legacy outcome label to the canonical outcome taxonomy.

    Parameters
    ----------
    legacy : str
        A legacy outcome label from one of the old taxonomies.

    Returns
    -------
    canonical : str
        The corresponding canonical outcome key.

    Notes
    -----
    This function emits a DeprecationWarning to inform users that they should
    update their code to use the canonical taxonomy directly.
    """
    # Mapping from legacy labels to canonical outcome keys
    _LEGACY_TO_CANONICAL: Dict[str, str] = {
        # From fcod.py (SC/SI/TS0/TS1/Empty) - these are already canonical
        "SC": "SC",
        "SI": "SI", 
        "TS0": "TS0",
        "TS1": "TS1",
        "Empty": "Empty",
        
        # From classification.py plots - various legacy formats
        "One_Correct": "SC",
        "one_correct": "SC",
        "One_Incorrect": "SI", 
        "one_incorrect": "SI",
        "Two_Set": "SC",  # This is ambiguous - needs context. For now map to SC
        "two_class": "SC",  # This is ambiguous - needs context. For now map to SC
        "two_class_0": "TS0",
        "two_class_1": "TS1", 
        "No_Set": "Empty",
        "no_set": "Empty",
        "empty": "Empty",
        "empty_0": "Empty",  # These are ambiguous without class context
        "empty_1": "Empty",  # These are ambiguous without class context
    }
    
    # Emit deprecation warning
    warnings.warn(
        f"Legacy outcome label '{legacy}' is deprecated and will be removed in a future version. "
        f"Use the canonical taxonomy instead (mapped to '{_LEGACY_TO_CANONICAL.get(legacy, 'Unknown')}').",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Return the canonical outcome, or raise KeyError if not found
    if legacy in _LEGACY_TO_CANONICAL:
        return _LEGACY_TO_CANONICAL[legacy]
    else:
        raise ValueError(f"Unknown legacy outcome label: {legacy}")