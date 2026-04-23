"""Unit tests for the legacy taxonomy helper."""

from __future__ import annotations

import pytest
import warnings

from conformalpy.plots._legacy_taxonomy import to_canonical_outcome


def test_to_canonical_outcome_fcod_labels():
    """Test mapping of FCOD legacy labels (which are already canonical)."""
    assert to_canonical_outcome("SC") == "SC"
    assert to_canonical_outcome("SI") == "SI"
    assert to_canonical_outcome("TS0") == "TS0"
    assert to_canonical_outcome("TS1") == "TS1"
    assert to_canonical_outcome("Empty") == "Empty"


def test_to_canonical_outcome_classification_labels():
    """Test mapping of classification.py legacy labels."""
    # Test the mappings that are unambiguous
    assert to_canonical_outcome("One_Correct") == "SC"
    assert to_canonical_outcome("one_correct") == "SC"
    assert to_canonical_outcome("One_Incorrect") == "SI"
    assert to_canonical_outcome("one_incorrect") == "SI"
    assert to_canonical_outcome("two_class_0") == "TS0"
    assert to_canonical_outcome("two_class_1") == "TS1"
    assert to_canonical_outcome("No_Set") == "Empty"
    assert to_canonical_outcome("no_set") == "Empty"
    assert to_canonical_outcome("empty") == "Empty"


def test_to_canonical_outcome_deprecation_warning():
    """Test that a DeprecationWarning is emitted."""
    with pytest.warns(DeprecationWarning) as warning_list:
        to_canonical_outcome("SC")
    
    # Check that we got exactly one warning
    assert len(warning_list) == 1
    warning = warning_list[0]
    assert issubclass(warning.category, DeprecationWarning)
    assert "Legacy outcome label 'SC' is deprecated" in str(warning.message)


def test_to_canonical_outcome_unknown_label():
    """Test that an unknown label raises ValueError."""
    with pytest.raises(ValueError, match="Unknown legacy outcome label"):
        to_canonical_outcome("Unknown_Label")


if __name__ == "__main__":
    pytest.main([__file__])