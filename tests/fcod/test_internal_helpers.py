"""Unit tests for the FCOD internal helpers."""

from __future__ import annotations

import numpy as np
import pytest

from conformalpy.fcod._internal import META_KEYS, renormalize_outcomes, make_bin_edges


def test_meta_keys():
    """Test that META_KEYS is a frozenset with the expected elements."""
    expected = frozenset({
        "grid", 
        "n_samples", 
        "feature_name", 
        "method", 
        "confidence_level", 
        "method_ci", 
        "n_bootstrap"
    })
    assert META_KEYS == expected


def test_renormalize_outcomes_basic():
    """Test renormalize_outcomes with a simple case."""
    fcod_result = {
        "SC": np.array([0.5, 0.5]),
        "SI": np.array([0.5, 0.5]),
        "grid": np.array([0, 1]),
        "n_samples": 100,
    }
    renormalize_outcomes(fcod_result)
    # Each column should sum to 1.0
    assert np.allclose(fcod_result["SC"] + fcod_result["SI"], 1.0)
    # Specifically, they should be [0.5, 0.5] and [0.5, 0.5] -> already normalized
    assert np.allclose(fcod_result["SC"], np.array([0.5, 0.5]))
    assert np.allclose(fcod_result["SI"], np.array([0.5, 0.5]))


def test_renormalize_outcomes_zero_sum():
    """Test renormalize_outcomes when the sum is zero (should become uniform)."""
    fcod_result = {
        "SC": np.array([0.0, 0.0]),
        "SI": np.array([0.0, 0.0]),
        "grid": np.array([0, 1]),
        "n_samples": 100,
    }
    renormalize_outcomes(fcod_result)
    # With two outcomes, uniform distribution is 0.5 each
    assert np.allclose(fcod_result["SC"], np.array([0.5, 0.5]))
    assert np.allclose(fcod_result["SI"], np.array([0.5, 0.5]))


def test_renormalize_outcomes_three_outcomes():
    """Test renormalize_outcomes with three outcome keys."""
    fcod_result = {
        "SC": np.array([0.0, 0.0]),
        "SI": np.array([0.0, 0.0]),
        "TS0": np.array([0.0, 0.0]),
        "grid": np.array([0, 1]),
        "n_samples": 100,
    }
    renormalize_outcomes(fcod_result)
    # With three outcomes, uniform distribution is 1/3 each
    expected = np.array([1.0/3.0, 1.0/3.0])
    assert np.allclose(fcod_result["SC"], expected)
    assert np.allclose(fcod_result["SI"], expected)
    assert np.allclose(fcod_result["TS0"], expected)


def test_renormalize_outcomes_mixed():
    """Test renormalize_outcomes with a mix of zero and non-zero sums."""
    fcod_result = {
        "SC": np.array([0.0, 2.0]),  # Second element non-zero
        "SI": np.array([0.0, 0.0]),  # All zero
        "grid": np.array([0, 1]),
        "n_samples": 100,
    }
    renormalize_outcomes(fcod_result)
    # First element: both zero -> uniform [0.5, 0.5]
    # Second element: SC=2.0, SI=0.0 -> sum=2.0 -> SC=1.0, SI=0.0
    assert np.allclose(fcod_result["SC"][0], 0.5)
    assert np.allclose(fcod_result["SI"][0], 0.5)
    assert np.allclose(fcod_result["SC"][1], 1.0)
    assert np.allclose(fcod_result["SI"][1], 0.0)


def test_make_bin_edges():
    """Test make_bin_edges with a simple grid."""
    grid = np.array([0, 1, 2, 3])
    edges = make_bin_edges(grid)
    expected = np.array([-0.5, 0.5, 1.5, 2.5, 3.5])
    assert np.allclose(edges, expected)


def test_make_bin_edges_single_point():
    """Test make_bin_edges with a single point."""
    grid = np.array([2.0])
    edges = make_bin_edges(grid)
    expected = np.array([1.5, 2.5])
    assert np.allclose(edges, expected)


def test_make_bin_edges_two_points():
    """Test make_bin_edges with two points."""
    grid = np.array([0, 2])
    edges = make_bin_edges(grid)
    # Bin width is 2, so edges: [0-1, 0+1, 2-1, 2+1]? Wait, let's compute:
    # For two points, we have one bin width: 2-0 = 2
    # Then edges: [0 - 2/2, (0+2)/2, 2 + 2/2] = [-1, 1, 3]
    expected = np.array([-1.0, 1.0, 3.0])
    assert np.allclose(edges, expected)


def test_make_bin_edges_empty():
    """Test make_bin_edges with an empty grid."""
    grid = np.array([])
    edges = make_bin_edges(grid)
    expected = np.array([0.0, 0.0])
    assert np.allclose(edges, expected)


if __name__ == "__main__":
    pytest.main([__file__])