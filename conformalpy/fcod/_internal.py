"""Internal helpers for conformal prediction FCOD module.

This module provides shared internal functions to eliminate code duplication
in fcod.py and confidence_intervals.py.
"""

from __future__ import annotations

from typing import FrozenSet
import numpy as np


# Meta keys that appear in FCOD result dictionaries
META_KEYS: FrozenSet[str] = frozenset({
    "grid", 
    "n_samples", 
    "feature_name", 
    "method", 
    "confidence_level", 
    "method_ci", 
    "n_bootstrap"
})


def renormalize_outcomes(fcod_result: dict) -> dict:
    """Renormalize outcome arrays in an FCOD result to sum to 1.0 at each point.

    Parameters
    ----------
    fcod_result : dict
        Dictionary containing outcome arrays (e.g., 'SC', 'SI', etc.) and metadata.
        The function modifies this dictionary in-place.

    Returns
    -------
    fcod_result : dict
        The same dictionary, with outcome arrays renormalized to sum to 1.0.
        If the sum is zero at a point, it is replaced with uniform distribution.
    """
    # Identify outcome keys (everything that's not in META_KEYS)
    outcome_keys = [k for k in fcod_result.keys() if k not in META_KEYS]
    
    if not outcome_keys:
        return fcod_result
    
    # Stack the outcome arrays to compute sums along axis 0
    # We assume all outcome arrays have the same shape
    try:
        outcome_arrays = [fcod_result[key] for key in outcome_keys]
        stacked = np.column_stack(outcome_arrays) if len(outcome_arrays) > 1 else np.column_stack([outcome_arrays[0]])
        sums = np.sum(stacked, axis=1)
        
        # Avoid division by zero: where sum is zero, set to uniform distribution
        zero_mask = sums == 0
        if np.any(zero_mask):
            uniform_value = 1.0 / len(outcome_keys)
            for i, key in enumerate(outcome_keys):
                fcod_result[key][zero_mask] = uniform_value
        
        # Renormalize non-zero sums
        nonzero_mask = ~zero_mask
        if np.any(nonzero_mask):
            for i, key in enumerate(outcome_keys):
                fcod_result[key][nonzero_mask] /= sums[nonzero_mask]
                
    except ValueError:
        # Handle case where arrays have different shapes (shouldn't happen in practice)
        pass
    
    return fcod_result


def make_bin_edges(grid: np.ndarray) -> np.ndarray:
    """Create bin edges from bin centers for histogram plotting.

    Parameters
    ----------
    grid : np.ndarray
        Array of bin centers.

    Returns
    -------
    bin_edges : np.ndarray
        Array of bin edges, with length len(grid) + 1.
        The edges are computed as midpoints between adjacent grid points,
        with the first and last edges extended outward by half the bin width.
    """
    if len(grid) < 2:
        # If we have fewer than 2 points, we can't compute bin widths
        # Return a default range around the single point or zeros
        if len(grid) == 1:
            # Single point: create a bin of width 1 centered on the point
            return np.array([grid[0] - 0.5, grid[0] + 0.5])
        else:
            # No points: return two zeros
            return np.array([0.0, 0.0])
    
    # Compute bin widths as differences between adjacent grid points
    bin_widths = np.diff(grid)
    
    # Assume constant bin width (use the first width)
    # In practice, grids should be uniformly spaced for histogram plotting
    bin_width = bin_widths[0]
    
    # Create edges: first edge is first grid point minus half bin width
    # Last edge is last grid point plus half bin width
    # Interior edges are midpoints between adjacent grid points
    edges = np.zeros(len(grid) + 1)
    edges[0] = grid[0] - bin_width / 2
    edges[-1] = grid[-1] + bin_width / 2
    edges[1:-1] = (grid[:-1] + grid[1:]) / 2
    
    return edges