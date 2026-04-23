"""Unit tests for the rare categories helper."""

from __future__ import annotations

import pandas as pd
import pytest

from conformalpy.plots._rare_categories import collapse_rare_categories


def test_collapse_rare_categories_top_n_only():
    """Test collapsing with top_n only."""
    counts = pd.Series([10, 8, 5, 3, 2, 1], index=['A', 'B', 'C', 'D', 'E', 'F'])
    result = collapse_rare_categories(counts, top_n=3)
    expected = ['A', 'B', 'C', 'Other']
    assert result == expected


def test_collapse_rare_categories_min_count_only():
    """Test collapsing with min_count only."""
    counts = pd.Series([10, 8, 5, 3, 2, 1], index=['A', 'B', 'C', 'D', 'E', 'F'])
    result = collapse_rare_categories(counts, min_count=4)
    expected = ['A', 'B', 'C', 'Other']  # A(10), B(8), C(5) >= 4; D(3), E(2), F(1) < 4
    assert result == expected


def test_collapse_rare_categories_both_combined():
    """Test collapsing with both top_n and min_count."""
    counts = pd.Series([10, 8, 5, 3, 2, 1], index=['A', 'B', 'C', 'D', 'E', 'F'])
    # top_n=2 keeps A,B; min_count=4 keeps A,B,C (since C=5>=4); combined should be A,B,C
    result = collapse_rare_categories(counts, top_n=2, min_count=4)
    expected = ['A', 'B', 'C', 'Other']  # Wait, let's think: top_n=2 gives A,B; min_count=4 gives A,B,C; 
    # Actually, we apply min_count first, then top_n. So:
    # Start: [10,8,5,3,2,1]
    # After min_count=4: [10,8,5] (A,B,C)
    # After top_n=2: [10,8] (A,B)
    # So result should be ['A', 'B', 'Other']
    expected = ['A', 'B', 'Other']
    assert result == expected


def test_collapse_rare_categories_sort_by_name():
    """Test sorting by name."""
    counts = pd.Series([10, 8, 5, 3], index=['delta', 'beta', 'alpha', 'gamma'])
    # Sort by name descending
    result = collapse_rare_categories(counts, sort_by='name', ascending=False)
    # Sorted by name descending: gamma, delta, beta, alpha
    expected = ['gamma', 'delta', 'beta', 'alpha']
    assert result == expected
    
    # Sort by name ascending
    result = collapse_rare_categories(counts, sort_by='name', ascending=True)
    # Sorted by name ascending: alpha, beta, delta, gamma
    expected = ['alpha', 'beta', 'delta', 'gamma']
    assert result == expected


def test_collapse_rare_categories_sort_by_count():
    """Test sorting by count."""
    counts = pd.Series([10, 8, 5, 3], index=['A', 'B', 'C', 'D'])
    # Sort by count descending (default)
    result = collapse_rare_categories(counts, sort_by='count', ascending=False)
    expected = ['A', 'B', 'C', 'D']  # Already sorted descending
    assert result == expected
    
    # Sort by count ascending
    result = collapse_rare_categories(counts, sort_by='count', ascending=True)
    expected = ['D', 'C', 'B', 'A']  # Ascending order
    assert result == expected


def test_collapse_rare_categories_empty_input():
    """Test collapsing with empty input."""
    counts = pd.Series([], dtype='int64')
    result = collapse_rare_categories(counts)
    expected = []
    assert result == expected


def test_collapse_rare_categories_no_collapsing_needed():
    """Test when no collapsing is needed."""
    counts = pd.Series([10, 8, 5], index=['A', 'B', 'C'])
    result = collapse_rare_categories(counts, top_n=5, min_count=0)
    expected = ['A', 'B', 'C']  # No 'Other' because all items are kept
    assert result == expected


def test_collapse_rare_categories_all_collapsed():
    """Test when all items are collapsed."""
    counts = pd.Series([1, 1, 1], index=['A', 'B', 'C'])
    result = collapse_rare_categories(counts, top_n=0)  # Keep top 0
    expected = ['Other']  # Everything collapsed
    assert result == expected
    
    result = collapse_rare_categories(counts, min_count=2)  # Keep only those with count >= 2
    expected = ['Other']  # All have count=1 < 2
    assert result == expected


def test_collapse_rare_categories_other_label_custom():
    """Test custom other_label."""
    counts = pd.Series([10, 5, 2], index=['A', 'B', 'C'])
    result = collapse_rare_categories(counts, top_n=1, other_label='Rest')
    expected = ['A', 'Rest']
    assert result == expected


def test_collapse_rare_categories_invalid_sort_by():
    """Test invalid sort_by raises ValueError."""
    counts = pd.Series([1, 2, 3], index=['A', 'B', 'C'])
    with pytest.raises(ValueError, match="sort_by must be 'count' or 'name'"):
        collapse_rare_categories(counts, sort_by='invalid')