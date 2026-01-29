"""Tests for ks_statistic function."""

import numpy as np
import pytest

from conformalpy.evaluation import ks_statistic


class TestKsStatistic:
    """Tests for ks_statistic."""

    def test_perfect_separation(self):
        """Test KS = 1 when classes are perfectly separated."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        assert ks_statistic(y_true, y_prob) == 1.0

    def test_no_separation(self):
        """Test KS ~ 0 when classes are completely overlapping."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_prob = np.random.rand(1000)
        ks = ks_statistic(y_true, y_prob)
        # Should be close to 0 (allow some randomness)
        assert ks < 0.15

    def test_partial_separation(self):
        """Test KS is between 0 and 1 for partial separation."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.2, 0.3, 0.6, 0.5, 0.7, 0.8])
        ks = ks_statistic(y_true, y_prob)
        assert 0 < ks < 1

    def test_returns_float(self):
        """Test that result is a float."""
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8])
        assert isinstance(ks_statistic(y_true, y_prob), float)

    def test_list_input(self):
        """Test that lists work as input."""
        y_true = [0, 0, 1, 1]
        y_prob = [0.1, 0.2, 0.8, 0.9]
        assert ks_statistic(y_true, y_prob) == 1.0
