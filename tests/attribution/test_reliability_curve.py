"""Tests for reliability_curve_feature function."""

import numpy as np
import pytest

from conformalpy.attribution import reliability_curve_feature


class TestReliabilityCurveFeature:
    """Tests for reliability_curve_feature."""

    def test_basic_functionality(self):
        """Test basic function output."""
        np.random.seed(42)
        x = np.random.randn(100)
        r = np.random.rand(100)
        r_bin = reliability_curve_feature(x, r, n_bins=5)
        assert len(r_bin) == 5

    def test_custom_bins(self):
        """Test with custom number of bins."""
        np.random.seed(42)
        x = np.random.randn(100)
        r = np.random.rand(100)
        r_bin = reliability_curve_feature(x, r, n_bins=10)
        assert len(r_bin) <= 10  # May have fewer due to duplicates

    def test_returns_series(self):
        """Test that result is a pandas Series."""
        import pandas as pd

        np.random.seed(42)
        x = np.random.randn(100)
        r = np.random.rand(100)
        r_bin = reliability_curve_feature(x, r)
        assert isinstance(r_bin, pd.Series)

    def test_constant_feature_raises(self):
        """Test that constant feature raises ValueError."""
        x = np.ones(100)
        r = np.random.rand(100)
        with pytest.raises(ValueError, match="cannot be binned"):
            reliability_curve_feature(x, r)

    def test_list_input(self):
        """Test that lists work as input."""
        np.random.seed(42)
        x = list(np.random.randn(100))
        r = list(np.random.rand(100))
        r_bin = reliability_curve_feature(x, r, n_bins=5)
        assert len(r_bin) == 5

    def test_feature_name_in_error(self):
        """Test that feature name appears in error message."""
        x = np.ones(100)
        r = np.random.rand(100)
        with pytest.raises(ValueError, match="my_feature"):
            reliability_curve_feature(x, r, feature_name="my_feature")

    def test_values_are_means(self):
        """Test that returned values are means of r within bins."""
        np.random.seed(42)
        x = np.arange(100).astype(float)
        r = np.arange(100).astype(float)
        r_bin = reliability_curve_feature(x, r, n_bins=5)
        # First bin should have mean around 9.5 (0-19), last bin around 89.5 (80-99)
        assert r_bin.iloc[0] < r_bin.iloc[-1]
