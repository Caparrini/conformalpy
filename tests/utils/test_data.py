"""Tests for data utility functions."""

import pandas as pd
import pytest

from conformalpy.utils import check_class_balance


class TestCheckClassBalance:
    """Tests for check_class_balance."""

    def test_basic_functionality(self, capsys):
        """Test basic output."""
        df = pd.DataFrame({"Default": [0, 0, 0, 1]})
        result = check_class_balance(df, name="Train")

        captured = capsys.readouterr()
        assert "Train set class distribution" in captured.out
        assert result[0] == 0.75
        assert result[1] == 0.25

    def test_returns_series(self):
        """Test that result is a pandas Series."""
        df = pd.DataFrame({"Default": [0, 1, 0, 1]})
        result = check_class_balance(df)
        assert isinstance(result, pd.Series)

    def test_custom_target_column(self, capsys):
        """Test with custom target column name."""
        df = pd.DataFrame({"target": [0, 0, 1, 1, 1]})
        result = check_class_balance(df, target_column="target", name="Test")

        captured = capsys.readouterr()
        assert "Test set class distribution" in captured.out
        assert result[1] == 0.6
        assert result[0] == 0.4

    def test_default_name(self, capsys):
        """Test default dataset name."""
        df = pd.DataFrame({"Default": [0, 1]})
        check_class_balance(df)

        captured = capsys.readouterr()
        assert "Dataset set class distribution" in captured.out
