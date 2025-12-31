import numpy as np
import pandas as pd
import pytest

from conformalpy.attribution.cap_basic import compute_cap_basic


def test_cap_basic_numeric_simple():
    """Numeric feature: CAP matches hand-computed value."""
    # X: one numeric feature with two value levels
    X = pd.DataFrame({"x": [0, 0, 1, 1]})
    # Reliability: low on first half, high on second half
    r = np.array([0.0, 0.0, 1.0, 1.0])
    # Global mean
    r_global = r.mean()  # 0.5

    cap_series, cap_bins = compute_cap_basic(X, r, n_bins=2)

    # Expected CAP:
    # bin1 -> r̄ = 0.0, bin2 -> r̄ = 1.0
    # CAP = (|0 - 0.5| + |1 - 0.5|) / 2 = 0.5
    assert "x" in cap_series.index
    assert np.isclose(cap_series["x"], 0.5, atol=1e-8)

    # There should be 2 bins with mean reliabilities
    r_bin = cap_bins["x"]
    assert isinstance(r_bin, pd.Series)
    assert r_bin.size == 2
    # Means should be 0 and 1 (order may differ)
    assert set(np.round(r_bin.values, 8)) == {0.0, 1.0}


def test_cap_basic_categorical():
    """Categorical feature: categories as bins, CAP computed correctly."""
    X = pd.DataFrame({"cat": ["A", "A", "B", "B"]})
    r = np.array([0.0, 0.0, 1.0, 1.0])

    cap_series, cap_bins = compute_cap_basic(X, r, n_bins=3)

    assert "cat" in cap_series.index
    assert np.isclose(cap_series["cat"], 0.5, atol=1e-8)

    r_bin = cap_bins["cat"]
    assert isinstance(r_bin, pd.Series)
    assert set(r_bin.index.astype(str)) == {"A", "B"}
    assert set(np.round(r_bin.values, 8)) == {0.0, 1.0}


def test_cap_basic_boolean():
    """Boolean feature: True/False bins handled correctly."""
    X = pd.DataFrame({"flag": [False, False, True, True]})
    r = np.array([0.0, 0.0, 1.0, 1.0])

    cap_series, cap_bins = compute_cap_basic(X, r, n_bins=2)

    assert "flag" in cap_series.index
    assert np.isclose(cap_series["flag"], 0.5, atol=1e-8)

    r_bin = cap_bins["flag"]
    # Two bins: False and True
    assert set(r_bin.index.tolist()) == {False, True}
    assert set(np.round(r_bin.values, 8)) == {0.0, 1.0}


def test_cap_basic_multiple_features_and_sorting():
    """Most varying feature should get higher CAP; constant gets 0."""
    X = pd.DataFrame(
        {
            "vary": [0, 0, 1, 1],
            "const": [1, 1, 1, 1],
        }
    )
    r = np.array([0.0, 0.0, 1.0, 1.0])

    with pytest.warns(UserWarning):
        cap_series, cap_bins = compute_cap_basic(X, r, n_bins=2)

    # 'vary' is informative, 'const' is not
    assert cap_series.index[0] == "vary"
    assert np.isclose(cap_series["vary"], 0.5, atol=1e-8)
    assert cap_series["const"] == 0.0
    assert cap_bins["const"] is None


def test_cap_basic_constant_boolean_warning():
    """Constant boolean feature should produce warning and CAP=0."""
    X = pd.DataFrame({"flag": [True, True, True, True]})
    r = np.array([0.1, 0.2, 0.3, 0.4])

    with pytest.warns(UserWarning):
        cap_series, cap_bins = compute_cap_basic(X, r, n_bins=2)

    assert cap_series["flag"] == 0.0
    assert cap_bins["flag"] is None


def test_cap_basic_unsupported_dtype_warning():
    """Unsupported dtypes (e.g. datetime) should be warned and CAP=0."""
    X = pd.DataFrame({"dt": pd.date_range("2020-01-01", periods=4)})
    r = np.array([0.1, 0.2, 0.3, 0.4])

    with pytest.warns(UserWarning):
        cap_series, cap_bins = compute_cap_basic(X, r, n_bins=2)

    assert cap_series["dt"] == 0.0
    assert cap_bins["dt"] is None


def test_cap_basic_input_validation_errors():
    """Input validation: X must be DataFrame, length match, n_bins>=2."""
    X = np.array([[0, 1], [2, 3]])
    r = np.array([0.0, 1.0])

    # X must be DataFrame
    with pytest.raises(ValueError):
        compute_cap_basic(X, r, n_bins=2)

    # Length mismatch
    X_df = pd.DataFrame({"x": [0, 1, 2]})
    r_short = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        compute_cap_basic(X_df, r_short, n_bins=2)

    # n_bins must be >= 2
    with pytest.raises(ValueError):
        compute_cap_basic(X_df, np.array([0.0, 1.0, 2.0]), n_bins=1)
