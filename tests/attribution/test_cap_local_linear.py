import numpy as np
import pandas as pd
import pytest

from conformalpy.attribution.cap_local_linear import compute_cap_local_linear


def _reconstruct_r_from_cap(r, cap_local):
    """
    Helper: given true r and cap_local = Z * beta_rest,
    estimate an intercept beta0_hat and reconstruct r_hat.

    We use:
        r_i ≈ beta0 + sum_j CAP_ij
    =>  beta0_hat = mean(r_i - sum_j CAP_ij)
    """
    r = np.asarray(r, dtype=float)
    cap_sum = cap_local.sum(axis=1).to_numpy(dtype=float)
    beta0_hat = np.mean(r - cap_sum)
    r_hat = beta0_hat + cap_sum
    return r_hat, beta0_hat


def test_cap_local_linear_numeric_standardize_true():
    """For a perfectly linear numeric relationship, the surrogate should
    reconstruct r (up to numerical precision) via beta0 + sum CAP_ij.
    """
    rng = np.random.default_rng(0)
    n = 100

    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    # True linear relationship: r = 1 + 2*x1 - 3*x2
    r = 1.0 + 2.0 * X["x1"].to_numpy() - 3.0 * X["x2"].to_numpy()

    cap_local, coef_ = compute_cap_local_linear(X, r, standardize=True)

    # Shapes
    assert cap_local.shape[0] == n
    assert cap_local.shape[1] == 2  # x1, x2
    assert coef_.shape[0] == 2

    # Reconstruction: r_hat = beta0_hat + sum_j CAP_ij ≈ r
    r_hat, beta0_hat = _reconstruct_r_from_cap(r, cap_local)
    assert np.allclose(r_hat, r, atol=1e-8)

    # Contributions should not be all zero
    assert not np.allclose(cap_local.values, 0.0)


def test_cap_local_linear_numeric_standardize_false():
    """Same as above, but without standardization."""
    rng = np.random.default_rng(1)
    n = 80

    X = pd.DataFrame(
        {
            "x1": rng.uniform(-1, 1, size=n),
            "x2": rng.uniform(0, 2, size=n),
        }
    )
    r = -0.7 + 0.5 * X["x1"].to_numpy() + 4.0 * X["x2"].to_numpy()

    cap_local, coef_ = compute_cap_local_linear(X, r, standardize=False)

    assert cap_local.shape == (n, 2)
    assert coef_.shape[0] == 2

    r_hat, beta0_hat = _reconstruct_r_from_cap(r, cap_local)
    assert np.allclose(r_hat, r, atol=1e-8)


def test_cap_local_linear_with_categorical():
    """Categorical features should be one-hot encoded and contribute to r."""
    X = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B", "C", "C"],
        }
    )
    # Assign linear scores by category: A=0, B=1, C=2
    mapping = {"A": 0.0, "B": 1.0, "C": 2.0}
    r = X["category"].map(mapping).to_numpy()

    cap_local, coef_ = compute_cap_local_linear(X, r, standardize=True)

    # After get_dummies(drop_first=False), expect 3 columns (one per category)
    assert cap_local.shape == (6, 3)
    assert coef_.shape[0] == 3

    # Reconstruction should be very close
    r_hat, beta0_hat = _reconstruct_r_from_cap(r, cap_local)
    assert np.allclose(r_hat, r, atol=1e-8)

    # Column names should reflect one-hot encoding
    assert all(name.startswith("category_") for name in cap_local.columns)


def test_cap_local_linear_mixed_types():
    """Mixed numeric + categorical should work and produce correct shapes."""
    X = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "cat": ["A", "B", "A", "B"],
        }
    )
    # Let r depend on both numeric and category
    # r = 1 * x + 2 if cat == "B" else 0
    r = X["x"].to_numpy() + (X["cat"] == "B").astype(float) * 2.0

    cap_local, coef_ = compute_cap_local_linear(X, r, standardize=True)

    # After one-hot encoding: x, cat_A, cat_B -> 3 columns
    assert cap_local.shape == (4, 3)
    assert coef_.shape[0] == 3

    r_hat, beta0_hat = _reconstruct_r_from_cap(r, cap_local)
    assert np.allclose(r_hat, r, atol=1e-8)


def test_cap_local_linear_input_validation():
    """Input validation: X must be DataFrame, r 1D, length match, non-empty."""
    # X not a DataFrame
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    r = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        compute_cap_local_linear(X, r, standardize=True)

    # r not 1D
    X_df = pd.DataFrame({"x": [0.0, 1.0]})
    r_2d = np.array([[0.0, 1.0]])
    with pytest.raises(ValueError):
        compute_cap_local_linear(X_df, r_2d, standardize=True)

    # length mismatch
    r_short = np.array([0.0])
    with pytest.raises(ValueError):
        compute_cap_local_linear(X_df, r_short, standardize=True)

    # zero columns after encoding
    X_empty = pd.DataFrame(index=[0, 1, 2])
    r_ok = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        compute_cap_local_linear(X_empty, r_ok, standardize=True)
