import numpy as np
import pandas as pd


def compute_cap_local_linear(X, r, standardize=True):
    """
    Compute local CAP contributions via a linear surrogate model.

    This function fits a linear regression model to approximate the
    reliability score :math:`r` as a function of the input features,
    and then decomposes the fitted value into **per-feature local
    contributions** for each sample.

    Let :math:`X` be the (possibly one-hot encoded) design matrix and
    let :math:`z_{ij}` denote the (optionally standardised) value of
    feature :math:`j` for sample :math:`i`. We fit

    .. math::

        r_i \\approx \\beta_0 + \\sum_{j=1}^p \\beta_j z_{ij},

    by ordinary least squares. The local CAP contribution of feature
    :math:`j` for sample :math:`i` is then defined as

    .. math::

        \\text{CAP}_{ij} = \\beta_j z_{ij}.

    These contributions satisfy, up to the quality of the linear fit,

    .. math::

        r_i \\approx \\beta_0 + \\sum_{j=1}^p \\text{CAP}_{ij}.

    In spirit, this is analogous to Linear SHAP applied to the
    reliability score, but using a global linear surrogate instead of a
    model-specific explainer.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Input features. Categorical columns are automatically converted
        to dummy variables via :func:`pandas.get_dummies`.

    r : array-like of shape (n_samples,)
        Reliability scores per sample. Must be aligned with the rows of
        ``X``.

    standardize : bool, default=True
        If ``True``, each encoded column is standardised to zero mean
        and unit variance before fitting the linear model. This makes
        coefficients and contributions more comparable across features.
        If ``False``, the raw encoded values are used.

    Returns
    -------
    cap_local : pandas.DataFrame of shape (n_samples, n_encoded_features)
        Matrix of local CAP contributions. Each column corresponds to an
        encoded feature (after one-hot encoding), and each entry
        ``cap_local.iloc[i, j]`` is the contribution :math:`\\text{CAP}_{ij}`
        of that encoded feature to the reliability of sample ``i``.

    coef_ : pandas.Series of shape (n_encoded_features,)
        Coefficients :math:`\\beta_j` of the linear surrogate model,
        indexed by the encoded feature names.

    Raises
    ------
    ValueError
        If ``X`` is not a :class:`pandas.DataFrame`, if the length of
        ``r`` does not match the number of rows in ``X``, or if the
        one-hot encoded design matrix has zero columns.

    Notes
    -----
    * Categorical features are expanded into one column per category
      (``drop_first=False``), which may induce multicollinearity; the
      least-squares solution is still well-defined via
      :func:`numpy.linalg.lstsq`, but coefficients may not be unique.
    * The method assumes an **additive linear approximation** of the
      reliability score. Non-linear effects and interactions are not
      explicitly modelled.
    * When ``standardize=True``, we standardise each encoded column
      :math:`x_j` as :math:`z_j = (x_j - \\mu_j)/\\sigma_j`. The local
      contributions are then :math:`\\beta_j z_{ij}` in this
      standardised space.
    """
    # Input validation
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")

    r = np.asarray(r, dtype=float)
    if r.ndim != 1:
        raise ValueError(
            f"r must be 1-dimensional, got array with shape {r.shape}."
        )

    if X.shape[0] != r.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but r has length {r.shape[0]}."
        )

    # One-hot encode categoricals
    X_enc = pd.get_dummies(X, drop_first=False)

    if X_enc.shape[1] == 0:
        raise ValueError(
            "After one-hot encoding, X has zero columns. "
            "Check that X contains at least one non-constant feature."
        )

    # Column-wise mean and std for potential reuse / inspection
    col_means = X_enc.mean(axis=0)
    col_stds = X_enc.std(axis=0).replace(0, 1.0)

    if standardize:
        Z = (X_enc - col_means) / col_stds
    else:
        Z = X_enc.copy()

    # Linear regression by ordinary least squares with explicit intercept
    Z_mat = Z.values
    n_samples, n_features = Z_mat.shape
    X_design = np.hstack([np.ones((n_samples, 1)), Z_mat])  # [1, Z]

    # beta = (X^T X)^(-1) X^T y, solved via lstsq
    beta, *_ = np.linalg.lstsq(X_design, r, rcond=None)

    # Intercept and coefficients
    beta0 = beta[0]          # noqa: F841  (kept for clarity / debugging)
    beta_rest = beta[1:]     # coefficients per encoded feature

    # Global coefficients as a Series
    coef_series = pd.Series(beta_rest, index=Z.columns, name="coef")

    # Local contributions: CAP_ij = beta_j * z_ij
    cap_local_vals = Z_mat * beta_rest  # broadcasting over columns
    cap_local = pd.DataFrame(cap_local_vals, columns=Z.columns, index=X.index)

    return cap_local, coef_series
