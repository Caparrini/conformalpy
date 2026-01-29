# conformalpy/attribution/cap_basic.py

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _is_categorical_or_string(series: pd.Series) -> bool:
    """
    Check if a pandas Series is categorical or string-like.

    Compatible with both pandas 2.x and 3.x.
    """
    # Check for CategoricalDtype (recommended over deprecated is_categorical_dtype)
    if isinstance(series.dtype, pd.CategoricalDtype):
        return True
    # Check for string dtype (works for both 'object' in pandas 2.x and 'str' in 3.x)
    if pd.api.types.is_string_dtype(series):
        return True
    return False


def compute_cap_basic(X, r, n_bins=10):
    """
    Compute univariate CAP scores per feature (no plotting).

    For each feature :math:`X_j`, this function measures how much the
    reliability score :math:`R` changes across different regions (bins)
    of that feature.

    Let the domain of :math:`X_j` be partitioned into :math:`B` bins
    :math:`\\{\\text{bin}_1, \\dots, \\text{bin}_B\\}`. Denote

    .. math::

        \\bar r_{j,b} = \\mathbb{E}[R \\mid X_j \\in \\text{bin}_b],
        \\qquad
        \\bar r = \\mathbb{E}[R].

    The CAP score for feature :math:`j` is defined as

    .. math::

        \\text{CAP}_j
        = \\frac{1}{B} \\sum_{b=1}^B
        \\left| \\bar r_{j,b} - \\bar r \\right|.

    Intuitively, :math:`\\text{CAP}_j` is large when the average
    reliability varies strongly across different ranges or categories
    of :math:`X_j`, and close to zero when reliability is essentially
    constant in :math:`X_j`.

    Features can be numeric, categorical or boolean:

    * numeric features are binned using quantiles (:func:`pandas.qcut`),
    * categorical features use their distinct categories as bins,
    * boolean features use ``True``/``False`` as bins.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Input features. Columns may be numeric, categorical (``object``
        or ``category`` dtype) or boolean.

    r : array-like of shape (n_samples,)
        Reliability scores per sample. Must be aligned with the rows of
        ``X``. Typically obtained from a function such as
        :func:`reliability_score`.

    n_bins : int, default=10
        Number of quantile bins for numeric features. Must be at least 2.
        This parameter is ignored for categorical and boolean features.

    Returns
    -------
    cap_series : pandas.Series of shape (n_features,)
        CAP score per feature, sorted in descending order (most
        reliability-sensitive features first). Features for which CAP
        could not be computed (e.g. constant or unsupported types) are
        assigned a score of 0.0.

    cap_bins : dict
        Mapping ``{feature_name: r_bin}``, where ``r_bin`` is:

        * a :class:`pandas.Series` indexed by bins or categories with the
          mean reliability per bin for that feature, or
        * ``None`` if the feature is constant, binning failed, or the
          dtype is unsupported.

    Raises
    ------
    ValueError
        If the length of ``r`` does not match the number of rows in ``X``,
        or if ``n_bins < 2``.

    Warns
    -----
    UserWarning
        Emitted when a feature is ignored or its CAP is set to 0.0 due to:
        being constant, numeric binning failure, or unsupported dtype.

    Notes
    -----
    This is a **univariate** measure: each feature is analysed
    independently. It does not capture interactions between features.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")

    r = np.asarray(r, dtype=float)

    if X.shape[0] != r.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but r has length {r.shape[0]}.")

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    X = X.copy()
    r_global = r.mean()

    cap_values: dict[str, float] = {}
    cap_bins: dict[str, pd.Series | None] = {}

    def _cap_from_rbin(col_name: str, r_bin: pd.Series) -> float:
        """Helper: CAP_j = mean(|r_bin - r_global|)."""
        if r_bin.size == 0:
            warnings.warn(
                f"Feature '{col_name}' produced empty bins; setting CAP to 0.0 and r_bin to None.",
                UserWarning,
                stacklevel=2,
            )
            cap_bins[col_name] = None
            return 0.0
        cap_bins[col_name] = r_bin
        return float(np.mean(np.abs(r_bin - r_global)))

    for col in X.columns:
        x_col = X[col]

        # Categorical or string
        if _is_categorical_or_string(x_col):
            if x_col.nunique() < 2:
                warnings.warn(
                    f"Feature '{col}' is constant (categorical); setting CAP to 0.0 and r_bin to None.",
                    UserWarning,
                    stacklevel=2,
                )
                cap_values[col] = 0.0
                cap_bins[col] = None
                continue

            df_tmp = pd.DataFrame({"bin": x_col.astype("category"), "R": r})
            r_bin = df_tmp.groupby("bin")["R"].mean()
            cap_values[col] = _cap_from_rbin(col, r_bin)
            continue

        # Boolean
        if x_col.dtype == bool:
            if x_col.nunique() < 2:
                warnings.warn(
                    f"Feature '{col}' is constant (boolean); setting CAP to 0.0 and r_bin to None.",
                    UserWarning,
                    stacklevel=2,
                )
                cap_values[col] = 0.0
                cap_bins[col] = None
                continue

            df_tmp = pd.DataFrame({"bin": x_col.astype(bool), "R": r})
            r_bin = df_tmp.groupby("bin")["R"].mean()
            cap_values[col] = _cap_from_rbin(col, r_bin)
            continue

        # Numeric
        if pd.api.types.is_numeric_dtype(x_col):
            if x_col.nunique() < 2:
                warnings.warn(
                    f"Feature '{col}' is constant (numeric); setting CAP to 0.0 and r_bin to None.",
                    UserWarning,
                    stacklevel=2,
                )
                cap_values[col] = 0.0
                cap_bins[col] = None
                continue

            try:
                bins = pd.qcut(x_col, q=n_bins, duplicates="drop")
            except ValueError as exc:
                warnings.warn(
                    f"Quantile binning failed for feature '{col}' "
                    f"(reason: {exc}); setting CAP to 0.0 and r_bin to None.",
                    UserWarning,
                    stacklevel=2,
                )
                cap_values[col] = 0.0
                cap_bins[col] = None
                continue

            df_tmp = pd.DataFrame({"bin": bins, "R": r})
            r_bin = df_tmp.groupby("bin")["R"].mean()
            cap_values[col] = _cap_from_rbin(col, r_bin)
            continue

        # Unsupported dtype
        warnings.warn(
            f"Feature '{col}' has unsupported dtype '{x_col.dtype}'; setting CAP to 0.0 and r_bin to None.",
            UserWarning,
            stacklevel=2,
        )
        cap_values[col] = 0.0
        cap_bins[col] = None

    cap_series = pd.Series(cap_values).sort_values(ascending=False)
    return cap_series, cap_bins


def reliability_curve_feature(
    x_feature,
    r,
    n_bins=10,
    plot=False,
    feature_name="feature",
    ax=None,
):
    """
    Compute the CAP score curve by feature bins.

    For a given feature :math:`X_j`, this function computes the mean
    reliability score :math:`\\bar{r}` within each quantile bin, showing
    how reliability varies across the feature's range.

    Parameters
    ----------
    x_feature : array-like of shape (n_samples,)
        Feature values to analyze.

    r : array-like of shape (n_samples,)
        CAP scores per sample.

    n_bins : int, default=10
        Number of quantile bins.

    plot : bool, default=False
        If True, display a line plot of mean CAP score by bin.

    feature_name : str, default="feature"
        Name of the feature (used in plot title).

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None and plot=True, creates a new figure.

    Returns
    -------
    r_bin : pandas.Series
        Mean CAP score per bin, indexed by bin intervals.

    Raises
    ------
    ValueError
        If the feature cannot be binned (e.g., constant values).

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.randn(100)
    >>> r = np.random.rand(100)
    >>> r_bin = reliability_curve_feature(x, r, n_bins=5)
    >>> len(r_bin)
    5
    """
    x_feature = np.asarray(x_feature)
    r = np.asarray(r)

    # Build DataFrame
    df = pd.DataFrame({"x": x_feature, "r": r})

    # Bin by quantiles
    try:
        df["bin"] = pd.qcut(df["x"], q=n_bins, duplicates="drop")
        # Check if binning actually produced bins
        if df["bin"].isna().all() or df["bin"].nunique() < 2:
            raise ValueError(
                f"Feature '{feature_name}' cannot be binned by quantiles "
                "(possibly constant)."
            )
    except ValueError:
        raise ValueError(
            f"Feature '{feature_name}' cannot be binned by quantiles "
            "(possibly constant)."
        )

    # Compute mean CAP score per bin
    r_bin = df.groupby("bin", observed=True)["r"].mean()

    # Plot if requested
    if plot:
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))

        r_bin.plot(marker="o", ax=ax)
        ax.set_title(f"CAP Score Curve by '{feature_name}'")
        ax.set_xlabel("Feature Bin (quantiles)")
        ax.set_ylabel("Mean CAP Score")
        ax.grid(True, alpha=0.3)

        if ax is None:
            plt.tight_layout()
            plt.show()

    return r_bin
