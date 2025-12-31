# conformalpy/plots/cap.py

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_cap_basic(cap_series, figsize=(10, 5), title="CAP global básico por feature"):
    """
    Plot CAP scores per feature as a horizontal bar chart.

    Parameters
    ----------
    cap_series : pandas.Series
        CAP scores per feature (typically output of compute_cap_basic),
        indexed by feature name.

    figsize : tuple of float, default=(10, 5)
        Figure size (width, height).

    title : str, default="CAP global básico por feature"
        Plot title.
    """
    if not isinstance(cap_series, pd.Series):
        cap_series = pd.Series(cap_series)

    plt.figure(figsize=figsize)
    sns.barplot(x=cap_series.values, y=cap_series.index, orient="h")
    plt.title(title)
    plt.xlabel("CAP")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()


def plot_cap_summary_beeswarm(X, cap_local, max_features=10, figsize=(8, 6)):
    """
    Plot a SHAP-like beeswarm summary for local CAP contributions.

    This function visualises the local CAP contributions (e.g. output of
    :func:`compute_cap_local_linear`) in a beeswarm-style plot, similar
    to the SHAP summary plot:

    * The horizontal axis shows the local CAP contribution
      :math:`\\text{CAP}_{ij}` for each encoded feature :math:`j` and
      sample :math:`i`.
    * Each row corresponds to one feature (ordered by global importance).
    * Each point is a sample; its colour encodes the (normalised) value
      of the underlying feature.

    Global importance for feature :math:`j` is defined as

    .. math::

        I_j = \\mathbb{E}_i \\big[ \\lvert \\text{CAP}_{ij} \\rvert \\big],

    and the top ``max_features`` features according to :math:`I_j` are
    displayed.

    For colouring, the raw feature value :math:`x_{ij}` is normalised
    *per feature* to the interval :math:`[0, 1]`:

    * numeric features: min–max scaling within that feature,
    * categorical features: category codes scaled to :math:`[0, 1]`.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Original input features. Used only to derive the feature values
        for colouring the points. Must have the same row index (or the
        same row order) as ``cap_local``. If an encoded feature column
        in ``cap_local`` is not present in ``X`` (e.g. a one-hot dummy),
        its colour values are set to 0.0 (interpreted as "low").

    cap_local : pandas.DataFrame of shape (n_samples, n_encoded_features)
        Local CAP contributions per sample and encoded feature, typically
        the output of :func:`compute_cap_local_linear`. Each column is a
        feature (possibly one-hot encoded), and each entry
        ``cap_local.iloc[i, j]`` is the local contribution of that
        feature to the reliability score for sample ``i``.

    max_features : int, default=10
        Maximum number of features (columns of ``cap_local``) to display.
        Features are sorted by their global importance
        :math:`I_j = \\mathbb{E}[|\\text{CAP}_{ij}|]` and the top
        ``max_features`` are shown.

    figsize : tuple of float, default=(8, 6)
        Figure size ``(width, height)`` passed to
        :func:`matplotlib.pyplot.figure`.

    Raises
    ------
    ValueError
        If ``X`` or ``cap_local`` are not :class:`pandas.DataFrame`,
        if they do not have the same number of rows, or if
        ``max_features < 1``.

    Notes
    -----
    * This is a **visualisation utility**; it does not compute CAP
      values by itself.
    * The colour scale is **feature-wise normalised**, so "low" / "high"
      is relative to the observed range of each feature, not global
      across features.
    """
    # Basic validation
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")
    if not isinstance(cap_local, pd.DataFrame):
        raise ValueError("cap_local must be a pandas.DataFrame.")

    if X.shape[0] != cap_local.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but cap_local has {cap_local.shape[0]} rows."
        )

    if max_features < 1:
        raise ValueError("max_features must be at least 1.")

    if cap_local.shape[1] == 0:
        raise ValueError("cap_local has zero columns; nothing to plot.")

    # Global importance = mean absolute contribution per feature
    global_imp = cap_local.abs().mean(axis=0).sort_values(ascending=False)
    top_cols = global_imp.head(max_features).index

    cap_top = cap_local[top_cols]

    # Prepare long-format DataFrame for plotting
    plot_data = []
    for col in top_cols:
        # If the encoded column exists in X, use its raw values for colour
        if col in X.columns:
            raw_vals = X[col]
        else:
            # Encoded/dummy column not present in X (e.g. one-hot category)
            # -> colour not well-defined; use NaNs (later mapped to 0.0).
            raw_vals = pd.Series(np.nan, index=cap_top.index)

        # Feature-wise normalisation to [0, 1] for colouring
        if np.issubdtype(raw_vals.dtype, np.number):
            vals = raw_vals.to_numpy(dtype=float)
            vmin = np.nanmin(vals)
            vmax = np.nanmax(vals)
            if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                norm_vals = (vals - vmin) / (vmax - vmin)
            else:
                norm_vals = np.zeros_like(vals)
        else:
            # Categorical: map categories to codes 0..K-1 and scale to [0, 1]
            codes = pd.Categorical(raw_vals).codes.astype(float)
            # codes == -1 corresponds to NaN -> set to 0
            codes[codes < 0] = 0.0
            if codes.max() > 0:
                norm_vals = codes / codes.max()
            else:
                norm_vals = codes  # all zeros

        df_j = pd.DataFrame(
            {
                "feature": col,
                "cap": cap_top[col].values,
                "feat_value": norm_vals,  # already normalised in [0, 1]
            }
        )
        plot_data.append(df_j)

    df_plot = pd.concat(plot_data, ignore_index=True)

    # Assign a discrete y-position to each feature (most important on top)
    order = list(top_cols[::-1])  # reverse so most important appears at top
    y_positions = {feat: i for i, feat in enumerate(order)}
    df_plot["y"] = df_plot["feature"].map(y_positions)

    # Small vertical jitter for beeswarm-like effect
    jitter = (np.random.rand(len(df_plot)) - 0.5) * 0.6
    df_plot["y_jitter"] = df_plot["y"] + jitter

    # Scatter plot
    plt.figure(figsize=figsize)
    sc = plt.scatter(
        df_plot["cap"].values,
        df_plot["y_jitter"].values,
        c=df_plot["feat_value"].values,
        cmap="coolwarm",
        alpha=0.6,
        s=10,
    )

    plt.yticks(list(y_positions.values()), list(y_positions.keys()))
    plt.axvline(0.0, color="grey", linewidth=1)
    plt.xlabel("CAP local (impacto en la confiabilidad)")
    plt.ylabel("Feature")
    plt.title("Resumen CAP: impacto de cada feature en la confiabilidad")

    cbar = plt.colorbar(sc)
    cbar.set_label("Valor de la feature (bajo → alto)")

    plt.tight_layout()
    plt.show()
