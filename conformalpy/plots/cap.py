# conformalpy/plots/cap.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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
        raise ValueError(f"X has {X.shape[0]} rows but cap_local has {cap_local.shape[0]} rows.")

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


def plot_cap_distribution(
    cap_scores,
    prediction_types=None,
    lam=0.5,
    mu=1.0,
    bins=30,
    show_reference_lines=True,
    figsize=(10, 4),
    show=True,
):
    """
    Visualize the empirical distribution of CAP scores.

    This function creates plots showing the distribution of the
    CAP score (Conformal Attribution of Predictability) computed from
    conformal prediction sets:

    1. **Histogram with KDE**: Shows the frequency distribution of CAP
       scores across all samples.
    2. **ECDF**: Shows the empirical cumulative distribution function.
    3. **Boxplot by type** (optional): If ``prediction_types`` is provided,
       shows the distribution stratified by prediction set type.

    Parameters
    ----------
    cap_scores : array-like of shape (n_samples,)
        CAP scores per sample, typically computed via
        :func:`conformalpy.attribution.reliability.discrete_cap_score`.

    prediction_types : array-like of shape (n_samples,) or None, default=None
        Categorical labels indicating the type of each prediction set
        (e.g., "One-set Correct", "Two-set", "One-set Incorrect").
        If provided, generates an additional boxplot stratified by type.

    lam : float, default=0.5
        Lambda parameter used in CAP score calculation. Used only for
        drawing reference lines at theoretical CAP values.

    mu : float, default=1.0
        Mu parameter used in CAP score calculation. Used only for
        drawing reference lines at theoretical CAP values.

    bins : int, default=30
        Number of bins for the histogram.

    show_reference_lines : bool, default=True
        If True, draws vertical/horizontal dashed lines at the theoretical
        CAP values: 1 (one-set correct), :math:`1-\\lambda` (two-set),
        :math:`-\\lambda` (one-set incorrect), and :math:`-\\mu` (empty set).

    figsize : tuple of float, default=(10, 4)
        Figure size ``(width, height)`` for the plot.
        When ``prediction_types`` is provided, the figure width is increased.

    show : bool, default=True
        If True, displays the plot via ``plt.show()``.
        If False, returns the figure and axes for further customization.

    Returns
    -------
    stats : dict
        Dictionary containing summary statistics:
        ``{'mean', 'std', 'min', 'max', 'median', 'q25', 'q75'}``.

    fig : matplotlib.figure.Figure, optional
        Returned only if ``show=False``. The matplotlib Figure object.

    axes : matplotlib.axes.Axes or array of Axes, optional
        Returned only if ``show=False``. The matplotlib Axes object(s).

    Examples
    --------
    >>> from conformalpy.attribution.reliability import discrete_cap_score
    >>> from conformalpy.plots.cap import plot_cap_distribution
    >>> cap_scores = discrete_cap_score(y_true, prediction_sets)
    >>> stats = plot_cap_distribution(cap_scores)
    >>> print(f"Mean CAP: {stats['mean']:.3f}")

    See Also
    --------
    conformalpy.attribution.reliability.discrete_cap_score :
        Function to compute discrete CAP scores.
    plot_cap_summary_beeswarm :
        Beeswarm plot for local CAP contributions.

    Notes
    -----
    The theoretical CAP values for binary classification are:

    - CAP = 1: one-set correct (ideal)
    - CAP = :math:`1 - \\lambda`: two-set (uncertain but covered)
    - CAP = :math:`-\\lambda`: one-set incorrect (error)
    - CAP = :math:`-\\mu`: empty set (failure, rare)

    For the default parameters (:math:`\\lambda=0.5`, :math:`\\mu=1.0`),
    these correspond to CAP :math:`\\in \\{1, 0.5, -0.5, -1\\}`.
    """
    cap_scores = np.asarray(cap_scores, dtype=float)

    # Compute summary statistics
    stats = {
        "mean": float(np.mean(cap_scores)),
        "std": float(np.std(cap_scores)),
        "min": float(np.min(cap_scores)),
        "max": float(np.max(cap_scores)),
        "median": float(np.median(cap_scores)),
        "q25": float(np.nanquantile(cap_scores, 0.25)),
        "q75": float(np.nanquantile(cap_scores, 0.75)),
    }

    # Reference values for vertical lines
    ref_values = {
        "One-set correct": 1.0,
        "Two-set": 1 - lam,
        "One-set incorrect": -lam,
        "Empty set": -mu,
    }
    ref_colors = ["green", "blue", "red", "gray"]

    # Determine layout
    if prediction_types is not None:
        fig, axes = plt.subplots(1, 3, figsize=(figsize[0] * 1.5, figsize[1]))
        ax_hist, ax_ecdf, ax_by_type = axes
    else:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        ax_hist, ax_ecdf = axes

    # --- Histogram ---
    sns.histplot(cap_scores, bins=bins, kde=True, ax=ax_hist, color="steelblue", alpha=0.7)
    ax_hist.set_xlabel("CAP Score")
    ax_hist.set_ylabel("Frequency")
    ax_hist.set_title("Distribution of CAP Scores")

    if show_reference_lines:
        for (label, val), color in zip(ref_values.items(), ref_colors):
            ax_hist.axvline(val, color=color, linestyle="--", alpha=0.7, linewidth=1.5)

    # --- ECDF ---
    sns.ecdfplot(cap_scores, ax=ax_ecdf, color="steelblue", linewidth=2)
    ax_ecdf.set_xlabel("CAP Score")
    ax_ecdf.set_ylabel("Cumulative Probability F(CAP ≤ x)")
    ax_ecdf.set_title("Empirical CDF of CAP Scores")

    if show_reference_lines:
        for (label, val), color in zip(ref_values.items(), ref_colors):
            ax_ecdf.axvline(val, color=color, linestyle="--", alpha=0.7, linewidth=1.5)

    # --- By prediction type (if provided) ---
    if prediction_types is not None:
        prediction_types = np.asarray(prediction_types)
        df = pd.DataFrame({"cap": cap_scores, "type": prediction_types})

        sns.boxplot(data=df, x="type", y="cap", hue="type", ax=ax_by_type, palette="Set2", legend=False)
        ax_by_type.set_xlabel("Prediction Set Type")
        ax_by_type.set_ylabel("CAP Score")
        ax_by_type.set_title("CAP by Prediction Type")
        ax_by_type.tick_params(axis="x", rotation=30)

        if show_reference_lines:
            for (label, val), color in zip(ref_values.items(), ref_colors):
                ax_by_type.axhline(val, color=color, linestyle="--", alpha=0.5, linewidth=1)

    plt.tight_layout()

    if show:
        plt.show()
        return stats
    else:
        return stats, fig, axes
