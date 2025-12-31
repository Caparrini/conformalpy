# conformalpy/plots/cap_categorical.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_cap_by_category(
    X,
    cap_local,
    feature_name,
    max_categories=None,
    figsize=(6, 4),
):
    """
    Plot mean CAP contribution by category for a categorical feature.

    This function aggregates local CAP contributions from all one-hot
    encoded dummies corresponding to a given categorical feature, and
    visualises the mean contribution per category as a horizontal bar
    chart.

    Let ``feature_name`` be a categorical feature in ``X``, and let
    ``cap_local`` contain one-hot encoded columns whose names start
    with ``feature_name + "_"``. For each sample :math:`i`, we define
    the total CAP contribution of the categorical feature as

    .. math::

        \\text{CAP}^{(\\text{cat})}_i
        = \\sum_{k \\in \\mathcal{D}} \\text{CAP}_{ik},

    where :math:`\\mathcal{D}` indexes all dummy columns derived from
    that feature. For each category :math:`c` we then compute

    .. math::

        \\bar c_c = \\mathbb{E}\\big[\\text{CAP}^{(\\text{cat})}_i
        \\mid X_i^{(\\text{cat})} = c \\big],

    and plot :math:`\\bar c_c` as a bar.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Original input features. Must contain ``feature_name`` as a
        column.

    cap_local : pandas.DataFrame of shape (n_samples, n_encoded_features)
        Local CAP contributions per sample and encoded feature, typically
        the output of :func:`conformalpy.attribution.compute_cap_local_linear`.
        Columns corresponding to this categorical feature are assumed to
        be one-hot encoded with names starting with
        ``feature_name + "_"``.

    feature_name : str
        Name of the categorical feature in ``X`` to visualise.

    max_categories : int or None, default=None
        If not ``None``, limit the plot to at most this number of
        categories, keeping the most frequent ones (by sample count).

    figsize : tuple of float, default=(6, 4)
        Figure size ``(width, height)`` passed to
        :func:`matplotlib.pyplot.figure`.

    Raises
    ------
    ValueError
        If ``feature_name`` is not a column in ``X``, or if no dummy
        columns matching this feature are found in ``cap_local``, or if
        there are no categories to plot.

    Notes
    -----
    The plot shows **mean CAP contribution per category**, which can be
    positive or negative depending on whether that category tends to
    increase or decrease the reliability score on average.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")
    if not isinstance(cap_local, pd.DataFrame):
        raise ValueError("cap_local must be a pandas.DataFrame.")

    if feature_name not in X.columns:
        raise ValueError(f"Feature '{feature_name}' is not present in X.")

    prefix = feature_name + "_"
    dummy_cols = [c for c in cap_local.columns if c.startswith(prefix)]
    if len(dummy_cols) == 0:
        raise ValueError(
            f"No dummy columns found in cap_local for categorical feature "
            f"'{feature_name}'. Expected columns starting with '{prefix}'."
        )

    # Aggregate CAP over all dummies for this feature
    cap_sum = cap_local[dummy_cols].sum(axis=1)

    df = pd.DataFrame(
        {
            "category": X[feature_name].astype("category"),
            "cap": cap_sum,
        }
    )
    if df["category"].nunique() == 0:
        raise ValueError(
            f"No categories found for feature '{feature_name}'."
        )

    summary = df.groupby("category")["cap"].agg(["mean", "count"])

    if max_categories is not None and summary.shape[0] > max_categories:
        summary = summary.sort_values("count", ascending=False).head(max_categories)

    # Plot mean CAP by category
    summary_sorted = summary.sort_values("mean", ascending=False)

    plt.figure(figsize=figsize)
    sns.barplot(
        x=summary_sorted["mean"].values,
        y=summary_sorted.index.astype(str),
        orient="h",
    )
    plt.axvline(0.0, color="grey", linestyle="--", linewidth=1)
    plt.xlabel("Mean CAP (total categorical contribution)")
    plt.ylabel(f"{feature_name} category")
    plt.title(f"{feature_name} — Mean CAP by category")
    plt.tight_layout()
    plt.show()


def plot_reliability_by_category(
    X,
    r,
    feature_name,
    figsize=(6, 4),
):
    """
    Plot reliability score distribution by category (boxplot).

    This function visualises the empirical distribution of the
    reliability score :math:`R` across the categories of a given
    categorical feature, using a boxplot per category.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Original input features. Must contain ``feature_name`` as a
        column.

    r : array-like of shape (n_samples,)
        Reliability scores per sample. Must be aligned with the rows of
        ``X``.

    feature_name : str
        Name of the categorical feature in ``X`` to visualise.

    figsize : tuple of float, default=(6, 4)
        Figure size ``(width, height)`` passed to
        :func:`matplotlib.pyplot.figure`.

    Raises
    ------
    ValueError
        If ``feature_name`` is not a column in ``X``, or if there are no
        categories to plot, or if the length of ``r`` does not match the
        number of rows in ``X``.

    Notes
    -----
    Categories are ordered by the median reliability score (from highest
    to lowest), which helps to visually identify categories associated
    with higher or lower reliability.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")

    r = np.asarray(r, dtype=float)
    if X.shape[0] != r.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but r has length {r.shape[0]}."
        )

    if feature_name not in X.columns:
        raise ValueError(f"Feature '{feature_name}' is not present in X.")

    df = pd.DataFrame(
        {
            "category": X[feature_name].astype("category"),
            "R": r,
        }
    )
    if df["category"].nunique() == 0:
        raise ValueError(
            f"No categories found for feature '{feature_name}'."
        )

    medians = df.groupby("category")["R"].median().sort_values(ascending=False)

    plt.figure(figsize=figsize)
    sns.boxplot(
        data=df,
        x="category",
        y="R",
        order=medians.index,
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Reliability score R")
    plt.xlabel(feature_name)
    plt.title(f"{feature_name} — Reliability R by category")
    plt.tight_layout()
    plt.show()


def plot_category_bucket_distribution(
    X,
    r,
    feature_name,
    thresholds=(0.3, 0.7),
    figsize=(6, 4),
):
    """
    Plot distribution of reliability buckets (Low/Medium/High) by category.

    This function discretises the reliability score :math:`R` into
    three buckets (``Low``, ``Medium``, ``High``) according to two
    thresholds, and plots the per-category distribution of these
    buckets as a stacked bar chart.

    Given thresholds :math:`t_1 < t_2`, each sample with reliability
    :math:`R_i` is assigned to

    .. math::

        \\text{bucket}(R_i) =
        \\begin{cases}
            \\text{Low},    & R_i < t_1, \\\\
            \\text{Medium}, & t_1 \\le R_i < t_2, \\\\
            \\text{High},   & R_i \\ge t_2.
        \\end{cases}

    For each category :math:`c` of the feature, we estimate the
    proportion of samples in each bucket and display them as a stacked
    bar.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Original input features. Must contain ``feature_name`` as a
        column.

    r : array-like of shape (n_samples,)
        Reliability scores per sample. Must be aligned with the rows of
        ``X``.

    feature_name : str
        Name of the categorical feature in ``X`` to visualise.

    thresholds : tuple of float, default=(0.3, 0.7)
        Pair ``(t1, t2)`` defining the boundaries between Low,
        Medium and High reliability. Must satisfy ``t1 < t2``.

    figsize : tuple of float, default=(6, 4)
        Figure size ``(width, height)`` passed to
        :func:`matplotlib.pyplot.figure`.

    Raises
    ------
    ValueError
        If ``feature_name`` is not a column in ``X``, if the length of
        ``r`` does not match the number of rows in ``X``, if
        ``thresholds`` is not a pair, or if ``t1 >= t2``.

    Notes
    -----
    This plot is useful to summarise, for each category, whether the
    model tends to be mostly in **low**, **medium** or **high**
    reliability regimes.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")

    r = np.asarray(r, dtype=float)
    if X.shape[0] != r.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but r has length {r.shape[0]}."
        )

    if feature_name not in X.columns:
        raise ValueError(f"Feature '{feature_name}' is not present in X.")

    if not isinstance(thresholds, (tuple, list)) or len(thresholds) != 2:
        raise ValueError(
            "thresholds must be a tuple or list of length 2, e.g. (0.3, 0.7)."
        )

    t1, t2 = thresholds
    if not (t1 < t2):
        raise ValueError(
            f"thresholds must satisfy t1 < t2, got ({t1}, {t2})."
        )

    categories = X[feature_name].astype("category")

    # Vectorised bucket assignment
    buckets = np.where(
        r >= t2,
        "High",
        np.where(r >= t1, "Medium", "Low"),
    )

    df = pd.DataFrame(
        {
            "category": categories,
            "bucket": buckets,
        }
    )
    if df["category"].nunique() == 0:
        raise ValueError(
            f"No categories found for feature '{feature_name}'."
        )

    tab = pd.crosstab(df["category"], df["bucket"], normalize="index")

    if tab.empty:
        raise ValueError(
            f"No data to plot reliability buckets for feature '{feature_name}'."
        )

    # Ensure consistent column order
    for col in ["Low", "Medium", "High"]:
        if col not in tab.columns:
            tab[col] = 0.0
    tab = tab[["Low", "Medium", "High"]]

    plt.figure(figsize=figsize)
    ax = plt.gca()
    tab.plot(kind="bar", stacked=True, ax=ax)
    plt.title(f"{feature_name} — Reliability buckets (Low/Med/High)")
    plt.ylabel("Proportion")
    plt.xlabel(feature_name)
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Bucket")
    plt.tight_layout()
    plt.show()


def plot_cap_distribution_by_category(
    X,
    cap_local,
    feature_name,
    max_categories=None,
    kind="violin",
    figsize=(6, 4),
):
    """
    Plot the distribution of CAP contributions by category for a
    categorical feature.

    This function aggregates local CAP contributions from all one-hot
    encoded dummies corresponding to a given categorical feature, and
    visualises the *distribution* of the total categorical contribution
    per category using either a violin plot or a boxplot.

    Let ``feature_name`` be a categorical feature in ``X``, and let
    ``cap_local`` contain one-hot encoded columns whose names start
    with ``feature_name + "_"``. For each sample :math:`i`, we define
    the total CAP contribution of the categorical feature as

    .. math::

        \\text{CAP}^{(f)}_i
        = \\sum_{k \\in \\mathcal{D}_f} \\text{CAP}_{ik},

    where :math:`\\mathcal{D}_f` indexes all dummy columns derived from
    feature :math:`f`. For each category :math:`c` we then consider the
    empirical distribution of :math:`\\text{CAP}^{(f)}_i` over all
    samples with :math:`f_i = c`.

    This plot complements the mean CAP per category by showing not only
    the *average* effect of a category, but also how stable or variable
    that effect is across samples.

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Original input features. Must contain ``feature_name`` as a
        column.

    cap_local : pandas.DataFrame of shape (n_samples, n_encoded_features)
        Local CAP contributions per sample and encoded feature, typically
        the output of
        :func:`conformalpy.attribution.compute_cap_local_linear`.
        Columns corresponding to this categorical feature are assumed to
        be one-hot encoded with names starting with
        ``feature_name + "_"``.

    feature_name : str
        Name of the categorical feature in ``X`` to visualise.

    max_categories : int or None, default=None
        If not ``None``, limit the plot to at most this number of
        categories, keeping the most frequent ones (by sample count).

    kind : {"violin", "box"}, default="violin"
        Type of distribution plot to use:
        * ``"violin"`` – violin plot per category (smoothed density);
        * ``"box"`` – standard boxplot per category.

    figsize : tuple of float, default=(6, 4)
        Figure size ``(width, height)`` passed to
        :func:`matplotlib.pyplot.figure`.

    Raises
    ------
    ValueError
        If ``X`` or ``cap_local`` are not :class:`pandas.DataFrame`,
        if ``feature_name`` is not in ``X``, if no matching dummy
        columns are found in ``cap_local``, if there are no categories
        to plot, or if ``kind`` is not one of ``{"violin", "box"}``.

    Notes
    -----
    * Categories are ordered by the *mean* total CAP contribution, from
      highest to lowest. This keeps consistency with
      :func:`plot_cap_by_category`.
    * Positive CAP values indicate that, for that category, the model
      tends to increase the reliability score on those samples;
      negative values indicate a decrease in reliability.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas.DataFrame.")
    if not isinstance(cap_local, pd.DataFrame):
        raise ValueError("cap_local must be a pandas.DataFrame.")

    if feature_name not in X.columns:
        raise ValueError(f"Feature '{feature_name}' is not present in X.")

    if kind not in {"violin", "box"}:
        raise ValueError(
            f"kind must be 'violin' or 'box', got '{kind}'."
        )

    prefix = feature_name + "_"
    dummy_cols = [c for c in cap_local.columns if c.startswith(prefix)]
    if len(dummy_cols) == 0:
        raise ValueError(
            f"No dummy columns found in cap_local for categorical feature "
            f"'{feature_name}'. Expected columns starting with '{prefix}'."
        )

    # Total CAP contribution for this categorical feature per sample
    cap_sum = cap_local[dummy_cols].sum(axis=1)

    df = pd.DataFrame(
        {
            "category": X[feature_name].astype("category"),
            "cap": cap_sum,
        }
    )

    if df["category"].nunique() == 0:
        raise ValueError(
            f"No categories found for feature '{feature_name}'."
        )

    # Limit to top categories by count if requested
    counts = df["category"].value_counts()
    if max_categories is not None and counts.shape[0] > max_categories:
        keep = counts.head(max_categories).index
        df = df[df["category"].isin(keep)]

    # Order categories by mean CAP (descending)
    mean_cap = df.groupby("category")["cap"].mean().sort_values(ascending=False)
    order = mean_cap.index

    plt.figure(figsize=figsize)

    if kind == "violin":
        sns.violinplot(
            data=df,
            x="category",
            y="cap",
            order=order,
            inner="quartile",
        )
    else:  # kind == "box"
        sns.boxplot(
            data=df,
            x="category",
            y="cap",
            order=order,
        )

    plt.axhline(0.0, color="grey", linestyle="--", linewidth=1)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Total CAP contribution for category")
    plt.xlabel(feature_name)
    plt.title(f"{feature_name} — CAP distribution by category")
    plt.tight_layout()
    plt.show()
