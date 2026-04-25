from collections import Counter
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binned_statistic


def plot_coverage_vs_confidence(summary_df: pd.DataFrame, title: str = "Coverage and Prediction Set Composition"):
    """
    Plot empirical coverage and prediction set type proportions against confidence level.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Must contain columns: ['Confidence', 'Coverage', 'One_Class_Correct', 'One_Class_Incorrect', 'Two_Class_Sets', 'No_Sets']
    title : str
        Title of the plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    Examples
    --------
    >>> import pandas as pd
    >>> from conformalpy.plots import plot_coverage_vs_confidence
    >>> # Create synthetic summary data
    >>> summary_df = pd.DataFrame({
    ...     'Confidence': [0.95, 0.90, 0.85, 0.80],
    ...     'Coverage': [0.94, 0.89, 0.84, 0.79],
    ...     'One_Class_Correct': [0.70, 0.65, 0.60, 0.55],
    ...     'One_Class_Incorrect': [0.10, 0.12, 0.14, 0.16],
    ...     'Two_Class_Sets': [0.15, 0.18, 0.21, 0.24],
    ...     'No_Sets': [0.05, 0.05, 0.05, 0.05]
    ... })
    >>> # Plot
    >>> fig, ax = plot_coverage_vs_confidence(summary_df)
    """
    # Convert to long format for area chart
    melted = summary_df.melt(
        id_vars=["Confidence", "Coverage"],
        value_vars=["One_Class_Correct", "One_Class_Incorrect", "Two_Class_Sets", "No_Sets"],
        var_name="Set_Type",
        value_name="Percentage",
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    # Area plot of uncertainty composition
    for key, grp in melted.groupby("Set_Type"):
        ax.fill_between(grp["Confidence"], grp["Percentage"], label=key, alpha=0.4)

    # Overlay coverage line
    ax.plot(summary_df["Confidence"], summary_df["Coverage"], color="blue", linewidth=2, label="Empirical Coverage")
    ax.plot(summary_df["Confidence"], summary_df["Confidence"], linestyle="--", color="red", label="Ideal Coverage")

    ax.set_xlabel("Confidence (1 - α)")
    ax.set_ylabel("Proportion / Coverage")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()

    return fig, ax


def plot_prediction_set_size_distribution(prediction_sets: list, title: str = "Prediction Set Size Distribution"):
    """
    Plot the distribution of prediction set sizes.

    Parameters
    ----------
    prediction_sets : list of lists
        Each inner list is the prediction set for one sample.
    title : str
        Title of the plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    sizes = [len(s) for s in prediction_sets]
    size_series = pd.Series(sizes)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.gca()
    sns.countplot(x=size_series, ax=ax)
    ax.set_xlabel("Prediction Set Size")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, axis="y")
    plt.tight_layout()

    return fig, ax


def plot_set_size_vs_true_label(prediction_sets: list, y_true: list, title: str = "Set Size vs True Label"):
    """
    Plot a stacked bar chart showing the distribution of true labels for each prediction set size.

    Parameters
    ----------
    prediction_sets : list of lists
        Each inner list is the prediction set for one sample.
    y_true : list or np.array
        True labels for each instance.
    title : str
        Title of the plot.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    sizes = [len(s) for s in prediction_sets]
    df = pd.DataFrame({"Set_Size": sizes, "True_Label": y_true})

    size_label_counts = df.groupby(["Set_Size", "True_Label"]).size().unstack(fill_value=0)
    size_label_props = size_label_counts.div(size_label_counts.sum(axis=1), axis=0)

    ax = size_label_props.plot(kind="bar", stacked=True, figsize=(8, 5))
    fig = ax.get_figure()
    ax.set_xlabel("Prediction Set Size")
    ax.set_ylabel("Proportion of True Labels")
    ax.set_title(title)
    ax.legend(title="True Label")
    ax.grid(True, axis="y")
    plt.tight_layout()

    return fig, ax


def plot_nonconformity_scores(
    y_calib, scores_calib, y_test, scores_test, qhat, title="Nonconformity Scores", palette=None
):
    """
    Plot nonconformity scores for calibration and test sets, highlighting class and q̂ threshold.

    Parameters
    ----------
    y_calib : array-like
        True labels of the calibration set.

    scores_calib : array-like
        Nonconformity scores of the calibration set.

    y_test : array-like
        True labels of the test set.

    scores_test : array-like
        Nonconformity scores of the test set.

    qhat : float
        Quantile threshold (1 - alpha).

    title : str
        Title of the plot.

    palette : dict, optional
        Color mapping for class labels. Defaults to {0: "red", 1: "cyan"}.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    if palette is None:
        palette = {0: "red", 1: "cyan"}

    df_calib = pd.DataFrame(
        {"Instance": np.arange(len(y_calib)), "Score": scores_calib, "Default": y_calib, "Set": "Calibration"}
    )

    df_test = pd.DataFrame({"Instance": np.arange(len(y_test)), "Score": scores_test, "Default": y_test, "Set": "Test"})

    df_plot = pd.concat([df_calib, df_test], ignore_index=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.scatterplot(
        data=df_plot, x="Instance", y="Score", hue="Default", style="Set", alpha=0.3, palette=palette, ax=ax
    )
    ax.axhline(y=qhat, color="cyan", linestyle="dashed", label="Umbral q̂")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_ylabel("Nonconformity Score")
    ax.set_xlabel("Instance")
    ax.legend(title="Class / Set")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    return fig, ax


def plot_conformal_coverage_vs_confidence(calibration_scores, probs_test, y_test, alphas=None):
    """
    Plot coverage and uncertainty metrics for conformal prediction using a stacked area chart.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_samples,)
        Nonconformity scores from the calibration set.

    probs_test : array-like of shape (n_samples, n_classes)
        Predicted probabilities for the test set.

    y_test : array-like of shape (n_samples,)
        True labels for the test set.

    alphas : array-like, optional
        List of alpha values to evaluate. Defaults to np.arange(0.01, 0.61, 0.01).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    if alphas is None:
        alphas = np.arange(0.01, 0.61, 0.01)

    calibration_scores = np.asarray(calibration_scores)
    probs_test = np.asarray(probs_test)
    y_test = np.asarray(y_test)

    metrics = []

    for alpha in alphas:
        qhat = np.quantile(calibration_scores, 1 - alpha)

        prediction_sets = [np.where(1 - prob <= qhat)[0].tolist() for prob in probs_test]

        covered = [y in pset for y, pset in zip(y_test, prediction_sets)]
        one_class_correct = [len(pset) == 1 and y == pset[0] for y, pset in zip(y_test, prediction_sets)]
        one_class_incorrect = [len(pset) == 1 and y != pset[0] for y, pset in zip(y_test, prediction_sets)]
        two_class_sets = [len(pset) == 2 for pset in prediction_sets]
        no_sets = [len(pset) == 0 for pset in prediction_sets]

        metrics.append(
            {
                "Confidence": 1 - alpha,
                "Coverage": np.mean(covered),
                "One_Class_Correct": np.mean(one_class_correct),
                "One_Class_Incorrect": np.mean(one_class_incorrect),
                "Two_Class_Sets": np.mean(two_class_sets),
                "No_Sets": np.mean(no_sets),
            }
        )

    df = pd.DataFrame(metrics)
    df = df.sort_values("Confidence")

    # Prepare stacked area values
    x = df["Confidence"]
    y_values = [df["One_Class_Correct"], df["One_Class_Incorrect"], df["Two_Class_Sets"], df["No_Sets"]]
    labels = ["One_Class_Correct", "One_Class_Incorrect", "Two_Class_Sets", "No_Sets"]
    colors = ["#2ca02c", "#d62728", "#1f77b4", "#7f7f7f"]

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.5)

    # Overlay coverage line
    ax.plot(x, df["Coverage"], color="blue", linewidth=2, label="Coverage")
    ax.plot(x, x, linestyle="--", color="red", label="Ideal")

    ax.set_title("Coverage and Prediction Set Uncertainty")
    ax.set_xlabel("Confidence Level (1 - α)")
    ax.set_ylabel("Empirical Coverage / Percentage")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", title="Set Type")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    return fig, ax


def _classify_prediction(y_true, pset):
    """
    Classify a prediction set outcome into one of 8 categories.

    Parameters
    ----------
    y_true : int
        True class label.
    pset : list
        Prediction set (list of predicted class labels).

    Returns
    -------
    str
        Category string: One_Correct_{y}, One_Incorrect_{y}, Two_Set_{y}, or No_Set_{y}.
    """
    if len(pset) == 1:
        return f"{'One_Correct' if pset[0] == y_true else 'One_Incorrect'}_{y_true}"
    elif len(pset) == 2:
        return f"Two_Set_{y_true}"
    elif len(pset) == 0:
        return f"No_Set_{y_true}"
    else:
        return f"Multi_Set_{y_true}"


def plot_conformal_coverage_by_class(
    calibration_scores,
    probs_test,
    y_test,
    alphas=None,
    cutoff_confidence=None,
    mondrian=False,
    y_calib=None,
):
    """
    Plot coverage and prediction set types broken down by true class.

    This function provides a detailed view of conformal prediction performance,
    showing how prediction sets are distributed across confidence levels for
    each true class separately.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_calib,)
        Nonconformity scores from the calibration set.

    probs_test : array-like of shape (n_test, n_classes)
        Predicted probabilities for the test set.

    y_test : array-like of shape (n_test,)
        True labels for the test set.

    alphas : array-like, optional
        Alpha values to evaluate. Defaults to np.arange(0, 1, 0.1).

    cutoff_confidence : float, optional
        If provided, draws a vertical line at this confidence level.

    mondrian : bool, default=False
        If True, compute per-class quantiles (Mondrian conformal prediction).

    y_calib : array-like, optional
        Calibration labels. Required if mondrian=True.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.
    """
    if alphas is None:
        alphas = np.arange(0, 1, 0.1)

    calibration_scores = np.asarray(calibration_scores)
    probs_test = np.asarray(probs_test)
    y_test = np.asarray(y_test)

    if mondrian and y_calib is None:
        raise ValueError("y_calib is required for mondrian=True")

    metrics = []
    nonconform = 1.0 - probs_test

    for alpha in alphas:
        if not mondrian:
            qhat = np.quantile(calibration_scores, 1 - alpha)
            keep_mask = nonconform <= qhat
            prediction_sets = [np.flatnonzero(row).tolist() for row in keep_mask]
        else:
            n_classes = probs_test.shape[1]
            qhats = np.full(n_classes, 1.0, dtype=float)
            for c in np.unique(y_calib):
                qhats[c] = np.quantile(calibration_scores[y_calib == c], 1 - alpha)
            keep_mask = nonconform <= qhats[None, :]
            pairs = np.argwhere(keep_mask)
            if pairs.size == 0:
                prediction_sets = [[] for _ in range(probs_test.shape[0])]
            else:
                row_counts = np.bincount(pairs[:, 0], minlength=probs_test.shape[0])
                split_at = np.cumsum(row_counts)[:-1]
                cols_split = np.split(pairs[:, 1], split_at)
                prediction_sets = [arr.tolist() for arr in cols_split]

        categories = [_classify_prediction(y, pset) for y, pset in zip(y_test, prediction_sets)]
        counts = Counter(categories)
        n = len(y_test)

        metrics.append(
            {
                "Confidence": 1 - alpha,
                "One_Correct_0": counts.get("One_Correct_0", 0) / n,
                "One_Correct_1": counts.get("One_Correct_1", 0) / n,
                "One_Incorrect_0": counts.get("One_Incorrect_0", 0) / n,
                "One_Incorrect_1": counts.get("One_Incorrect_1", 0) / n,
                "Two_Set_0": counts.get("Two_Set_0", 0) / n,
                "Two_Set_1": counts.get("Two_Set_1", 0) / n,
                "No_Set_0": counts.get("No_Set_0", 0) / n,
                "No_Set_1": counts.get("No_Set_1", 0) / n,
                "Coverage": np.mean([y in pset for y, pset in zip(y_test, prediction_sets)]),
            }
        )

    df = pd.DataFrame(metrics).sort_values("Confidence")

    x = df["Confidence"]
    y_values = [
        df["One_Correct_0"],
        df["One_Correct_1"],
        df["One_Incorrect_0"],
        df["One_Incorrect_1"],
        df["Two_Set_0"],
        df["Two_Set_1"],
        df["No_Set_0"],
        df["No_Set_1"],
    ]
    labels = [
        "Correct class 0",
        "Correct class 1",
        "Incorrect class 0",
        "Incorrect class 1",
        "Two-set (class 0)",
        "Two-set (class 1)",
        "Empty (class 0)",
        "Empty (class 1)",
    ]
    colors = [
        "#a1d99b",
        "#238b45",
        "#fcbba1",
        "#cb181d",
        "#9ecae1",
        "#2171b5",
        "#bdbdbd",
        "#525252",
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.9)

    ax.plot(x, df["Coverage"], color="black", linewidth=2, label="Empirical coverage")
    ax.plot(x, x, linestyle="--", color="red", linewidth=1.5, label="Ideal (x = y)")

    if cutoff_confidence is not None:
        ax.axvline(
            x=cutoff_confidence, color="orange", linestyle="--", linewidth=2, label=f"Cutoff {cutoff_confidence:.2f}"
        )

    ax.set_title("Coverage and Prediction Set Types by Class" + (" (Mondrian)" if mondrian else ""))
    ax.set_xlabel("Confidence Level (1 - α)")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    return fig, ax


def plot_balanced_conformal_coverage(
    calibration_scores,
    probs_test,
    y_test,
    alphas=None,
    cutoff_confidence=None,
    mondrian=False,
    y_calib=None,
):
    """
    Plot class-balanced coverage and prediction set types.

    Each class contributes equally (50%) to the visualization, regardless of
    class imbalance in the test set. This provides a balanced view of
    conformal prediction performance across classes.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_calib,)
        Nonconformity scores from the calibration set.

    probs_test : array-like of shape (n_test, 2)
        Predicted probabilities for the test set. Must be binary classification.

    y_test : array-like of shape (n_test,)
        True labels for the test set.

    alphas : array-like, optional
        Alpha values to evaluate. Defaults to np.arange(0.01, 1.0, 0.01).

    cutoff_confidence : float, optional
        If provided, draws a vertical line at this confidence level.

    mondrian : bool, default=False
        If True, compute per-class quantiles (Mondrian conformal prediction).

    y_calib : array-like, optional
        Calibration labels. Required if mondrian=True.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    Raises
    ------
    ValueError
        If probs_test is not for binary classification or if mondrian=True
        but y_calib is not provided.
    """
    if alphas is None:
        alphas = np.arange(0.01, 1.0, 0.01)

    calibration_scores = np.asarray(calibration_scores)
    probs_test = np.asarray(probs_test)
    y_test = np.asarray(y_test)

    if probs_test.ndim != 2 or probs_test.shape[1] != 2:
        raise ValueError("This function assumes binary classification with probs_test.shape[1] == 2.")
    if mondrian and y_calib is None:
        raise ValueError("y_calib is required when mondrian=True")

    n_classes = probs_test.shape[1]
    nonconform = 1.0 - probs_test
    class_counts = {0: int(np.sum(y_test == 0)), 1: int(np.sum(y_test == 1))}

    metrics = []

    for alpha in alphas:
        if not mondrian:
            qhat = np.quantile(calibration_scores, 1 - alpha)
            keep_mask = nonconform <= qhat
        else:
            qhats = np.full(n_classes, 1.0, dtype=float)
            for c in np.unique(y_calib):
                qhats[int(c)] = np.quantile(calibration_scores[y_calib == c], 1 - alpha)
            keep_mask = nonconform <= qhats[None, :]

        pairs = np.argwhere(keep_mask)
        if pairs.size == 0:
            prediction_sets = [[] for _ in range(probs_test.shape[0])]
        else:
            row_counts = np.bincount(pairs[:, 0], minlength=probs_test.shape[0])
            split_at = np.cumsum(row_counts)[:-1]
            cols_split = np.split(pairs[:, 1], split_at)
            prediction_sets = [arr.tolist() for arr in cols_split]

        categories_0, categories_1 = [], []
        for y, pset in zip(y_test, prediction_sets):
            lab = _classify_prediction(int(y), pset)
            if y == 0:
                categories_0.append(lab)
            else:
                categories_1.append(lab)

        c0 = Counter(categories_0)
        c1 = Counter(categories_1)

        def frac(cnt, total):
            return (cnt / total) if total > 0 else 0.0

        idx0 = np.flatnonzero(y_test == 0)
        idx1 = np.flatnonzero(y_test == 1)
        cov0 = np.mean([0 in prediction_sets[i] for i in idx0]) if idx0.size else 0.0
        cov1 = np.mean([1 in prediction_sets[i] for i in idx1]) if idx1.size else 0.0

        metrics.append(
            {
                "Confidence": 1 - alpha,
                "One_Correct_0": 0.5 * frac(c0.get("One_Correct_0", 0), class_counts[0]),
                "One_Correct_1": 0.5 * frac(c1.get("One_Correct_1", 0), class_counts[1]),
                "One_Incorrect_0": 0.5 * frac(c0.get("One_Incorrect_0", 0), class_counts[0]),
                "One_Incorrect_1": 0.5 * frac(c1.get("One_Incorrect_1", 0), class_counts[1]),
                "Two_Set_0": 0.5 * frac(c0.get("Two_Set_0", 0), class_counts[0]),
                "Two_Set_1": 0.5 * frac(c1.get("Two_Set_1", 0), class_counts[1]),
                "No_Set_0": 0.5 * frac(c0.get("No_Set_0", 0), class_counts[0]),
                "No_Set_1": 0.5 * frac(c1.get("No_Set_1", 0), class_counts[1]),
                "Coverage": 0.5 * cov0 + 0.5 * cov1,
            }
        )

    df = pd.DataFrame(metrics).sort_values("Confidence")

    x = df["Confidence"]
    y_values = [
        df["One_Correct_0"],
        df["One_Correct_1"],
        df["One_Incorrect_0"],
        df["One_Incorrect_1"],
        df["Two_Set_0"],
        df["Two_Set_1"],
        df["No_Set_0"],
        df["No_Set_1"],
    ]
    labels = [
        "Correct class 0",
        "Correct class 1",
        "Incorrect class 0",
        "Incorrect class 1",
        "Two-set (class 0)",
        "Two-set (class 1)",
        "Empty (class 0)",
        "Empty (class 1)",
    ]
    colors = [
        "#a1d99b",
        "#238b45",
        "#fcbba1",
        "#cb181d",
        "#9ecae1",
        "#2171b5",
        "#bdbdbd",
        "#525252",
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.9)

    ax.plot(x, df["Coverage"], color="black", linewidth=2, label="Balanced empirical coverage")
    ax.plot(x, x, linestyle="--", color="red", linewidth=1.5, label="Ideal (x = y)")

    if cutoff_confidence is not None:
        ax.axvline(
            x=cutoff_confidence, color="orange", linestyle="--", linewidth=2, label=f"Cutoff {cutoff_confidence:.2f}"
        )

    ax.set_title("Balanced Coverage by Class" + (" (Mondrian)" if mondrian else ""))
    ax.set_xlabel("Confidence Level (1 - α)")
    ax.set_ylabel("Class-balanced proportion")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    return fig, ax


def plot_conformal_by_true_class(
    calibration_scores,
    probs_test,
    y_test,
    alphas=None,
    cutoff_confidence=None,
    mondrian=False,
    y_calib=None,
    class_names=None,
):
    """
    Plot conformal prediction outcomes as small multiples, one panel per true class.

    Each panel shows the distribution of prediction outcomes (correct, incorrect,
    two-set, empty) normalized within that class. This provides a detailed view
    of how conformal prediction performs for each class separately.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_calib,)
        Nonconformity scores from the calibration set.

    probs_test : array-like of shape (n_test, 2)
        Predicted probabilities for the test set. Must be binary classification.

    y_test : array-like of shape (n_test,)
        True labels for the test set.

    alphas : array-like, optional
        Alpha values to evaluate. Defaults to np.arange(0.01, 1.0, 0.01).

    cutoff_confidence : float, optional
        If provided, draws a vertical line at this confidence level.

    mondrian : bool, default=False
        If True, compute per-class quantiles (Mondrian conformal prediction).

    y_calib : array-like, optional
        Calibration labels. Required if mondrian=True.

    class_names : tuple of str, optional
        Names for class 0 and class 1. Defaults to ("Class 0", "Class 1").

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : array of matplotlib.axes.Axes
        Array of axes objects (one per class).

    Raises
    ------
    ValueError
        If probs_test is not for binary classification or if mondrian=True
        but y_calib is not provided.

    Notes
    -----
    Unlike ``plot_conformal_coverage_by_class`` which shows all classes in one
    stacked plot, this function creates separate panels for each class, making
    it easier to compare within-class behavior.
    """
    if alphas is None:
        alphas = np.arange(0.01, 1.0, 0.01)
    if class_names is None:
        class_names = ("Class 0", "Class 1")

    calibration_scores = np.asarray(calibration_scores)
    probs_test = np.asarray(probs_test)
    y_test = np.asarray(y_test)

    if mondrian and y_calib is None:
        raise ValueError("y_calib is required for mondrian=True")

    nonconform = 1.0 - probs_test
    n_classes = probs_test.shape[1]
    if n_classes != 2:
        raise ValueError("This function assumes binary classification (2 classes).")

    def categorize(y_true, pset):
        if len(pset) == 0:
            return "No_Set"
        if len(pset) == 1:
            return "One_Correct" if pset[0] == y_true else "One_Incorrect"
        return "Two_Set"

    rows = []
    for alpha in alphas:
        if not mondrian:
            qhat = np.quantile(calibration_scores, 1 - alpha)
            keep_mask = nonconform <= qhat
        else:
            qhats = np.full(n_classes, 1.0, dtype=float)
            for c in np.unique(y_calib):
                qhats[c] = np.quantile(calibration_scores[y_calib == c], 1 - alpha)
            keep_mask = nonconform <= qhats[None, :]

        pairs = np.argwhere(keep_mask)
        if pairs.size == 0:
            prediction_sets = [[] for _ in range(probs_test.shape[0])]
        else:
            row_counts = np.bincount(pairs[:, 0], minlength=probs_test.shape[0])
            split_at = np.cumsum(row_counts)[:-1]
            cols_split = np.split(pairs[:, 1], split_at)
            prediction_sets = [arr.tolist() for arr in cols_split]

        conf = 1 - alpha
        for c in [0, 1]:
            idx = np.flatnonzero(y_test == c)
            if idx.size == 0:
                continue
            cats = [categorize(y_test[i], prediction_sets[i]) for i in idx]
            counts = Counter(cats)
            denom = float(idx.size)
            coverage = np.mean([y_test[i] in prediction_sets[i] for i in idx])

            rows.append(
                {
                    "Confidence": conf,
                    "TrueClass": c,
                    "One_Correct": counts.get("One_Correct", 0) / denom,
                    "One_Incorrect": counts.get("One_Incorrect", 0) / denom,
                    "Two_Set": counts.get("Two_Set", 0) / denom,
                    "No_Set": counts.get("No_Set", 0) / denom,
                    "Coverage": coverage,
                    "ClassSize": idx.size,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["TrueClass", "Confidence"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    stack_labels = ["One_Correct", "One_Incorrect", "Two_Set", "No_Set"]
    stack_colors = ["#a1d99b", "#fcbba1", "#9ecae1", "#bdbdbd"]

    for ax, c in zip(axes, [0, 1]):
        sub = df[df["TrueClass"] == c]
        x = sub["Confidence"].values
        y_series = [sub[k].values for k in stack_labels]

        ax.stackplot(x, *y_series, labels=stack_labels, colors=stack_colors, alpha=0.9)
        ax.plot(x, sub["Coverage"].values, color="black", linewidth=2, label="Coverage")
        ax.plot(x, x, linestyle="--", color="red", linewidth=1.5, label="Ideal (x=y)")

        if cutoff_confidence is not None:
            ax.axvline(x=cutoff_confidence, color="orange", linestyle="--", linewidth=2)

        cls_n = int(sub["ClassSize"].iloc[0]) if len(sub) else 0
        ax.set_title(f"{class_names[c]}  (n={cls_n})")
        ax.set_xlabel("Confidence (1 - α)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_aspect("equal", adjustable="box")

    axes[0].set_ylabel("Proportion within class")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Conformal outcomes by true class" + (" (Mondrian)" if mondrian else ""), y=1.08, fontsize=12)
    plt.tight_layout()

    return fig, axes


# =============================================================================
# Prediction Set Profile Plots
# =============================================================================


def plot_prediction_set_profiles_by_feature(
    feature_values,
    prediction_sets,
    y_true,
    bins=10,
    title="Prediction Set Profiles vs Feature Value",
    figsize=(12, 6),
):
    """
    Plot the percentage of prediction set types by binned values of a feature.

    Parameters
    ----------
    feature_values : array-like of shape (n_samples,)
        Feature values used to bin the data.

    prediction_sets : list of list or set
        Prediction sets for each instance.

    y_true : array-like of shape (n_samples,)
        True class labels.

    bins : int or array-like, default=10
        Number of bins or custom bin edges.

    title : str, default="Prediction Set Profiles vs Feature Value"
        Plot title.

    figsize : tuple, default=(12, 6)
        Figure size.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax1 : matplotlib.axes.Axes
        Primary axes object.
    ax2 : matplotlib.axes.Axes
        Secondary axes object (for sample count).

    Examples
    --------
    >>> fig, ax1, ax2 = plot_prediction_set_profiles_by_feature(
    ...     X_test["age"].values,
    ...     prediction_sets,
    ...     y_test
    ... )
    """
    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)

    if len(feature_values) != len(prediction_sets) or len(feature_values) != len(y_true):
        raise ValueError("feature_values, prediction_sets, and y_true must have the same length")

    # Classify types of prediction sets
    one_class_correct = np.array([len(pset) == 1 and y == next(iter(pset)) for y, pset in zip(y_true, prediction_sets)])
    one_class_incorrect = np.array(
        [len(pset) == 1 and y != next(iter(pset)) for y, pset in zip(y_true, prediction_sets)]
    )
    two_class_sets = np.array([len(pset) == 2 for pset in prediction_sets])
    no_sets = np.array([len(pset) == 0 for pset in prediction_sets])

    # Compute bin edges once
    bin_edges = np.histogram_bin_edges(feature_values, bins=bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Assign samples to bins once
    bin_indices = np.digitize(feature_values, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)
    n_bins = len(bin_centers)

    # Vectorized accumulation using np.add.at
    bin_counts = np.zeros(n_bins)
    sum_correct = np.zeros(n_bins)
    sum_incorrect = np.zeros(n_bins)
    sum_two_class = np.zeros(n_bins)
    sum_no_set = np.zeros(n_bins)

    np.add.at(bin_counts, bin_indices, 1)
    np.add.at(sum_correct, bin_indices, one_class_correct.astype(float))
    np.add.at(sum_incorrect, bin_indices, one_class_incorrect.astype(float))
    np.add.at(sum_two_class, bin_indices, two_class_sets.astype(float))
    np.add.at(sum_no_set, bin_indices, no_sets.astype(float))

    # Compute means (avoiding division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        y1 = np.where(bin_counts > 0, sum_correct / bin_counts, np.nan)
        y2 = np.where(bin_counts > 0, sum_incorrect / bin_counts, np.nan)
        y3 = np.where(bin_counts > 0, sum_two_class / bin_counts, np.nan)
        y4 = np.where(bin_counts > 0, sum_no_set / bin_counts, np.nan)

    # Plot
    fig, ax1 = plt.subplots(figsize=figsize)

    ax1.plot(bin_centers, y1, marker="o", label="One-Class Correct", color="#2ca02c")
    ax1.plot(bin_centers, y2, marker="o", label="One-Class Incorrect", color="#d62728")
    ax1.plot(bin_centers, y3, marker="o", label="Two-Class Sets", color="#1f77b4")
    ax1.plot(bin_centers, y4, marker="o", label="No Sets", color="#7f7f7f")

    ax1.set_xlabel("Feature Value (binned)")
    ax1.set_ylabel("Fraction per Type")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.axvline(x=np.mean(feature_values), linestyle="--", color="gray", label="Feature Mean")

    # Add secondary y-axis for count
    ax2 = ax1.twinx()
    bar_width = bin_edges[1] - bin_edges[0] if len(bin_edges) > 1 else 1.0
    ax2.bar(bin_centers, bin_counts, width=bar_width, color="gray", alpha=0.2, label="Sample Count")
    ax2.set_ylabel("Sample Count")

    # Legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", title="Legend")

    fig.suptitle(title)
    plt.tight_layout()

    return fig, ax1, ax2


def plot_prediction_set_profiles_by_category(
    cat_values,
    prediction_sets,
    y_true,
    category_order="freq",
    include_types=("one_correct", "one_incorrect", "two_class", "no_set"),
    top_n=None,
    min_count=None,
    other_label="Other",
    style="grouped",
    figsize=(12, 6),
    title="Prediction Set Profiles by Category",
    colors=None,
    rotate_xticks=45,
    y_mode="fraction",
):
    """
    Plot distribution of prediction set types per category.

    Parameters
    ----------
    cat_values : array-like of shape (n_samples,)
        Category label per sample.

    prediction_sets : list of list or set
        Prediction sets for each instance.

    y_true : array-like of shape (n_samples,)
        True class labels.

    category_order : str or list, default="freq"
        How to order categories:
        - "freq": by sample count (descending)
        - "alpha": alphabetically
        - list: explicit order
        - "by:<metric>": sort by metric (e.g., "by:one_correct", "by:-one_correct")

    include_types : tuple, default=("one_correct", "one_incorrect", "two_class", "no_set")
        Which prediction set types to include in the plot.

    top_n : int, optional
        Keep only top-N categories by count, collapse others.

    min_count : int, optional
        Keep only categories with at least this many samples.

    other_label : str, default="Other"
        Label for collapsed categories.

    style : str, default="grouped"
        "grouped" for side-by-side bars, "stacked" for stacked bars.

    figsize : tuple, default=(12, 6)
        Figure size.

    title : str, default="Prediction Set Profiles by Category"
        Plot title.

    colors : dict, optional
        Override colors, e.g., {"one_correct": "#2ca02c"}.

    rotate_xticks : int, default=45
        Rotation angle for x-axis labels.

    y_mode : str, default="fraction"
        "fraction" for proportions, "count" for absolute counts.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax1 : matplotlib.axes.Axes
        Primary axes object.
    ax2 : matplotlib.axes.Axes
        Secondary axes object (for sample count).

    Examples
    --------
    >>> fig, ax1, ax2 = plot_prediction_set_profiles_by_category(
    ...     X_test["home_ownership"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     top_n=5
    ... )
    """
    y_mode = str(y_mode).lower()
    if y_mode not in {"fraction", "count"}:
        raise ValueError(f'y_mode must be "fraction" or "count", got {y_mode!r}')

    cat_values = np.asarray(cat_values)
    y_true = np.asarray(y_true)

    if len(cat_values) != len(prediction_sets) or len(cat_values) != len(y_true):
        raise ValueError("cat_values, prediction_sets, and y_true must have the same length")

    # Classify per-sample outcomes
    one_class_correct = np.array([len(ps) == 1 and y == next(iter(ps)) for y, ps in zip(y_true, prediction_sets)])
    one_class_incorrect = np.array([len(ps) == 1 and y != next(iter(ps)) for y, ps in zip(y_true, prediction_sets)])
    two_class_sets = np.array([len(ps) == 2 for ps in prediction_sets])
    no_sets = np.array([len(ps) == 0 for ps in prediction_sets])

    df = pd.DataFrame(
        {
            "cat": cat_values,
            "one_correct": one_class_correct.astype(float),
            "one_incorrect": one_class_incorrect.astype(float),
            "two_class": two_class_sets.astype(float),
            "no_set": no_sets.astype(float),
        }
    )

    # Collapse rare categories
    if other_label is not None and (top_n is not None or min_count is not None):
        counts = df["cat"].value_counts(dropna=False)
        keep = counts.index
        if top_n is not None:
            keep = counts.nlargest(top_n).index
        if min_count is not None:
            keep = counts[counts >= min_count].index.intersection(keep)
        df.loc[~df["cat"].isin(keep), "cat"] = other_label

    # Aggregate
    grouped_frac = df.groupby("cat", dropna=False).agg(
        one_correct=("one_correct", "mean"),
        one_incorrect=("one_incorrect", "mean"),
        two_class=("two_class", "mean"),
        no_set=("no_set", "mean"),
        count=("cat", "size"),
    )
    grouped_cnt = df.groupby("cat", dropna=False).agg(
        one_correct_count=("one_correct", "sum"),
        one_incorrect_count=("one_incorrect", "sum"),
        two_class_count=("two_class", "sum"),
        no_set_count=("no_set", "sum"),
    )
    grouped = grouped_frac.join(grouped_cnt)

    # Determine order
    def _order_index(g):
        if isinstance(category_order, (list, tuple, pd.Index, np.ndarray)):
            custom = [c for c in category_order if c in g.index]
            rest = [c for c in g.index if c not in custom]
            return custom + rest

        if isinstance(category_order, str) and category_order.startswith("by:"):
            key = category_order[3:]
            descending = key.startswith("-")
            key = key[1:] if descending else key
            valid_base = set(include_types) | {"count"}
            valid_count_cols = {f"{k}_count" for k in include_types}
            if key in include_types and y_mode == "count":
                key = f"{key}_count"
            valid_all = valid_base | valid_count_cols
            key = key if key in valid_all else "count"
            return g.sort_values(key, ascending=not descending).index.tolist()

        if category_order == "alpha":
            return sorted(g.index, key=lambda x: str(x))

        return g.sort_values("count", ascending=False).index.tolist()

    grouped = grouped.loc[_order_index(grouped)]

    # Colors
    default_colors = {
        "one_correct": "#2ca02c",
        "one_incorrect": "#d62728",
        "two_class": "#1f77b4",
        "no_set": "#7f7f7f",
    }
    if colors:
        default_colors.update(colors)

    labels_map = {
        "one_correct": "One-Class Correct",
        "one_incorrect": "One-Class Incorrect",
        "two_class": "Two-Class Sets",
        "no_set": "No Sets",
    }

    plot_cols = list(include_types)
    plot_cols_for_df = plot_cols if y_mode == "fraction" else [f"{c}_count" for c in plot_cols]

    # Plot
    cats = grouped.index.tolist()
    x = np.arange(len(cats))
    m = len(plot_cols)

    fig, ax1 = plt.subplots(figsize=figsize)

    if style == "stacked":
        bottom = np.zeros(len(grouped))
        for base_col, plot_col in zip(plot_cols, plot_cols_for_df):
            ax1.bar(
                x,
                grouped[plot_col].values,
                bottom=bottom,
                width=0.8,
                label=labels_map[base_col],
                color=default_colors[base_col],
            )
            bottom += grouped[plot_col].values
    else:
        total_width = 0.8
        bar_w = total_width / max(m, 1)
        offsets = (np.arange(m) - (m - 1) / 2) * bar_w
        for off, base_col, plot_col in zip(offsets, plot_cols, plot_cols_for_df):
            ax1.bar(
                x + off,
                grouped[plot_col].values,
                width=bar_w,
                label=labels_map[base_col],
                color=default_colors[base_col],
            )

    if y_mode == "fraction":
        ax1.set_ylabel("Fraction per Type")
        ax1.set_ylim(0, 1.05)
    else:
        ax1.set_ylabel("Number of Samples")
        ymax = float(np.nanmax(grouped[plot_cols_for_df].to_numpy())) if m > 0 else 0.0
        ax1.set_ylim(0, ymax * 1.1 if ymax > 0 else 1.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(c) for c in cats], rotation=rotate_xticks, ha="right")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(x, grouped["count"].values, marker="o", linewidth=0, alpha=0.6, label="Sample Count", color="black")
    ax2.set_ylabel("Sample Count")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", title="Legend")

    fig.suptitle(title)
    plt.tight_layout()

    return fig, ax1, ax2


def plot_prediction_set_profiles_split_by_true(
    cat_values,
    prediction_sets,
    y_true,
    *,
    category_order="freq",
    include_types=("one_correct", "one_incorrect", "two_class", "no_set"),
    top_n=None,
    min_count=None,
    other_label="Other",
    style="grouped",
    figsize_per_col=(7, 6),
    scale=1.2,
    ncols=3,
    sharey=True,
    colors=None,
    rotate_xticks=45,
    label_order=None,
    label_names=None,
    title="Prediction Set Profiles — split by true label",
):
    """
    Plot prediction set profiles by category, with separate subplots for each true label.

    Parameters
    ----------
    cat_values : array-like of shape (n_samples,)
        Category label per sample.

    prediction_sets : list of list or set
        Prediction sets for each instance.

    y_true : array-like of shape (n_samples,)
        True class labels.

    category_order : str or list, default="freq"
        How to order categories within each subplot.

    include_types : tuple, default=("one_correct", "one_incorrect", "two_class", "no_set")
        Which prediction set types to include.

    top_n : int, optional
        Keep only top-N categories.

    min_count : int, optional
        Keep only categories with at least this many samples.

    other_label : str, default="Other"
        Label for collapsed categories.

    style : str, default="grouped"
        "grouped" or "stacked".

    figsize_per_col : tuple, default=(7, 6)
        Size per subplot column.

    scale : float, default=1.2
        Global scaling factor.

    ncols : int, default=3
        Number of columns in subplot grid.

    sharey : bool, default=True
        Share y-axis across subplots.

    colors : dict, optional
        Override colors.

    rotate_xticks : int, default=45
        X-tick rotation.

    label_order : list, optional
        Order of true labels for subplots.

    label_names : dict, optional
        Mapping from label values to display names.

    title : str, default="Prediction Set Profiles — split by true label"
        Overall figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    axes : numpy.ndarray of matplotlib.axes.Axes
        Array of axes objects.

    Examples
    --------
    >>> fig, axes = plot_prediction_set_profiles_split_by_true(
    ...     X_test["purpose"].values,
    ...     prediction_sets,
    ...     y_test,
    ...     label_names={0: "No Default", 1: "Default"}
    ... )
    """
    cat_values = np.asarray(cat_values)
    y_true = np.asarray(y_true)

    if len(cat_values) != len(prediction_sets) or len(cat_values) != len(y_true):
        raise ValueError("cat_values, prediction_sets, and y_true must have the same length")

    one_class_correct = np.array([len(ps) == 1 and y == next(iter(ps)) for y, ps in zip(y_true, prediction_sets)])
    one_class_incorrect = np.array([len(ps) == 1 and y != next(iter(ps)) for y, ps in zip(y_true, prediction_sets)])
    two_class_sets = np.array([len(ps) == 2 for ps in prediction_sets])
    no_sets = np.array([len(ps) == 0 for ps in prediction_sets])

    base_df = pd.DataFrame(
        {
            "cat": cat_values,
            "y_true": y_true,
            "one_correct": one_class_correct.astype(float),
            "one_incorrect": one_class_incorrect.astype(float),
            "two_class": two_class_sets.astype(float),
            "no_set": no_sets.astype(float),
        }
    )

    default_colors = {
        "one_correct": "#2ca02c",
        "one_incorrect": "#d62728",
        "two_class": "#1f77b4",
        "no_set": "#7f7f7f",
    }
    if colors:
        default_colors.update(colors)

    labels_map = {
        "one_correct": "One-Class Correct",
        "one_incorrect": "One-Class Incorrect",
        "two_class": "Two-Class Sets",
        "no_set": "No Sets",
    }

    def _lname(v):
        return label_names.get(v, v) if isinstance(label_names, dict) else v

    uniq_labels = np.unique(y_true)
    if label_order is not None:
        uniq_labels = [lbl for lbl in label_order if lbl in set(uniq_labels)]
    else:
        try:
            uniq_labels = sorted(uniq_labels.tolist())
        except Exception:
            uniq_labels = list(uniq_labels)

    def _aggregate_for_slice(df_slice):
        df = df_slice.copy()
        if other_label is not None and (top_n is not None or min_count is not None):
            counts = df["cat"].value_counts(dropna=False)
            keep = counts.index
            if top_n is not None:
                keep = counts.nlargest(top_n).index
            if min_count is not None:
                keep = counts[counts >= min_count].index.intersection(keep)
            df.loc[~df["cat"].isin(keep), "cat"] = other_label

        grouped = df.groupby("cat", dropna=False).agg(
            one_correct=("one_correct", "mean"),
            one_incorrect=("one_incorrect", "mean"),
            two_class=("two_class", "mean"),
            no_set=("no_set", "mean"),
            count=("cat", "size"),
        )

        def _order_index(g):
            if isinstance(category_order, (list, tuple, pd.Index, np.ndarray)):
                custom = [c for c in category_order if c in g.index]
                rest = [c for c in g.index if c not in custom]
                return custom + rest
            if isinstance(category_order, str) and category_order.startswith("by:"):
                key = category_order[3:]
                descending = key.startswith("-")
                key = key[1:] if descending else key
                key = key if key in set(include_types) | {"count"} else "count"
                return g.sort_values(key, ascending=not descending).index.tolist()
            if category_order == "alpha":
                return sorted(g.index, key=lambda x: str(x))
            return g.sort_values("count", ascending=False).index.tolist()

        return grouped.loc[_order_index(grouped)]

    grouped_slices = {lab: _aggregate_for_slice(base_df[base_df["y_true"] == lab]) for lab in uniq_labels}
    global_max_count = max(g["count"].max() for g in grouped_slices.values())

    n = len(uniq_labels)
    nrows = ceil(n / ncols)
    fig_w = figsize_per_col[0] * ncols * scale
    fig_h = figsize_per_col[1] * nrows * scale
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharey=sharey)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    for i, lab in enumerate(uniq_labels):
        r, c = divmod(i, ncols)
        ax1 = axes[r, c]
        grouped = grouped_slices[lab]

        cats = grouped.index.tolist()
        x = np.arange(len(cats))
        m = len(include_types)

        if style == "stacked":
            bottom = np.zeros(len(grouped))
            for col in include_types:
                ax1.bar(
                    x, grouped[col].values, bottom=bottom, width=0.8, label=labels_map[col], color=default_colors[col]
                )
                bottom += grouped[col].values
        else:
            total_width = 0.8
            bar_w = total_width / max(m, 1)
            offsets = (np.arange(m) - (m - 1) / 2) * bar_w
            for off, col in zip(offsets, include_types):
                ax1.bar(x + off, grouped[col].values, width=bar_w, label=labels_map[col], color=default_colors[col])

        ax1.set_title(f"True label = {_lname(lab)}  (n={int(grouped['count'].sum())})", fontsize=11)
        ax1.set_ylabel("Fraction per Type")
        ax1.set_ylim(0, 1.05)
        ax1.set_xticks(x)
        ax1.set_xticklabels([str(c) for c in cats], rotation=rotate_xticks, ha="right")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

        ax2 = ax1.twinx()
        ax2.plot(x, grouped["count"].values, marker="o", linewidth=1.0, alpha=0.6, color="black")
        ax2.set_ylabel("Sample Count")
        ax2.set_ylim(0, global_max_count * 1.05)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    handles, labels = [], []
    for k in include_types:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=default_colors[k]))
        labels.append(labels_map[k])
    fig.legend(handles, labels, loc="upper center", ncol=len(include_types), frameon=True)

    fig.suptitle(title, y=0.995, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    return fig, axes


# =============================================================================
# Prediction Profiles by Feature and Class
# =============================================================================


def _classify_prediction_set_extended(y_true, pset):
    """
    Classify a prediction set into extended categories.

    Returns one of:
    - "one_correct": singleton set containing true label
    - "one_incorrect": singleton set not containing true label
    - "two_class_0": two-class set for true label 0
    - "two_class_1": two-class set for true label 1
    - "empty_0": empty set for true label 0
    - "empty_1": empty set for true label 1
    """
    pset = set(pset) if not isinstance(pset, set) else pset
    if len(pset) == 1:
        return "one_correct" if y_true in pset else "one_incorrect"
    elif len(pset) == 2:
        return f"two_class_{y_true}"
    elif len(pset) == 0:
        return f"empty_{y_true}"
    return None


def plot_prediction_profiles_by_feature_class(
    feature_values,
    prediction_sets,
    y_true,
    bins=10,
    split_by="true",
    title=None,
    figsize=(14, 5),
    show_histogram=True,
    ax=None,
):
    """
    Plot prediction set profiles by feature bins, split by predicted or true class.

    This visualization shows how the distribution of prediction set types
    (correct, incorrect, two-class, empty) varies across different values
    of a numeric feature, with separate subplots for each class.

    Parameters
    ----------
    feature_values : array-like of shape (n_samples,)
        Numeric feature values used to bin the data.

    prediction_sets : list of sets or lists
        Prediction sets for each instance.

    y_true : array-like of shape (n_samples,)
        True class labels (binary: 0 or 1).

    bins : int, default=10
        Number of bins for the feature.

    split_by : {"true", "predicted"}, default="true"
        How to split the subplots:

        - "true": Split by true class (y=0 vs y=1)
        - "predicted": Split by predicted class (pred=0 vs pred=1,
          including two-class sets in both)

    title : str, optional
        Main title. If None, uses a default based on `split_by`.

    figsize : tuple, default=(14, 5)
        Figure size.

    show_histogram : bool, default=True
        If True, show a background histogram of sample counts per bin.

    ax : array of matplotlib.axes.Axes, optional
        If provided, must be an array of 2 axes to plot on.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.

    axes : array of matplotlib.axes.Axes
        The axes objects.

    Examples
    --------
    >>> fig, axes = plot_prediction_profiles_by_feature_class(
    ...     X_test["income"],
    ...     prediction_sets,
    ...     y_test,
    ...     split_by="true",
    ... )

    Notes
    -----
    The plot shows six categories with distinct styles:

    - **One Correct** (solid green): Singleton sets with correct prediction
    - **One Incorrect** (solid red): Singleton sets with wrong prediction
    - **Two-Class (aligned)** (dashed green): Two-class sets shown in the
      subplot matching the true label
    - **Two-Class (other)** (dashed red): Two-class sets shown in the other
      subplot
    - **Empty (class 0/1)** (dotted gray): Empty sets by true class
    """
    feature_values = np.asarray(feature_values)
    y_true = np.asarray(y_true)

    if len(feature_values) != len(prediction_sets) or len(feature_values) != len(y_true):
        raise ValueError("feature_values, prediction_sets, and y_true must have same length")

    if split_by not in ("true", "predicted"):
        raise ValueError("split_by must be 'true' or 'predicted'")

    # Determine predicted class for each sample
    predicted = []
    for pset in prediction_sets:
        pset = set(pset) if not isinstance(pset, set) else pset
        if len(pset) == 1:
            predicted.append(next(iter(pset)))
        elif len(pset) == 2:
            predicted.append(2)  # Two-class: include in both subplots
        else:
            predicted.append(-1)  # Empty
    predicted = np.array(predicted)

    # Create filters for subplots
    if split_by == "predicted":
        filters = {
            "Predicted = 0": np.array([(p == 0) or (p == 2) for p in predicted]),
            "Predicted = 1": np.array([(p == 1) or (p == 2) for p in predicted]),
        }
        default_title = "Prediction Set Profiles by Feature — Split by Predicted Class"
    else:  # split_by == "true"
        filters = {
            "True Class = 0": y_true == 0,
            "True Class = 1": y_true == 1,
        }
        default_title = "Prediction Set Profiles by Feature — Split by True Class"

    if title is None:
        title = default_title

    # Extended category labels
    labels = [
        "one_correct",
        "one_incorrect",
        "two_class_0",
        "two_class_1",
        "empty_0",
        "empty_1",
    ]

    # Style configuration
    GREEN = "#31a354"
    RED = "#e34a33"
    GREY_LIGHT = "#bdbdbd"
    GREY_DARK = "#636363"

    def _get_target_class(subplot_title):
        """Extract target class (0 or 1) from subplot title."""
        if "0" in subplot_title:
            return 0
        elif "1" in subplot_title:
            return 1
        return None

    def _get_style(label, subplot_title):
        """Get line style based on category and subplot."""
        target_class = _get_target_class(subplot_title)

        if label == "one_correct":
            return dict(color=GREEN, linestyle="-", marker="o", markerfacecolor=GREEN, markeredgecolor=GREEN)
        if label == "one_incorrect":
            return dict(color=RED, linestyle="-", marker="o", markerfacecolor=RED, markeredgecolor=RED)

        # Two-class: green if aligned with target, red otherwise
        if label.startswith("two_class"):
            two_class = int(label.split("_")[-1])
            col = GREEN if (target_class is not None and two_class == target_class) else RED
            return dict(color=col, linestyle="--", marker="o", markerfacecolor="none", markeredgecolor=col)

        # Empty sets: gray
        if label == "empty_0":
            return dict(color=GREY_LIGHT, linestyle=":", marker="s", markerfacecolor="none", markeredgecolor=GREY_LIGHT)
        if label == "empty_1":
            return dict(color=GREY_DARK, linestyle=":", marker="s", markerfacecolor="none", markeredgecolor=GREY_DARK)

        return dict(color="black", linestyle="-", marker="o")

    # Compute bin edges and centers
    bin_edges = np.histogram_bin_edges(feature_values, bins=bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Compute global max count for consistent y-axis on histograms
    global_max_count = 0
    for mask in filters.values():
        fv = feature_values[mask]
        bin_counts, _ = np.histogram(fv, bins=bin_edges)
        if len(bin_counts) > 0:
            global_max_count = max(global_max_count, bin_counts.max())

    # Create figure
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
    else:
        axes = ax
        fig = axes[0].get_figure()

    # Label mapping for legend
    label_display = {
        "one_correct": "One Correct",
        "one_incorrect": "One Incorrect",
        "two_class_0": "Two-Class (y=0)",
        "two_class_1": "Two-Class (y=1)",
        "empty_0": "Empty (y=0)",
        "empty_1": "Empty (y=1)",
    }

    for ax1, (subplot_title, mask) in zip(axes.flatten(), filters.items()):
        fv = feature_values[mask]
        yt = y_true[mask]
        ps = [prediction_sets[i] for i, m in enumerate(mask) if m]

        # Classify each prediction set
        categories = [_classify_prediction_set_extended(y, p) for y, p in zip(yt, ps)]
        data_by_label = {lab: np.array([cat == lab for cat in categories]) for lab in labels}

        # Compute bin counts for histogram
        bin_counts, _ = np.histogram(fv, bins=bin_edges)

        # Plot each category
        for lab in labels:
            mask_values = data_by_label[lab].astype(float)
            if len(fv) > 0:
                bin_means = binned_statistic(fv, mask_values, statistic="mean", bins=bin_edges)[0]
            else:
                bin_means = np.zeros(len(bin_centers))
            style = _get_style(lab, subplot_title)
            ax1.plot(bin_centers, bin_means, label=label_display[lab], **style)

        # Add mean line
        if len(fv) > 0:
            ax1.axvline(np.mean(fv), linestyle="--", color="gray", alpha=0.6)

        ax1.set_title(subplot_title)
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.set_ylabel("Fraction")
        ax1.set_xlabel("Feature Value (binned)")

        # Background histogram
        if show_histogram:
            ax_hist = ax1.twinx()
            ax_hist.bar(bin_centers, bin_counts, width=np.diff(bin_edges), color="gray", alpha=0.2)
            ax_hist.set_ylim(0, global_max_count * 1.1)
            ax_hist.set_ylabel("Sample Count", color="gray")
            ax_hist.tick_params(axis="y", colors="gray")

    # Legend on first subplot
    axes.flatten()[0].legend(loc="upper left", fontsize=8, title="Set Type")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    return fig, axes


# =============================================================================
# Singleton Confusion Matrix Visualization
# =============================================================================


def plot_singleton_confusion_matrix(
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    class_names: dict = None,
    ax: plt.Axes = None,
    cmap: str = "Blues",
    show_percentages: bool = True,
    show_composition: bool = True,
    figsize: tuple = (12, 5),
    title: str = None,
) -> tuple:
    """
    Plot visualization of singleton prediction confusion matrix.

    Creates a two-panel visualization:
    1. Heatmap of the confusion matrix for singleton predictions
    2. Stacked bar chart showing SC/SI composition

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    class_names : dict, optional
        Mapping from class labels to names for display.
        E.g., ``{0: "approve", 1: "reject"}``.
        If None, uses ``{0: "class_0", 1: "class_1"}``.

    ax : array of matplotlib.axes.Axes, optional
        If provided, must be an array of 2 axes to plot on.
        If None, creates a new figure with 2 subplots.

    cmap : str, default="Blues"
        Colormap for the heatmap.

    show_percentages : bool, default=True
        If True, show percentages alongside counts in heatmap cells.

    show_composition : bool, default=True
        If True, include the second subplot showing SC/SI composition.
        If False, only plot the confusion matrix.

    figsize : tuple, default=(12, 5)
        Figure size if creating new figure.

    title : str, optional
        Main title for the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.

    axes : array of matplotlib.axes.Axes
        The axes objects.

    See Also
    --------
    conformalpy.outcomes.singleton_confusion_matrix : Compute the confusion matrix.
    conformalpy.outcomes.singleton_confusion_report : Text report.

    Examples
    --------
    >>> from conformalpy.plots import plot_singleton_confusion_matrix
    >>> prediction_sets = [{0}, {1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 0, 1, 1, 0]
    >>> fig, axes = plot_singleton_confusion_matrix(
    ...     prediction_sets, y_true,
    ...     class_names={0: "approve", 1: "reject"}
    ... )
    """
    from ..outcomes import singleton_confusion_matrix

    # Compute confusion matrix
    result = singleton_confusion_matrix(prediction_sets, y_true, class_names=class_names)

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    name_0 = class_names.get(0, "class_0")
    name_1 = class_names.get(1, "class_1")

    counts = result["counts"]
    n_sing = result["n_singletons"]
    n_sc = result["n_sc"]
    n_si = result["n_si"]

    # Create figure
    if ax is None:
        if show_composition:
            fig, axes = plt.subplots(1, 2, figsize=figsize)
        else:
            fig, axes = plt.subplots(1, 1, figsize=(figsize[0] // 2, figsize[1]))
            axes = [axes]  # Make it iterable
    else:
        axes = ax
        fig = axes[0].get_figure() if hasattr(axes, "__len__") else axes.get_figure()
        if not hasattr(axes, "__len__"):
            axes = [axes]

    # Plot 1: Confusion Matrix Heatmap
    ax1 = axes[0]

    matrix = result["matrix"]

    # Create annotation text with counts and percentages
    if show_percentages and n_sing > 0:
        annot = np.array(
            [
                [f"{counts['TN']}\n({counts['TN'] / n_sing:.1%})", f"{counts['FP']}\n({counts['FP'] / n_sing:.1%})"],
                [f"{counts['FN']}\n({counts['FN'] / n_sing:.1%})", f"{counts['TP']}\n({counts['TP'] / n_sing:.1%})"],
            ]
        )
    else:
        annot = np.array(
            [
                [str(counts["TN"]), str(counts["FP"])],
                [str(counts["FN"]), str(counts["TP"])],
            ]
        )

    sns.heatmap(
        matrix,
        annot=annot,
        fmt="",
        cmap=cmap,
        xticklabels=[f"pred={name_0}", f"pred={name_1}"],
        yticklabels=[f"true={name_0}", f"true={name_1}"],
        ax=ax1,
        cbar=True,
        square=True,
    )
    ax1.set_title("Singleton Confusion Matrix")
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")

    # Plot 2: SC/SI Composition (stacked bar)
    if show_composition and len(axes) > 1:
        ax2 = axes[1]

        # SC composition
        [counts["TN"], counts["TP"]]
        # SI composition
        [counts["FN"], counts["FP"]]

        np.arange(2)
        width = 0.5

        # Colors
        GREEN = "#31a354"
        RED = "#e34a33"
        GREEN_LIGHT = "#a1d99b"
        RED_LIGHT = "#fc9272"

        # SC bars (green)
        ax2.bar(0, counts["TN"], width, label=f"TN (true {name_0}s)", color=GREEN)
        ax2.bar(0, counts["TP"], width, bottom=counts["TN"], label=f"TP (true {name_1}s)", color=GREEN_LIGHT)

        # SI bars (red)
        ax2.bar(1, counts["FN"], width, label=f"FN (false {name_0}s)", color=RED)
        ax2.bar(1, counts["FP"], width, bottom=counts["FN"], label=f"FP (false {name_1}s)", color=RED_LIGHT)

        # Add total labels on top
        if n_sc > 0:
            ax2.text(0, n_sc + max(n_sc, n_si) * 0.02, f"SC={n_sc}\n({n_sc / n_sing:.1%})", ha="center", fontsize=10)
        if n_si > 0:
            ax2.text(1, n_si + max(n_sc, n_si) * 0.02, f"SI={n_si}\n({n_si / n_sing:.1%})", ha="center", fontsize=10)

        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["SC (Correct)", "SI (Incorrect)"])
        ax2.set_ylabel("Count")
        ax2.set_title("Singleton Composition")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.set_ylim(0, max(n_sc, n_si) * 1.15)

    # Main title
    if title is None:
        title = f"Singleton Prediction Analysis (n={n_sing} of {len(prediction_sets)})"
    fig.suptitle(title, fontsize=12, y=1.02)

    plt.tight_layout()

    return fig, axes
