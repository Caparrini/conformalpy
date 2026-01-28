from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_coverage_vs_confidence(summary_df: pd.DataFrame, title: str = "Coverage and Prediction Set Composition"):
    """
    Plot empirical coverage and prediction set type proportions against confidence level.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Must contain columns: ['Confidence', 'Coverage', 'One_Class_Correct', 'One_Class_Incorrect', 'Two_Class_Sets', 'No_Sets']
    title : str
        Title of the plot.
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
    plt.show()


def plot_prediction_set_size_distribution(prediction_sets: list, title: str = "Prediction Set Size Distribution"):
    """
    Plot the distribution of prediction set sizes.

    Parameters
    ----------
    prediction_sets : list of lists
        Each inner list is the prediction set for one sample.
    title : str
        Title of the plot.
    """
    sizes = [len(s) for s in prediction_sets]
    size_series = pd.Series(sizes)

    plt.figure(figsize=(8, 5))
    sns.countplot(x=size_series)
    plt.xlabel("Prediction Set Size")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()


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
    """
    sizes = [len(s) for s in prediction_sets]
    df = pd.DataFrame({"Set_Size": sizes, "True_Label": y_true})

    size_label_counts = df.groupby(["Set_Size", "True_Label"]).size().unstack(fill_value=0)
    size_label_props = size_label_counts.div(size_label_counts.sum(axis=1), axis=0)

    size_label_props.plot(kind="bar", stacked=True, figsize=(8, 5))
    plt.xlabel("Prediction Set Size")
    plt.ylabel("Proportion of True Labels")
    plt.title(title)
    plt.legend(title="True Label")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()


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
    """
    if palette is None:
        palette = {0: "red", 1: "cyan"}

    df_calib = pd.DataFrame(
        {"Instance": np.arange(len(y_calib)), "Score": scores_calib, "Default": y_calib, "Set": "Calibration"}
    )

    df_test = pd.DataFrame({"Instance": np.arange(len(y_test)), "Score": scores_test, "Default": y_test, "Set": "Test"})

    df_plot = pd.concat([df_calib, df_test], ignore_index=True)

    plt.figure(figsize=(12, 5))
    sns.scatterplot(data=df_plot, x="Instance", y="Score", hue="Default", style="Set", alpha=0.3, palette=palette)
    plt.axhline(y=qhat, color="cyan", linestyle="dashed", label="Umbral q̂")
    plt.ylim(0, 1)
    plt.title(title)
    plt.ylabel("Nonconformity Score")
    plt.xlabel("Instance")
    plt.legend(title="Class / Set")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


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
    None
        Displays the plot.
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
    plt.figure(figsize=(12, 6))
    plt.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.5)

    # Overlay coverage line
    plt.plot(x, df["Coverage"], color="blue", linewidth=2, label="Coverage")
    plt.plot(x, x, linestyle="--", color="red", label="Ideal")

    plt.title("Coverage and Prediction Set Uncertainty")
    plt.xlabel("Confidence Level (1 - α)")
    plt.ylabel("Empirical Coverage / Percentage")
    plt.ylim(0, 1.05)
    plt.legend(loc="upper left", title="Set Type")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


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
    None
        Displays the plot.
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

    plt.figure(figsize=(10, 7))
    plt.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.9)

    plt.plot(x, df["Coverage"], color="black", linewidth=2, label="Empirical coverage")
    plt.plot(x, x, linestyle="--", color="red", linewidth=1.5, label="Ideal (x = y)")

    if cutoff_confidence is not None:
        plt.axvline(
            x=cutoff_confidence, color="orange", linestyle="--", linewidth=2, label=f"Cutoff {cutoff_confidence:.2f}"
        )

    plt.title("Coverage and Prediction Set Types by Class" + (" (Mondrian)" if mondrian else ""))
    plt.xlabel("Confidence Level (1 - α)")
    plt.ylabel("Proportion")
    plt.ylim(0, 1.05)
    plt.xlim(0, 1.0)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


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
    None
        Displays the plot.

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

    plt.figure(figsize=(10, 7))
    plt.stackplot(x, *y_values, labels=labels, colors=colors, alpha=0.9)

    plt.plot(x, df["Coverage"], color="black", linewidth=2, label="Balanced empirical coverage")
    plt.plot(x, x, linestyle="--", color="red", linewidth=1.5, label="Ideal (x = y)")

    if cutoff_confidence is not None:
        plt.axvline(
            x=cutoff_confidence, color="orange", linestyle="--", linewidth=2, label=f"Cutoff {cutoff_confidence:.2f}"
        )

    plt.title("Balanced Coverage by Class" + (" (Mondrian)" if mondrian else ""))
    plt.xlabel("Confidence Level (1 - α)")
    plt.ylabel("Class-balanced proportion")
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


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
    None
        Displays the plot with two panels (one per class).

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
    plt.show()
