"""
Evaluation metrics for conformal classification.

This module provides metrics for evaluating conformal prediction sets:

**Marginal Metrics:**
- :func:`coverage_score`: Overall coverage
- :func:`average_set_size`: Mean set size

**Class-Conditional Metrics:**
- :func:`class_conditional_coverage`: Coverage per class
- :func:`worst_class_coverage`: Minimum coverage (fairness)
- :func:`coverage_gap`: Max - min coverage (disparity)

**Set Composition Metrics:**
- :func:`one_class_correct_score`: Single correct predictions
- :func:`one_class_incorrect_score`: Single incorrect predictions
- :func:`empty_sets_score`: Empty prediction sets

**Statistical Tests:**
- :func:`ks_statistic`: Kolmogorov-Smirnov statistic for discrimination
"""

from typing import List, Set, Union

import numpy as np
from scipy.stats import ks_2samp


# =============================================================================
# Helper functions for vectorized operations
# =============================================================================


def _precompute_set_properties(
    prediction_sets: List[Union[Set, List]],
    true_labels: np.ndarray,
) -> tuple:
    """
    Precompute common properties of prediction sets for efficient metric computation.

    Returns
    -------
    tuple of (set_sizes, covered, is_singleton)
        - set_sizes: array of set sizes
        - covered: boolean array indicating if true label is in prediction set
        - is_singleton: boolean array indicating if set has exactly 1 element
    """
    n_samples = len(prediction_sets)
    set_sizes = np.empty(n_samples, dtype=np.int32)
    covered = np.empty(n_samples, dtype=bool)

    for i in range(n_samples):
        pset = prediction_sets[i]
        set_sizes[i] = len(pset)
        covered[i] = true_labels[i] in pset

    is_singleton = set_sizes == 1
    return set_sizes, covered, is_singleton


def coverage_score(
    prediction_sets: List[Union[Set, List]],
    true_labels: np.ndarray,
) -> float:
    """
    Compute empirical coverage: proportion of prediction sets that contain the true label.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.
    true_labels : array-like
        True class labels.

    Returns
    -------
    float
        Empirical coverage (between 0 and 1).
    """
    true_labels = np.asarray(true_labels)
    n_samples = len(prediction_sets)

    # Vectorized coverage computation
    covered = np.empty(n_samples, dtype=bool)
    for i in range(n_samples):
        covered[i] = true_labels[i] in prediction_sets[i]

    return float(np.mean(covered))


def average_set_size(prediction_sets: List[Union[Set, List]]) -> float:
    """
    Compute average size of prediction sets.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    Returns
    -------
    float
        Mean prediction set size.
    """
    # Vectorized: compute all sizes at once
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.int32)
    return float(np.mean(sizes))


def one_class_correct_score(
    prediction_sets: List[Union[Set, List]],
    true_labels: np.ndarray,
) -> float:
    """
    Compute proportion of prediction sets with only the correct class (SC rate).

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.
    true_labels : array-like
        True class labels.

    Returns
    -------
    float
        Proportion of singleton sets containing the true label.
    """
    true_labels = np.asarray(true_labels)
    set_sizes, covered, is_singleton = _precompute_set_properties(prediction_sets, true_labels)

    # SC = singleton AND covered
    sc_mask = is_singleton & covered
    return float(np.mean(sc_mask))


def one_class_incorrect_score(
    prediction_sets: List[Union[Set, List]],
    true_labels: np.ndarray,
) -> float:
    """
    Compute proportion of prediction sets with only one (wrong) class (SI rate).

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.
    true_labels : array-like
        True class labels.

    Returns
    -------
    float
        Proportion of singleton sets NOT containing the true label.
    """
    true_labels = np.asarray(true_labels)
    set_sizes, covered, is_singleton = _precompute_set_properties(prediction_sets, true_labels)

    # SI = singleton AND NOT covered
    si_mask = is_singleton & ~covered
    return float(np.mean(si_mask))


def two_class_sets_score(prediction_sets: List[Union[Set, List]]) -> float:
    """
    Compute proportion of prediction sets with exactly 2 classes.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    Returns
    -------
    float
        Proportion of two-element sets.
    """
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.int32)
    return float(np.mean(sizes == 2))


def empty_sets_score(prediction_sets: List[Union[Set, List]]) -> float:
    """
    Compute proportion of prediction sets that are empty.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    Returns
    -------
    float
        Proportion of empty sets.
    """
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.int32)
    return float(np.mean(sizes == 0))


def efficiency_score(
    prediction_sets: List[Union[Set, List]],
    *,
    n_classes: int,
) -> float:
    """
    Compute efficiency of prediction sets.

    Efficiency measures how informative the prediction sets are. A singleton
    prediction has efficiency 1.0 (maximum information), while a prediction
    set containing all classes has efficiency 1/K (minimum information).

    For each prediction set S, the efficiency is defined as::

        efficiency(S) = 1 / len(S) if len(S) > 0, else 0

    The overall efficiency is the average across all prediction sets.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    n_classes : int
        Number of classes in the classification problem. Used for
        interpreting efficiency values (1/n_classes is the minimum).

    Returns
    -------
    float
        Average efficiency score (between 1/n_classes and 1.0 for non-empty sets).
        Empty sets contribute 0 to the efficiency.

    Notes
    -----
    Efficiency is particularly useful for multiclass problems where
    set sizes can vary significantly. A model that produces mostly
    singleton predictions has high efficiency, while one that produces
    mostly full sets has low efficiency.

    The metric complements coverage: high coverage with high efficiency
    indicates a well-calibrated conformal predictor.

    See Also
    --------
    average_set_size : Alternative metric for set informativeness.
    one_class_correct_score : Proportion of efficient AND correct predictions.

    Examples
    --------
    >>> prediction_sets = [{0}, {0, 1}, {0, 1, 2}]
    >>> efficiency_score(prediction_sets, n_classes=3)
    0.611...  # (1/1 + 1/2 + 1/3) / 3
    """
    n_samples = len(prediction_sets)
    if n_samples == 0:
        return 0.0

    # Compute sizes once
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.float64)

    # Efficiency = 1/size for non-empty, 0 for empty
    # Use np.divide with out/where to avoid division by zero warning
    efficiencies = np.zeros_like(sizes)
    np.divide(1.0, sizes, out=efficiencies, where=sizes > 0)

    return float(np.mean(efficiencies))


def conformal_classification_summary(prediction_sets, true_labels, include_class_coverage=False):
    """
    Compute all standard conformal classification evaluation metrics.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    include_class_coverage : bool, default=True
        If True, includes per-class coverage in the output.

    Returns
    -------
    dict
        Dictionary with:
            - coverage: Marginal coverage (proportion of samples where true label is in set)
            - avg_set_size: Average prediction set size
            - one_class_correct: Proportion of singleton sets containing true label
            - one_class_incorrect: Proportion of singleton sets NOT containing true label
            - two_class_sets: Proportion of two-element sets
            - empty_sets: Proportion of empty sets
            - class_coverage: (if include_class_coverage) Dict mapping class -> coverage

    Examples
    --------
    >>> pred_sets = [{0}, {0, 1}, {1}, {0}]
    >>> y_true = [0, 1, 1, 0]
    >>> summary = conformal_classification_summary(pred_sets, y_true)
    >>> print(f"Coverage: {summary['coverage']:.2f}")
    Coverage: 1.00
    """
    true_labels = np.asarray(true_labels)

    result = {
        "coverage": coverage_score(prediction_sets, true_labels),
        "avg_set_size": average_set_size(prediction_sets),
        "one_class_correct": one_class_correct_score(prediction_sets, true_labels),
        "one_class_incorrect": one_class_incorrect_score(prediction_sets, true_labels),
        "two_class_sets": two_class_sets_score(prediction_sets),
        "empty_sets": empty_sets_score(prediction_sets),
    }

    if include_class_coverage:
        # Compute per-class coverage using precomputed coverage array
        classes = np.unique(true_labels)
        n_samples = len(prediction_sets)

        # Precompute coverage for all samples once
        covered = np.empty(n_samples, dtype=bool)
        for i in range(n_samples):
            covered[i] = true_labels[i] in prediction_sets[i]

        class_cov = {}
        for c in classes:
            mask = true_labels == c
            if mask.sum() == 0:
                class_cov[c] = np.nan
            else:
                class_cov[c] = float(np.mean(covered[mask]))
        result["class_coverage"] = class_cov

    return result


# =============================================================================
# Class-Conditional Coverage Metrics
# =============================================================================


def class_conditional_coverage(prediction_sets, true_labels, classes=None):
    """
    Compute coverage separately for each class.

    Marginal coverage can hide significant disparities between classes.
    For example, a model might achieve 90% marginal coverage while having
    99% coverage on easy classes and only 50% on hard classes.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    classes : array-like, optional
        Classes to compute coverage for. If None, uses all unique classes
        in true_labels.

    Returns
    -------
    dict
        Dictionary mapping each class to its coverage score.

    See Also
    --------
    worst_class_coverage : Minimum coverage across classes.
    coverage_gap : Difference between best and worst class coverage.

    Notes
    -----
    Class-conditional coverage is important for fairness analysis.
    From Ding et al. (2023):

        "Marginal coverage can be achieved by substantially undercovering
        some classes and overcovering others. For example, on ImageNet,
        'water jug' has 50.8% coverage while 'flamingo' has 99.2%."

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {1}]
    >>> true_labels = [0, 1, 0, 1]
    >>> class_conditional_coverage(prediction_sets, true_labels)
    {0: 1.0, 1: 1.0}
    """
    true_labels = np.asarray(true_labels)
    n_samples = len(prediction_sets)

    if classes is None:
        classes = np.unique(true_labels)

    # Precompute coverage for all samples once (avoids double indexing)
    covered = np.empty(n_samples, dtype=bool)
    for i in range(n_samples):
        covered[i] = true_labels[i] in prediction_sets[i]

    coverage_by_class = {}
    for c in classes:
        mask = true_labels == c
        if mask.sum() == 0:
            continue
        coverage_by_class[c] = float(np.mean(covered[mask]))

    return coverage_by_class


def worst_class_coverage(prediction_sets, true_labels, classes=None):
    """
    Compute the minimum coverage across all classes.

    This is a key fairness metric. A model with high marginal coverage
    but low worst-class coverage may be unreliable for minority classes.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    classes : array-like, optional
        Classes to consider. If None, uses all unique classes.

    Returns
    -------
    float
        Minimum coverage across all classes.

    See Also
    --------
    class_conditional_coverage : Coverage for each class.
    coverage_gap : Difference between best and worst coverage.

    Notes
    -----
    This metric is related to "equalized coverage" from Romano et al. (2020):

        "We want prediction intervals that have equal coverage across
        different subgroups, even when the underlying distributions differ."

    In credit scoring, worst-class coverage helps ensure the model doesn't
    systematically undercover certain customer segments.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0}]  # class 1 undercovered
    >>> true_labels = [0, 1, 0, 1]
    >>> worst_class_coverage(prediction_sets, true_labels)
    0.5
    """
    cov_by_class = class_conditional_coverage(prediction_sets, true_labels, classes)

    if len(cov_by_class) == 0:
        return np.nan

    return min(cov_by_class.values())


def coverage_gap(prediction_sets, true_labels, classes=None):
    """
    Compute the gap between best and worst class coverage.

    A large coverage gap indicates the model treats different classes
    very differently in terms of uncertainty quantification.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    classes : array-like, optional
        Classes to consider. If None, uses all unique classes.

    Returns
    -------
    float
        Difference between maximum and minimum class coverage.
        Returns 0.0 if all classes have identical coverage.

    See Also
    --------
    class_conditional_coverage : Coverage for each class.
    worst_class_coverage : Minimum coverage.

    Notes
    -----
    The coverage gap is a disparity metric. A gap of 0 means perfect
    equalized coverage across classes. Larger gaps indicate unfairness.

    For regulatory compliance in credit scoring, a large coverage gap
    might indicate the model needs recalibration or that Mondrian
    conformal prediction should be used.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0}]
    >>> true_labels = [0, 1, 0, 1]
    >>> coverage_gap(prediction_sets, true_labels)  # 100% vs 50%
    0.5
    """
    cov_by_class = class_conditional_coverage(prediction_sets, true_labels, classes)

    if len(cov_by_class) == 0:
        return np.nan

    return max(cov_by_class.values()) - min(cov_by_class.values())


def size_stratified_coverage(prediction_sets, true_labels):
    """
    Compute coverage stratified by prediction set size.

    This reveals whether coverage varies with set size. Ideally, coverage
    should be consistent regardless of set size.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    Returns
    -------
    dict
        Dictionary mapping set size to coverage for that size.

    Notes
    -----
    If coverage is much lower for singleton sets than for larger sets,
    this suggests the model is overconfident on hard examples.

    Examples
    --------
    >>> prediction_sets = [{0}, {0}, {0, 1}, {0, 1}]
    >>> true_labels = [0, 1, 0, 1]  # singletons: 50% coverage, pairs: 100%
    >>> size_stratified_coverage(prediction_sets, true_labels)
    {1: 0.5, 2: 1.0}
    """
    true_labels = np.asarray(true_labels)
    n_samples = len(prediction_sets)

    # Precompute sizes and coverage once
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.int32)
    covered = np.empty(n_samples, dtype=bool)
    for i in range(n_samples):
        covered[i] = true_labels[i] in prediction_sets[i]

    unique_sizes = np.unique(sizes)
    coverage_by_size = {}
    for size in unique_sizes:
        mask = sizes == size
        if mask.sum() > 0:
            coverage_by_size[int(size)] = float(np.mean(covered[mask]))

    return coverage_by_size


def class_conditional_set_size(prediction_sets, true_labels, classes=None):
    """
    Compute average set size separately for each class.

    This helps identify if the model is more uncertain about certain classes.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    classes : array-like, optional
        Classes to compute set sizes for. If None, uses all unique classes.

    Returns
    -------
    dict
        Dictionary mapping each class to its average set size.

    Notes
    -----
    Larger set sizes for certain classes indicate the model is less
    confident about those classes. This can help identify where the
    underlying classifier needs improvement.

    Examples
    --------
    >>> prediction_sets = [{0}, {0, 1}, {0}, {0, 1}]
    >>> true_labels = [0, 1, 0, 1]
    >>> class_conditional_set_size(prediction_sets, true_labels)
    {0: 1.0, 1: 2.0}  # Class 1 has larger sets (more uncertainty)
    """
    true_labels = np.asarray(true_labels)

    if classes is None:
        classes = np.unique(true_labels)

    # Precompute all sizes once (avoids creating temporary lists per class)
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.int32)

    size_by_class = {}
    for c in classes:
        mask = true_labels == c
        if mask.sum() == 0:
            continue
        size_by_class[c] = float(np.mean(sizes[mask]))

    return size_by_class


def conditional_coverage_summary(prediction_sets, true_labels, classes=None):
    """
    Compute a comprehensive summary of class-conditional metrics.

    This provides a complete picture of how conformal prediction
    performance varies across classes.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    true_labels : array-like
        True class labels.

    classes : array-like, optional
        Classes to analyze. If None, uses all unique classes.

    Returns
    -------
    dict
        Dictionary with:
            - marginal_coverage: Overall coverage
            - class_coverage: Coverage per class
            - worst_class_coverage: Minimum class coverage
            - coverage_gap: Max - min coverage
            - class_set_size: Average set size per class
            - size_stratified_coverage: Coverage by set size

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0}]
    >>> true_labels = [0, 1, 0, 1]
    >>> summary = conditional_coverage_summary(prediction_sets, true_labels)
    >>> summary['worst_class_coverage']
    0.5
    """
    return {
        "marginal_coverage": coverage_score(prediction_sets, true_labels),
        "class_coverage": class_conditional_coverage(prediction_sets, true_labels, classes),
        "worst_class_coverage": worst_class_coverage(prediction_sets, true_labels, classes),
        "coverage_gap": coverage_gap(prediction_sets, true_labels, classes),
        "class_set_size": class_conditional_set_size(prediction_sets, true_labels, classes),
        "size_stratified_coverage": size_stratified_coverage(prediction_sets, true_labels),
    }


# =============================================================================
# Coverage Report (sklearn-style)
# =============================================================================


def classification_coverage_report(
    prediction_sets,
    y_true,
    *,
    alpha=0.10,
    target_coverage=None,
    sample_weight=None,
    digits=2,
    output_dict=False,
):
    """
    Build a text report showing per-class coverage metrics.

    Similar to sklearn's ``classification_report``, this function provides
    a formatted summary of coverage performance for conformal prediction,
    useful for validating Mondrian (class-conditional) conformal predictors.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    alpha : float, default=0.10
        Significance level. Expected coverage is ``1 - alpha``.
        Ignored if ``target_coverage`` is provided.

    target_coverage : float, optional
        Target coverage level. If None, computed as ``1 - alpha``.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights. Not yet implemented.

    digits : int, default=2
        Number of digits for formatting output floating point values.

    output_dict : bool, default=False
        If True, return output as dict. If False, return as string.

    Returns
    -------
    report : str or dict
        Text summary of per-class coverage metrics if ``output_dict=False``.
        Dictionary with per-class metrics if ``output_dict=True``.
        Dictionary structure::

            {'class_0': {'coverage': 0.95,
                         'n_samples': 100,
                         'deviation': 0.05},
             'class_1': {'coverage': 0.88,
                         'n_samples': 150,
                         'deviation': -0.02},
             'macro_avg': {'coverage': 0.915},
             'weighted_avg': {'coverage': 0.906},
             'marginal': {'coverage': 0.91},
             'target_coverage': 0.90,
             'worst_class_coverage': 0.88}

    See Also
    --------
    class_conditional_coverage : Compute coverage per class.
    coverage_score : Compute marginal coverage.
    worst_class_coverage : Minimum coverage across classes.

    Examples
    --------
    >>> from conformalpy.evaluation import classification_coverage_report
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 1, 0, 0, 1, 1]
    >>> print(classification_coverage_report(prediction_sets, y_true))
                  coverage   n_samples   deviation
    <BLANKLINE>
         class 0      1.00         3       +0.10
         class 1      1.00         3       +0.10
    <BLANKLINE>
       macro avg      1.00         6       +0.10
    weighted avg      1.00         6       +0.10
        marginal      1.00         6       +0.10
    <BLANKLINE>
    target: 0.90   worst class: 1.00
    """
    y_true = np.asarray(y_true)

    if target_coverage is None:
        target_coverage = 1 - alpha

    classes = np.unique(y_true)
    n_samples_total = len(y_true)

    # Compute per-class metrics
    class_cov = class_conditional_coverage(prediction_sets, y_true, classes)

    class_counts = {}
    for c in classes:
        class_counts[c] = int(np.sum(y_true == c))

    # Build results dictionary
    results = {}
    coverages = []
    weights = []

    for c in classes:
        cov = class_cov.get(c, np.nan)
        n_c = class_counts[c]
        dev = cov - target_coverage if not np.isnan(cov) else np.nan

        results[f"class {c}"] = {
            "coverage": cov,
            "n_samples": n_c,
            "deviation": dev,
        }
        if not np.isnan(cov):
            coverages.append(cov)
            weights.append(n_c)

    # Aggregate metrics
    marginal_cov = coverage_score(prediction_sets, y_true)
    macro_avg = np.mean(coverages) if coverages else np.nan
    weighted_avg = np.average(coverages, weights=weights) if coverages else np.nan
    worst_cov = min(coverages) if coverages else np.nan

    results["macro avg"] = {
        "coverage": macro_avg,
        "n_samples": n_samples_total,
        "deviation": macro_avg - target_coverage if not np.isnan(macro_avg) else np.nan,
    }
    results["weighted avg"] = {
        "coverage": weighted_avg,
        "n_samples": n_samples_total,
        "deviation": weighted_avg - target_coverage if not np.isnan(weighted_avg) else np.nan,
    }
    results["marginal"] = {
        "coverage": marginal_cov,
        "n_samples": n_samples_total,
        "deviation": marginal_cov - target_coverage,
    }
    results["target_coverage"] = target_coverage
    results["worst_class_coverage"] = worst_cov

    if output_dict:
        return results

    # Build text report
    width = max(len(f"class {c}") for c in classes)
    width = max(width, len("weighted avg"))

    headers = ["coverage", "n_samples", "deviation"]
    head_fmt = "{:>{width}s} " + " {:>10}" * len(headers)
    row_fmt = "{:>{width}s} " + " {:>10.{digits}f}" + " {:>10d}" + " {:>+10.{digits}f}"
    avg_fmt = "{:>{width}s} " + " {:>10.{digits}f}" + " {:>10d}" + " {:>+10.{digits}f}"

    lines = [head_fmt.format("", *headers, width=width), ""]

    # Per-class rows
    for c in classes:
        key = f"class {c}"
        r = results[key]
        lines.append(
            row_fmt.format(
                key,
                r["coverage"],
                r["n_samples"],
                r["deviation"],
                width=width,
                digits=digits,
            )
        )

    lines.append("")

    # Aggregate rows
    for avg_key in ["macro avg", "weighted avg", "marginal"]:
        r = results[avg_key]
        lines.append(
            avg_fmt.format(
                avg_key,
                r["coverage"],
                r["n_samples"],
                r["deviation"],
                width=width,
                digits=digits,
            )
        )

    lines.append("")
    lines.append(
        f"target: {target_coverage:.{digits}f}   "
        f"worst class: {worst_cov:.{digits}f}"
    )

    return "\n".join(lines)


# =============================================================================
# Statistical Tests
# =============================================================================


# =============================================================================
# Selective Prediction / Accuracy-Coverage Curve
# =============================================================================


def compute_accuracy_coverage_curve(
    conformal_classifier,
    X_cal,
    y_cal,
    X_test,
    y_test,
    *,
    alpha_range=(0.01, 0.30),
    n_points=30,
):
    """
    Compute accuracy vs coverage curve for selective prediction.

    This is the standard evaluation for selective prediction (El-Yaniv &
    Wiener, 2010; Geifman & El-Yaniv, 2017). For conformal prediction,
    "coverage" refers to the proportion of singleton predictions (decisions
    that can be automated), and "accuracy" is computed only on those singletons.

    As alpha increases (lower confidence), prediction sets shrink, leading to:
    - Higher coverage (more singletons = more automated decisions)
    - Potentially lower accuracy (less conservative decisions)

    Parameters
    ----------
    conformal_classifier : ConformalClassifier
        A conformal classifier instance (not yet calibrated, or will be
        re-calibrated at each alpha).
    X_cal : array-like of shape (n_cal_samples, n_features)
        Calibration features.
    y_cal : array-like of shape (n_cal_samples,)
        Calibration labels.
    X_test : array-like of shape (n_test_samples, n_features)
        Test features.
    y_test : array-like of shape (n_test_samples,)
        Test labels.
    alpha_range : tuple, default=(0.01, 0.30)
        Range of alpha values to evaluate.
    n_points : int, default=30
        Number of alpha values to test.

    Returns
    -------
    curve_data : dict
        Dictionary with:
            - alpha: Array of alpha values
            - coverage: Array of coverage rates (proportion of singletons)
            - accuracy: Array of accuracy on singletons only
            - n_singletons: Array of singleton counts at each alpha
            - baseline_accuracy: Overall model accuracy (reference point)
            - baseline_coverage: Always 1.0 (full automation reference)

    See Also
    --------
    compute_accuracy_coverage_from_sets : Compute from pre-computed sets.

    Notes
    -----
    The accuracy-coverage curve is a key visualization for selective
    prediction. A good conformal predictor should achieve higher accuracy
    at lower coverage (i.e., when it's more selective).

    The baseline point (coverage=1.0, accuracy=overall_accuracy) represents
    full automation without conformal prediction. The curve should ideally
    stay above the baseline for all coverage levels.

    References
    ----------
    .. [1] El-Yaniv, R., & Wiener, Y. (2010). "On the Foundations of
           Noise-free Selective Classification." JMLR.
    .. [2] Geifman, Y., & El-Yaniv, R. (2017). "Selective Classification
           for Deep Neural Networks." NeurIPS.

    Examples
    --------
    >>> from conformalpy.classifier import ConformalClassifier
    >>> from conformalpy.evaluation import compute_accuracy_coverage_curve
    >>> clf = ConformalClassifier(model=model)
    >>> curve = compute_accuracy_coverage_curve(clf, X_cal, y_cal, X_test, y_test)
    >>> plt.plot(curve['coverage'], curve['accuracy'])
    >>> plt.xlabel('Coverage (automation rate)')
    >>> plt.ylabel('Accuracy on automated decisions')
    """
    y_cal = np.asarray(y_cal)
    y_test = np.asarray(y_test)

    alphas = np.linspace(alpha_range[0], alpha_range[1], n_points)

    coverages = []
    accuracies = []
    n_singletons_list = []

    # Store original alpha
    original_alpha = conformal_classifier.alpha

    for alpha in alphas:
        # Re-calibrate at this alpha
        conformal_classifier.alpha = alpha
        conformal_classifier.calibrate(X_cal, y_cal)

        # Get prediction sets
        prediction_sets = conformal_classifier.predict(X_test)

        # Compute metrics
        singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
        n_singletons = int(np.sum(singleton_mask))
        coverage = n_singletons / len(y_test) if len(y_test) > 0 else 0.0

        if n_singletons > 0:
            # Extract singleton predictions
            y_pred_singleton = np.array([
                next(iter(prediction_sets[i]))
                for i in range(len(prediction_sets))
                if singleton_mask[i]
            ])
            y_true_singleton = y_test[singleton_mask]
            accuracy = np.mean(y_pred_singleton == y_true_singleton)
        else:
            accuracy = np.nan

        coverages.append(coverage)
        accuracies.append(accuracy)
        n_singletons_list.append(n_singletons)

    # Restore original alpha
    conformal_classifier.alpha = original_alpha

    # Compute baseline (full automation using point predictions)
    y_pred_all = conformal_classifier.model.predict(X_test)
    baseline_accuracy = np.mean(y_pred_all == y_test)

    return {
        "alpha": alphas,
        "coverage": np.array(coverages),
        "accuracy": np.array(accuracies),
        "n_singletons": np.array(n_singletons_list),
        "baseline_accuracy": baseline_accuracy,
        "baseline_coverage": 1.0,
        "n_test_samples": len(y_test),
    }


def compute_accuracy_coverage_from_sets(
    prediction_sets_by_alpha,
    y_test,
    y_pred,
    alpha_values,
):
    """
    Compute accuracy-coverage curve from pre-computed prediction sets.

    This is useful when you have already computed prediction sets at
    different alpha values and want to analyze the accuracy-coverage
    trade-off without re-calibrating.

    Parameters
    ----------
    prediction_sets_by_alpha : list of list
        List of prediction set lists, one per alpha value.
        Each inner list contains prediction sets for all test samples.
    y_test : array-like of shape (n_samples,)
        True test labels.
    y_pred : array-like of shape (n_samples,)
        Point predictions from the model (for baseline).
    alpha_values : array-like
        Alpha values corresponding to prediction_sets_by_alpha.

    Returns
    -------
    curve_data : dict
        Same structure as compute_accuracy_coverage_curve.

    See Also
    --------
    compute_accuracy_coverage_curve : Compute with automatic calibration.

    Examples
    --------
    >>> # Pre-compute prediction sets at different alphas
    >>> alpha_values = [0.05, 0.10, 0.15, 0.20]
    >>> sets_by_alpha = []
    >>> for alpha in alpha_values:
    ...     clf.alpha = alpha
    ...     clf.calibrate(X_cal, y_cal)
    ...     sets_by_alpha.append(clf.predict(X_test))
    >>> curve = compute_accuracy_coverage_from_sets(
    ...     sets_by_alpha, y_test, y_pred, alpha_values
    ... )
    """
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    alpha_values = np.asarray(alpha_values)

    coverages = []
    accuracies = []
    n_singletons_list = []

    for prediction_sets in prediction_sets_by_alpha:
        singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
        n_singletons = int(np.sum(singleton_mask))
        coverage = n_singletons / len(y_test) if len(y_test) > 0 else 0.0

        if n_singletons > 0:
            y_pred_singleton = np.array([
                next(iter(prediction_sets[i]))
                for i in range(len(prediction_sets))
                if singleton_mask[i]
            ])
            y_true_singleton = y_test[singleton_mask]
            accuracy = np.mean(y_pred_singleton == y_true_singleton)
        else:
            accuracy = np.nan

        coverages.append(coverage)
        accuracies.append(accuracy)
        n_singletons_list.append(n_singletons)

    baseline_accuracy = np.mean(y_pred == y_test)

    return {
        "alpha": alpha_values,
        "coverage": np.array(coverages),
        "accuracy": np.array(accuracies),
        "n_singletons": np.array(n_singletons_list),
        "baseline_accuracy": baseline_accuracy,
        "baseline_coverage": 1.0,
        "n_test_samples": len(y_test),
    }


def compute_accuracy_coverage_from_scores(
    calibration_scores,
    test_probs,
    y_test,
    *,
    alpha_range=(0.01, 0.30),
    n_points=30,
    alphas=None,
):
    """
    Compute accuracy-coverage curve efficiently from nonconformity scores.

    This is a vectorized alternative to compute_accuracy_coverage_curve that
    avoids repeated calibration by computing all quantiles at once. Use this
    when you have direct access to calibration scores and test probabilities.

    Parameters
    ----------
    calibration_scores : array-like of shape (n_cal_samples,)
        Nonconformity scores from the calibration set.
    test_probs : array-like of shape (n_test_samples, n_classes)
        Predicted probabilities for the test set.
    y_test : array-like of shape (n_test_samples,)
        True test labels.
    alpha_range : tuple, default=(0.01, 0.30)
        Range of alpha values to evaluate.
    n_points : int, default=30
        Number of alpha values to test.
    alphas : array-like, optional
        Explicit alpha values to use. If provided, alpha_range and n_points
        are ignored.

    Returns
    -------
    curve_data : dict
        Dictionary with:
            - alpha: Array of alpha values
            - coverage: Array of coverage rates (proportion of singletons)
            - accuracy: Array of accuracy on singletons only
            - n_singletons: Array of singleton counts at each alpha
            - baseline_accuracy: Overall model accuracy (reference point)
            - baseline_coverage: Always 1.0 (full automation reference)

    Notes
    -----
    This function assumes LAC (hinge) nonconformity scores where
    score = 1 - prob[true_class]. It computes quantiles once using
    sorted scores for efficiency.

    Examples
    --------
    >>> # Get scores from calibration
    >>> cal_probs = model.predict_proba(X_cal)
    >>> cal_scores = 1 - cal_probs[np.arange(len(y_cal)), y_cal]
    >>> test_probs = model.predict_proba(X_test)
    >>> curve = compute_accuracy_coverage_from_scores(
    ...     cal_scores, test_probs, y_test
    ... )
    """
    calibration_scores = np.asarray(calibration_scores)
    test_probs = np.asarray(test_probs)
    y_test = np.asarray(y_test)

    if alphas is None:
        alphas = np.linspace(alpha_range[0], alpha_range[1], n_points)
    else:
        alphas = np.asarray(alphas)

    n_cal = len(calibration_scores)
    n_test = len(y_test)

    # Sort calibration scores once
    sorted_scores = np.sort(calibration_scores)

    # Compute all quantiles at once using vectorized indexing
    # For conformal prediction: quantile at level (1-alpha)
    # Using "higher" interpolation: index = ceil((1-alpha) * (n+1)) - 1
    quantile_levels = 1 - alphas
    indices = np.ceil(quantile_levels * (n_cal + 1)).astype(int) - 1
    indices = np.clip(indices, 0, n_cal - 1)
    qhats = sorted_scores[indices]  # Shape: (n_alphas,)

    # Compute nonconformity scores for all test samples
    # For LAC: score for class k = 1 - prob[k]
    test_scores = 1 - test_probs  # Shape: (n_test, n_classes)

    # For each alpha, determine which classes are in the prediction set
    # Class k is in set if test_scores[:, k] <= qhat
    # Shape: (n_alphas, n_test, n_classes)
    in_set = test_scores[np.newaxis, :, :] <= qhats[:, np.newaxis, np.newaxis]

    # Count set sizes: (n_alphas, n_test)
    set_sizes = in_set.sum(axis=2)

    # Singleton mask: (n_alphas, n_test)
    singleton_mask = set_sizes == 1

    # For singletons, get the predicted class
    # singleton_pred[a, i] = class if singleton, else -1
    singleton_pred = np.where(singleton_mask, np.argmax(in_set, axis=2), -1)

    # Compute metrics for each alpha
    coverages = np.zeros(len(alphas))
    accuracies = np.zeros(len(alphas))
    n_singletons_arr = np.zeros(len(alphas), dtype=int)

    for i, alpha in enumerate(alphas):
        mask = singleton_mask[i]
        n_sing = mask.sum()
        n_singletons_arr[i] = n_sing
        coverages[i] = n_sing / n_test if n_test > 0 else 0.0

        if n_sing > 0:
            pred = singleton_pred[i, mask]
            true = y_test[mask]
            accuracies[i] = np.mean(pred == true)
        else:
            accuracies[i] = np.nan

    # Baseline: point predictions
    y_pred_all = np.argmax(test_probs, axis=1)
    baseline_accuracy = np.mean(y_pred_all == y_test)

    return {
        "alpha": alphas,
        "coverage": coverages,
        "accuracy": accuracies,
        "n_singletons": n_singletons_arr,
        "baseline_accuracy": baseline_accuracy,
        "baseline_coverage": 1.0,
        "n_test_samples": n_test,
    }


def plot_accuracy_coverage_curve(
    curve_data,
    *,
    ax=None,
    show_baseline=True,
    show_alpha_labels=True,
    n_alpha_labels=5,
    title="Accuracy-Coverage Curve (Selective Prediction)",
    xlabel="Coverage (automation rate)",
    ylabel="Accuracy on automated decisions",
    figsize=(8, 6),
):
    """
    Plot accuracy vs coverage curve for selective prediction.

    This visualization shows the trade-off between automation rate (coverage)
    and prediction accuracy when using conformal prediction for selective
    prediction / human-AI collaboration.

    Parameters
    ----------
    curve_data : dict
        Output from compute_accuracy_coverage_curve or
        compute_accuracy_coverage_from_sets.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates a new figure.
    show_baseline : bool, default=True
        If True, shows the baseline point (full automation).
    show_alpha_labels : bool, default=True
        If True, annotates selected points with their alpha values.
    n_alpha_labels : int, default=5
        Number of alpha labels to show along the curve.
    title : str, default="Accuracy-Coverage Curve (Selective Prediction)"
        Plot title.
    xlabel : str, default="Coverage (automation rate)"
        X-axis label.
    ylabel : str, default="Accuracy on automated decisions"
        Y-axis label.
    figsize : tuple, default=(8, 6)
        Figure size if creating new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    See Also
    --------
    compute_accuracy_coverage_curve : Compute the curve data.
    compute_accuracy_coverage_from_sets : Compute from pre-computed sets.

    Examples
    --------
    >>> curve = compute_accuracy_coverage_curve(clf, X_cal, y_cal, X_test, y_test)
    >>> fig, ax = plot_accuracy_coverage_curve(curve)
    >>> plt.show()
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    coverage = curve_data["coverage"]
    accuracy = curve_data["accuracy"]
    alpha = curve_data["alpha"]
    baseline_accuracy = curve_data["baseline_accuracy"]
    baseline_coverage = curve_data["baseline_coverage"]

    # Filter out NaN values for plotting
    valid_mask = ~np.isnan(accuracy)
    coverage_valid = coverage[valid_mask]
    accuracy_valid = accuracy[valid_mask]
    alpha_valid = alpha[valid_mask]

    # Plot the curve
    ax.plot(
        coverage_valid,
        accuracy_valid,
        "b-o",
        linewidth=2,
        markersize=4,
        label="CP Selective Prediction",
    )

    # Show baseline point
    if show_baseline:
        ax.scatter(
            [baseline_coverage],
            [baseline_accuracy],
            color="red",
            s=100,
            marker="*",
            zorder=5,
            label=f"Baseline (full automation): {baseline_accuracy:.1%}",
        )

    # Add alpha labels
    if show_alpha_labels and len(alpha_valid) > 0:
        # Select evenly spaced points
        n_labels = min(n_alpha_labels, len(alpha_valid))
        indices = np.linspace(0, len(alpha_valid) - 1, n_labels, dtype=int)

        for idx in indices:
            ax.annotate(
                f"α={alpha_valid[idx]:.2f}",
                (coverage_valid[idx], accuracy_valid[idx]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
                color="gray",
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    # Set axis limits
    ax.set_xlim(0, 1.05)
    y_min = min(accuracy_valid.min() if len(accuracy_valid) > 0 else 0.5, baseline_accuracy) - 0.05
    y_max = max(accuracy_valid.max() if len(accuracy_valid) > 0 else 1.0, baseline_accuracy) + 0.05
    ax.set_ylim(y_min, y_max)

    fig.tight_layout()
    return fig, ax


def ks_statistic(y_true, y_prob):
    """
    Compute the Kolmogorov-Smirnov statistic for binary classification.

    The KS statistic measures the maximum difference between the cumulative
    distributions of predicted probabilities for the positive and negative
    classes. A higher KS value indicates better discriminative ability.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0 or 1).

    y_prob : array-like
        Predicted probabilities for the positive class.

    Returns
    -------
    float
        The KS statistic (between 0 and 1).

    Notes
    -----
    The KS statistic is commonly used in credit scoring to evaluate
    a model's ability to separate good and bad borrowers. Values above
    0.4 are typically considered good discrimination.

    Examples
    --------
    >>> y_true = np.array([0, 0, 1, 1])
    >>> y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    >>> ks_statistic(y_true, y_prob)
    1.0
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    return ks_2samp(pos, neg).statistic
