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

import numpy as np
from scipy.stats import ks_2samp


def coverage_score(prediction_sets, true_labels):
    """
    Compute empirical coverage: proportion of prediction sets that contain the true label.
    """
    return np.mean([true_labels[i] in prediction_sets[i] for i in range(len(true_labels))])


def average_set_size(prediction_sets):
    """
    Compute average size of prediction sets.
    """
    return np.mean([len(s) for s in prediction_sets])


def one_class_correct_score(prediction_sets, true_labels):
    """
    Compute proportion of prediction sets with only the correct class.
    """
    return np.mean(
        [len(prediction_sets[i]) == 1 and true_labels[i] in prediction_sets[i] for i in range(len(true_labels))]
    )


def one_class_incorrect_score(prediction_sets, true_labels):
    """
    Compute proportion of prediction sets with only one (wrong) class.
    """
    return np.mean(
        [len(prediction_sets[i]) == 1 and true_labels[i] not in prediction_sets[i] for i in range(len(true_labels))]
    )


def two_class_sets_score(prediction_sets):
    """
    Compute proportion of prediction sets with exactly 2 classes.
    """
    return np.mean([len(s) == 2 for s in prediction_sets])


def empty_sets_score(prediction_sets):
    """
    Compute proportion of prediction sets that are empty.
    """
    return np.mean([len(s) == 0 for s in prediction_sets])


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
        # Compute per-class coverage inline to avoid forward reference
        classes = np.unique(true_labels)
        class_cov = {}
        for c in classes:
            mask = true_labels == c
            if mask.sum() == 0:
                class_cov[c] = np.nan
            else:
                class_cov[c] = np.mean([
                    true_labels[i] in (set(prediction_sets[i]) if not isinstance(prediction_sets[i], set) else prediction_sets[i])
                    for i in np.where(mask)[0]
                ])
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

    if classes is None:
        classes = np.unique(true_labels)

    coverage_by_class = {}
    for c in classes:
        mask = true_labels == c
        if mask.sum() == 0:
            continue

        class_sets = [prediction_sets[i] for i in range(len(prediction_sets)) if mask[i]]
        class_labels = true_labels[mask]

        coverage_by_class[c] = coverage_score(class_sets, class_labels)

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
    sizes = np.array([len(s) for s in prediction_sets])
    unique_sizes = np.unique(sizes)

    coverage_by_size = {}
    for size in unique_sizes:
        mask = sizes == size
        size_sets = [prediction_sets[i] for i in range(len(prediction_sets)) if mask[i]]
        size_labels = true_labels[mask]

        if len(size_labels) > 0:
            coverage_by_size[int(size)] = coverage_score(size_sets, size_labels)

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

    size_by_class = {}
    for c in classes:
        mask = true_labels == c
        if mask.sum() == 0:
            continue

        class_sets = [prediction_sets[i] for i in range(len(prediction_sets)) if mask[i]]
        size_by_class[c] = average_set_size(class_sets)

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
# Statistical Tests
# =============================================================================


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
