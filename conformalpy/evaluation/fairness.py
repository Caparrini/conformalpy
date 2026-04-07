"""
Fairness evaluation metrics for conformal prediction.

This module provides metrics for evaluating coverage fairness across
arbitrary sensitive groups (race, gender, income bracket, etc.),
complementing the class-conditional metrics in ``classification_metrics.py``.

**Group-Conditional Metrics:**

- :func:`group_conditional_coverage`: Coverage per group
- :func:`worst_group_coverage`: Minimum coverage across groups
- :func:`coverage_disparity`: Max - min coverage across groups
- :func:`equalized_coverage_score`: Equality score (1 = perfect parity)
- :func:`group_conditional_set_size`: Average set size per group

**Reports:**

- :func:`fairness_coverage_report`: sklearn-style text report

**Statistical Tests:**

- :func:`coverage_parity_test`: Chi-squared test for equal coverage
"""

from typing import Union

import numpy as np
from scipy.stats import chi2_contingency


def group_conditional_coverage(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
) -> dict[str, float]:
    """
    Compute coverage separately for each group.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels (e.g., race, gender, region).

    Returns
    -------
    dict
        Dictionary mapping each group label to its coverage score.

    See Also
    --------
    worst_group_coverage : Minimum coverage across groups.
    coverage_disparity : Max - min coverage across groups.
    class_conditional_coverage : Coverage per class (not per group).

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [0]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> group_conditional_coverage(prediction_sets, y_true, groups)
    {'A': 1.0, 'B': 0.5}
    """
    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    n_samples = len(prediction_sets)

    covered = np.empty(n_samples, dtype=bool)
    for i in range(n_samples):
        covered[i] = y_true[i] in prediction_sets[i]

    unique_groups = np.unique(groups)
    coverage_by_group = {}
    for g in unique_groups:
        mask = groups == g
        if mask.sum() == 0:
            continue
        coverage_by_group[g] = float(np.mean(covered[mask]))

    return coverage_by_group


def worst_group_coverage(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
) -> float:
    """
    Compute the minimum coverage across all groups.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels.

    Returns
    -------
    float
        Minimum coverage across all groups.

    See Also
    --------
    group_conditional_coverage : Coverage for each group.
    coverage_disparity : Max - min coverage across groups.

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [0]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> worst_group_coverage(prediction_sets, y_true, groups)
    0.5
    """
    cov_by_group = group_conditional_coverage(prediction_sets, y_true, groups)
    if len(cov_by_group) == 0:
        return np.nan
    return min(cov_by_group.values())


def coverage_disparity(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
) -> float:
    """
    Compute the gap between best and worst group coverage.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels.

    Returns
    -------
    float
        Difference between maximum and minimum group coverage.
        Returns 0.0 if all groups have identical coverage.

    See Also
    --------
    group_conditional_coverage : Coverage for each group.
    equalized_coverage_score : Normalized equality score.

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [0]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> coverage_disparity(prediction_sets, y_true, groups)
    0.5
    """
    cov_by_group = group_conditional_coverage(prediction_sets, y_true, groups)
    if len(cov_by_group) == 0:
        return np.nan
    return max(cov_by_group.values()) - min(cov_by_group.values())


def equalized_coverage_score(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
) -> float:
    """
    Compute an equality score for coverage across groups.

    Returns 1.0 when all groups have equal coverage, 0.0 at maximum
    disparity. Computed as ``1 - coverage_disparity``.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels.

    Returns
    -------
    float
        Equalized coverage score in [0, 1].

    See Also
    --------
    coverage_disparity : The raw disparity measure.

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [1]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> equalized_coverage_score(prediction_sets, y_true, groups)
    1.0
    """
    disparity = coverage_disparity(prediction_sets, y_true, groups)
    if np.isnan(disparity):
        return np.nan
    return 1.0 - disparity


def group_conditional_set_size(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
) -> dict[str, float]:
    """
    Compute average prediction set size per group.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels (unused, kept for API consistency).
    groups : array-like of shape (n_samples,)
        Group membership labels.

    Returns
    -------
    dict
        Dictionary mapping each group label to its average set size.

    Examples
    --------
    >>> prediction_sets = [[0], [0, 1], [0], [0, 1]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> group_conditional_set_size(prediction_sets, y_true, groups)
    {'A': 1.5, 'B': 1.5}
    """
    groups = np.asarray(groups)
    sizes = np.array([len(s) for s in prediction_sets], dtype=np.float64)

    unique_groups = np.unique(groups)
    size_by_group = {}
    for g in unique_groups:
        mask = groups == g
        if mask.sum() == 0:
            continue
        size_by_group[g] = float(np.mean(sizes[mask]))

    return size_by_group


def fairness_coverage_report(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
    *,
    alpha: float = 0.10,
    digits: int = 2,
    output_dict: bool = False,
) -> Union[str, dict]:
    """
    Build a text report showing per-group fairness metrics.

    Similar to sklearn's ``classification_report``, provides a formatted
    summary of coverage and set size across sensitive groups.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels.
    alpha : float, default=0.10
        Significance level. Expected coverage is ``1 - alpha``.
    digits : int, default=2
        Number of digits for formatting output floating point values.
    output_dict : bool, default=False
        If True, return output as dict. If False, return as string.

    Returns
    -------
    report : str or dict
        Text summary or dictionary with per-group metrics.

    See Also
    --------
    group_conditional_coverage : Coverage for each group.
    coverage_parity_test : Statistical test for equal coverage.
    classification_coverage_report : Per-class coverage report.

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [0], [1], [0, 1]]
    >>> y_true = np.array([0, 1, 0, 0, 1, 1])
    >>> groups = np.array(['A', 'A', 'A', 'B', 'B', 'B'])
    >>> print(fairness_coverage_report(prediction_sets, y_true, groups))
    """
    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    target_coverage = 1 - alpha

    group_cov = group_conditional_coverage(prediction_sets, y_true, groups)
    group_size = group_conditional_set_size(prediction_sets, y_true, groups)

    unique_groups = sorted(group_cov.keys(), key=str)

    # Build results dictionary
    results = {}
    for g in unique_groups:
        n_g = int(np.sum(groups == g))
        cov = group_cov[g]
        sz = group_size[g]
        results[str(g)] = {
            "coverage": cov,
            "set_size": sz,
            "n_samples": n_g,
            "deviation": cov - target_coverage,
        }

    # Aggregates
    all_coverages = [group_cov[g] for g in unique_groups]
    all_set_sizes = [group_size[g] for g in unique_groups]
    all_group_ns = [int(np.sum(groups == g)) for g in unique_groups]
    n_total = len(y_true)

    worst_cov = min(all_coverages) if all_coverages else np.nan
    disparity = (max(all_coverages) - min(all_coverages)) if all_coverages else np.nan

    # Marginal coverage
    covered = np.array([y_true[i] in prediction_sets[i] for i in range(n_total)])
    marginal_cov = float(np.mean(covered))

    # Size-weighted mean set size across groups (matches overall mean
    # set size when groups partition the test set).
    if all_group_ns and sum(all_group_ns) > 0:
        mean_set_size = float(np.average(all_set_sizes, weights=all_group_ns))
    else:
        mean_set_size = float("nan")

    results["overall"] = {
        "marginal_coverage": marginal_cov,
        "mean_set_size": mean_set_size,
        "worst_group_coverage": worst_cov,
        "coverage_disparity": disparity,
        "equalized_coverage_score": 1.0 - disparity if not np.isnan(disparity) else np.nan,
        "target_coverage": target_coverage,
    }

    if output_dict:
        return results

    # Build text report
    width = max(len(str(g)) for g in unique_groups)
    width = max(width, len("overall"))

    headers = ["coverage", "set_size", "n_samples", "deviation"]
    head_fmt = "{:>{width}s} " + " {:>10}" * len(headers)
    row_fmt = "{:>{width}s} " + " {:>10.{digits}f}" + " {:>10.{digits}f}" + " {:>10d}" + " {:>+10.{digits}f}"

    lines = [head_fmt.format("", *headers, width=width), ""]

    for g in unique_groups:
        r = results[str(g)]
        lines.append(
            row_fmt.format(
                str(g),
                r["coverage"],
                r["set_size"],
                r["n_samples"],
                r["deviation"],
                width=width,
                digits=digits,
            )
        )

    lines.append("")
    lines.append(
        f"target: {target_coverage:.{digits}f}   "
        f"worst group: {worst_cov:.{digits}f}   "
        f"disparity: {disparity:.{digits}f}"
    )

    return "\n".join(lines)


def coverage_parity_test(
    prediction_sets: list[list[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
    *,
    method: str = "chi2",
) -> dict:
    """
    Statistical test for whether coverage differs across groups.

    Uses a chi-squared test on the covered/not-covered contingency table.

    Parameters
    ----------
    prediction_sets : list of lists
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True class labels.
    groups : array-like of shape (n_samples,)
        Group membership labels.
    method : str, default='chi2'
        Test method. Currently only ``'chi2'`` is supported.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``statistic``: float, test statistic
        - ``p_value``: float, p-value
        - ``rejected``: bool, True if p_value < 0.05
        - ``method``: str, the test used
        - ``per_group_coverage``: dict, coverage per group

    Raises
    ------
    ValueError
        If fewer than 2 groups are present or if method is unsupported.

    See Also
    --------
    group_conditional_coverage : Coverage for each group.
    coverage_disparity : Max - min coverage.

    Examples
    --------
    >>> prediction_sets = [[0], [1], [0, 1], [0]]
    >>> y_true = np.array([0, 1, 0, 1])
    >>> groups = np.array(['A', 'A', 'B', 'B'])
    >>> result = coverage_parity_test(prediction_sets, y_true, groups)
    >>> result['method']
    'chi2'
    """
    if method != "chi2":
        raise ValueError(f"Unsupported method '{method}'. Only 'chi2' is supported.")

    y_true = np.asarray(y_true)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)

    if len(unique_groups) < 2:
        raise ValueError(f"At least 2 groups are required for a parity test, got {len(unique_groups)}.")

    n_samples = len(prediction_sets)
    covered = np.empty(n_samples, dtype=bool)
    for i in range(n_samples):
        covered[i] = y_true[i] in prediction_sets[i]

    # Build contingency table: rows = groups, cols = [covered, not_covered]
    contingency = np.zeros((len(unique_groups), 2), dtype=np.int64)
    for idx, g in enumerate(unique_groups):
        mask = groups == g
        contingency[idx, 0] = int(np.sum(covered[mask]))
        contingency[idx, 1] = int(np.sum(~covered[mask]))

    per_group_cov = group_conditional_coverage(prediction_sets, y_true, groups)

    # If any column is all zeros (e.g., 100% or 0% coverage in all groups),
    # chi-squared is degenerate: no disparity can be detected.
    if np.any(contingency.sum(axis=0) == 0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "rejected": False,
            "method": method,
            "per_group_coverage": per_group_cov,
        }

    statistic, p_value, _, _ = chi2_contingency(contingency)

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "rejected": p_value < 0.05,
        "method": method,
        "per_group_coverage": per_group_cov,
    }
