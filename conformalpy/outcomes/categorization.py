"""
Outcome categorization for conformal prediction sets.

This module categorizes conformal prediction sets into interpretable outcomes.

**Binary classification (K=2):**

- **SC (Single Correct)**: Singleton set containing the true label - the model
  is confident AND correct.
- **SI (Single Incorrect)**: Singleton set NOT containing the true label - the
  model is confident BUT wrong (failure mode).
- **TS0 (Two-Set, true=0)**: Both classes included, true label is 0 - the model
  is uncertain, actual outcome was negative.
- **TS1 (Two-Set, true=1)**: Both classes included, true label is 1 - the model
  is uncertain, actual outcome was positive.
- **Empty**: Empty prediction set - possible with some nonconformity measures
  (e.g., hinge/inverse probability).

**Multiclass classification (K>2):**

- **SC (Single Correct)**: Singleton set containing the true label.
- **SI (Single Incorrect)**: Singleton set NOT containing the true label.
- **MC (Multi-set Covered)**: Multi-set (|S|>1) that contains the true label.
- **MU (Multi-set Uncovered)**: Multi-set (|S|>1) that does NOT contain the
  true label (coverage failure with uncertainty).
- **Empty**: Empty prediction set.

These outcomes are fundamental for:
1. Understanding where the model is confident vs uncertain
2. Identifying failure modes (SI cases)
3. Building operational frameworks with decision zones
4. Computing Feature-Conditioned Outcome Distributions (FCODs)
"""

from enum import Enum
from typing import Literal, Union

import numpy as np


class Outcome(str, Enum):
    """
    Enumeration of conformal prediction outcomes.

    Attributes
    ----------
    SC : str
        Single Correct - singleton set with correct class.
    SI : str
        Single Incorrect - singleton set with wrong class.
    TS0 : str
        Two-Set with true label 0 - uncertain, actual negative (binary only).
    TS1 : str
        Two-Set with true label 1 - uncertain, actual positive (binary only).
    MC : str
        Multi-set Covered - multi-set containing true label (multiclass).
    MU : str
        Multi-set Uncovered - multi-set not containing true label (multiclass).
    EMPTY : str
        Empty prediction set.
    """

    SC = "SC"
    SI = "SI"
    TS0 = "TS0"
    TS1 = "TS1"
    MC = "MC"
    MU = "MU"
    EMPTY = "Empty"


# Type alias for outcome values
OutcomeType = Literal["SC", "SI", "TS0", "TS1", "MC", "MU", "Empty"]

# Canonical outcome keys by classification type
BINARY_OUTCOMES = ["SC", "SI", "TS0", "TS1", "Empty"]
MULTICLASS_OUTCOMES = ["SC", "SI", "MC", "MU", "Empty"]


def _detect_n_classes(
    prediction_sets: list,
    y_true: np.ndarray,
) -> int:
    """
    Auto-detect the number of classes from prediction sets and true labels.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets.
    y_true : ndarray
        True labels.

    Returns
    -------
    n_classes : int
        Detected number of classes (minimum 2).
    """
    max_label = int(np.max(y_true)) if len(y_true) > 0 else 0
    for pset in prediction_sets:
        s = set(pset) if not isinstance(pset, set) else pset
        if s:
            max_label = max(max_label, max(s))
    return max(max_label + 1, 2)


def get_outcome_keys(n_classes: int | None = None) -> list[str]:
    """
    Return the canonical outcome keys for the given number of classes.

    Parameters
    ----------
    n_classes : int or None
        Number of classes. If None or 2, returns binary outcomes.

    Returns
    -------
    keys : list of str
        Outcome key names.
    """
    if n_classes is None or n_classes == 2:
        return list(BINARY_OUTCOMES)
    return list(MULTICLASS_OUTCOMES)


def categorize_outcomes(
    prediction_sets: list,
    y_true: np.ndarray,
    return_type: Literal["array", "enum"] = "array",
    n_classes: int | None = None,
) -> np.ndarray:
    """
    Categorize each prediction set into outcome categories.

    For binary classification (n_classes=2), assigns each prediction set
    to one of: SC, SI, TS0, TS1, or Empty.

    For multiclass classification (n_classes>2), assigns each prediction set
    to one of: SC, SI, MC (Multi-set Covered), MU (Multi-set Uncovered),
    or Empty.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample. Each element should be
        a set or list containing the predicted class labels.

    y_true : array-like of shape (n_samples,)
        True labels.

    return_type : {"array", "enum"}, default="array"
        If "array", returns string labels. If "enum", returns Outcome enum values.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected from prediction sets and
        y_true. If 2, uses binary outcomes (TS0/TS1). If >2, uses multiclass
        outcomes (MC/MU).

    Returns
    -------
    outcomes : ndarray of shape (n_samples,)
        Array of outcome labels for each sample.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> categorize_outcomes(prediction_sets, y_true)
    array(['SC', 'SI', 'TS0', 'TS1', 'Empty'], dtype='<U5')

    >>> # Multiclass example
    >>> prediction_sets = [{0}, {1}, {0, 1, 2}, {1, 2}, set()]
    >>> y_true = np.array([0, 0, 1, 0, 2])
    >>> categorize_outcomes(prediction_sets, y_true, n_classes=3)
    array(['SC', 'SI', 'MC', 'MU', 'Empty'], dtype='<U5')

    Notes
    -----
    The outcomes have the following interpretation:

    - **SC** indicates the model made a confident, correct prediction
    - **SI** indicates a confident but wrong prediction (failure mode)
    - **TS0/TS1** (binary) indicate uncertainty with true class distinction
    - **MC** (multiclass) indicates uncertainty but the true class is covered
    - **MU** (multiclass) indicates uncertainty and the true class is NOT covered
    - **Empty** can occur with hinge nonconformity when no class meets the threshold
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if len(y_true) != n_samples:
        raise ValueError(
            f"Length mismatch: prediction_sets has {n_samples} elements, y_true has {len(y_true)} elements"
        )

    if n_classes is None:
        n_classes = _detect_n_classes(prediction_sets, y_true)

    is_binary = n_classes == 2
    outcomes = np.empty(n_samples, dtype=object)

    for i, (pset, y) in enumerate(zip(prediction_sets, y_true)):
        pset = set(pset) if not isinstance(pset, set) else pset
        size = len(pset)

        if size == 0:
            outcomes[i] = Outcome.EMPTY if return_type == "enum" else "Empty"
        elif size == 1:
            if y in pset:
                outcomes[i] = Outcome.SC if return_type == "enum" else "SC"
            else:
                outcomes[i] = Outcome.SI if return_type == "enum" else "SI"
        else:
            # Multi-set: |S| >= 2
            if is_binary:
                if y == 0:
                    outcomes[i] = Outcome.TS0 if return_type == "enum" else "TS0"
                else:
                    outcomes[i] = Outcome.TS1 if return_type == "enum" else "TS1"
            else:
                if y in pset:
                    outcomes[i] = Outcome.MC if return_type == "enum" else "MC"
                else:
                    outcomes[i] = Outcome.MU if return_type == "enum" else "MU"

    if return_type == "array":
        return outcomes.astype(str)

    return outcomes


def categorize_outcomes_vectorized(
    prediction_sets: list,
    y_true: np.ndarray,
    n_classes: int | None = None,
) -> np.ndarray:
    """
    Vectorized version of outcome categorization for better performance.

    This is optimized for large datasets where the loop-based version
    might be slow.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels. For binary classification, should be 0 or 1.
        For multiclass, can be any integer class labels.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected. If 2, uses binary
        outcomes (TS0/TS1). If >2, uses multiclass outcomes (MC/MU).

    Returns
    -------
    outcomes : ndarray of shape (n_samples,)
        Array of outcome labels (strings).

    See Also
    --------
    categorize_outcomes : Non-vectorized version with enum support.

    Notes
    -----
    For binary classification (2 classes), outcomes are:
    SC, SI, TS0, TS1, Empty.

    For multiclass (>2 classes), outcomes are:
    SC, SI, MC (Multi-set Covered), MU (Multi-set Uncovered), Empty.
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if n_classes is None:
        n_classes = _detect_n_classes(prediction_sets, y_true)

    is_binary = n_classes == 2

    # Compute set sizes and containment
    sizes = np.array([len(pset) for pset in prediction_sets])
    contains_true = np.array(
        [y in (set(pset) if not isinstance(pset, set) else pset) for y, pset in zip(y_true, prediction_sets)]
    )

    # Initialize outcomes array
    outcomes = np.empty(n_samples, dtype="<U5")

    # Classify based on size and correctness
    empty_mask = sizes == 0
    singleton_mask = sizes == 1
    multiset_mask = sizes >= 2

    # Empty sets
    outcomes[empty_mask] = "Empty"

    # Singleton sets
    outcomes[singleton_mask & contains_true] = "SC"
    outcomes[singleton_mask & ~contains_true] = "SI"

    # Multi-sets (two or more classes)
    if is_binary:
        outcomes[multiset_mask & (y_true == 0)] = "TS0"
        outcomes[multiset_mask & (y_true != 0)] = "TS1"
    else:
        outcomes[multiset_mask & contains_true] = "MC"
        outcomes[multiset_mask & ~contains_true] = "MU"

    return outcomes


def outcome_counts(
    prediction_sets: list,
    y_true: np.ndarray,
    n_classes: int | None = None,
) -> dict[str, int]:
    """
    Count the number of samples in each outcome category.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected.

    Returns
    -------
    counts : dict
        Dictionary mapping outcome names to counts.
        Keys are "SC", "SI", "TS0", "TS1", "Empty" for binary,
        or "SC", "SI", "MC", "MU", "Empty" for multiclass.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> outcome_counts(prediction_sets, y_true)
    {'SC': 2, 'SI': 1, 'TS0': 1, 'TS1': 1, 'Empty': 0}
    """
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true, n_classes=n_classes)
    unique, counts = np.unique(outcomes, return_counts=True)
    count_dict = dict(zip(unique, counts))

    if n_classes is None:
        n_classes = _detect_n_classes(prediction_sets, np.asarray(y_true))

    all_outcomes = get_outcome_keys(n_classes)
    return {outcome: count_dict.get(outcome, 0) for outcome in all_outcomes}


def outcome_proportions(
    prediction_sets: list,
    y_true: np.ndarray,
    n_classes: int | None = None,
) -> dict[str, float]:
    """
    Compute the proportion of samples in each outcome category.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected.

    Returns
    -------
    proportions : dict
        Dictionary mapping outcome names to proportions (0 to 1).

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> props = outcome_proportions(prediction_sets, y_true)
    >>> print(f"SC: {props['SC']:.1%}, SI: {props['SI']:.1%}")
    SC: 40.0%, SI: 20.0%

    Notes
    -----
    The proportions always sum to 1.0 (within floating point precision).
    """
    counts = outcome_counts(prediction_sets, y_true, n_classes=n_classes)
    total = sum(counts.values())

    if total == 0:
        return {outcome: 0.0 for outcome in counts}

    return {outcome: count / total for outcome, count in counts.items()}


def outcome_indicators(
    prediction_sets: list,
    y_true: np.ndarray,
    n_classes: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute binary indicator arrays for each outcome.

    This is useful for computing outcome-specific statistics, such as
    outcome rates across bins of a feature (for FCODs).

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected.

    Returns
    -------
    indicators : dict
        Dictionary mapping outcome names to boolean arrays.
        Each array has shape (n_samples,) with True where the sample
        belongs to that outcome. Keys depend on n_classes:
        binary → SC, SI, TS0, TS1, Empty;
        multiclass → SC, SI, MC, MU, Empty.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> indicators = outcome_indicators(prediction_sets, y_true)
    >>> indicators['SC']
    array([ True, False, False, False,  True])
    >>> indicators['TS1']
    array([False, False, False,  True, False])
    """
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true, n_classes=n_classes)

    if n_classes is None:
        n_classes = _detect_n_classes(prediction_sets, np.asarray(y_true))

    keys = get_outcome_keys(n_classes)
    return {key: outcomes == key for key in keys}


def outcome_summary(
    prediction_sets: list,
    y_true: np.ndarray,
    n_classes: int | None = None,
) -> dict:
    """
    Compute a comprehensive summary of outcome statistics.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels.

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected.

    Returns
    -------
    summary : dict
        Dictionary with:
            - n_samples: Total number of samples
            - counts: Count per outcome
            - proportions: Proportion per outcome
            - confidence_rate: Proportion of singleton sets (SC + SI)
            - uncertainty_rate: Proportion of multi-sets
            - accuracy_when_confident: SC / (SC + SI)
            - coverage: Proportion where true label is in prediction set

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> summary = outcome_summary(prediction_sets, y_true)
    >>> print(f"Confidence rate: {summary['confidence_rate']:.1%}")
    Confidence rate: 60.0%
    """
    counts = outcome_counts(prediction_sets, y_true, n_classes=n_classes)
    proportions = outcome_proportions(prediction_sets, y_true, n_classes=n_classes)
    n_samples = sum(counts.values())

    if n_classes is None:
        n_classes = _detect_n_classes(prediction_sets, np.asarray(y_true))

    # Derived metrics
    confident_count = counts["SC"] + counts["SI"]

    if n_classes == 2:
        uncertain_count = counts["TS0"] + counts["TS1"]
        covered_count = counts["SC"] + counts["TS0"] + counts["TS1"]
    else:
        uncertain_count = counts["MC"] + counts["MU"]
        covered_count = counts["SC"] + counts["MC"]

    confidence_rate = confident_count / n_samples if n_samples > 0 else 0.0
    uncertainty_rate = uncertain_count / n_samples if n_samples > 0 else 0.0

    # Accuracy when confident (excluding empty and uncertain)
    accuracy_when_confident = counts["SC"] / confident_count if confident_count > 0 else np.nan

    # Coverage (true label in prediction set)
    coverage = covered_count / n_samples if n_samples > 0 else 0.0

    return {
        "n_samples": n_samples,
        "counts": counts,
        "proportions": proportions,
        "confidence_rate": confidence_rate,
        "uncertainty_rate": uncertainty_rate,
        "accuracy_when_confident": accuracy_when_confident,
        "coverage": coverage,
    }


def get_outcome_mask(
    prediction_sets: list,
    y_true: np.ndarray,
    outcomes: Union[str, list[str]],
    n_classes: int | None = None,
) -> np.ndarray:
    """
    Get a boolean mask for samples belonging to specified outcomes.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True labels.

    outcomes : str or list of str
        Outcome(s) to select. Can be a single outcome like "SC" or
        a list like ["TS0", "TS1"] (binary) or ["MC", "MU"] (multiclass).

    n_classes : int or None, default=None
        Number of classes. If None, auto-detected.

    Returns
    -------
    mask : ndarray of shape (n_samples,)
        Boolean array, True for samples in the specified outcome(s).

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])

    >>> # Get uncertain samples (both TS0 and TS1)
    >>> uncertain_mask = get_outcome_mask(prediction_sets, y_true, ["TS0", "TS1"])
    >>> uncertain_mask
    array([False, False,  True,  True, False])

    >>> # Get confident correct samples
    >>> sc_mask = get_outcome_mask(prediction_sets, y_true, "SC")
    >>> sc_mask
    array([ True, False, False, False,  True])
    """
    if isinstance(outcomes, str):
        outcomes = [outcomes]

    indicators = outcome_indicators(prediction_sets, y_true, n_classes=n_classes)

    mask = np.zeros(len(prediction_sets), dtype=bool)
    for outcome in outcomes:
        if outcome not in indicators:
            valid = ", ".join(indicators.keys())
            raise ValueError(f"Unknown outcome '{outcome}'. Valid outcomes are: {valid}")
        mask |= indicators[outcome]

    return mask


# =============================================================================
# SI (Single Incorrect) Error Analysis
# =============================================================================


def si_error_analysis(
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    class_names: dict = None,
) -> dict:
    """
    Analyze Single Incorrect (SI) outcomes by predicted class.

    SI outcomes represent confident but wrong predictions - the failure mode
    of conformal prediction. This function breaks down SI errors by the
    predicted class to understand the nature of failures.

    For binary classification (e.g., credit scoring):

    - **SI with y_pred=0, y_true=1**: False approval - predicted "no default"
      but the borrower defaulted. This is typically the costlier error.
    - **SI with y_pred=1, y_true=0**: False rejection - predicted "default"
      but the borrower would have repaid. Lost business opportunity.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    class_names : dict, optional
        Mapping from class labels to names for display.
        E.g., ``{0: "no_default", 1: "default"}``.
        If None, uses ``{0: "class_0", 1: "class_1"}``.

    Returns
    -------
    result : dict
        Dictionary with:
            - n_si: Total SI count
            - si_rate: SI / total samples
            - by_predicted_class: Dict mapping predicted class to count
            - by_true_class: Dict mapping true class to count
            - confusion: Dict with FP/FN breakdown
                - false_positive: Predicted 1, true 0 (false alarm)
                - false_negative: Predicted 0, true 1 (missed detection)
            - proportions: Same breakdown as proportions of total SI

    See Also
    --------
    outcome_summary : General outcome statistics.
    categorize_outcomes : Categorize all prediction sets.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 0, 1, 1, 0]
    >>> result = si_error_analysis(prediction_sets, y_true)
    >>> result['n_si']
    2
    >>> result['confusion']
    {'false_positive': 1, 'false_negative': 1}

    Notes
    -----
    For P2P lending applications:

    - High false_negative rate (predicting 0 when true is 1) means approving
      loans that will default - this leads to financial losses.
    - High false_positive rate (predicting 1 when true is 0) means rejecting
      good borrowers - this leads to lost revenue opportunities.

    The relative cost of these errors depends on the business context:

    - If default losses >> lost revenue: Focus on reducing false_negatives
    - If customer acquisition is critical: Balance both error types
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    # Identify SI cases
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)
    si_mask = outcomes == "SI"
    n_si = int(np.sum(si_mask))

    if n_si == 0:
        return {
            "n_si": 0,
            "si_rate": 0.0,
            "by_predicted_class": {0: 0, 1: 0},
            "by_true_class": {0: 0, 1: 0},
            "confusion": {"false_positive": 0, "false_negative": 0},
            "proportions": {
                "by_predicted_class": {0: 0.0, 1: 0.0},
                "by_true_class": {0: 0.0, 1: 0.0},
            },
            "class_names": class_names,
        }

    # Extract predicted class for SI cases (the single element in the set)
    y_pred_si = np.array([next(iter(prediction_sets[i])) for i in range(n_samples) if si_mask[i]])
    y_true_si = y_true[si_mask]

    # Count by predicted class
    by_predicted = {
        0: int(np.sum(y_pred_si == 0)),
        1: int(np.sum(y_pred_si == 1)),
    }

    # Count by true class
    by_true = {
        0: int(np.sum(y_true_si == 0)),
        1: int(np.sum(y_true_si == 1)),
    }

    # Confusion breakdown
    # False positive: predicted 1 (positive/default), true 0 (negative/no-default)
    # False negative: predicted 0 (negative/no-default), true 1 (positive/default)
    false_positive = int(np.sum((y_pred_si == 1) & (y_true_si == 0)))
    false_negative = int(np.sum((y_pred_si == 0) & (y_true_si == 1)))

    # Proportions
    prop_by_predicted = {
        0: by_predicted[0] / n_si if n_si > 0 else 0.0,
        1: by_predicted[1] / n_si if n_si > 0 else 0.0,
    }
    prop_by_true = {
        0: by_true[0] / n_si if n_si > 0 else 0.0,
        1: by_true[1] / n_si if n_si > 0 else 0.0,
    }

    return {
        "n_si": n_si,
        "si_rate": n_si / n_samples if n_samples > 0 else 0.0,
        "by_predicted_class": by_predicted,
        "by_true_class": by_true,
        "confusion": {
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
        "proportions": {
            "by_predicted_class": prop_by_predicted,
            "by_true_class": prop_by_true,
        },
        "class_names": class_names,
    }


def si_error_report(
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    class_names: dict = None,
    digits: int = 2,
) -> str:
    """
    Generate a text report of SI (Single Incorrect) error analysis.

    Similar to sklearn's classification_report, this provides a formatted
    summary of SI errors broken down by predicted vs true class.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    class_names : dict, optional
        Mapping from class labels to names.
        E.g., ``{0: "approve", 1: "reject"}``.

    digits : int, default=2
        Number of decimal places for proportions.

    Returns
    -------
    report : str
        Formatted text report.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 0, 1, 1, 0]
    >>> print(si_error_report(prediction_sets, y_true,
    ...                       class_names={0: "approve", 1: "reject"}))
    SI Error Analysis
    =================
    Total SI errors: 2 (40.0% of samples)
    <BLANKLINE>
    By predicted class:
      Predicted approve: 1 (50.0%)
      Predicted reject:  1 (50.0%)
    <BLANKLINE>
    Confusion breakdown:
      False approvals (pred=approve, true=reject): 1 (50.0%)
      False rejections (pred=reject, true=approve): 1 (50.0%)
    """
    analysis = si_error_analysis(prediction_sets, y_true, class_names=class_names)

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    len(prediction_sets)
    n_si = analysis["n_si"]

    lines = [
        "SI Error Analysis",
        "=================",
        f"Total SI errors: {n_si} ({analysis['si_rate']:.{digits}%} of samples)",
        "",
    ]

    if n_si == 0:
        lines.append("No SI errors found.")
        return "\n".join(lines)

    # By predicted class
    lines.append("By predicted class:")
    for cls in [0, 1]:
        count = analysis["by_predicted_class"][cls]
        prop = analysis["proportions"]["by_predicted_class"][cls]
        name = class_names.get(cls, f"class_{cls}")
        lines.append(f"  Predicted {name}: {count} ({prop:.{digits}%})")

    lines.append("")

    # Confusion breakdown with domain-specific names
    lines.append("Confusion breakdown:")
    fp = analysis["confusion"]["false_positive"]
    fn = analysis["confusion"]["false_negative"]
    fp_prop = fp / n_si if n_si > 0 else 0.0
    fn_prop = fn / n_si if n_si > 0 else 0.0

    name_0 = class_names.get(0, "class_0")
    name_1 = class_names.get(1, "class_1")

    lines.append(f"  False {name_0}s (pred={name_0}, true={name_1}): {fn} ({fn_prop:.{digits}%})")
    lines.append(f"  False {name_1}s (pred={name_1}, true={name_0}): {fp} ({fp_prop:.{digits}%})")

    return "\n".join(lines)


# =============================================================================
# Singleton Confusion Matrix Analysis
# =============================================================================


def singleton_confusion_matrix(
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    class_names: dict = None,
) -> dict:
    """
    Compute confusion matrix for singleton (one-set) predictions only.

    This function analyzes only the samples where the conformal predictor
    made a confident decision (prediction set with exactly one class).
    It breaks down SC (Single Correct) and SI (Single Incorrect) outcomes
    into the standard confusion matrix components.

    For binary classification (e.g., credit scoring):

    - **TN (True Negative)**: Predicted 0, true 0 → Correct approval
    - **FP (False Positive)**: Predicted 1, true 0 → Wrong rejection
    - **FN (False Negative)**: Predicted 0, true 1 → Wrong approval (costly!)
    - **TP (True Positive)**: Predicted 1, true 1 → Correct rejection

    Note: SC = TN + TP (singleton correct), SI = FN + FP (singleton incorrect)

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    class_names : dict, optional
        Mapping from class labels to names for display.
        E.g., ``{0: "no_default", 1: "default"}``.
        If None, uses ``{0: "class_0", 1: "class_1"}``.

    Returns
    -------
    result : dict
        Dictionary with:
            - matrix: ndarray of shape (2, 2), confusion matrix [[TN, FP], [FN, TP]]
            - counts: dict with TN, FP, FN, TP counts
            - n_singletons: total number of singleton predictions
            - n_sc: count of Single Correct (TN + TP)
            - n_si: count of Single Incorrect (FN + FP)
            - metrics: dict with derived metrics:
                - precision_class_0: TN / (TN + FN) - precision for predicting class 0
                - precision_class_1: TP / (TP + FP) - precision for predicting class 1
                - sc_composition: dict with TN/SC and TP/SC proportions
                - si_composition: dict with FN/SI and FP/SI proportions
            - class_names: the class names used

    See Also
    --------
    si_error_analysis : Detailed analysis of SI (incorrect) outcomes only.
    outcome_summary : General outcome statistics.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 0, 1, 1, 0]
    >>> result = singleton_confusion_matrix(prediction_sets, y_true)
    >>> result['counts']
    {'TN': 1, 'FP': 1, 'FN': 1, 'TP': 1}
    >>> result['n_sc']
    2
    >>> result['n_si']
    2

    Notes
    -----
    For P2P lending applications:

    - **High TN proportion in SC** means the model is confident mainly when
      approving good borrowers (low-risk decisions).
    - **High TP proportion in SC** means the model is confident mainly when
      rejecting defaulters (catching bad loans).
    - **High FN in SI** (false approvals) is typically the costliest error
      as it leads to defaults.
    - **High FP in SI** (false rejections) means lost business opportunities.

    The ratio TN/TP within SC reveals whether model confidence is skewed
    toward one class, which may indicate calibration issues or class imbalance.
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    # Identify singleton predictions
    singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
    n_singletons = int(np.sum(singleton_mask))

    if n_singletons == 0:
        return {
            "matrix": np.array([[0, 0], [0, 0]]),
            "counts": {"TN": 0, "FP": 0, "FN": 0, "TP": 0},
            "n_singletons": 0,
            "n_sc": 0,
            "n_si": 0,
            "metrics": {
                "precision_class_0": np.nan,
                "precision_class_1": np.nan,
                "sc_composition": {"TN_ratio": np.nan, "TP_ratio": np.nan},
                "si_composition": {"FN_ratio": np.nan, "FP_ratio": np.nan},
            },
            "class_names": class_names,
        }

    # Extract predictions and true labels for singletons
    y_pred_singleton = np.array([next(iter(prediction_sets[i])) for i in range(n_samples) if singleton_mask[i]])
    y_true_singleton = y_true[singleton_mask]

    # Compute confusion matrix components
    # TN: pred=0, true=0
    TN = int(np.sum((y_pred_singleton == 0) & (y_true_singleton == 0)))
    # FP: pred=1, true=0
    FP = int(np.sum((y_pred_singleton == 1) & (y_true_singleton == 0)))
    # FN: pred=0, true=1
    FN = int(np.sum((y_pred_singleton == 0) & (y_true_singleton == 1)))
    # TP: pred=1, true=1
    TP = int(np.sum((y_pred_singleton == 1) & (y_true_singleton == 1)))

    # Verify counts
    n_sc = TN + TP  # Singleton Correct
    n_si = FN + FP  # Singleton Incorrect

    # Build confusion matrix (standard sklearn format)
    matrix = np.array([[TN, FP], [FN, TP]])

    # Compute metrics
    # Precision for class 0: of all predicted 0, how many are correct
    pred_0_count = TN + FN
    precision_class_0 = TN / pred_0_count if pred_0_count > 0 else np.nan

    # Precision for class 1: of all predicted 1, how many are correct
    pred_1_count = TP + FP
    precision_class_1 = TP / pred_1_count if pred_1_count > 0 else np.nan

    # SC composition: how SC is distributed between TN and TP
    sc_composition = {
        "TN_ratio": TN / n_sc if n_sc > 0 else np.nan,
        "TP_ratio": TP / n_sc if n_sc > 0 else np.nan,
    }

    # SI composition: how SI is distributed between FN and FP
    si_composition = {
        "FN_ratio": FN / n_si if n_si > 0 else np.nan,
        "FP_ratio": FP / n_si if n_si > 0 else np.nan,
    }

    return {
        "matrix": matrix,
        "counts": {"TN": TN, "FP": FP, "FN": FN, "TP": TP},
        "n_singletons": n_singletons,
        "n_sc": n_sc,
        "n_si": n_si,
        "metrics": {
            "precision_class_0": precision_class_0,
            "precision_class_1": precision_class_1,
            "sc_composition": sc_composition,
            "si_composition": si_composition,
        },
        "class_names": class_names,
    }


def singleton_confusion_report(
    prediction_sets: list,
    y_true: np.ndarray,
    *,
    class_names: dict = None,
    digits: int = 2,
) -> str:
    """
    Generate a text report of singleton prediction confusion matrix.

    Similar to sklearn's classification_report, this provides a formatted
    summary of the confusion matrix for singleton (confident) predictions.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    class_names : dict, optional
        Mapping from class labels to names.
        E.g., ``{0: "approve", 1: "reject"}``.

    digits : int, default=2
        Number of decimal places for proportions.

    Returns
    -------
    report : str
        Formatted text report.

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0}, {1}, {0, 1}]
    >>> y_true = [0, 0, 1, 1, 0]
    >>> print(singleton_confusion_report(prediction_sets, y_true,
    ...                                  class_names={0: "approve", 1: "reject"}))
    Singleton Prediction Analysis
    =============================
    Total singletons: 4 (80.0% of samples)
    <BLANKLINE>
    Confusion Matrix (singleton predictions only):
                      pred=approve  pred=reject
      true=approve            1            1
      true=reject             1            1
    <BLANKLINE>
    SC (Correct):  2 (50.0% of singletons)
      - True approves (TN): 1 (50.0% of SC)
      - True rejects (TP):  1 (50.0% of SC)
    <BLANKLINE>
    SI (Incorrect): 2 (50.0% of singletons)
      - False approves (FN): 1 (50.0% of SI) [COSTLY]
      - False rejects (FP):  1 (50.0% of SI)
    """
    result = singleton_confusion_matrix(prediction_sets, y_true, class_names=class_names)

    if class_names is None:
        class_names = {0: "class_0", 1: "class_1"}

    n_samples = len(prediction_sets)
    n_sing = result["n_singletons"]
    counts = result["counts"]
    n_sc = result["n_sc"]
    n_si = result["n_si"]
    metrics = result["metrics"]

    name_0 = class_names.get(0, "class_0")
    name_1 = class_names.get(1, "class_1")

    lines = [
        "Singleton Prediction Analysis",
        "=============================",
        f"Total singletons: {n_sing} ({n_sing / n_samples:.{digits}%} of samples)",
        "",
    ]

    if n_sing == 0:
        lines.append("No singleton predictions found.")
        return "\n".join(lines)

    # Confusion matrix display
    lines.append("Confusion Matrix (singleton predictions only):")
    col_width = max(len(f"pred={name_0}"), len(f"pred={name_1}")) + 2
    header = f"{'':>{col_width}}  pred={name_0}  pred={name_1}"
    lines.append(header)
    lines.append(
        f"  true={name_0}  {counts['TN']:>{len(f'pred={name_0}') - 2}}  {counts['FP']:>{len(f'pred={name_1}') - 2}}"
    )
    lines.append(
        f"  true={name_1}  {counts['FN']:>{len(f'pred={name_0}') - 2}}  {counts['TP']:>{len(f'pred={name_1}') - 2}}"
    )
    lines.append("")

    # SC breakdown
    sc_pct = n_sc / n_sing if n_sing > 0 else 0
    lines.append(f"SC (Correct):  {n_sc} ({sc_pct:.{digits}%} of singletons)")
    if n_sc > 0:
        tn_ratio = metrics["sc_composition"]["TN_ratio"]
        tp_ratio = metrics["sc_composition"]["TP_ratio"]
        lines.append(f"  - True {name_0}s (TN): {counts['TN']} ({tn_ratio:.{digits}%} of SC)")
        lines.append(f"  - True {name_1}s (TP):  {counts['TP']} ({tp_ratio:.{digits}%} of SC)")
    lines.append("")

    # SI breakdown
    si_pct = n_si / n_sing if n_sing > 0 else 0
    lines.append(f"SI (Incorrect): {n_si} ({si_pct:.{digits}%} of singletons)")
    if n_si > 0:
        fn_ratio = metrics["si_composition"]["FN_ratio"]
        fp_ratio = metrics["si_composition"]["FP_ratio"]
        lines.append(f"  - False {name_0}s (FN): {counts['FN']} ({fn_ratio:.{digits}%} of SI) [COSTLY]")
        lines.append(f"  - False {name_1}s (FP):  {counts['FP']} ({fp_ratio:.{digits}%} of SI)")

    return "\n".join(lines)
