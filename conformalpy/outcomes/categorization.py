"""
Outcome categorization for conformal prediction sets.

This module categorizes conformal prediction sets into interpretable outcomes
for binary classification problems:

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

These outcomes are fundamental for:
1. Understanding where the model is confident vs uncertain
2. Identifying failure modes (SI cases)
3. Building operational frameworks with decision zones
4. Computing Partial Dependence Plots (PDPs) of uncertainty
"""

from enum import Enum
from typing import Literal, Union

import numpy as np


class Outcome(str, Enum):
    """
    Enumeration of conformal prediction outcomes for binary classification.

    Attributes
    ----------
    SC : str
        Single Correct - singleton set with correct class
    SI : str
        Single Incorrect - singleton set with wrong class
    TS0 : str
        Two-Set with true label 0 - uncertain, actual negative
    TS1 : str
        Two-Set with true label 1 - uncertain, actual positive
    EMPTY : str
        Empty prediction set
    """

    SC = "SC"
    SI = "SI"
    TS0 = "TS0"
    TS1 = "TS1"
    EMPTY = "Empty"


# Type alias for outcome values
OutcomeType = Literal["SC", "SI", "TS0", "TS1", "Empty"]


def categorize_outcomes(
    prediction_sets: list,
    y_true: np.ndarray,
    return_type: Literal["array", "enum"] = "array",
) -> np.ndarray:
    """
    Categorize each prediction set into one of five outcomes.

    For binary classification, this function assigns each prediction set
    to one of: SC (Single Correct), SI (Single Incorrect), TS0 (Two-Set
    with true=0), TS1 (Two-Set with true=1), or Empty.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample. Each element should be
        a set or list containing the predicted class labels.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    return_type : {"array", "enum"}, default="array"
        If "array", returns string labels. If "enum", returns Outcome enum values.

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

    Notes
    -----
    The outcomes have the following interpretation:

    - **SC** indicates the model made a confident, correct prediction
    - **SI** indicates a confident but wrong prediction (failure mode)
    - **TS0/TS1** indicate uncertainty - the model hedged by including both classes
    - **Empty** can occur with hinge nonconformity when no class meets the threshold

    For operational frameworks:
    - High SC rate → good for automatic decisions
    - High SI rate → model needs improvement or recalibration
    - High TS rate → consider manual review for these cases
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    if len(y_true) != n_samples:
        raise ValueError(
            f"Length mismatch: prediction_sets has {n_samples} elements, "
            f"y_true has {len(y_true)} elements"
        )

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
        elif size == 2:
            if y == 0:
                outcomes[i] = Outcome.TS0 if return_type == "enum" else "TS0"
            else:
                outcomes[i] = Outcome.TS1 if return_type == "enum" else "TS1"
        else:
            # For multiclass (>2 classes), treat as uncertain
            # This shouldn't happen in binary classification
            if y == 0:
                outcomes[i] = Outcome.TS0 if return_type == "enum" else "TS0"
            else:
                outcomes[i] = Outcome.TS1 if return_type == "enum" else "TS1"

    if return_type == "array":
        return outcomes.astype(str)

    return outcomes


def categorize_outcomes_vectorized(
    prediction_sets: list,
    y_true: np.ndarray,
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
        True binary labels (0 or 1).

    Returns
    -------
    outcomes : ndarray of shape (n_samples,)
        Array of outcome labels (strings).

    See Also
    --------
    categorize_outcomes : Non-vectorized version with enum support.
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)

    # Compute set sizes and containment
    sizes = np.array([len(pset) for pset in prediction_sets])
    contains_true = np.array([
        y in (set(pset) if not isinstance(pset, set) else pset)
        for y, pset in zip(y_true, prediction_sets)
    ])

    # Initialize outcomes array
    outcomes = np.empty(n_samples, dtype="<U5")

    # Classify based on size and correctness
    empty_mask = sizes == 0
    singleton_mask = sizes == 1
    twoset_mask = sizes >= 2

    # Empty sets
    outcomes[empty_mask] = "Empty"

    # Singleton sets
    outcomes[singleton_mask & contains_true] = "SC"
    outcomes[singleton_mask & ~contains_true] = "SI"

    # Two-set (or larger)
    outcomes[twoset_mask & (y_true == 0)] = "TS0"
    outcomes[twoset_mask & (y_true == 1)] = "TS1"

    return outcomes


def outcome_counts(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict[str, int]:
    """
    Count the number of samples in each outcome category.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    Returns
    -------
    counts : dict
        Dictionary mapping outcome names to counts.
        Keys are: "SC", "SI", "TS0", "TS1", "Empty"

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> outcome_counts(prediction_sets, y_true)
    {'SC': 2, 'SI': 1, 'TS0': 1, 'TS1': 1, 'Empty': 0}
    """
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)
    unique, counts = np.unique(outcomes, return_counts=True)
    count_dict = dict(zip(unique, counts))

    # Ensure all outcomes are present
    all_outcomes = ["SC", "SI", "TS0", "TS1", "Empty"]
    return {outcome: count_dict.get(outcome, 0) for outcome in all_outcomes}


def outcome_proportions(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict[str, float]:
    """
    Compute the proportion of samples in each outcome category.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    Returns
    -------
    proportions : dict
        Dictionary mapping outcome names to proportions (0 to 1).
        Keys are: "SC", "SI", "TS0", "TS1", "Empty"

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
    counts = outcome_counts(prediction_sets, y_true)
    total = sum(counts.values())

    if total == 0:
        return {outcome: 0.0 for outcome in counts}

    return {outcome: count / total for outcome, count in counts.items()}


def outcome_indicators(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute binary indicator arrays for each outcome.

    This is useful for computing outcome-specific statistics, such as
    outcome rates across bins of a feature (for PDPs).

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    Returns
    -------
    indicators : dict
        Dictionary mapping outcome names to boolean arrays.
        Each array has shape (n_samples,) with True where the sample
        belongs to that outcome.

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
    outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

    return {
        "SC": outcomes == "SC",
        "SI": outcomes == "SI",
        "TS0": outcomes == "TS0",
        "TS1": outcomes == "TS1",
        "Empty": outcomes == "Empty",
    }


def outcome_summary(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict:
    """
    Compute a comprehensive summary of outcome statistics.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    Returns
    -------
    summary : dict
        Dictionary with:
            - n_samples: Total number of samples
            - counts: Count per outcome
            - proportions: Proportion per outcome
            - confidence_rate: Proportion of singleton sets (SC + SI)
            - uncertainty_rate: Proportion of two-sets (TS0 + TS1)
            - accuracy_when_confident: SC / (SC + SI) - accuracy among confident predictions
            - coverage: Proportion where true label is in set (SC + TS0 + TS1) / total

    Examples
    --------
    >>> prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, {0}]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> summary = outcome_summary(prediction_sets, y_true)
    >>> print(f"Confidence rate: {summary['confidence_rate']:.1%}")
    Confidence rate: 60.0%
    """
    counts = outcome_counts(prediction_sets, y_true)
    proportions = outcome_proportions(prediction_sets, y_true)
    n_samples = sum(counts.values())

    # Derived metrics
    confident_count = counts["SC"] + counts["SI"]
    uncertain_count = counts["TS0"] + counts["TS1"]

    confidence_rate = confident_count / n_samples if n_samples > 0 else 0.0
    uncertainty_rate = uncertain_count / n_samples if n_samples > 0 else 0.0

    # Accuracy when confident (excluding empty and uncertain)
    accuracy_when_confident = (
        counts["SC"] / confident_count if confident_count > 0 else np.nan
    )

    # Coverage (true label in prediction set)
    covered_count = counts["SC"] + counts["TS0"] + counts["TS1"]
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
) -> np.ndarray:
    """
    Get a boolean mask for samples belonging to specified outcomes.

    Parameters
    ----------
    prediction_sets : list of sets or lists
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).

    outcomes : str or list of str
        Outcome(s) to select. Can be a single outcome like "SC" or
        a list like ["TS0", "TS1"].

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

    indicators = outcome_indicators(prediction_sets, y_true)

    mask = np.zeros(len(prediction_sets), dtype=bool)
    for outcome in outcomes:
        if outcome not in indicators:
            raise ValueError(
                f"Unknown outcome '{outcome}'. "
                f"Valid outcomes are: SC, SI, TS0, TS1, Empty"
            )
        mask |= indicators[outcome]

    return mask
