"""
Comparison metrics for prediction sets from different methods.

This module provides functions to compare prediction sets from
different conformal prediction methods:

- :func:`compare_prediction_methods`: Symmetric comparison of two methods
"""

from collections import defaultdict


def compare_prediction_methods(method_a_sets, method_b_sets):
    """
    Compare two arrays of prediction sets from different conformal methods.

    This function computes symmetric comparison metrics between prediction
    sets from two different methods. It's useful for understanding how
    different calibration strategies or nonconformity functions affect
    the resulting prediction sets.

    Parameters
    ----------
    method_a_sets : list of sets or lists
        Prediction sets from method A. Each element can be a set or list
        like {}, {0}, {1}, {0, 1}.

    method_b_sets : list of sets or lists
        Prediction sets from method B (same format as method_a_sets).

    Returns
    -------
    dict
        Dictionary containing comparison metrics:

        - total_samples : int
            Total number of samples compared.
        - exact_agreements : int
            Number of samples where both methods produced identical sets.
        - partial_agreements : int
            Number of samples where sets overlap but aren't identical.
        - complete_disagreements : int
            Number of samples where sets have no overlap.
        - exact_agreement_pct : float
            Percentage of exact agreements.
        - partial_agreement_pct : float
            Percentage of partial agreements.
        - complete_disagreement_pct : float
            Percentage of complete disagreements.
        - agreement_rates : dict
            For each class (0, 1): counts of both_present and both_absent.
        - disagreement_types : dict
            For each class: counts of a_only and b_only.
        - set_size_distribution : dict
            Set size distribution for each method.
        - specific_disagreements : list
            Detailed info on first disagreements (for debugging).

    Raises
    ------
    ValueError
        If the two methods have different numbers of predictions.

    Examples
    --------
    >>> method_a = [{0}, {0, 1}, {1}]
    >>> method_b = [{0}, {0}, {1}]
    >>> result = compare_prediction_methods(method_a, method_b)
    >>> result['exact_agreements']
    2
    >>> result['exact_agreement_pct']
    66.66666666666667

    Notes
    -----
    This comparison is useful for:

    1. Comparing Mondrian vs. standard conformal prediction
    2. Evaluating different nonconformity functions (hinge vs. APS vs. RAPS)
    3. Assessing the effect of different calibration set sizes
    """
    if len(method_a_sets) != len(method_b_sets):
        raise ValueError("Both methods must have the same number of predictions")

    # Convert all inputs to sets for consistent comparison
    method_a_sets = [
        set(pred) if not isinstance(pred, set) else pred for pred in method_a_sets
    ]
    method_b_sets = [
        set(pred) if not isinstance(pred, set) else pred for pred in method_b_sets
    ]

    metrics = {
        "total_samples": len(method_a_sets),
        "exact_agreements": 0,
        "partial_agreements": 0,
        "complete_disagreements": 0,
        "agreement_rates": {
            0: {"both_present": 0, "both_absent": 0},
            1: {"both_present": 0, "both_absent": 0},
        },
        "disagreement_types": {
            0: {"a_only": 0, "b_only": 0},
            1: {"a_only": 0, "b_only": 0},
        },
        "set_size_distribution": {
            "method_a": defaultdict(int),
            "method_b": defaultdict(int),
        },
        "specific_disagreements": [],
    }

    for i, (a_set, b_set) in enumerate(zip(method_a_sets, method_b_sets)):
        # Record set sizes
        metrics["set_size_distribution"]["method_a"][len(a_set)] += 1
        metrics["set_size_distribution"]["method_b"][len(b_set)] += 1

        # Check exact agreement
        if a_set == b_set:
            metrics["exact_agreements"] += 1
        # Check partial agreement (some overlap)
        elif a_set & b_set:
            metrics["partial_agreements"] += 1
        else:
            metrics["complete_disagreements"] += 1

        # Element-wise agreement analysis
        for element in [0, 1]:
            in_a = element in a_set
            in_b = element in b_set

            if in_a and in_b:
                metrics["agreement_rates"][element]["both_present"] += 1
            elif not in_a and not in_b:
                metrics["agreement_rates"][element]["both_absent"] += 1
            elif in_a and not in_b:
                metrics["disagreement_types"][element]["a_only"] += 1
            else:  # in_b and not in_a
                metrics["disagreement_types"][element]["b_only"] += 1

        # Record specific disagreements (limit to first 100 for efficiency)
        if a_set != b_set and len(metrics["specific_disagreements"]) < 100:
            metrics["specific_disagreements"].append(
                {
                    "index": i,
                    "method_a": a_set,
                    "method_b": b_set,
                    "a_not_b": a_set - b_set,
                    "b_not_a": b_set - a_set,
                    "common_elements": a_set & b_set,
                }
            )

    # Calculate percentages
    total = metrics["total_samples"]
    metrics["exact_agreement_pct"] = (
        metrics["exact_agreements"] / total * 100 if total else 0
    )
    metrics["partial_agreement_pct"] = (
        metrics["partial_agreements"] / total * 100 if total else 0
    )
    metrics["complete_disagreement_pct"] = (
        metrics["complete_disagreements"] / total * 100 if total else 0
    )

    return metrics
