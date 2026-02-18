"""
Counterfactual value analysis for conformal prediction.

This module provides tools to quantify the operational value of using
conformal prediction compared to standard point prediction automation:

**Scenario Computation:**
- :func:`compute_baseline_scenario`: Full automation without CP
- :func:`compute_cp_perfect_review_scenario`: CP with perfect human review
- :func:`compute_cp_realistic_review_scenario`: CP with realistic human review

**Value Analysis:**
- :func:`compute_cp_value_analysis`: Compare all scenarios
- :func:`compute_human_accuracy_sensitivity`: Sensitivity to reviewer accuracy
- :func:`compute_breakeven_accuracy`: Minimum reviewer accuracy for CP value

**Visualization:**
- :func:`plot_cp_value_comparison`: Bar chart comparing scenarios
- :func:`plot_human_accuracy_sensitivity`: Sensitivity curve

The core question answered: "What is the value of using conformal prediction
in an operational setting compared to automating all decisions?"
"""

from dataclasses import dataclass, field

import numpy as np

from .impact import CostMatrix


@dataclass
class CPValueScenario:
    """
    Results from a single conformal prediction value scenario.

    Attributes
    ----------
    name : str
        Descriptive name for the scenario.
    automation_rate : float
        Proportion of decisions made automatically (0 to 1).
    accuracy : float
        Overall accuracy of all decisions (automated + reviewed).
    fn_count : int
        Number of false negative errors (approved defaults).
    fp_count : int
        Number of false positive errors (rejected good loans).
    total_cost : float
        Total cost of all decisions.
    cost_per_sample : float
        Average cost per sample.
    cost_breakdown : dict
        Breakdown of costs by type (TN, FP, FN, TP, review).

    Examples
    --------
    >>> scenario = CPValueScenario(
    ...     name="Baseline",
    ...     automation_rate=1.0,
    ...     accuracy=0.85,
    ...     fn_count=50,
    ...     fp_count=30,
    ...     total_cost=50000,
    ...     cost_per_sample=50,
    ...     cost_breakdown={"fn_cost": 45000, "fp_cost": 5000}
    ... )
    """

    name: str
    automation_rate: float
    accuracy: float
    fn_count: int
    fp_count: int
    total_cost: float
    cost_per_sample: float
    cost_breakdown: dict = field(default_factory=dict)


def compute_baseline_scenario(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
) -> CPValueScenario:
    """
    Compute Scenario 1: Full automation without conformal prediction.

    All predictions are automated using point predictions from the model.
    This represents the baseline cost without uncertainty quantification.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Point predictions from the model.
    costs : CostMatrix
        Cost matrix for different outcomes.

    Returns
    -------
    scenario : CPValueScenario
        Scenario results with all metrics.

    See Also
    --------
    compute_cp_perfect_review_scenario : CP with perfect human review.
    compute_cp_realistic_review_scenario : CP with realistic human review.

    Examples
    --------
    >>> from conformalpy.framework import CostMatrix
    >>> costs = CostMatrix(
    ...     true_negative_cost=0,
    ...     false_negative_cost=1000,  # Cost of approved default
    ...     false_positive_cost=100,   # Opportunity cost
    ... )
    >>> y_true = np.array([0, 0, 1, 1, 0])
    >>> y_pred = np.array([0, 1, 0, 1, 0])
    >>> scenario = compute_baseline_scenario(y_true, y_pred, costs)
    >>> scenario.automation_rate
    1.0
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_samples = len(y_true)

    # Compute confusion matrix components
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))

    # Compute costs
    tn_cost = tn * costs.true_negative_cost
    fp_cost = fp * costs.false_positive_cost
    fn_cost = fn * costs.false_negative_cost
    tp_cost = tp * costs.true_positive_cost

    total_cost = tn_cost + fp_cost + fn_cost + tp_cost
    accuracy = (tn + tp) / n_samples if n_samples > 0 else 0.0

    return CPValueScenario(
        name="Baseline (Full Automation)",
        automation_rate=1.0,
        accuracy=accuracy,
        fn_count=fn,
        fp_count=fp,
        total_cost=total_cost,
        cost_per_sample=total_cost / n_samples if n_samples > 0 else 0.0,
        cost_breakdown={
            "tn_cost": tn_cost,
            "fp_cost": fp_cost,
            "fn_cost": fn_cost,
            "tp_cost": tp_cost,
            "review_cost": 0.0,
            "tn_count": tn,
            "fp_count": fp,
            "fn_count": fn,
            "tp_count": tp,
        },
    )


def compute_cp_perfect_review_scenario(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
) -> CPValueScenario:
    """
    Compute Scenario 2: CP with perfect human review.

    Singleton predictions are automated, two-set predictions are reviewed
    by humans who make perfect decisions (100% accuracy on reviewed cases).

    This represents the upper bound of CP value - the best possible outcome
    if human reviewers never make mistakes.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Point predictions from the model.
    costs : CostMatrix
        Cost matrix for different outcomes.

    Returns
    -------
    scenario : CPValueScenario
        Scenario results with all metrics.

    Notes
    -----
    For two-set predictions, the human reviewer sees both classes in the
    prediction set and makes the correct decision (y_true). This means:
    - No FN or FP errors occur in reviewed cases
    - Only singleton predictions can have errors (SI outcomes)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_samples = len(prediction_sets)

    # Identify singletons and two-sets
    singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
    twoset_mask = np.array([len(ps) == 2 for ps in prediction_sets])
    empty_mask = np.array([len(ps) == 0 for ps in prediction_sets])

    n_singletons = int(np.sum(singleton_mask))
    n_twosets = int(np.sum(twoset_mask))

    # Extract predicted class for singletons
    y_pred_singleton = np.zeros(n_samples, dtype=int)
    for i, ps in enumerate(prediction_sets):
        if len(ps) == 1:
            y_pred_singleton[i] = next(iter(ps))
        else:
            y_pred_singleton[i] = y_pred[i]  # Use point prediction for non-singletons

    # Singleton decisions (automated)
    tn_auto = int(np.sum((y_pred_singleton == 0) & (y_true == 0) & singleton_mask))
    fp_auto = int(np.sum((y_pred_singleton == 1) & (y_true == 0) & singleton_mask))
    fn_auto = int(np.sum((y_pred_singleton == 0) & (y_true == 1) & singleton_mask))
    tp_auto = int(np.sum((y_pred_singleton == 1) & (y_true == 1) & singleton_mask))

    # Two-set decisions (perfect human review - all correct)
    tn_review = int(np.sum((y_true == 0) & twoset_mask))
    tp_review = int(np.sum((y_true == 1) & twoset_mask))

    # Empty sets - treat as needing review, assume perfect decision
    tn_empty = int(np.sum((y_true == 0) & empty_mask))
    tp_empty = int(np.sum((y_true == 1) & empty_mask))

    # Total counts
    tn_total = tn_auto + tn_review + tn_empty
    tp_total = tp_auto + tp_review + tp_empty
    fn_total = fn_auto  # Only from automated singletons
    fp_total = fp_auto  # Only from automated singletons

    # Compute costs
    tn_cost = tn_total * costs.true_negative_cost
    fp_cost = fp_total * costs.false_positive_cost
    fn_cost = fn_total * costs.false_negative_cost
    tp_cost = tp_total * costs.true_positive_cost
    review_cost = (n_twosets + int(np.sum(empty_mask))) * costs.manual_review_cost

    total_cost = tn_cost + fp_cost + fn_cost + tp_cost + review_cost
    accuracy = (tn_total + tp_total) / n_samples if n_samples > 0 else 0.0
    automation_rate = n_singletons / n_samples if n_samples > 0 else 0.0

    return CPValueScenario(
        name="CP + Perfect Review",
        automation_rate=automation_rate,
        accuracy=accuracy,
        fn_count=fn_total,
        fp_count=fp_total,
        total_cost=total_cost,
        cost_per_sample=total_cost / n_samples if n_samples > 0 else 0.0,
        cost_breakdown={
            "tn_cost": tn_cost,
            "fp_cost": fp_cost,
            "fn_cost": fn_cost,
            "tp_cost": tp_cost,
            "review_cost": review_cost,
            "tn_count": tn_total,
            "fp_count": fp_total,
            "fn_count": fn_total,
            "tp_count": tp_total,
            "n_reviewed": n_twosets + int(np.sum(empty_mask)),
        },
    )


def compute_cp_realistic_review_scenario(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
    *,
    human_accuracy: float = 0.85,
    review_cost_per_sample: float = None,
) -> CPValueScenario:
    """
    Compute Scenario 3: CP with realistic human review.

    Singleton predictions are automated, two-set predictions are reviewed
    by humans with a specified accuracy rate.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Point predictions from the model.
    costs : CostMatrix
        Cost matrix for different outcomes.
    human_accuracy : float, default=0.85
        Accuracy of human reviewers on two-set predictions (0 to 1).
        A value of 0.85 means reviewers correctly classify 85% of
        uncertain cases.
    review_cost_per_sample : float, optional
        Override the manual_review_cost from CostMatrix for this scenario.
        If None, uses costs.manual_review_cost.

    Returns
    -------
    scenario : CPValueScenario
        Scenario results with all metrics.

    Notes
    -----
    For two-set predictions with human_accuracy < 1.0:

    - ``human_accuracy`` fraction of cases are decided correctly
    - ``1 - human_accuracy`` fraction have errors distributed based on
      the class distribution in the reviewed cases

    The human reviewer's errors are assumed to be uniformly distributed
    across both error types (FN and FP), weighted by the class proportions
    in the reviewed cases.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_samples = len(prediction_sets)

    if review_cost_per_sample is None:
        review_cost_per_sample = costs.manual_review_cost

    # Identify singletons and two-sets
    singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
    twoset_mask = np.array([len(ps) == 2 for ps in prediction_sets])
    empty_mask = np.array([len(ps) == 0 for ps in prediction_sets])

    n_singletons = int(np.sum(singleton_mask))
    n_twosets = int(np.sum(twoset_mask))
    n_empty = int(np.sum(empty_mask))
    n_reviewed = n_twosets + n_empty

    # Extract predicted class for singletons
    y_pred_singleton = np.zeros(n_samples, dtype=int)
    for i, ps in enumerate(prediction_sets):
        if len(ps) == 1:
            y_pred_singleton[i] = next(iter(ps))
        else:
            y_pred_singleton[i] = y_pred[i]

    # Singleton decisions (automated) - same as perfect scenario
    tn_auto = int(np.sum((y_pred_singleton == 0) & (y_true == 0) & singleton_mask))
    fp_auto = int(np.sum((y_pred_singleton == 1) & (y_true == 0) & singleton_mask))
    fn_auto = int(np.sum((y_pred_singleton == 0) & (y_true == 1) & singleton_mask))
    tp_auto = int(np.sum((y_pred_singleton == 1) & (y_true == 1) & singleton_mask))

    # Two-set + empty decisions (human review with errors)
    review_mask = twoset_mask | empty_mask
    n_class0_reviewed = int(np.sum((y_true == 0) & review_mask))
    n_class1_reviewed = int(np.sum((y_true == 1) & review_mask))

    # Correct decisions by human
    tn_review_correct = n_class0_reviewed * human_accuracy
    tp_review_correct = n_class1_reviewed * human_accuracy

    # Errors by human
    # When human makes error on class 0 (true=0), they predict 1 -> FP
    fp_review = n_class0_reviewed * (1 - human_accuracy)
    # When human makes error on class 1 (true=1), they predict 0 -> FN
    fn_review = n_class1_reviewed * (1 - human_accuracy)

    # Total counts
    tn_total = tn_auto + tn_review_correct
    tp_total = tp_auto + tp_review_correct
    fn_total = fn_auto + fn_review
    fp_total = fp_auto + fp_review

    # Compute costs
    tn_cost = tn_total * costs.true_negative_cost
    fp_cost = fp_total * costs.false_positive_cost
    fn_cost = fn_total * costs.false_negative_cost
    tp_cost = tp_total * costs.true_positive_cost
    review_cost = n_reviewed * review_cost_per_sample

    total_cost = tn_cost + fp_cost + fn_cost + tp_cost + review_cost
    accuracy = (tn_total + tp_total) / n_samples if n_samples > 0 else 0.0
    automation_rate = n_singletons / n_samples if n_samples > 0 else 0.0

    return CPValueScenario(
        name=f"CP + Realistic Review ({human_accuracy:.0%})",
        automation_rate=automation_rate,
        accuracy=accuracy,
        fn_count=int(round(fn_total)),
        fp_count=int(round(fp_total)),
        total_cost=total_cost,
        cost_per_sample=total_cost / n_samples if n_samples > 0 else 0.0,
        cost_breakdown={
            "tn_cost": tn_cost,
            "fp_cost": fp_cost,
            "fn_cost": fn_cost,
            "tp_cost": tp_cost,
            "review_cost": review_cost,
            "tn_count": tn_total,
            "fp_count": fp_total,
            "fn_count": fn_total,
            "tp_count": tp_total,
            "n_reviewed": n_reviewed,
            "human_accuracy": human_accuracy,
        },
    )


def compute_cp_value_analysis(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
    *,
    human_accuracy: float = 0.85,
    review_cost_per_sample: float = None,
) -> dict:
    """
    Complete conformal prediction value analysis comparing all scenarios.

    Compares three operational scenarios:
    1. **Baseline**: Full automation without CP
    2. **CP + Perfect Review**: CP with perfect human review (upper bound)
    3. **CP + Realistic Review**: CP with realistic human accuracy

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Point predictions from the model.
    costs : CostMatrix
        Cost matrix for different outcomes.
    human_accuracy : float, default=0.85
        Accuracy of human reviewers for realistic scenario.
    review_cost_per_sample : float, optional
        Override manual review cost from CostMatrix.

    Returns
    -------
    analysis : dict
        Dictionary with:
            - scenarios: list of CPValueScenario (3 scenarios)
            - delta_cost: Cost reduction from baseline to realistic
            - delta_cost_pct: Percentage cost reduction
            - delta_cost_per_sample: Per-sample cost reduction
            - errors_avoided_fn: Reduction in FN errors
            - errors_avoided_fp: Reduction in FP errors
            - breakeven_accuracy: Minimum human accuracy for CP to be profitable
            - roi: Return on investment of using CP

    See Also
    --------
    compute_human_accuracy_sensitivity : Sensitivity to reviewer accuracy.
    compute_breakeven_accuracy : Find minimum human accuracy for value.

    Examples
    --------
    >>> from conformalpy.framework import CostMatrix
    >>> costs = CostMatrix(
    ...     false_negative_cost=1000,
    ...     false_positive_cost=100,
    ...     manual_review_cost=50,
    ... )
    >>> analysis = compute_cp_value_analysis(
    ...     prediction_sets, y_true, y_pred, costs,
    ...     human_accuracy=0.85
    ... )
    >>> print(f"Cost reduction: ${analysis['delta_cost']:.0f}")
    >>> print(f"ROI: {analysis['roi']:.1%}")
    """
    # Compute all three scenarios
    baseline = compute_baseline_scenario(y_true, y_pred, costs)
    perfect = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, costs)
    realistic = compute_cp_realistic_review_scenario(
        prediction_sets,
        y_true,
        y_pred,
        costs,
        human_accuracy=human_accuracy,
        review_cost_per_sample=review_cost_per_sample,
    )

    # Compute deltas
    delta_cost = baseline.total_cost - realistic.total_cost
    delta_cost_pct = delta_cost / baseline.total_cost if baseline.total_cost != 0 else 0
    delta_cost_per_sample = baseline.cost_per_sample - realistic.cost_per_sample

    errors_avoided_fn = baseline.fn_count - realistic.fn_count
    errors_avoided_fp = baseline.fp_count - realistic.fp_count

    # Compute ROI
    # Investment = review costs for CP scenario
    # Return = cost reduction from avoided errors
    review_cost = realistic.cost_breakdown.get("review_cost", 0)
    error_savings = errors_avoided_fn * costs.false_negative_cost + errors_avoided_fp * costs.false_positive_cost
    roi = (error_savings - review_cost) / review_cost if review_cost > 0 else np.inf

    # Compute breakeven accuracy
    breakeven = compute_breakeven_accuracy(
        prediction_sets,
        y_true,
        y_pred,
        costs,
        baseline_cost=baseline.total_cost,
        review_cost_per_sample=review_cost_per_sample,
    )

    return {
        "scenarios": [baseline, perfect, realistic],
        "baseline": baseline,
        "perfect_review": perfect,
        "realistic_review": realistic,
        "delta_cost": delta_cost,
        "delta_cost_pct": delta_cost_pct,
        "delta_cost_per_sample": delta_cost_per_sample,
        "errors_avoided_fn": errors_avoided_fn,
        "errors_avoided_fp": errors_avoided_fp,
        "breakeven_accuracy": breakeven,
        "roi": roi,
        "human_accuracy": human_accuracy,
        "n_samples": len(prediction_sets),
    }


def compute_breakeven_accuracy(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
    *,
    baseline_cost: float = None,
    review_cost_per_sample: float = None,
    tolerance: float = 0.001,
) -> float:
    """
    Compute minimum human reviewer accuracy for CP to be cost-effective.

    Finds the human accuracy at which the CP scenario cost equals the
    baseline (full automation) cost. Below this accuracy, CP is not
    cost-effective.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_pred : array-like of shape (n_samples,)
        Point predictions.
    costs : CostMatrix
        Cost matrix.
    baseline_cost : float, optional
        Pre-computed baseline total cost. If None, computed internally.
    review_cost_per_sample : float, optional
        Override manual review cost from CostMatrix.
    tolerance : float, default=0.001
        Tolerance for binary search convergence.

    Returns
    -------
    breakeven_accuracy : float
        Minimum human accuracy for CP to be profitable (0 to 1).
        Returns 0.0 if CP is always profitable.
        Returns 1.0 if CP is never profitable (even with perfect review).

    Notes
    -----
    Uses binary search to find the accuracy where:
    cost(CP + review at accuracy) = cost(baseline)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Compute baseline if not provided
    if baseline_cost is None:
        baseline = compute_baseline_scenario(y_true, y_pred, costs)
        baseline_cost = baseline.total_cost

    # Check if perfect review is still worse than baseline
    perfect = compute_cp_perfect_review_scenario(prediction_sets, y_true, y_pred, costs)
    if perfect.total_cost >= baseline_cost:
        return 1.0  # Even perfect review doesn't help

    # Check if worst review (50%) is already better
    worst = compute_cp_realistic_review_scenario(
        prediction_sets,
        y_true,
        y_pred,
        costs,
        human_accuracy=0.5,
        review_cost_per_sample=review_cost_per_sample,
    )
    if worst.total_cost <= baseline_cost:
        return 0.5  # Even 50% accuracy is profitable

    # Binary search for breakeven
    low, high = 0.5, 1.0

    while high - low > tolerance:
        mid = (low + high) / 2
        scenario = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            costs,
            human_accuracy=mid,
            review_cost_per_sample=review_cost_per_sample,
        )

        if scenario.total_cost <= baseline_cost:
            high = mid
        else:
            low = mid

    return (low + high) / 2


def compute_human_accuracy_sensitivity(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
    *,
    accuracy_range: tuple[float, float] = (0.50, 1.00),
    n_points: int = 20,
    review_cost_per_sample: float = None,
) -> dict:
    """
    Compute sensitivity of total cost to human reviewer accuracy.

    Varies the human reviewer accuracy across a range and computes
    the total cost at each point.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_pred : array-like of shape (n_samples,)
        Point predictions.
    costs : CostMatrix
        Cost matrix.
    accuracy_range : tuple, default=(0.50, 1.00)
        Range of human accuracy values to test.
    n_points : int, default=20
        Number of points in the range.
    review_cost_per_sample : float, optional
        Override manual review cost.

    Returns
    -------
    sensitivity : dict
        Dictionary with:
            - accuracy: Array of human accuracy values
            - total_cost: Array of total costs at each accuracy
            - cost_per_sample: Array of per-sample costs
            - fn_count: Array of FN counts at each accuracy
            - fp_count: Array of FP counts at each accuracy
            - baseline_cost: Baseline (full automation) cost
            - breakeven_accuracy: Accuracy where CP becomes profitable

    Examples
    --------
    >>> sensitivity = compute_human_accuracy_sensitivity(
    ...     prediction_sets, y_true, y_pred, costs
    ... )
    >>> import matplotlib.pyplot as plt
    >>> plt.plot(sensitivity['accuracy'], sensitivity['total_cost'])
    >>> plt.axhline(sensitivity['baseline_cost'], linestyle='--', label='Baseline')
    >>> plt.xlabel('Human Reviewer Accuracy')
    >>> plt.ylabel('Total Cost')
    """
    accuracies = np.linspace(accuracy_range[0], accuracy_range[1], n_points)

    total_costs = []
    costs_per_sample = []
    fn_counts = []
    fp_counts = []

    for acc in accuracies:
        scenario = compute_cp_realistic_review_scenario(
            prediction_sets,
            y_true,
            y_pred,
            costs,
            human_accuracy=acc,
            review_cost_per_sample=review_cost_per_sample,
        )
        total_costs.append(scenario.total_cost)
        costs_per_sample.append(scenario.cost_per_sample)
        fn_counts.append(scenario.fn_count)
        fp_counts.append(scenario.fp_count)

    # Compute baseline
    baseline = compute_baseline_scenario(y_true, y_pred, costs)

    # Compute breakeven
    breakeven = compute_breakeven_accuracy(
        prediction_sets,
        y_true,
        y_pred,
        costs,
        baseline_cost=baseline.total_cost,
        review_cost_per_sample=review_cost_per_sample,
    )

    return {
        "accuracy": accuracies,
        "total_cost": np.array(total_costs),
        "cost_per_sample": np.array(costs_per_sample),
        "fn_count": np.array(fn_counts),
        "fp_count": np.array(fp_counts),
        "baseline_cost": baseline.total_cost,
        "baseline_cost_per_sample": baseline.cost_per_sample,
        "breakeven_accuracy": breakeven,
    }


def cp_value_report(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    costs: CostMatrix,
    *,
    human_accuracy: float = 0.85,
    review_cost_per_sample: float = None,
    digits: int = 2,
) -> str:
    """
    Generate a text report of CP value analysis.

    Similar to sklearn's classification_report, this provides a formatted
    summary comparing the three operational scenarios.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_true : array-like
        True labels.
    y_pred : array-like
        Point predictions.
    costs : CostMatrix
        Cost matrix.
    human_accuracy : float, default=0.85
        Assumed human reviewer accuracy.
    review_cost_per_sample : float, optional
        Override manual review cost.
    digits : int, default=2
        Decimal places for percentages.

    Returns
    -------
    report : str
        Formatted text report.

    Examples
    --------
    >>> print(cp_value_report(prediction_sets, y_true, y_pred, costs))
    """
    analysis = compute_cp_value_analysis(
        prediction_sets,
        y_true,
        y_pred,
        costs,
        human_accuracy=human_accuracy,
        review_cost_per_sample=review_cost_per_sample,
    )

    lines = [
        "CP Value Analysis",
        "=================",
        f"Samples: {analysis['n_samples']}",
        f"Human reviewer accuracy: {human_accuracy:.{digits}%}",
        "",
        "Scenario Comparison:",
        "-" * 70,
        f"{'Scenario':<30} {'Auto%':>8} {'Accuracy':>10} {'FN':>6} {'FP':>6} {'Cost':>12}",
        "-" * 70,
    ]

    for scenario in analysis["scenarios"]:
        lines.append(
            f"{scenario.name:<30} "
            f"{scenario.automation_rate:>7.{digits}%} "
            f"{scenario.accuracy:>9.{digits}%} "
            f"{scenario.fn_count:>6} "
            f"{scenario.fp_count:>6} "
            f"{scenario.total_cost:>12,.0f}"
        )

    lines.extend(
        [
            "-" * 70,
            "",
            "Value of Conformal Prediction:",
            f"  Cost reduction: ${analysis['delta_cost']:,.0f} ({analysis['delta_cost_pct']:.{digits}%})",
            f"  Cost per sample reduction: ${analysis['delta_cost_per_sample']:.2f}",
            f"  FN errors avoided: {analysis['errors_avoided_fn']}",
            f"  FP errors avoided: {analysis['errors_avoided_fp']}",
            f"  Breakeven human accuracy: {analysis['breakeven_accuracy']:.{digits}%}",
        ]
    )

    if analysis["roi"] != np.inf:
        lines.append(f"  ROI: {analysis['roi']:.{digits}%}")
    else:
        lines.append("  ROI: ∞ (no review cost)")

    return "\n".join(lines)


# =============================================================================
# Visualization Functions
# =============================================================================


def plot_cp_value_comparison(
    analysis: dict,
    *,
    ax=None,
    show_breakdown: bool = True,
    figsize: tuple[float, float] = (10, 6),
    title: str = None,
):
    """
    Plot bar chart comparing CP scenarios with cost breakdown.

    Parameters
    ----------
    analysis : dict
        Output from compute_cp_value_analysis.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    show_breakdown : bool, default=True
        If True, show stacked bars with cost breakdown.
        If False, show simple bars with total cost.
    figsize : tuple, default=(10, 6)
        Figure size if creating new figure.
    title : str, optional
        Plot title. If None, uses default.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object.
    ax : matplotlib.axes.Axes
        Axes object.

    Examples
    --------
    >>> analysis = compute_cp_value_analysis(pred_sets, y_true, y_pred, costs)
    >>> fig, ax = plot_cp_value_comparison(analysis)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    scenarios = analysis["scenarios"]
    names = [s.name for s in scenarios]
    x = np.arange(len(scenarios))
    width = 0.6

    if show_breakdown:
        # Stacked bar with cost breakdown
        # Get cost components (handle both positive and negative costs)
        fn_costs = [s.cost_breakdown.get("fn_cost", 0) for s in scenarios]
        fp_costs = [s.cost_breakdown.get("fp_cost", 0) for s in scenarios]
        [s.cost_breakdown.get("tn_cost", 0) for s in scenarios]
        [s.cost_breakdown.get("tp_cost", 0) for s in scenarios]
        review_costs = [s.cost_breakdown.get("review_cost", 0) for s in scenarios]

        # Plot stacked bars
        colors = {
            "fn": "#e74c3c",  # Red for FN (costly)
            "fp": "#f39c12",  # Orange for FP
            "review": "#3498db",  # Blue for review
            "tn": "#2ecc71",  # Green for TN (often profit)
            "tp": "#27ae60",  # Darker green for TP
        }

        # Stack positive costs
        bottom = np.zeros(len(scenarios))

        if any(c > 0 for c in fn_costs):
            ax.bar(x, fn_costs, width, bottom=bottom, label="FN Cost (Defaults Approved)", color=colors["fn"])
            bottom = bottom + np.array(fn_costs)

        if any(c > 0 for c in fp_costs):
            ax.bar(x, fp_costs, width, bottom=bottom, label="FP Cost (Good Loans Rejected)", color=colors["fp"])
            bottom = bottom + np.array(fp_costs)

        if any(c > 0 for c in review_costs):
            ax.bar(x, review_costs, width, bottom=bottom, label="Review Cost", color=colors["review"])

        # Add total cost labels
        for i, scenario in enumerate(scenarios):
            ax.text(
                i,
                scenario.total_cost + max(s.total_cost for s in scenarios) * 0.02,
                f"${scenario.total_cost:,.0f}",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )

        ax.legend(loc="upper right")

    else:
        # Simple bars with total cost
        totals = [s.total_cost for s in scenarios]
        bars = ax.bar(x, totals, width, color=["#e74c3c", "#3498db", "#2ecc71"])

        # Add value labels
        for bar, total in zip(bars, totals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(totals) * 0.02,
                f"${total:,.0f}",
                ha="center",
                fontsize=10,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Total Cost ($)")

    if title is None:
        title = "CP Value Analysis: Scenario Comparison"
    ax.set_title(title)

    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    return fig, ax


def plot_human_accuracy_sensitivity(
    sensitivity: dict,
    *,
    ax=None,
    show_baseline: bool = True,
    show_breakeven: bool = True,
    figsize: tuple[float, float] = (10, 6),
    title: str = None,
):
    """
    Plot sensitivity of cost to human reviewer accuracy.

    Parameters
    ----------
    sensitivity : dict
        Output from compute_human_accuracy_sensitivity.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    show_baseline : bool, default=True
        Show horizontal line for baseline (full automation) cost.
    show_breakeven : bool, default=True
        Show vertical line at breakeven accuracy.
    figsize : tuple, default=(10, 6)
        Figure size if creating new figure.
    title : str, optional
        Plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object.
    ax : matplotlib.axes.Axes
        Axes object.

    Examples
    --------
    >>> sensitivity = compute_human_accuracy_sensitivity(
    ...     pred_sets, y_true, y_pred, costs
    ... )
    >>> fig, ax = plot_human_accuracy_sensitivity(sensitivity)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    # Plot cost curve
    ax.plot(
        sensitivity["accuracy"],
        sensitivity["total_cost"],
        "b-",
        linewidth=2,
        marker="o",
        markersize=4,
        label="CP + Review Cost",
    )

    # Baseline reference
    if show_baseline:
        ax.axhline(
            sensitivity["baseline_cost"], color="red", linestyle="--", linewidth=2, label="Baseline (Full Automation)"
        )

    # Breakeven point
    if show_breakeven and sensitivity["breakeven_accuracy"] < 1.0:
        be_acc = sensitivity["breakeven_accuracy"]
        ax.axvline(be_acc, color="green", linestyle=":", linewidth=2, label=f"Breakeven ({be_acc:.0%})")

        # Mark the intersection
        ax.plot(be_acc, sensitivity["baseline_cost"], "go", markersize=10)

    # Shade profitable region
    mask = sensitivity["total_cost"] <= sensitivity["baseline_cost"]
    if np.any(mask):
        ax.fill_between(
            sensitivity["accuracy"],
            sensitivity["total_cost"],
            sensitivity["baseline_cost"],
            where=mask,
            alpha=0.2,
            color="green",
            label="CP Value (savings)",
        )

    ax.set_xlabel("Human Reviewer Accuracy")
    ax.set_ylabel("Total Cost ($)")
    ax.set_xlim(sensitivity["accuracy"].min(), sensitivity["accuracy"].max())

    # Format x-axis as percentages
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    if title is None:
        title = "Sensitivity Analysis: Cost vs Human Reviewer Accuracy"
    ax.set_title(title)

    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    plt.tight_layout()

    return fig, ax
