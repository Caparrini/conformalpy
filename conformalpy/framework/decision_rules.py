"""
Operational decision rules for conformal prediction frameworks.

This module defines decision rules that translate conformal predictions
into actionable decisions for business applications like P2P lending:

- **Auto-approve**: High confidence of no default (SC with pred=0)
- **Auto-reject**: High confidence of default (SC with pred=1)
- **Manual review**: Uncertain cases (TS outcomes)
- **Audit**: Model failures (SI outcomes)

.. note::

    This is a library-specific contribution that builds on the conformal
    prediction sets from Vovk et al. (2005). The decision framework
    mapping prediction outcomes to operational actions is original to
    conformalpy.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import numpy as np


class Decision(str, Enum):
    """Operational decisions for loan applications."""

    AUTO_APPROVE = "auto_approve"
    AUTO_REJECT = "auto_reject"
    MANUAL_REVIEW = "manual_review"
    AUDIT = "audit"
    UNDEFINED = "undefined"


@dataclass
class DecisionRule:
    """
    A single decision rule mapping outcomes to decisions.

    Parameters
    ----------
    name : str
        Rule name for identification.
    description : str
        Human-readable description.
    condition : callable
        Function(prediction_set, y_true, y_pred) → bool
    decision : Decision
        The decision to make if condition is True.
    priority : int
        Lower priority rules are evaluated first.
    """

    name: str
    description: str
    condition: Callable
    decision: Decision
    priority: int = 0


@dataclass
class DecisionFramework:
    """
    Framework of decision rules for operational use.

    Parameters
    ----------
    rules : list of DecisionRule
        Ordered list of rules to apply.
    default_decision : Decision
        Decision when no rule matches.

    Examples
    --------
    >>> framework = create_lending_framework()
    >>> decisions = framework.apply(pred_sets, y_pred)
    """

    rules: list[DecisionRule] = field(default_factory=list)
    default_decision: Decision = Decision.MANUAL_REVIEW

    def add_rule(self, rule: DecisionRule):
        """Add a rule to the framework."""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority)

    def apply_single(
        self,
        prediction_set: set,
        y_pred: int,
        y_true: Optional[int] = None,
    ) -> Decision:
        """
        Apply decision rules to a single sample.

        Parameters
        ----------
        prediction_set : set
            The conformal prediction set.
        y_pred : int
            Point prediction from base model.
        y_true : int, optional
            True label (only needed for rules that use it).

        Returns
        -------
        decision : Decision
            The operational decision.
        """
        for rule in self.rules:
            if rule.condition(prediction_set, y_true, y_pred):
                return rule.decision
        return self.default_decision

    def apply(
        self,
        prediction_sets: list,
        y_pred: np.ndarray,
        y_true: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply decision rules to all samples.

        Parameters
        ----------
        prediction_sets : list of sets
            Conformal prediction sets.
        y_pred : array-like
            Point predictions.
        y_true : array-like, optional
            True labels.

        Returns
        -------
        decisions : ndarray
            Array of decision strings.
        """
        y_pred = np.asarray(y_pred)
        if y_true is not None:
            y_true = np.asarray(y_true)

        n_samples = len(prediction_sets)
        decisions = np.empty(n_samples, dtype=object)

        for i in range(n_samples):
            pset = prediction_sets[i]
            pred = y_pred[i]
            true = y_true[i] if y_true is not None else None
            decisions[i] = self.apply_single(pset, pred, true).value

        return decisions.astype(str)


def create_lending_framework(
    auto_approve_on_sc_no_default: bool = True,
    auto_reject_on_sc_default: bool = True,
    review_on_uncertainty: bool = True,
    audit_on_si: bool = True,
) -> DecisionFramework:
    """
    Create a decision framework for P2P lending.

    Parameters
    ----------
    auto_approve_on_sc_no_default : bool, default=True
        Auto-approve when SC and prediction is no-default.
    auto_reject_on_sc_default : bool, default=True
        Auto-reject when SC and prediction is default.
    review_on_uncertainty : bool, default=True
        Send to manual review when uncertain (two-set).
    audit_on_si : bool, default=True
        Flag for audit when SI (confident but unknown outcome).

    Returns
    -------
    framework : DecisionFramework
        Configured decision framework.

    Notes
    -----
    The framework uses these rules in priority order:
    1. SI → Audit (model made confident wrong prediction)
    2. SC + pred=0 → Auto-approve (confident no-default)
    3. SC + pred=1 → Auto-reject (confident default)
    4. TS → Manual review (uncertain)
    5. Empty → Manual review (no prediction)
    """
    framework = DecisionFramework()

    if audit_on_si:
        framework.add_rule(
            DecisionRule(
                name="si_audit",
                description="Audit: Model was confident but wrong",
                condition=lambda pset, y_true, y_pred: len(pset) == 1 and y_true is not None and y_true not in pset,
                decision=Decision.AUDIT,
                priority=0,
            )
        )

    if auto_approve_on_sc_no_default:
        framework.add_rule(
            DecisionRule(
                name="sc_approve",
                description="Auto-approve: Confident prediction of no default",
                condition=lambda pset, y_true, y_pred: len(pset) == 1 and 0 in pset and y_pred == 0,
                decision=Decision.AUTO_APPROVE,
                priority=1,
            )
        )

    if auto_reject_on_sc_default:
        framework.add_rule(
            DecisionRule(
                name="sc_reject",
                description="Auto-reject: Confident prediction of default",
                condition=lambda pset, y_true, y_pred: len(pset) == 1 and 1 in pset and y_pred == 1,
                decision=Decision.AUTO_REJECT,
                priority=1,
            )
        )

    if review_on_uncertainty:
        framework.add_rule(
            DecisionRule(
                name="ts_review",
                description="Manual review: Model is uncertain",
                condition=lambda pset, y_true, y_pred: len(pset) >= 2,
                decision=Decision.MANUAL_REVIEW,
                priority=2,
            )
        )

    # Empty sets go to manual review
    framework.add_rule(
        DecisionRule(
            name="empty_review",
            description="Manual review: Empty prediction set",
            condition=lambda pset, y_true, y_pred: len(pset) == 0,
            decision=Decision.MANUAL_REVIEW,
            priority=3,
        )
    )

    return framework


def apply_simple_rules(
    prediction_sets: list,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Apply simple decision rules without a full framework.

    This is a convenience function for common use cases.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions (0 = no default, 1 = default).

    Returns
    -------
    decisions : ndarray
        Decision for each sample.

    Notes
    -----
    Rules applied:
    - Singleton {0} with pred=0 → auto_approve
    - Singleton {1} with pred=1 → auto_reject
    - Two-set → manual_review
    - Empty → manual_review
    """
    y_pred = np.asarray(y_pred)
    n_samples = len(prediction_sets)
    decisions = np.full(n_samples, Decision.UNDEFINED.value, dtype=object)

    for i, pset in enumerate(prediction_sets):
        pset = set(pset) if not isinstance(pset, set) else pset
        size = len(pset)
        pred = y_pred[i]

        if size == 0:
            decisions[i] = Decision.MANUAL_REVIEW.value
        elif size == 1:
            if 0 in pset and pred == 0:
                decisions[i] = Decision.AUTO_APPROVE.value
            elif 1 in pset and pred == 1:
                decisions[i] = Decision.AUTO_REJECT.value
            else:
                decisions[i] = Decision.MANUAL_REVIEW.value
        else:
            decisions[i] = Decision.MANUAL_REVIEW.value

    return decisions.astype(str)


def decision_counts(
    prediction_sets: list,
    y_pred: np.ndarray,
    framework: Optional[DecisionFramework] = None,
) -> dict[str, int]:
    """
    Count samples per decision type.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    framework : DecisionFramework, optional
        Framework to use. If None, uses simple rules.

    Returns
    -------
    counts : dict
        Mapping decision names to counts.
    """
    if framework is not None:
        decisions = framework.apply(prediction_sets, y_pred)
    else:
        decisions = apply_simple_rules(prediction_sets, y_pred)

    unique, counts = np.unique(decisions, return_counts=True)
    count_dict = dict(zip(unique, counts))

    all_decisions = [d.value for d in Decision]
    return {d: count_dict.get(d, 0) for d in all_decisions}


def decision_proportions(
    prediction_sets: list,
    y_pred: np.ndarray,
    framework: Optional[DecisionFramework] = None,
) -> dict[str, float]:
    """
    Compute proportion of samples per decision type.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    framework : DecisionFramework, optional
        Framework to use.

    Returns
    -------
    proportions : dict
        Mapping decision names to proportions.
    """
    counts = decision_counts(prediction_sets, y_pred, framework)
    total = sum(counts.values())

    if total == 0:
        return {d: 0.0 for d in counts}

    return {d: c / total for d, c in counts.items()}


def automation_rate(
    prediction_sets: list,
    y_pred: np.ndarray,
    framework: Optional[DecisionFramework] = None,
) -> float:
    """
    Compute the proportion of samples that can be auto-decided.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.
    y_pred : array-like
        Point predictions.
    framework : DecisionFramework, optional
        Framework to use.

    Returns
    -------
    rate : float
        Proportion of auto-approve + auto-reject decisions.
    """
    props = decision_proportions(prediction_sets, y_pred, framework)
    return props.get(Decision.AUTO_APPROVE.value, 0) + props.get(Decision.AUTO_REJECT.value, 0)
