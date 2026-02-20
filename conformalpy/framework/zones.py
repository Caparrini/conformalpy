"""
Decision zone classification for operational frameworks.

This module provides functionality to classify samples into operational
decision zones based on conformal prediction outcomes:

- **Safe Zone**: High probability of SC (confident and correct) → auto-decide
- **Uncertain Zone**: High probability of TS (two-set) → manual review
- **Problematic Zone**: Elevated SI (confident but wrong) → audit needed

These zones enable operationalization of conformal predictions in real-world
decision systems like P2P lending platforms.

.. note::

    This is a library-specific contribution that builds on the conformal
    prediction sets from Vovk et al. (2005). The zone taxonomy (Safe,
    Uncertain, Problematic) is original to conformalpy.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

import numpy as np


class Zone(str, Enum):
    """Decision zones for operational framework."""

    SAFE = "safe"
    UNCERTAIN = "uncertain"
    PROBLEMATIC = "problematic"
    UNCLASSIFIED = "unclassified"


@dataclass
class ZoneThresholds:
    """
    Thresholds for zone classification.

    Parameters
    ----------
    safe_sc_min : float
        Minimum SC proportion to be considered safe.
    uncertain_ts_min : float
        Minimum TS (TS0+TS1) proportion to be considered uncertain.
    problematic_si_min : float
        Minimum SI proportion to be considered problematic.

    Notes
    -----
    Zones are evaluated in priority order: safe → uncertain → problematic.
    If none match, sample is unclassified.
    """

    safe_sc_min: float = 0.7
    uncertain_ts_min: float = 0.3
    problematic_si_min: float = 0.1

    def __post_init__(self):
        """Validate thresholds."""
        if not 0 <= self.safe_sc_min <= 1:
            raise ValueError("safe_sc_min must be between 0 and 1")
        if not 0 <= self.uncertain_ts_min <= 1:
            raise ValueError("uncertain_ts_min must be between 0 and 1")
        if not 0 <= self.problematic_si_min <= 1:
            raise ValueError("problematic_si_min must be between 0 and 1")


def classify_sample_zone(
    prediction_set: set,
    y_true: int,
    thresholds: Optional[ZoneThresholds] = None,
) -> Zone:
    """
    Classify a single sample into a decision zone.

    Parameters
    ----------
    prediction_set : set
        The conformal prediction set for this sample.

    y_true : int
        The true label (0 or 1).

    thresholds : ZoneThresholds, optional
        Zone thresholds. Not used for single-sample classification
        since we use deterministic outcome-based rules.

    Returns
    -------
    zone : Zone
        The decision zone for this sample.

    Notes
    -----
    For single samples, zone assignment is deterministic based on outcome:
    - SC → SAFE (confident and correct)
    - SI → PROBLEMATIC (confident but wrong)
    - TS0/TS1 → UNCERTAIN (hedged prediction)
    - Empty → UNCLASSIFIED
    """
    pset = set(prediction_set) if not isinstance(prediction_set, set) else prediction_set
    size = len(pset)

    if size == 0:
        return Zone.UNCLASSIFIED
    elif size == 1:
        if y_true in pset:
            return Zone.SAFE  # SC - correct and confident
        else:
            return Zone.PROBLEMATIC  # SI - wrong and confident
    else:
        return Zone.UNCERTAIN  # TS - hedged


def classify_zones(
    prediction_sets: list,
    y_true: np.ndarray,
) -> np.ndarray:
    """
    Classify all samples into decision zones.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets, one per sample.

    y_true : array-like of shape (n_samples,)
        True binary labels.

    Returns
    -------
    zones : ndarray of shape (n_samples,)
        Zone assignment for each sample.

    Examples
    --------
    >>> pred_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
    >>> y_true = np.array([0, 0, 0, 1, 0])
    >>> zones = classify_zones(pred_sets, y_true)
    >>> zones
    array(['safe', 'problematic', 'uncertain', 'uncertain', 'unclassified'],
          dtype='<U12')
    """
    y_true = np.asarray(y_true)
    n_samples = len(prediction_sets)
    zones = np.empty(n_samples, dtype=object)

    for i, (pset, y) in enumerate(zip(prediction_sets, y_true)):
        zones[i] = classify_sample_zone(pset, y).value

    return zones.astype(str)


def classify_zones_by_threshold(
    outcome_probs: dict[str, np.ndarray],
    thresholds: Optional[ZoneThresholds] = None,
) -> np.ndarray:
    """
    Classify samples into zones based on outcome probability thresholds.

    This is useful for FCOD-based zone classification where you have
    smoothed outcome probabilities rather than discrete outcomes.

    Parameters
    ----------
    outcome_probs : dict
        Dictionary with keys 'SC', 'SI', 'TS0', 'TS1' mapping to
        probability arrays of shape (n_samples,).

    thresholds : ZoneThresholds, optional
        Zone classification thresholds. If None, uses defaults.

    Returns
    -------
    zones : ndarray of shape (n_samples,)
        Zone assignment for each sample.
    """
    if thresholds is None:
        thresholds = ZoneThresholds()

    sc = outcome_probs.get("SC", np.zeros(1))
    si = outcome_probs.get("SI", np.zeros(1))
    ts = outcome_probs.get("TS0", np.zeros(1)) + outcome_probs.get("TS1", np.zeros(1))

    n_samples = len(sc)
    zones = np.full(n_samples, Zone.UNCLASSIFIED.value, dtype=object)

    # Priority order: safe → uncertain → problematic
    safe_mask = sc >= thresholds.safe_sc_min
    uncertain_mask = ts >= thresholds.uncertain_ts_min
    problematic_mask = si >= thresholds.problematic_si_min

    # Apply in reverse priority (later overwrites earlier)
    zones[problematic_mask] = Zone.PROBLEMATIC.value
    zones[uncertain_mask] = Zone.UNCERTAIN.value
    zones[safe_mask] = Zone.SAFE.value

    return zones.astype(str)


def zone_counts(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict[str, int]:
    """
    Count samples in each decision zone.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.

    y_true : array-like
        True labels.

    Returns
    -------
    counts : dict
        Dictionary mapping zone names to counts.
    """
    zones = classify_zones(prediction_sets, y_true)
    unique, counts = np.unique(zones, return_counts=True)
    count_dict = dict(zip(unique, counts))

    # Ensure all zones present
    all_zones = [z.value for z in Zone]
    return {zone: count_dict.get(zone, 0) for zone in all_zones}


def zone_proportions(
    prediction_sets: list,
    y_true: np.ndarray,
) -> dict[str, float]:
    """
    Compute proportion of samples in each decision zone.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.

    y_true : array-like
        True labels.

    Returns
    -------
    proportions : dict
        Dictionary mapping zone names to proportions.
    """
    counts = zone_counts(prediction_sets, y_true)
    total = sum(counts.values())

    if total == 0:
        return {zone: 0.0 for zone in counts}

    return {zone: count / total for zone, count in counts.items()}


def get_zone_mask(
    prediction_sets: list,
    y_true: np.ndarray,
    zones: Union[str, list[str]],
) -> np.ndarray:
    """
    Get boolean mask for samples in specified zone(s).

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.

    y_true : array-like
        True labels.

    zones : str or list of str
        Zone(s) to select. Can be "safe", "uncertain", "problematic",
        or a list of these.

    Returns
    -------
    mask : ndarray of shape (n_samples,)
        Boolean mask, True for samples in specified zone(s).

    Examples
    --------
    >>> pred_sets = [{0}, {1}, {0, 1}]
    >>> y_true = np.array([0, 0, 0])
    >>> mask = get_zone_mask(pred_sets, y_true, "safe")
    >>> mask
    array([ True, False, False])
    """
    if isinstance(zones, str):
        zones = [zones]

    zone_assignments = classify_zones(prediction_sets, y_true)

    mask = np.zeros(len(prediction_sets), dtype=bool)
    for zone in zones:
        mask |= zone_assignments == zone

    return mask


def zone_summary(
    prediction_sets: list,
    y_true: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute comprehensive zone statistics.

    Parameters
    ----------
    prediction_sets : list of sets
        Conformal prediction sets.

    y_true : array-like
        True labels.

    y_pred : array-like, optional
        Point predictions from the base model. If provided,
        computes accuracy per zone.

    Returns
    -------
    summary : dict
        Dictionary with:
            - counts: Samples per zone
            - proportions: Proportion per zone
            - coverage_per_zone: Coverage (true in set) per zone
            - accuracy_per_zone: Accuracy per zone (if y_pred provided)
    """
    y_true = np.asarray(y_true)
    zones = classify_zones(prediction_sets, y_true)

    counts = zone_counts(prediction_sets, y_true)
    proportions = zone_proportions(prediction_sets, y_true)

    # Coverage per zone
    coverage_per_zone = {}
    for zone in [z.value for z in Zone]:
        mask = zones == zone
        if mask.sum() > 0:
            covered = [
                y_true[i]
                in (set(prediction_sets[i]) if not isinstance(prediction_sets[i], set) else prediction_sets[i])
                for i in np.where(mask)[0]
            ]
            coverage_per_zone[zone] = np.mean(covered)
        else:
            coverage_per_zone[zone] = np.nan

    result = {
        "counts": counts,
        "proportions": proportions,
        "coverage_per_zone": coverage_per_zone,
    }

    # Accuracy per zone (if y_pred provided)
    if y_pred is not None:
        y_pred = np.asarray(y_pred)
        accuracy_per_zone = {}
        for zone in [z.value for z in Zone]:
            mask = zones == zone
            if mask.sum() > 0:
                accuracy_per_zone[zone] = np.mean(y_pred[mask] == y_true[mask])
            else:
                accuracy_per_zone[zone] = np.nan
        result["accuracy_per_zone"] = accuracy_per_zone

    return result
