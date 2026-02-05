"""
Loss functions for multi-label conformal risk control.

Each function takes binary ground truth and binary prediction sets and
returns per-sample losses. Functions are annotated with their monotonicity
property, which determines which calibration methods can use them.

**Monotone losses** (CRC/RCPS compatible):
- :func:`multilabel_recall_loss`: 1 - recall per sample

**Non-monotone losses** (require LTT):
- :func:`multilabel_precision_loss`: 1 - precision per sample
- :func:`multilabel_hamming_loss`: symmetric difference / n_labels
- :func:`multilabel_f1_loss`: 1 - F1 per sample
"""

import numpy as np


def multilabel_recall_loss(
    y_true: np.ndarray,
    prediction_sets: np.ndarray,
) -> np.ndarray:
    """
    1 - recall per sample. Monotone (suitable for CRC/RCPS).

    For each sample i:

    .. math::

        L_i = 1 - \\frac{|y_i \\cap S_i|}{|y_i|}

    Parameters
    ----------
    y_true : ndarray of shape (n_samples, n_labels)
        Binary ground truth labels.
    prediction_sets : ndarray of shape (n_samples, n_labels)
        Binary prediction sets.

    Returns
    -------
    ndarray of shape (n_samples,)
        Per-sample recall loss in [0, 1].
        Samples with no true labels get loss 0.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    prediction_sets = np.asarray(prediction_sets, dtype=np.float64)

    intersection = np.sum(y_true * prediction_sets, axis=1)
    n_true = np.sum(y_true, axis=1)

    # Edge case: no true labels -> loss = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        losses = np.where(n_true > 0, 1.0 - intersection / n_true, 0.0)
    return losses


def multilabel_precision_loss(
    y_true: np.ndarray,
    prediction_sets: np.ndarray,
) -> np.ndarray:
    """
    1 - precision per sample. Non-monotone (requires LTT).

    For each sample i:

    .. math::

        L_i = 1 - \\frac{|y_i \\cap S_i|}{|S_i|}

    Parameters
    ----------
    y_true : ndarray of shape (n_samples, n_labels)
        Binary ground truth labels.
    prediction_sets : ndarray of shape (n_samples, n_labels)
        Binary prediction sets.

    Returns
    -------
    ndarray of shape (n_samples,)
        Per-sample precision loss in [0, 1].
        Samples with empty prediction sets get loss 0.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    prediction_sets = np.asarray(prediction_sets, dtype=np.float64)

    intersection = np.sum(y_true * prediction_sets, axis=1)
    n_predicted = np.sum(prediction_sets, axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        losses = np.where(n_predicted > 0, 1.0 - intersection / n_predicted, 0.0)
    return losses


def multilabel_hamming_loss(
    y_true: np.ndarray,
    prediction_sets: np.ndarray,
) -> np.ndarray:
    """
    Symmetric difference / n_labels per sample. Non-monotone.

    For each sample i:

    .. math::

        L_i = \\frac{|y_i \\triangle S_i|}{K}

    where K is the number of labels.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples, n_labels)
        Binary ground truth labels.
    prediction_sets : ndarray of shape (n_samples, n_labels)
        Binary prediction sets.

    Returns
    -------
    ndarray of shape (n_samples,)
        Per-sample Hamming loss in [0, 1].
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    prediction_sets = np.asarray(prediction_sets, dtype=np.float64)

    n_labels = y_true.shape[1]
    symmetric_diff = np.sum(np.abs(y_true - prediction_sets), axis=1)

    return symmetric_diff / n_labels


def multilabel_f1_loss(
    y_true: np.ndarray,
    prediction_sets: np.ndarray,
) -> np.ndarray:
    """
    1 - F1 score per sample. Non-monotone.

    For each sample i:

    .. math::

        L_i = 1 - \\frac{2 |y_i \\cap S_i|}{|y_i| + |S_i|}

    Parameters
    ----------
    y_true : ndarray of shape (n_samples, n_labels)
        Binary ground truth labels.
    prediction_sets : ndarray of shape (n_samples, n_labels)
        Binary prediction sets.

    Returns
    -------
    ndarray of shape (n_samples,)
        Per-sample F1 loss in [0, 1].
        Samples with |y_i| = 0 and |S_i| = 0 get loss 0.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    prediction_sets = np.asarray(prediction_sets, dtype=np.float64)

    intersection = np.sum(y_true * prediction_sets, axis=1)
    n_true = np.sum(y_true, axis=1)
    n_predicted = np.sum(prediction_sets, axis=1)
    denom = n_true + n_predicted

    with np.errstate(invalid="ignore", divide="ignore"):
        losses = np.where(denom > 0, 1.0 - 2.0 * intersection / denom, 0.0)
    return losses


# Monotonicity metadata for validation
MONOTONE_LOSSES = {"recall"}
NON_MONOTONE_LOSSES = {"precision", "hamming", "f1"}

LOSS_REGISTRY = {
    "recall": multilabel_recall_loss,
    "precision": multilabel_precision_loss,
    "hamming": multilabel_hamming_loss,
    "f1": multilabel_f1_loss,
}
