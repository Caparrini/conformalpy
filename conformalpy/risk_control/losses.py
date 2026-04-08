# File: conformalpy/risk_control/losses.py
"""
Loss functions for Conformal Risk Control.

All loss functions must satisfy the monotonicity requirement:
L(y, S(λ)) is non-increasing in λ, where larger λ produces larger sets.

This means: as prediction sets grow (λ increases), loss should decrease.
"""

import numpy as np


def miscoverage_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
) -> np.ndarray:
    """
    Standard miscoverage loss (0/1 loss).

    L = 1 if true label not in prediction set, 0 otherwise.

    This is the loss function that standard conformal prediction controls.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels.
    prediction_sets : list of list of int
        Prediction sets for each sample.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Loss values (0 or 1).

    Examples
    --------
    >>> y_true = np.array([0, 1, 2])
    >>> pred_sets = [[0, 1], [1], [0]]
    >>> miscoverage_loss(y_true, pred_sets)
    array([0., 0., 1.])
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    losses = np.zeros(n)

    for i in range(n):
        if y_true[i] not in prediction_sets[i]:
            losses[i] = 1.0

    return losses


def fnr_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    positive_class: int = 1,
) -> np.ndarray:
    """
    False Negative Rate loss for binary classification.

    For positive samples only:
    L = 1 if positive class not in prediction set, 0 otherwise.
    For negative samples: L = 0 (they don't contribute to FNR).

    This loss is useful when you want to control the rate of missing
    positive cases (e.g., medical diagnosis, fraud detection).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (binary: 0 or 1).
    prediction_sets : list of list of int
        Prediction sets for each sample.
    positive_class : int, default=1
        The positive class label.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Loss values (0 or 1). Non-positive samples have loss 0.

    Notes
    -----
    Conformal Risk Control bounds the *marginal* mean of this loss:
    ``E[L] = losses.mean() = P(Y == positive AND positive ∉ C(X))``,
    which is a joint probability — *not* the conditional FNR
    ``P(positive ∉ C | Y == positive)``. The two coincide only when
    every sample is positive. To recover the conditional FNR after
    calibration, divide by the positive prevalence::

        conditional_fnr = losses[y_true == positive_class].mean()

    which can exceed alpha when positives are rare even though CRC's
    bound on ``losses.mean()`` holds.

    Examples
    --------
    >>> y_true = np.array([0, 1, 1, 0])
    >>> pred_sets = [[0], [0, 1], [0], [0, 1]]
    >>> fnr_loss(y_true, pred_sets)
    array([0., 0., 1., 0.])
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    losses = np.zeros(n)

    for i in range(n):
        if y_true[i] == positive_class and positive_class not in prediction_sets[i]:
            losses[i] = 1.0

    return losses


def fdr_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    positive_class: int = 1,
) -> np.ndarray:
    """
    False Discovery Rate loss.

    For samples where positive class is predicted (in the set):
    L = 1 if true label is not positive, 0 if true label is positive.
    For samples where positive class is not predicted: L = 0.

    This measures: among predictions that include the positive class,
    what fraction are actually negative?

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (binary: 0 or 1).
    prediction_sets : list of list of int
        Prediction sets for each sample.
    positive_class : int, default=1
        The positive class label.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Loss values (0 or 1).

    Notes
    -----
    To compute overall FDR:
        predicted_positive = [positive_class in s for s in prediction_sets]
        fdr = losses[predicted_positive].mean()

    Examples
    --------
    >>> y_true = np.array([0, 1, 0, 1])
    >>> pred_sets = [[0, 1], [0, 1], [0], [1]]
    >>> fdr_loss(y_true, pred_sets)
    array([1., 0., 0., 0.])
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    losses = np.zeros(n)

    for i in range(n):
        # Only consider samples where positive class is in the set
        if positive_class in prediction_sets[i] and y_true[i] != positive_class:
            losses[i] = 1.0

    return losses


def precision_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    positive_class: int = 1,
) -> np.ndarray:
    """
    Precision-based loss (1 - precision indicator).

    Same as FDR loss: measures false discoveries among positive predictions.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (binary: 0 or 1).
    prediction_sets : list of list of int
        Prediction sets for each sample.
    positive_class : int, default=1
        The positive class label.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Loss values (0 or 1).

    See Also
    --------
    fdr_loss : Equivalent loss function.
    """
    return fdr_loss(y_true, prediction_sets, positive_class)


def recall_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    positive_class: int = 1,
) -> np.ndarray:
    """
    Recall-based loss (1 - recall indicator).

    Same as FNR loss: measures missed positives among true positives.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (binary: 0 or 1).
    prediction_sets : list of list of int
        Prediction sets for each sample.
    positive_class : int, default=1
        The positive class label.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Loss values (0 or 1).

    See Also
    --------
    fnr_loss : Equivalent loss function.
    """
    return fnr_loss(y_true, prediction_sets, positive_class)


def set_size_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    n_classes: int = 2,
) -> np.ndarray:
    """
    Normalized set size as a loss.

    L = |S| / K where |S| is set size and K is number of classes.

    This loss is minimized when sets are small (singletons).
    Note: This is NOT monotone in λ (larger sets = higher loss),
    so it cannot be directly used with CRC. It's provided for
    evaluation purposes.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (unused, kept for API consistency).
    prediction_sets : list of list of int
        Prediction sets for each sample.
    n_classes : int, default=2
        Number of classes for normalization.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Normalized set sizes in [0, 1].

    Notes
    -----
    This loss is NOT monotone decreasing in λ, so it cannot be
    used as a risk control target. Use it for evaluation only.

    Examples
    --------
    >>> y_true = np.array([0, 1, 0])
    >>> pred_sets = [[0], [0, 1], [0, 1, 2]]
    >>> set_size_loss(y_true, pred_sets, n_classes=3)
    array([0.333..., 0.666..., 1.0])
    """
    n = len(prediction_sets)
    losses = np.zeros(n)

    for i in range(n):
        losses[i] = len(prediction_sets[i]) / n_classes

    return losses


def weighted_loss(
    y_true: np.ndarray,
    prediction_sets: list[list[int]],
    class_weights: dict[int, float],
) -> np.ndarray:
    """
    Weighted miscoverage loss with class-specific weights.

    L = w_y if true label not in set, 0 otherwise.
    Useful for imbalanced problems where some classes matter more.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels.
    prediction_sets : list of list of int
        Prediction sets for each sample.
    class_weights : dict
        Mapping from class label to weight. Missing classes get weight 1.

    Returns
    -------
    losses : ndarray of shape (n_samples,)
        Weighted loss values.

    Examples
    --------
    >>> y_true = np.array([0, 1, 1])
    >>> pred_sets = [[1], [0], [0, 1]]
    >>> weights = {0: 1.0, 1: 5.0}  # Class 1 matters 5x more
    >>> weighted_loss(y_true, pred_sets, weights)
    array([1., 5., 0.])
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    losses = np.zeros(n)

    for i in range(n):
        if y_true[i] not in prediction_sets[i]:
            weight = class_weights.get(int(y_true[i]), 1.0)
            losses[i] = weight

    return losses
