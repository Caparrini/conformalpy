"""
Nonconformity score functions for conformal classification.

This module implements several nonconformity measures used in conformal
prediction for classification tasks:

- **LAC** (Least Ambiguous set-valued Classifier): ``lac_nonconformity``
- **APS** (Adaptive Prediction Sets): ``aps_nonconformity``
- **RAPS** (Regularized Adaptive Prediction Sets): ``raps_nonconformity``
- **SAPS** (Sorted Adaptive Prediction Sets): ``saps_nonconformity``

See individual function docstrings for references.
"""

import numpy as np
from joblib import Parallel, delayed


def _validate_inputs(y_true, y_prob):
    """
    Validate inputs for nonconformity score functions.

    Parameters
    ----------
    y_true : array-like
        True class labels.
    y_prob : array-like
        Predicted class probabilities.

    Returns
    -------
    y_true : np.ndarray
        Validated true labels.
    y_prob : np.ndarray
        Validated probability matrix.
    n_classes : int
        Number of classes.

    Raises
    ------
    ValueError
        If inputs have invalid shapes or values.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_prob.ndim != 2:
        raise ValueError(f"`y_prob` must be a 2D array of shape (n_samples, n_classes), got shape {y_prob.shape}.")

    if y_true.ndim != 1:
        raise ValueError(f"`y_true` must be a 1D array, got shape {y_true.shape}.")

    if len(y_true) != y_prob.shape[0]:
        raise ValueError(
            f"Number of samples in `y_true` and `y_prob` must match. Got {len(y_true)} and {y_prob.shape[0]}."
        )

    if not np.issubdtype(y_true.dtype, np.integer):
        raise TypeError(
            f"`y_true` must be an integer array, got dtype {y_true.dtype}. Labels must be zero-indexed integers."
        )

    n_classes = y_prob.shape[1]
    if not np.all((y_true >= 0) & (y_true < n_classes)):
        raise ValueError(f"Values in `y_true` must be integers between 0 and {n_classes - 1}.")

    return y_true, y_prob, n_classes


def lac_nonconformity(y_true, y_prob):
    """
    Compute nonconformity scores using the LAC (Least Ambiguous Classifier) method.

    This nonconformity function is defined as:

        s(x, y) = 1 - P(y | x)

    Where:
        - y is the true label (integer: 0, 1, ..., n_classes - 1)
        - P(y | x) is the predicted probability of the true class

    For each observation i:
        s(x_i, y_i) = 1 - P(y_i | x_i)

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels (integers from 0 to n_classes - 1).

    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities from the classifier.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores for each instance.

    Raises
    ------
    ValueError
        If inputs are not of compatible shapes or contain invalid values.

    See Also
    --------
    aps_nonconformity : Adaptive Prediction Sets (no empty sets).
    raps_nonconformity : Regularized APS (smaller sets).

    Notes
    -----
    **LAC** (Least Ambiguous set-valued Classifier) was introduced by
    Sadinle et al. (2019). The score ``1 - P(y|x)`` produces the smallest
    prediction sets on average when the classifier is well-calibrated,
    but may produce empty sets when the model is uncertain.

    **Note on terminology:**

    - **LAC**: Uses score ``1 - P(y|x)`` (this function)
    - **Hinge**: Uses score ``max_{j≠y} P(j|x) - P(y|x)`` (margin-based)

    In **binary classification**, LAC and Hinge are equivalent because:
    ``max_{j≠y} P(j|x) - P(y|x) = (1 - P(y|x)) - P(y|x) = 1 - 2·P(y|x)``
    is a monotonic transformation of LAC.

    For applications where empty sets are undesirable, consider using
    `aps_nonconformity` or `raps_nonconformity` instead.

    References
    ----------
    1. Sadinle, M., Lei, J., & Wasserman, L. (2019).
       "Least Ambiguous Set-Valued Classifiers With Bounded Error Levels."
       Journal of the American Statistical Association, 114(525), 223-234.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.nonconformity.classification import lac_nonconformity
    >>> y_true = np.array([0, 1, 2])
    >>> y_prob = np.array([
    ...     [0.9, 0.05, 0.05],  # high confidence in true class
    ...     [0.1, 0.8, 0.1],    # high confidence in true class
    ...     [0.4, 0.4, 0.2],    # low confidence in true class
    ... ])
    >>> scores = lac_nonconformity(y_true, y_prob)
    >>> scores
    array([0.1, 0.2, 0.8])
    """
    y_true, y_prob, _ = _validate_inputs(y_true, y_prob)

    # Check for NaN or inf values in probabilities
    if np.any(np.isnan(y_prob)):
        raise ValueError("Model probabilities contain NaN values. Check your model for numerical issues.")
    if np.any(np.isinf(y_prob)):
        raise ValueError("Model probabilities contain infinite values. Check your model for numerical issues.")

    # Check that probabilities are non-negative
    if np.any(y_prob < 0):
        raise ValueError("Model probabilities contain negative values. Probabilities must be non-negative.")

    # Compute the predicted probability for the true class
    true_class_probs = y_prob[np.arange(len(y_true)), y_true]

    # Return 1 - probability of the true class (nonconformity score)
    return 1.0 - true_class_probs


def hinge_nonconformity(y_true, y_prob):
    """
    Compute nonconformity scores using the Hinge (margin-based) method.

    The Hinge nonconformity score is defined as:

        s(x, y) = max_{j != y} P(j | x) - P(y | x)

    This is the difference between the highest probability assigned to any
    competing class and the probability of the true class. Negative scores
    indicate the true class has the highest probability.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels (integers from 0 to n_classes - 1).

    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities from the classifier.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores for each instance.

    Raises
    ------
    ValueError
        If inputs are not of compatible shapes or contain invalid values.

    See Also
    --------
    lac_nonconformity : LAC score (1 - P(y|x)).

    Notes
    -----
    In **binary classification**, Hinge and LAC produce equivalent prediction
    sets because ``max_{j!=y} P(j|x) - P(y|x) = 1 - 2*P(y|x)`` is a
    monotonic transformation of ``1 - P(y|x)``.

    For **multiclass** (K > 2), Hinge and LAC differ: Hinge considers the
    strongest competing class, while LAC only considers the true class
    probability.

    References
    ----------
    1. Vovk, V., Gammerman, A., & Shafer, G. (2005).
       *Algorithmic Learning in a Random World.* Springer.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.nonconformity.classification import hinge_nonconformity
    >>> y_true = np.array([0, 1, 2])
    >>> y_prob = np.array([
    ...     [0.7, 0.2, 0.1],
    ...     [0.1, 0.8, 0.1],
    ...     [0.4, 0.4, 0.2],
    ... ])
    >>> scores = hinge_nonconformity(y_true, y_prob)
    >>> scores
    array([-0.5, -0.6,  0. ])
    """
    y_true, y_prob, _ = _validate_inputs(y_true, y_prob)

    # Probability of the true class
    true_class_probs = y_prob[np.arange(len(y_true)), y_true]

    # Mask out the true class to find max of competing classes
    y_prob_masked = y_prob.copy()
    y_prob_masked[np.arange(len(y_true)), y_true] = -np.inf
    max_other_probs = np.max(y_prob_masked, axis=1)

    return max_other_probs - true_class_probs


inverse_probability_nonconformity = lac_nonconformity
"""Alias for `lac_nonconformity`. Also known as Inverse Probability score."""


def prob_complement_nonconformity(y_true, y_prob):
    """
    Deprecated alias for `lac_nonconformity`.

    **Deprecated.** Use ``lac_nonconformity`` instead. This alias will be removed in a future version.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores.
    """
    import warnings

    warnings.warn(
        "prob_complement_nonconformity is deprecated. Use lac_nonconformity instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return lac_nonconformity(y_true, y_prob)


def _aps_single_sample(probs, true_label, u_val):
    """Compute APS score for a single sample (helper for parallelization)."""
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    rank = np.where(sorted_idx == true_label)[0][0]
    cumsum_before = np.sum(sorted_probs[:rank]) if rank > 0 else 0.0
    return cumsum_before + u_val * sorted_probs[rank]


def aps_nonconformity(y_true, y_prob, random_state=None, parallel=False, n_jobs=-1):
    """
    Compute nonconformity scores using Adaptive Prediction Sets (APS).

    APS computes scores by summing the sorted class probabilities from highest
    to lowest until the true class is reached. This method guarantees no empty
    prediction sets and provides better adaptiveness than the Hinge score.

    The nonconformity score is defined as:

    $$
    s(x, y) = \\sum_{k=1}^{\\text{rank}(y)} \\hat{\\pi}_{(k)}(x) + u \\cdot \\hat{\\pi}_{(\\text{rank}(y))}(x)
    $$

    where $\\hat{\\pi}_{(k)}(x)$ is the k-th largest predicted probability
    and $u \\sim \\text{Uniform}(0, 1)$ is a random tie-breaker.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels (integers from 0 to n_classes - 1).

    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities from the classifier.

    random_state : int, RandomState instance or None, default=None
        Controls the randomization for tie-breaking. Pass an int for
        reproducible results.

    parallel : bool, default=False
        If True, use parallel processing for large datasets
        (n_samples > 100,000). Can provide 2-4x speedup on large datasets.

    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all available cores.
        Only used when parallel=True.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores for each instance.

    Raises
    ------
    ValueError
        If inputs are not of compatible shapes or contain invalid values.

    See Also
    --------
    lac_nonconformity : LAC score (may produce empty sets, smallest size).
    raps_nonconformity : Regularized APS (smaller sets than APS).

    Notes
    -----
    APS was introduced by Romano et al. (2020). Unlike the
    Hinge score, APS never produces empty prediction sets because the score
    incorporates information about where the true class ranks among all classes.

    The randomization (u) ensures exact coverage at finite samples by breaking
    ties when multiple samples have the same cumulative probability.

    References
    ----------
    1. Romano, Y., Sesia, M., & Candès, E. J. (2020).
       "Classification with Valid and Adaptive Coverage."
       Advances in Neural Information Processing Systems (NeurIPS).

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.nonconformity.classification import aps_nonconformity
    >>> y_true = np.array([0, 1, 2])
    >>> y_prob = np.array([
    ...     [0.7, 0.2, 0.1],  # true class has highest prob
    ...     [0.1, 0.6, 0.3],  # true class has highest prob
    ...     [0.5, 0.4, 0.1],  # true class has lowest prob
    ... ])
    >>> scores = aps_nonconformity(y_true, y_prob, random_state=42)
    >>> # First sample: true class (0) is rank 1, score ≈ u*0.7
    >>> # Third sample: true class (2) is rank 3, score ≈ 0.5 + 0.4 + u*0.1
    """
    y_true, y_prob, n_classes = _validate_inputs(y_true, y_prob)
    n_samples = len(y_true)

    rng = np.random.default_rng(random_state)
    u = rng.uniform(size=n_samples)

    # Use parallel processing for large datasets
    # Note: parallelization overhead means it's only beneficial for very large datasets
    if parallel and n_samples > 100000:
        scores = np.array(
            Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_aps_single_sample)(y_prob[i], y_true[i], u[i]) for i in range(n_samples)
            )
        )
    else:
        scores = np.zeros(n_samples)
        for i in range(n_samples):
            scores[i] = _aps_single_sample(y_prob[i], y_true[i], u[i])

    return scores


def _raps_single_sample(probs, true_label, u_val, k_reg, lambda_reg):
    """Compute RAPS score for a single sample (helper for parallelization)."""
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    rank_0idx = np.where(sorted_idx == true_label)[0][0]
    rank = rank_0idx + 1  # 1-indexed rank
    cumsum_before = np.sum(sorted_probs[:rank_0idx]) if rank_0idx > 0 else 0.0
    aps_score = cumsum_before + u_val * sorted_probs[rank_0idx]
    penalty = lambda_reg * max(0, rank - k_reg)
    return aps_score + penalty


def raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=None, parallel=False, n_jobs=-1):
    """
    Compute nonconformity scores using Regularized Adaptive Prediction Sets (RAPS).

    RAPS extends APS by adding a regularization term that penalizes prediction
    sets larger than a target size. This typically results in sets 5-10x smaller
    than APS while maintaining valid coverage.

    The nonconformity score is defined as:

    $$
    s(x, y) = \\text{APS}(x, y) + \\lambda \\cdot (\\text{rank}(y) - k_{\\text{reg}})^+
    $$

    where $(z)^+ = \\max(0, z)$ and $k_{\\text{reg}}$ is the target
    set size.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels (integers from 0 to n_classes - 1).

    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities from the classifier.

    k_reg : int, default=1
        Target prediction set size. Regularization penalty is applied when
        the true label's rank exceeds this value. Common choices:

        - ``k_reg=1``: Prefer singleton sets (strongest regularization)
        - ``k_reg=2``: Allow pairs before penalizing
        - ``k_reg=n_classes``: No regularization (equivalent to APS)

    lambda_reg : float, default=0.1
        Regularization strength. Larger values produce smaller sets but may
        sacrifice some adaptiveness. Typical range: 0.01 to 0.5.

    random_state : int, RandomState instance or None, default=None
        Controls the randomization for tie-breaking. Pass an int for
        reproducible results.

    parallel : bool, default=False
        If True, use parallel processing for large datasets
        (n_samples > 100,000). Can provide 2-4x speedup on large datasets.

    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all available cores.
        Only used when parallel=True.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores for each instance.

    Raises
    ------
    ValueError
        If inputs are not of compatible shapes or contain invalid values.

    See Also
    --------
    lac_nonconformity : LAC score (may produce empty sets, smallest size).
    aps_nonconformity : APS without regularization.

    Notes
    -----
    RAPS was introduced by Angelopoulos et al. (2021). The key insight is
    that APS produces unnecessarily large prediction sets for uncertain
    examples. By penalizing large sets, RAPS achieves a better trade-off
    between coverage and efficiency.

    Recommended parameter settings from the original paper:

    - For ImageNet (1000 classes): ``k_reg=5``, ``lambda_reg=0.01``
    - For smaller problems: ``k_reg=1``, ``lambda_reg=0.1``

    References
    ----------
    1. Angelopoulos, A. N., Bates, S., Malik, J., & Jordan, M. I. (2021).
       "Uncertainty Sets for Image Classifiers using Conformal Prediction."
       International Conference on Learning Representations (ICLR).

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.nonconformity.classification import raps_nonconformity
    >>> y_true = np.array([0, 1, 2])
    >>> y_prob = np.array([
    ...     [0.7, 0.2, 0.1],  # true class rank 1, no penalty
    ...     [0.1, 0.6, 0.3],  # true class rank 1, no penalty
    ...     [0.5, 0.4, 0.1],  # true class rank 3, penalty = 0.1 * (3-1) = 0.2
    ... ])
    >>> scores = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=42)
    """
    y_true, y_prob, n_classes = _validate_inputs(y_true, y_prob)
    n_samples = len(y_true)

    if k_reg < 1:
        raise ValueError(f"`k_reg` must be >= 1, got {k_reg}.")
    if lambda_reg < 0:
        raise ValueError(f"`lambda_reg` must be >= 0, got {lambda_reg}.")

    rng = np.random.default_rng(random_state)
    u = rng.uniform(size=n_samples)

    # Use parallel processing for large datasets
    # Note: parallelization overhead means it's only beneficial for very large datasets
    if parallel and n_samples > 100000:
        scores = np.array(
            Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_raps_single_sample)(y_prob[i], y_true[i], u[i], k_reg, lambda_reg) for i in range(n_samples)
            )
        )
    else:
        scores = np.zeros(n_samples)
        for i in range(n_samples):
            scores[i] = _raps_single_sample(y_prob[i], y_true[i], u[i], k_reg, lambda_reg)

    return scores


def _saps_single_sample(probs, true_label, u_val, lambda_reg):
    """Compute SAPS score for a single sample (helper for parallelization)."""
    # Get max probability and rank of true class
    max_prob = np.max(probs)
    sorted_idx = np.argsort(probs)[::-1]  # Descending order
    rank = np.where(sorted_idx == true_label)[0][0] + 1  # 1-indexed rank

    if rank == 1:
        # True class is top-ranked: score = u * max_prob
        return u_val * max_prob
    else:
        # Otherwise: score = max_prob + (rank - 2 + u) * lambda
        return max_prob + (rank - 2 + u_val) * lambda_reg


def saps_nonconformity(y_true, y_prob, lambda_reg=0.01, random_state=None, parallel=False, n_jobs=-1):
    """
    Compute nonconformity scores using Sorted Adaptive Prediction Sets (SAPS).

    SAPS is designed for deep learning classifiers where probability estimates
    may be miscalibrated. Unlike APS/RAPS which sum all probabilities up to
    the true class, SAPS uses only the maximum probability and the rank of
    the true class, making it more robust to miscalibration.

    The nonconformity score is defined as:

    $$
    s(x, y) = \\begin{cases}
        u \\cdot \\hat{\\pi}_{\\max}(x) & \\text{if } o(y) = 1 \\\\
        \\hat{\\pi}_{\\max}(x) + (o(y) - 2 + u) \\cdot \\lambda & \\text{otherwise}
    \\end{cases}
    $$

    where:

    - $\\hat{\\pi}_{\\max}(x)$ is the maximum softmax probability
    - $o(y)$ is the rank of the true class (1 = highest probability)
    - $u \\sim \\text{Uniform}(0, 1)$ is a random tie-breaker
    - $\\lambda$ is a hyperparameter weighting the rank information

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels (integers from 0 to n_classes - 1).

    y_prob : array-like of shape (n_samples, n_classes)
        Predicted class probabilities from the classifier.

    lambda_reg : float, default=0.01
        Weight for the rank-based penalty term. Controls the trade-off between
        the maximum probability and rank information:

        - Smaller values (0.001-0.01): Rely more on max probability
        - Larger values (0.1-0.5): Rely more on rank information

        For ImageNet-scale problems, 0.01 is recommended.

    random_state : int, RandomState instance or None, default=None
        Controls the randomization for tie-breaking. Pass an int for
        reproducible results.

    parallel : bool, default=False
        If True, use parallel processing for large datasets.
        Can provide speedup on datasets > 100,000 samples.

    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all available cores.
        Only used when parallel=True.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores for each instance.

    Raises
    ------
    ValueError
        If inputs are not of compatible shapes or contain invalid values.

    See Also
    --------
    lac_nonconformity : LAC score (may produce empty sets, smallest size).
    aps_nonconformity : APS (uses all probabilities up to true class).
    raps_nonconformity : Regularized APS (smaller sets than APS).

    Notes
    -----
    SAPS was introduced by Huang et al. (2024). The key insight
    is that probability values from deep classifiers are often miscalibrated,
    especially for lower-ranked classes. By using only the maximum probability
    and discarding other probability values, SAPS minimizes the dependence on
    unreliable probability estimates.

    **Advantages over APS/RAPS:**

    - More robust to probability miscalibration
    - Produces significantly smaller prediction sets (up to 7x smaller on ImageNet)
    - Better conditional coverage (more uniform across classes)

    **Recommended settings:**

    - For ImageNet (1000 classes): ``lambda_reg=0.01``
    - For smaller problems: ``lambda_reg=0.01`` to ``0.1``

    References
    ----------
    1. Huang, J., Xi, H., Zhang, L., Yao, H., Qiu, Y., & Wei, H. (2024).
       "Conformal Prediction for Deep Classifier via Label Ranking."
       International Conference on Machine Learning (ICML).

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.nonconformity.classification import saps_nonconformity
    >>> y_true = np.array([0, 1, 2])
    >>> y_prob = np.array([
    ...     [0.7, 0.2, 0.1],  # true class rank 1, score = u * 0.7
    ...     [0.1, 0.6, 0.3],  # true class rank 1, score = u * 0.6
    ...     [0.5, 0.4, 0.1],  # true class rank 3, score = 0.5 + (3-2+u) * 0.01
    ... ])
    >>> scores = saps_nonconformity(y_true, y_prob, lambda_reg=0.01, random_state=42)
    >>> # First two samples have low scores (true class is top-ranked)
    >>> # Third sample has higher score (true class is rank 3)
    """
    y_true, y_prob, n_classes = _validate_inputs(y_true, y_prob)
    n_samples = len(y_true)

    if lambda_reg < 0:
        raise ValueError(f"`lambda_reg` must be >= 0, got {lambda_reg}.")

    rng = np.random.default_rng(random_state)
    u = rng.uniform(size=n_samples)

    # Use parallel processing for large datasets
    if parallel and n_samples > 100000:
        scores = np.array(
            Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_saps_single_sample)(y_prob[i], y_true[i], u[i], lambda_reg) for i in range(n_samples)
            )
        )
    else:
        scores = np.zeros(n_samples)
        for i in range(n_samples):
            scores[i] = _saps_single_sample(y_prob[i], y_true[i], u[i], lambda_reg)

    return scores
