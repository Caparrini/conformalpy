# conformalpy/attribution/reliability.py

import numpy as np


def discrete_cap_score(y_true, pred_sets, p_values=None, lam=0.5, mu=1.0, gamma=0.0):
    """
    Compute a discrete CAP score for each conformal prediction.

    CAP (Conformal Attribution of Predictability) combines coverage (whether
    the true label is contained in the prediction set) and set size (efficiency)
    into a single scalar per sample.

    In the binary case with ``gamma=0``, the score takes one of four discrete values:

    * ``1``            : correct one-element set (``{y}``) — ideal prediction
    * ``1 - lam``      : correct two-element set (``{0, 1}``) — uncertain but covered
    * ``-lam``         : incorrect non-empty set — prediction error
    * ``-mu``          : empty prediction set (no-set) — prediction failure

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.

    pred_sets : sequence of array-like
        Conformal prediction sets, one per sample. Each element is converted
        to a :class:`set`, e.g. ``[ [0], [0, 1], [], ... ]``.

    p_values : array-like of shape (n_samples, 2), default=None
        Conformal p-values per class for each sample. Only used if
        ``gamma != 0.0``. This implementation assumes **binary
        classification** and expects two columns (``[p_class0, p_class1]``).

    lam : float, default=0.5
        Penalty parameter for inefficient sets and errors. For a correct
        two-element prediction set, the CAP score is ``1 - lam``;
        for any incorrect non-empty set it is ``-lam``.

    mu : float, default=1.0
        Penalty for empty prediction sets (no-set). The CAP score
        for no-sets is ``-mu``.

    gamma : float, default=0.0
        Weight of the p-value margin term. If non-zero and ``p_values`` is
        provided, a margin ``m_i = max(p_i) - second_max(p_i)`` is computed
        and added as ``gamma * m_i`` to the score, making it continuous.

    Returns
    -------
    cap : ndarray of shape (n_samples,)
        CAP scores for each sample. In the binary case with ``gamma=0``,
        the possible values are ``{1, 1 - lam, -lam, -mu}``.

    Examples
    --------
    >>> from conformalpy.attribution import discrete_cap_score
    >>> y_true = [0, 1, 0, 1]
    >>> pred_sets = [[0], [0, 1], [1], []]
    >>> cap = discrete_cap_score(y_true, pred_sets, lam=0.5, mu=1.0)
    >>> print(cap)
    [ 1.   0.5 -0.5 -1. ]

    Notes
    -----
    This function is designed for **binary classification** and produces
    discrete scores that categorize predictions by their operational usefulness:
    correct and decisive (1) > correct but uncertain (1-λ) > incorrect (-λ) > no prediction (-μ).

    The score is not a calibrated probability but a utility-based metric for
    ranking and attributing prediction quality.
    """
    n = len(y_true)
    cap = np.zeros(n, dtype=float)

    for i in range(n):
        y = y_true[i]
        G = set(pred_sets[i])
        s = len(G)
        c = 1 if y in G else 0

        # Base CAP score
        if s == 0:
            cap_base = -mu  # no-set
        else:
            if c == 1:
                if s == 1:
                    cap_base = 1.0  # correct one-set
                else:  # s == 2
                    cap_base = 1.0 - lam  # correct two-set
            else:
                cap_base = -lam  # incorrect non-empty set

        # Optional p-value margin term (makes score continuous)
        margin_term = 0.0
        if gamma != 0.0 and p_values is not None:
            p0, p1 = p_values[i]
            p_sorted = sorted([p0, p1], reverse=True)
            m = p_sorted[0] - p_sorted[1]
            margin_term = gamma * m

        cap[i] = cap_base + margin_term

    return cap


def continuous_cap_score(p_values, y_true, lam=0.5):
    """
    Compute continuous CAP score based on conformal p-values.

    The continuous CAP score uses p-values directly instead of discretizing
    into coverage/set-size, preserving the full information from conformal
    prediction. This is the recommended approach for SHAP-based attribution.

    The score is computed as:

    .. math::

        r(x) = p_{\\text{true}}(x) - \\lambda \\cdot p_{\\text{other}}(x)

    where:

    - :math:`p_{\\text{true}}` is the p-value of the true class (coverage proxy)
    - :math:`p_{\\text{other}}` is the max p-value of incorrect classes (inefficiency proxy)
    - :math:`\\lambda \\in [0, 1]` is the trade-off parameter

    Parameters
    ----------
    p_values : array-like of shape (n_samples, n_classes)
        Conformal p-values for each class, typically from
        ``ConformalClassifier.predict_p_values()``.

    y_true : array-like of shape (n_samples,)
        True class labels (integers in range ``[0, n_classes)``).

    lam : float, default=0.5
        Trade-off parameter between coverage and efficiency.
        Higher values penalize inefficiency (large prediction sets) more.

    Returns
    -------
    r_scores : ndarray of shape (n_samples,)
        Continuous CAP scores in range ``[-lam, 1]``.

    p_true : ndarray of shape (n_samples,)
        P-values of the true class for each sample.

    p_other : ndarray of shape (n_samples,)
        Maximum p-value among incorrect classes for each sample.

    Examples
    --------
    >>> import numpy as np
    >>> from conformalpy.attribution import continuous_cap_score
    >>> p_values = np.array([[0.8, 0.2], [0.3, 0.9], [0.5, 0.5]])
    >>> y_true = np.array([0, 1, 0])
    >>> r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=0.5)
    >>> print(r)
    [0.7 0.75 0.25]

    Notes
    -----
    **Interpretation of the score:**

    - High ``r`` (close to 1): High p-value for true class, low for others.
      This indicates a confident, correct prediction likely to be a singleton.
    - Low ``r`` (close to -λ): Low p-value for true class, high for others.
      This indicates the true class may not be covered and prediction is uncertain.

    **Relationship to discrete CAP score:**

    The continuous version generalizes the discrete version:

    - Coverage ``c ≈ 1`` when ``p_true > α``
    - Set size ``s ≈ 1 + (p_other > α)``
    - ``r_discrete ≈ threshold(r_continuous)``

    **Advantages over discrete:**

    - Preserves full information from conformal p-values
    - Valid target for SHAP decomposition
    - Higher granularity for ranking predictions

    See Also
    --------
    discrete_cap_score : Discrete version based on coverage and set size.
    ConformalClassifier.predict_p_values : Compute p-values for classification.

    References
    ----------
    Based on the CAP (Conformal Attribution of Predictability) methodology
    for understanding model reliability through conformal prediction.
    """
    p_values = np.asarray(p_values)
    y_true = np.asarray(y_true)

    n_samples, n_classes = p_values.shape

    if len(y_true) != n_samples:
        raise ValueError(
            f"Number of samples in p_values ({n_samples}) and y_true ({len(y_true)}) must match."
        )

    if not (0 <= lam <= 1):
        raise ValueError(f"lam must be in [0, 1], got {lam}")

    # P-value of the true class
    p_true = p_values[np.arange(n_samples), y_true]

    # P-value of the "other" class(es)
    # For binary: simply the other class
    # For multiclass: max of all incorrect classes
    if n_classes == 2:
        # Binary case: other class is 1 - y_true
        p_other = p_values[np.arange(n_samples), 1 - y_true]
    else:
        # Multiclass: max over incorrect classes
        mask = np.ones_like(p_values, dtype=bool)
        mask[np.arange(n_samples), y_true] = False
        p_other_masked = np.where(mask, p_values, -np.inf)
        p_other = p_other_masked.max(axis=1)

    # CAP Score: r = p_true - λ * p_other
    r_scores = p_true - lam * p_other

    return r_scores, p_true, p_other
