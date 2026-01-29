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
