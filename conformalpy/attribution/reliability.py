# conformalpy/attribution/reliability.py

import numpy as np

def reliability_score(y_true, pred_sets, p_values=None,
                      lam=0.5, mu=1.0, gamma=0.0):
    """
    Compute a conformal reliability score for each prediction.

    The score combines coverage (whether the true label is contained in the
    prediction set) and set size (efficiency) into a single scalar per sample.
    Optionally, an additional term based on the margin between conformal
    p-values can be added.

    In the binary case with ``gamma=0``, the score takes one of four values:

    * ``1``            : correct one-element set (``{y}``)
    * ``1 - lam``      : correct two-element set (``{0, 1}``)
    * ``-lam``         : incorrect non-empty set
    * ``-mu``          : empty prediction set (no-set)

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
        Penalty parameter for errors and inefficient sets. For a correct
        two-element prediction set, the base reliability is ``1 - lam``;
        for any incorrect non-empty set it is ``-lam``.

    mu : float, default=1.0
        Penalty for empty prediction sets (no-set). The base reliability
        for no-sets is ``-mu``.

    gamma : float, default=0.0
        Weight of the p-value margin term. If non-zero and ``p_values`` is
        provided, a margin
        ``m_i = max(p_i) - second_max(p_i)`` is computed (in the binary case,
        simply ``|p0 - p1|`` after sorting in descending order) and added as
        ``gamma * m_i`` to the score.

    Returns
    -------
    r : ndarray of shape (n_samples,)
        Reliability scores for each sample. In the binary case with
        ``gamma=0``, the possible values are ``{1, 1 - lam, -lam, -mu}``.

    Notes
    -----
    This function is designed for **binary classification** and for ordering
    predictions by their operational usefulness (correct and decisive vs.
    correct but non-discriminative vs. incorrect / no-set). The score is not
    a calibrated probability.
    """
    n = len(y_true)
    r = np.zeros(n, dtype=float)

    for i in range(n):
        y = y_true[i]
        G = set(pred_sets[i])
        s = len(G)
        c = 1 if y in G else 0

        # Base term r0
        if s == 0:
            r0 = -mu  # no-set
        else:
            if c == 1:
                if s == 1:
                    r0 = 1.0           # correct one-set
                else:  # s == 2
                    r0 = 1.0 - lam     # correct two-set
            else:
                r0 = -lam             # incorrect non-empty set

        # Optional p-value margin term
        margin_term = 0.0
        if gamma != 0.0 and p_values is not None:
            p0, p1 = p_values[i]
            p_sorted = sorted([p0, p1], reverse=True)
            m = p_sorted[0] - p_sorted[1]
            margin_term = gamma * m

        r[i] = r0 + margin_term

    return r
