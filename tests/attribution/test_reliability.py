import numpy as np
import pytest

from conformalpy.attribution.reliability import reliability_score


def test_reliability_basic_cases_default_params():
    """Check the four main cases with default lam=0.5, mu=1.0, gamma=0."""
    # y_true:     0      0        1        0        0
    y_true    = [0,     0,       1,       0,       0]
    # pred_sets: {0}   {0,1}    {1}      {1}      {}
    pred_sets = [[0], [0, 1],  [1],    [1],     []]

    r = reliability_score(y_true, pred_sets, lam=0.5, mu=1.0, gamma=0.0)

    # expected:
    # [0]     -> correct one-set        ->  1.0
    # [0,1]   -> correct two-set        ->  0.5  (1 - lam)
    # [1]     -> correct one-set        ->  1.0
    # [1]     with y=0 -> incorrect set -> -0.5  (-lam)
    # []      -> no-set                 -> -1.0  (-mu)
    expected = np.array([1.0, 0.5, 1.0, -0.5, -1.0])
    assert np.allclose(r, expected)


def test_reliability_respects_lam_and_mu():
    """lam controls penalty for errors/two-sets, mu for no-sets."""
    y_true    = [0, 0, 0]
    pred_sets = [[0, 1], [1], []]  # two-set correct, one-set incorrect, no-set

    r = reliability_score(y_true, pred_sets, lam=0.2, mu=2.0, gamma=0.0)

    # two-set correct    -> 1 - lam = 0.8
    # one-set incorrect  -> -lam    = -0.2
    # no-set             -> -mu     = -2.0
    expected = np.array([0.8, -0.2, -2.0])
    assert np.allclose(r, expected)


def test_reliability_with_pvalues_and_gamma():
    """Gamma * margin is added on top of the base reliability."""
    y_true    = [0, 0]
    pred_sets = [[0], [0, 1]]  # one-set correct, two-set correct

    # p-values per sample: [p0, p1]
    p_values = np.array([
        [0.9, 0.1],   # margin = 0.8
        [0.6, 0.4],   # margin = 0.2
    ])

    lam = 0.5
    gamma = 0.25

    r = reliability_score(y_true, pred_sets, p_values=p_values,
                          lam=lam, mu=1.0, gamma=gamma)

    # base:
    # sample 0: correct one-set -> 1.0
    # sample 1: correct two-set -> 1 - lam = 0.5
    # margins:
    # sample 0: 0.9 - 0.1 = 0.8 -> gamma * m = 0.25 * 0.8 = 0.2
    # sample 1: 0.6 - 0.4 = 0.2 -> gamma * m = 0.25 * 0.2 = 0.05
    expected = np.array([1.0 + 0.2, 0.5 + 0.05])
    assert np.allclose(r, expected)


def test_gamma_ignored_if_pvalues_is_none():
    """If p_values is None, gamma must have no effect."""
    y_true    = [0, 0]
    pred_sets = [[0], [0, 1]]

    r_gamma0 = reliability_score(y_true, pred_sets,
                                 p_values=None, lam=0.5, mu=1.0, gamma=0.0)
    r_gamma1 = reliability_score(y_true, pred_sets,
                                 p_values=None, lam=0.5, mu=1.0, gamma=0.5)

    # Both should be identical since p_values is None
    assert np.allclose(r_gamma0, r_gamma1)


def test_accepts_numpy_and_lists():
    """Function should work with both lists and numpy arrays."""
    y_true = np.array([0, 1])
    pred_sets = [np.array([0]), np.array([0, 1])]

    r = reliability_score(y_true, pred_sets, lam=0.5, mu=1.0, gamma=0.0)

    # first: correct one-set -> 1.0
    # second: correct two-set -> 0.5
    expected = np.array([1.0, 0.5])
    assert np.allclose(r, expected)
