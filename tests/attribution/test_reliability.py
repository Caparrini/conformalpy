import numpy as np
import pytest

from conformalpy.attribution.reliability import continuous_cap_score, discrete_cap_score


def test_discrete_cap_score_basic_cases_default_params():
    """Check the four main cases with default lam=0.5, mu=1.0, gamma=0."""
    # y_true:     0      0        1        0        0
    y_true = [0, 0, 1, 0, 0]
    # pred_sets: {0}   {0,1}    {1}      {1}      {}
    pred_sets = [[0], [0, 1], [1], [1], []]

    r = discrete_cap_score(y_true, pred_sets, lam=0.5, mu=1.0, gamma=0.0)

    # expected:
    # [0]     -> correct one-set        ->  1.0
    # [0,1]   -> correct two-set        ->  0.5  (1 - lam)
    # [1]     -> correct one-set        ->  1.0
    # [1]     with y=0 -> incorrect set -> -0.5  (-lam)
    # []      -> no-set                 -> -1.0  (-mu)
    expected = np.array([1.0, 0.5, 1.0, -0.5, -1.0])
    assert np.allclose(r, expected)


def test_discrete_cap_score_respects_lam_and_mu():
    """lam controls penalty for errors/two-sets, mu for no-sets."""
    y_true = [0, 0, 0]
    pred_sets = [[0, 1], [1], []]  # two-set correct, one-set incorrect, no-set

    r = discrete_cap_score(y_true, pred_sets, lam=0.2, mu=2.0, gamma=0.0)

    # two-set correct    -> 1 - lam = 0.8
    # one-set incorrect  -> -lam    = -0.2
    # no-set             -> -mu     = -2.0
    expected = np.array([0.8, -0.2, -2.0])
    assert np.allclose(r, expected)


def test_discrete_cap_score_with_pvalues_and_gamma():
    """Gamma * margin is added on top of the base CAP score."""
    y_true = [0, 0]
    pred_sets = [[0], [0, 1]]  # one-set correct, two-set correct

    # p-values per sample: [p0, p1]
    p_values = np.array(
        [
            [0.9, 0.1],  # margin = 0.8
            [0.6, 0.4],  # margin = 0.2
        ]
    )

    lam = 0.5
    gamma = 0.25

    r = discrete_cap_score(y_true, pred_sets, p_values=p_values, lam=lam, mu=1.0, gamma=gamma)

    # base:
    # sample 0: correct one-set -> 1.0
    # sample 1: correct two-set -> 1 - lam = 0.5
    # margins:
    # sample 0: 0.9 - 0.1 = 0.8 -> gamma * m = 0.25 * 0.8 = 0.2
    # sample 1: 0.6 - 0.4 = 0.2 -> gamma * m = 0.25 * 0.2 = 0.05
    expected = np.array([1.0 + 0.2, 0.5 + 0.05])
    assert np.allclose(r, expected)


def test_discrete_cap_score_gamma_ignored_if_pvalues_is_none():
    """If p_values is None, gamma must have no effect."""
    y_true = [0, 0]
    pred_sets = [[0], [0, 1]]

    r_gamma0 = discrete_cap_score(y_true, pred_sets, p_values=None, lam=0.5, mu=1.0, gamma=0.0)
    r_gamma1 = discrete_cap_score(y_true, pred_sets, p_values=None, lam=0.5, mu=1.0, gamma=0.5)

    # Both should be identical since p_values is None
    assert np.allclose(r_gamma0, r_gamma1)


def test_discrete_cap_score_accepts_numpy_and_lists():
    """Function should work with both lists and numpy arrays."""
    y_true = np.array([0, 1])
    pred_sets = [np.array([0]), np.array([0, 1])]

    r = discrete_cap_score(y_true, pred_sets, lam=0.5, mu=1.0, gamma=0.0)

    # first: correct one-set -> 1.0
    # second: correct two-set -> 0.5
    expected = np.array([1.0, 0.5])
    assert np.allclose(r, expected)


# =============================================================================
# Tests for continuous_cap_score
# =============================================================================


class TestContinuousCAPScoreBasic:
    """Basic tests for continuous_cap_score."""

    def test_basic_binary_example(self):
        """Test basic binary classification example from docstring."""
        p_values = np.array([[0.8, 0.2], [0.3, 0.9], [0.5, 0.5]])
        y_true = np.array([0, 1, 0])
        lam = 0.5

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=lam)

        # Sample 0: y=0, p_true=0.8, p_other=0.2, r = 0.8 - 0.5*0.2 = 0.7
        # Sample 1: y=1, p_true=0.9, p_other=0.3, r = 0.9 - 0.5*0.3 = 0.75
        # Sample 2: y=0, p_true=0.5, p_other=0.5, r = 0.5 - 0.5*0.5 = 0.25
        expected_r = np.array([0.7, 0.75, 0.25])
        expected_p_true = np.array([0.8, 0.9, 0.5])
        expected_p_other = np.array([0.2, 0.3, 0.5])

        np.testing.assert_allclose(r, expected_r)
        np.testing.assert_allclose(p_true, expected_p_true)
        np.testing.assert_allclose(p_other, expected_p_other)

    def test_output_shapes(self):
        """Test that outputs have correct shapes."""
        p_values = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5], [0.1, 0.9]])
        y_true = np.array([0, 1, 0, 1])

        r, p_true, p_other = continuous_cap_score(p_values, y_true)

        assert r.shape == (4,)
        assert p_true.shape == (4,)
        assert p_other.shape == (4,)

    def test_output_range(self):
        """Test that r is in the expected range [-lam, 1]."""
        # Generate random p-values
        np.random.seed(42)
        p_values = np.random.rand(100, 2)
        y_true = np.random.randint(0, 2, size=100)
        lam = 0.5

        r, _, _ = continuous_cap_score(p_values, y_true, lam=lam)

        assert np.all(r >= -lam), f"Min r = {r.min()}, expected >= {-lam}"
        assert np.all(r <= 1.0), f"Max r = {r.max()}, expected <= 1.0"


class TestContinuousCAPScoreLambda:
    """Tests for different lambda values."""

    def test_lambda_zero_equals_p_true(self):
        """When lam=0, r should equal p_true."""
        p_values = np.array([[0.8, 0.2], [0.3, 0.9]])
        y_true = np.array([0, 1])

        r, p_true, _ = continuous_cap_score(p_values, y_true, lam=0.0)

        np.testing.assert_allclose(r, p_true)

    def test_lambda_one_max_penalty(self):
        """When lam=1, r = p_true - p_other."""
        p_values = np.array([[0.8, 0.2], [0.3, 0.9]])
        y_true = np.array([0, 1])

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=1.0)

        expected = p_true - p_other
        np.testing.assert_allclose(r, expected)

    def test_different_lambda_values(self):
        """Test with different lambda values."""
        p_values = np.array([[0.8, 0.4]])
        y_true = np.array([0])

        for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
            r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=lam)
            expected = 0.8 - lam * 0.4
            np.testing.assert_allclose(r, [expected])


class TestContinuousCAPScoreEdgeCases:
    """Tests for edge cases."""

    def test_perfect_prediction(self):
        """Test with p_true=1, p_other=0 (ideal case)."""
        p_values = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_true = np.array([0, 1])

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=0.5)

        # r = 1.0 - 0.5 * 0.0 = 1.0
        np.testing.assert_allclose(r, [1.0, 1.0])
        np.testing.assert_allclose(p_true, [1.0, 1.0])
        np.testing.assert_allclose(p_other, [0.0, 0.0])

    def test_worst_case_prediction(self):
        """Test with p_true=0, p_other=1 (worst case)."""
        p_values = np.array([[0.0, 1.0], [1.0, 0.0]])
        y_true = np.array([0, 1])
        lam = 0.5

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=lam)

        # r = 0.0 - 0.5 * 1.0 = -0.5
        np.testing.assert_allclose(r, [-0.5, -0.5])
        np.testing.assert_allclose(p_true, [0.0, 0.0])
        np.testing.assert_allclose(p_other, [1.0, 1.0])

    def test_uniform_p_values(self):
        """Test with equal p-values for both classes."""
        p_values = np.array([[0.5, 0.5], [0.3, 0.3]])
        y_true = np.array([0, 1])
        lam = 0.5

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=lam)

        # r = 0.5 - 0.5 * 0.5 = 0.25 for first sample
        # r = 0.3 - 0.5 * 0.3 = 0.15 for second sample
        np.testing.assert_allclose(r, [0.25, 0.15])


class TestContinuousCAPScoreMulticlass:
    """Tests for multiclass classification (n_classes > 2)."""

    def test_multiclass_three_classes(self):
        """Test with 3 classes."""
        p_values = np.array(
            [
                [0.8, 0.1, 0.1],  # y=0, p_true=0.8, p_other=max(0.1, 0.1)=0.1
                [0.1, 0.7, 0.2],  # y=1, p_true=0.7, p_other=max(0.1, 0.2)=0.2
                [0.2, 0.3, 0.5],  # y=2, p_true=0.5, p_other=max(0.2, 0.3)=0.3
            ]
        )
        y_true = np.array([0, 1, 2])
        lam = 0.5

        r, p_true, p_other = continuous_cap_score(p_values, y_true, lam=lam)

        expected_p_true = np.array([0.8, 0.7, 0.5])
        expected_p_other = np.array([0.1, 0.2, 0.3])
        expected_r = expected_p_true - lam * expected_p_other

        np.testing.assert_allclose(p_true, expected_p_true)
        np.testing.assert_allclose(p_other, expected_p_other)
        np.testing.assert_allclose(r, expected_r)

    def test_multiclass_p_other_is_max(self):
        """Test that p_other is the max of incorrect classes."""
        p_values = np.array(
            [
                [0.5, 0.1, 0.4],  # y=0, p_other should be max(0.1, 0.4) = 0.4
            ]
        )
        y_true = np.array([0])

        _, _, p_other = continuous_cap_score(p_values, y_true)

        np.testing.assert_allclose(p_other, [0.4])


class TestContinuousCAPScoreValidation:
    """Tests for input validation."""

    def test_shape_mismatch_raises(self):
        """Test that mismatched shapes raise ValueError."""
        p_values = np.array([[0.8, 0.2], [0.3, 0.7]])
        y_true = np.array([0, 1, 0])  # Wrong length

        with pytest.raises(ValueError, match="must match"):
            continuous_cap_score(p_values, y_true)

    def test_invalid_lambda_raises(self):
        """Test that invalid lambda values raise ValueError."""
        p_values = np.array([[0.8, 0.2]])
        y_true = np.array([0])

        with pytest.raises(ValueError, match="lam must be"):
            continuous_cap_score(p_values, y_true, lam=-0.1)

        with pytest.raises(ValueError, match="lam must be"):
            continuous_cap_score(p_values, y_true, lam=1.5)

    def test_accepts_lists(self):
        """Test that function accepts lists as input."""
        p_values = [[0.8, 0.2], [0.3, 0.7]]
        y_true = [0, 1]

        r, p_true, p_other = continuous_cap_score(p_values, y_true)

        assert isinstance(r, np.ndarray)
        assert isinstance(p_true, np.ndarray)
        assert isinstance(p_other, np.ndarray)


class TestContinuousCAPScoreInterpretation:
    """Tests for score interpretation."""

    def test_high_r_means_good_prediction(self):
        """High p_true and low p_other should give high r."""
        # Good prediction: high p_true, low p_other
        p_values_good = np.array([[0.95, 0.05]])
        # Bad prediction: low p_true, high p_other
        p_values_bad = np.array([[0.05, 0.95]])

        y_true = np.array([0])

        r_good, _, _ = continuous_cap_score(p_values_good, y_true)
        r_bad, _, _ = continuous_cap_score(p_values_bad, y_true)

        assert r_good[0] > r_bad[0], "Good prediction should have higher r"
        assert r_good[0] > 0.5, "Good prediction should have r > 0.5"
        assert r_bad[0] < 0, "Bad prediction should have r < 0"
