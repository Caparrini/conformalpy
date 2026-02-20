# File: tests/test_multiclass/test_outcomes_multiclass.py
"""
Tests for outcome categorization with multiclass (K > 2) data.

These tests verify that the outcome categorization works correctly
for multiclass problems while maintaining backward compatibility with binary.
"""

import numpy as np
import pytest

from conformalpy.outcomes.categorization import (
    BINARY_OUTCOMES,
    MULTICLASS_OUTCOMES,
    categorize_outcomes,
    categorize_outcomes_vectorized,
    get_outcome_keys,
    get_outcome_mask,
    outcome_counts,
    outcome_indicators,
    outcome_proportions,
    outcome_summary,
)

# =============================================================================
# Test: Multiclass Outcome Categorization
# =============================================================================


class TestCategorizeOutcomesMulticlass:
    """Tests for categorize_outcomes with multiclass data."""

    def test_singleton_correct_multiclass(self):
        """SC when |S| = 1 and y in S for any class."""
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        assert all(o == "SC" for o in outcomes), f"All should be SC, got {outcomes}"

    def test_singleton_incorrect_multiclass(self):
        """SI when |S| = 1 and y not in S for any class."""
        prediction_sets = [{1}, {0}, {0}, {0}, {0}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        assert all(o == "SI" for o in outcomes), f"All should be SI, got {outcomes}"

    def test_multiset_covered_is_mc(self):
        """Multi-set containing true class should be MC for multiclass."""
        prediction_sets = [{0, 1}, {1, 2, 3}, {0, 2, 4}, {0, 1, 2, 3}, {1, 2, 3, 4}]
        y_true = np.array([0, 2, 4, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        for i, (o, ps, y) in enumerate(zip(outcomes, prediction_sets, y_true)):
            assert y in ps, f"Test setup error: y={y} not in {ps}"
            assert o == "MC", f"Sample {i}: covered set {ps} with y={y} should be MC, got {o}"

    def test_multiset_uncovered_is_mu(self):
        """Multi-set NOT containing true class should be MU for multiclass."""
        prediction_sets = [{1, 2}, {0, 2}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        for i, (o, ps, y) in enumerate(zip(outcomes, prediction_sets, y_true)):
            assert y not in ps, f"Test setup error: y={y} is in {ps}"
            assert o == "MU", f"Sample {i}: uncovered set {ps} with y={y} should be MU, got {o}"

    def test_full_set_is_mc(self):
        """Full set (|S| = K) should be MC (always covered)."""
        full_set = {0, 1, 2, 3, 4}
        prediction_sets = [full_set.copy() for _ in range(5)]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        for o in outcomes:
            assert o == "MC", f"Full set should be MC, got {o}"

    def test_empty_set_multiclass(self):
        """Empty sets should be 'Empty' regardless of true label."""
        prediction_sets = [set(), set(), set()]
        y_true = np.array([0, 2, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=5)

        assert all(o == "Empty" for o in outcomes), f"All should be Empty, got {outcomes}"

    def test_mixed_outcomes_multiclass(self):
        """Test mixed outcomes in a 4-class problem."""
        prediction_sets = [
            {0},  # SC if y=0
            {1},  # SI if y=0
            {0, 1},  # MC if y=1 (covered multi-set)
            {2, 3},  # MU if y=0 (uncovered multi-set)
            set(),  # Empty
            {0, 1, 2, 3},  # MC if y=3 (full set, covered)
        ]
        y_true = np.array([0, 0, 1, 0, 2, 3])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=4)

        assert outcomes[0] == "SC", f"Expected SC for singleton correct, got {outcomes[0]}"
        assert outcomes[1] == "SI", f"Expected SI for singleton incorrect, got {outcomes[1]}"
        assert outcomes[2] == "MC", f"Expected MC for covered multi-set, got {outcomes[2]}"
        assert outcomes[3] == "MU", f"Expected MU for uncovered multi-set, got {outcomes[3]}"
        assert outcomes[4] == "Empty", f"Expected Empty for empty set, got {outcomes[4]}"
        assert outcomes[5] == "MC", f"Expected MC for full set, got {outcomes[5]}"

    def test_auto_detect_n_classes(self):
        """Auto-detection should use multiclass outcomes when K>2."""
        prediction_sets = [{0}, {1}, {0, 1, 2}]
        y_true = np.array([0, 0, 1])

        # Auto-detect: max label is 2, so n_classes=3
        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC"
        assert outcomes[1] == "SI"
        assert outcomes[2] == "MC"


# =============================================================================
# Test: Backward Compatibility for Binary Classification
# =============================================================================


class TestBackwardCompatibilityBinary:
    """Tests for backward compatibility with binary (2-class) classification."""

    def test_binary_ts0_outcome(self):
        """TS0 should be produced for 2-class problems when true=0."""
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=2)

        assert all(o == "TS0" for o in outcomes), f"Expected TS0, got {outcomes}"

    def test_binary_ts1_outcome(self):
        """TS1 should be produced for 2-class problems when true=1."""
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([1, 1, 1])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=2)

        assert all(o == "TS1" for o in outcomes), f"Expected TS1, got {outcomes}"

    def test_binary_all_outcomes(self):
        """Test all 5 binary outcomes in a single call."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=2)

        assert outcomes[0] == "SC", f"Expected SC, got {outcomes[0]}"
        assert outcomes[1] == "SI", f"Expected SI, got {outcomes[1]}"
        assert outcomes[2] == "TS0", f"Expected TS0, got {outcomes[2]}"
        assert outcomes[3] == "TS1", f"Expected TS1, got {outcomes[3]}"
        assert outcomes[4] == "Empty", f"Expected Empty, got {outcomes[4]}"

    def test_binary_auto_detection_uses_ts(self):
        """Auto-detected binary should still use TS0/TS1."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0, 1])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[2] == "TS0"
        assert outcomes[3] == "TS1"

    def test_n_classes_2_explicit_matches_auto(self):
        """Explicit n_classes=2 should match auto-detected binary."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        auto = categorize_outcomes(prediction_sets, y_true)
        explicit = categorize_outcomes(prediction_sets, y_true, n_classes=2)

        np.testing.assert_array_equal(auto, explicit)


# =============================================================================
# Test: Vectorized Categorization
# =============================================================================


class TestCategorizeOutcomesVectorized:
    """Tests for vectorized outcome categorization."""

    def test_vectorized_matches_loop_multiclass(self):
        """Vectorized should match loop-based for multiclass."""
        np.random.seed(42)
        n_samples = 100
        n_classes = 5

        prediction_sets = []
        for _ in range(n_samples):
            size = np.random.randint(0, n_classes + 1)
            if size == 0:
                prediction_sets.append(set())
            else:
                prediction_sets.append(set(np.random.choice(n_classes, size, replace=False)))

        y_true = np.random.randint(0, n_classes, n_samples)

        outcomes_loop = categorize_outcomes(prediction_sets, y_true, n_classes=n_classes)
        outcomes_vec = categorize_outcomes_vectorized(prediction_sets, y_true, n_classes=n_classes)

        np.testing.assert_array_equal(outcomes_loop, outcomes_vec)

    def test_vectorized_performance_large_dataset(self):
        """Vectorized should handle large datasets efficiently."""
        np.random.seed(42)
        n_samples = 10000

        prediction_sets = [
            {0} if np.random.rand() < 0.3 else ({1} if np.random.rand() < 0.5 else {0, 1}) for _ in range(n_samples)
        ]
        y_true = np.random.randint(0, 2, n_samples)

        outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

        assert len(outcomes) == n_samples

    def test_vectorized_multiclass_mc_mu(self):
        """Vectorized should produce MC/MU for multiclass."""
        prediction_sets = [{0, 1, 2}, {1, 2}, {0}]
        y_true = np.array([1, 0, 0])

        outcomes = categorize_outcomes_vectorized(prediction_sets, y_true, n_classes=3)

        assert outcomes[0] == "MC"  # {0,1,2} contains y=1
        assert outcomes[1] == "MU"  # {1,2} does not contain y=0
        assert outcomes[2] == "SC"  # {0} contains y=0


# =============================================================================
# Test: Outcome Counts and Proportions
# =============================================================================


class TestOutcomeCountsMulticlass:
    """Tests for outcome_counts with multiclass data."""

    def test_counts_sum_to_n_samples(self):
        """Counts should sum to total number of samples."""
        prediction_sets = [{0}, {1}, {2}, {0, 1}, {1, 2}, set()]
        y_true = np.array([0, 0, 0, 1, 0, 2])

        counts = outcome_counts(prediction_sets, y_true, n_classes=3)

        assert sum(counts.values()) == len(prediction_sets)

    def test_proportions_sum_to_one(self):
        """Proportions should sum to 1.0."""
        prediction_sets = [{0}, {1}, {2}, {0, 1}, {1, 2}, set()]
        y_true = np.array([0, 0, 0, 1, 0, 2])

        proportions = outcome_proportions(prediction_sets, y_true, n_classes=3)

        assert abs(sum(proportions.values()) - 1.0) < 1e-10

    def test_multiclass_counts_have_mc_mu_keys(self):
        """Multiclass counts should have MC/MU keys, not TS0/TS1."""
        prediction_sets = [{0}, {1}, {0, 1, 2}]
        y_true = np.array([0, 0, 1])

        counts = outcome_counts(prediction_sets, y_true, n_classes=3)

        assert "MC" in counts
        assert "MU" in counts
        assert "TS0" not in counts
        assert "TS1" not in counts

    def test_binary_counts_have_ts_keys(self):
        """Binary counts should have TS0/TS1 keys, not MC/MU."""
        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        counts = outcome_counts(prediction_sets, y_true, n_classes=2)

        assert "TS0" in counts
        assert "TS1" in counts
        assert "MC" not in counts
        assert "MU" not in counts


# =============================================================================
# Test: Outcome Summary
# =============================================================================


class TestOutcomeSummaryMulticlass:
    """Tests for outcome_summary with multiclass data."""

    def test_summary_coverage_correct(self):
        """Coverage should equal (SC + MC) / total for multiclass."""
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        summary = outcome_summary(prediction_sets, y_true, n_classes=5)

        assert summary["coverage"] == 1.0

    def test_summary_coverage_multiclass_with_mc(self):
        """Coverage should include MC but not MU."""
        prediction_sets = [{0}, {1, 2}, {0, 2}]
        y_true = np.array([0, 1, 1])

        summary = outcome_summary(prediction_sets, y_true, n_classes=3)

        # SC=1 ({0}→y=0), MC=1 ({1,2}→y=1), MU=1 ({0,2}→y=1 not in set)
        assert summary["coverage"] == pytest.approx(2 / 3)

    def test_summary_confidence_rate(self):
        """Confidence rate should equal singleton rate."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0, 1])

        summary = outcome_summary(prediction_sets, y_true, n_classes=2)

        assert summary["confidence_rate"] == 0.5

    def test_summary_accuracy_when_confident(self):
        """Accuracy when confident = SC / (SC + SI)."""
        prediction_sets = [{0}, {0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0, 1])

        summary = outcome_summary(prediction_sets, y_true, n_classes=2)

        assert abs(summary["accuracy_when_confident"] - 2 / 3) < 1e-10


# =============================================================================
# Test: Outcome Indicators and Masks
# =============================================================================


class TestOutcomeIndicatorsMulticlass:
    """Tests for outcome_indicators and get_outcome_mask."""

    def test_indicators_are_boolean(self):
        """Indicator arrays should be boolean."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        indicators = outcome_indicators(prediction_sets, y_true, n_classes=2)

        for name, arr in indicators.items():
            assert arr.dtype == bool, f"Indicator {name} should be boolean"

    def test_indicators_mutually_exclusive(self):
        """Each sample should belong to exactly one outcome."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        indicators = outcome_indicators(prediction_sets, y_true, n_classes=2)

        total = sum(indicators[k].astype(int) for k in indicators)
        np.testing.assert_array_equal(total, np.ones(len(prediction_sets)))

    def test_multiclass_indicators_mutually_exclusive(self):
        """Each sample should belong to exactly one outcome in multiclass."""
        prediction_sets = [{0}, {1}, {0, 1, 2}, {1, 2}, set()]
        y_true = np.array([0, 0, 1, 0, 2])

        indicators = outcome_indicators(prediction_sets, y_true, n_classes=3)

        total = sum(indicators[k].astype(int) for k in indicators)
        np.testing.assert_array_equal(total, np.ones(len(prediction_sets)))

    def test_multiclass_indicators_have_mc_mu(self):
        """Multiclass indicators should have MC/MU keys."""
        prediction_sets = [{0}, {1}, {0, 1, 2}]
        y_true = np.array([0, 0, 1])

        indicators = outcome_indicators(prediction_sets, y_true, n_classes=3)

        assert "MC" in indicators
        assert "MU" in indicators
        assert "TS0" not in indicators

    def test_mask_single_outcome(self):
        """get_outcome_mask with single outcome."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, "SC", n_classes=2)

        expected = np.array([True, False, False, False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_mask_multiple_outcomes(self):
        """get_outcome_mask with multiple outcomes."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, ["TS0", "TS1"], n_classes=2)

        expected = np.array([False, False, True, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_mask_mc_mu_multiclass(self):
        """get_outcome_mask with MC/MU for multiclass."""
        prediction_sets = [{0}, {0, 1, 2}, {1, 2}]
        y_true = np.array([0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, ["MC", "MU"], n_classes=3)

        expected = np.array([False, True, True])
        np.testing.assert_array_equal(mask, expected)


# =============================================================================
# Test: get_outcome_keys
# =============================================================================


class TestGetOutcomeKeys:
    """Tests for get_outcome_keys utility."""

    def test_binary_keys(self):
        """Binary should return TS0/TS1 keys."""
        keys = get_outcome_keys(2)
        assert keys == list(BINARY_OUTCOMES)

    def test_multiclass_keys(self):
        """Multiclass should return MC/MU keys."""
        keys = get_outcome_keys(5)
        assert keys == list(MULTICLASS_OUTCOMES)

    def test_none_defaults_to_binary(self):
        """None should default to binary keys."""
        keys = get_outcome_keys(None)
        assert keys == list(BINARY_OUTCOMES)


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases in outcome categorization."""

    def test_single_sample(self):
        """Should work with single sample."""
        prediction_sets = [{0}]
        y_true = np.array([0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC"

    def test_all_empty_sets(self):
        """Should handle all empty sets."""
        prediction_sets = [set(), set(), set()]
        y_true = np.array([0, 1, 2])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=3)

        assert all(o == "Empty" for o in outcomes)

    def test_all_full_sets_3class(self):
        """Should handle all full sets for 3-class problem."""
        full_set = {0, 1, 2}
        prediction_sets = [full_set.copy(), full_set.copy(), full_set.copy()]
        y_true = np.array([0, 1, 2])

        outcomes = categorize_outcomes(prediction_sets, y_true, n_classes=3)

        assert all(o == "MC" for o in outcomes)

    def test_length_mismatch_raises(self):
        """Should raise error for length mismatch."""
        prediction_sets = [{0}, {1}]
        y_true = np.array([0, 1, 2])

        with pytest.raises(ValueError, match="Length mismatch"):
            categorize_outcomes(prediction_sets, y_true)
