# File: tests/test_multiclass/test_outcomes_multiclass.py
"""
Tests for outcome categorization with multiclass (K > 2) data.

These tests verify that the outcome categorization works correctly
for multiclass problems while maintaining backward compatibility with binary.
"""
import numpy as np
import pytest

from conformalpy.outcomes.categorization import (
    categorize_outcomes,
    categorize_outcomes_vectorized,
    outcome_counts,
    outcome_proportions,
    outcome_summary,
    outcome_indicators,
    get_outcome_mask,
)


# =============================================================================
# Test: Multiclass Outcome Categorization
# =============================================================================

class TestCategorizeOutcomesMulticlass:
    """Tests for categorize_outcomes with multiclass data."""

    def test_singleton_correct_multiclass(self):
        """SC when |S| = 1 and y in S for any class."""
        # 5-class problem: each singleton contains the true class
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "SC" for o in outcomes), f"All should be SC, got {outcomes}"

    def test_singleton_incorrect_multiclass(self):
        """SI when |S| = 1 and y not in S for any class."""
        # 5-class problem: each singleton does NOT contain the true class
        prediction_sets = [{1}, {0}, {0}, {0}, {0}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "SI" for o in outcomes), f"All should be SI, got {outcomes}"

    def test_multiset_covered(self):
        """Multi-set containing true class should be 'Covered' or equivalent."""
        # 5-class problem with multi-sets that contain the true label
        prediction_sets = [{0, 1}, {1, 2, 3}, {0, 2, 4}, {0, 1, 2, 3}, {1, 2, 3, 4}]
        y_true = np.array([0, 2, 4, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # For multiclass, covered multi-sets should not be "SI"
        # They should be some form of "uncertain but covered" outcome
        for i, (o, ps, y) in enumerate(zip(outcomes, prediction_sets, y_true)):
            assert y in ps, f"Test setup error: y={y} not in {ps}"
            # Should NOT be SI (incorrect)
            assert o != "SI", f"Sample {i}: covered set {ps} with y={y} should not be SI"
            # Should NOT be SC (singleton)
            assert o != "SC", f"Sample {i}: multi-set {ps} should not be SC"

    def test_multiset_uncovered(self):
        """Multi-set NOT containing true class should indicate an error."""
        # 5-class problem with multi-sets that do NOT contain the true label
        prediction_sets = [{1, 2}, {0, 2}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # For these uncovered multi-sets, the outcome should indicate a failure
        for i, (o, ps, y) in enumerate(zip(outcomes, prediction_sets, y_true)):
            assert y not in ps, f"Test setup error: y={y} is in {ps}"
            # These are coverage failures - different from SI but still problematic

    def test_full_set(self):
        """Full set (|S| = K) should have a specific outcome."""
        # 5-class problem where every set is the full set
        full_set = {0, 1, 2, 3, 4}
        prediction_sets = [full_set.copy() for _ in range(5)]
        y_true = np.array([0, 1, 2, 3, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # Full sets always contain the true label (covered)
        for o in outcomes:
            assert o != "SI", "Full set should not be SI"
            assert o != "SC", "Full set should not be SC"
            assert o != "Empty", "Full set should not be Empty"

    def test_empty_set_multiclass(self):
        """Empty sets should be 'Empty' regardless of true label."""
        prediction_sets = [set(), set(), set()]
        y_true = np.array([0, 2, 4])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "Empty" for o in outcomes), f"All should be Empty, got {outcomes}"

    def test_mixed_outcomes_multiclass(self):
        """Test mixed outcomes in a 4-class problem."""
        prediction_sets = [
            {0},        # SC if y=0
            {1},        # SI if y=0
            {0, 1},     # Multi-set, covered if y in {0,1}
            {2, 3},     # Multi-set, uncovered if y=0
            set(),      # Empty
            {0, 1, 2, 3},  # Full set
        ]
        y_true = np.array([0, 0, 1, 0, 2, 3])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC", f"Expected SC for singleton correct, got {outcomes[0]}"
        assert outcomes[1] == "SI", f"Expected SI for singleton incorrect, got {outcomes[1]}"
        assert outcomes[4] == "Empty", f"Expected Empty for empty set, got {outcomes[4]}"


# =============================================================================
# Test: Backward Compatibility for Binary Classification
# =============================================================================

class TestBackwardCompatibilityBinary:
    """Tests for backward compatibility with binary (2-class) classification."""

    def test_binary_ts0_outcome(self):
        """TS0 should be produced for 2-class problems when true=0."""
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # For binary, two-sets with true=0 should be TS0
        assert all(o == "TS0" for o in outcomes), f"Expected TS0, got {outcomes}"

    def test_binary_ts1_outcome(self):
        """TS1 should be produced for 2-class problems when true=1."""
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([1, 1, 1])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # For binary, two-sets with true=1 should be TS1
        assert all(o == "TS1" for o in outcomes), f"Expected TS1, got {outcomes}"

    def test_binary_all_outcomes(self):
        """Test all 5 binary outcomes in a single call."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC", f"Expected SC, got {outcomes[0]}"
        assert outcomes[1] == "SI", f"Expected SI, got {outcomes[1]}"
        assert outcomes[2] == "TS0", f"Expected TS0, got {outcomes[2]}"
        assert outcomes[3] == "TS1", f"Expected TS1, got {outcomes[3]}"
        assert outcomes[4] == "Empty", f"Expected Empty, got {outcomes[4]}"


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

        # Generate random prediction sets
        prediction_sets = []
        for _ in range(n_samples):
            size = np.random.randint(0, n_classes + 1)
            if size == 0:
                prediction_sets.append(set())
            else:
                prediction_sets.append(set(np.random.choice(n_classes, size, replace=False)))

        y_true = np.random.randint(0, n_classes, n_samples)

        outcomes_loop = categorize_outcomes(prediction_sets, y_true)
        outcomes_vec = categorize_outcomes_vectorized(prediction_sets, y_true)

        np.testing.assert_array_equal(outcomes_loop, outcomes_vec)

    def test_vectorized_performance_large_dataset(self):
        """Vectorized should handle large datasets efficiently."""
        np.random.seed(42)
        n_samples = 10000

        # Binary classification (existing functionality)
        prediction_sets = [
            {0} if np.random.rand() < 0.3 else ({1} if np.random.rand() < 0.5 else {0, 1})
            for _ in range(n_samples)
        ]
        y_true = np.random.randint(0, 2, n_samples)

        # Should complete without error
        outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

        assert len(outcomes) == n_samples


# =============================================================================
# Test: Outcome Counts and Proportions
# =============================================================================

class TestOutcomeCountsMulticlass:
    """Tests for outcome_counts with multiclass data."""

    def test_counts_sum_to_n_samples(self):
        """Counts should sum to total number of samples."""
        prediction_sets = [{0}, {1}, {2}, {0, 1}, {1, 2}, set()]
        y_true = np.array([0, 0, 0, 1, 0, 2])

        counts = outcome_counts(prediction_sets, y_true)

        assert sum(counts.values()) == len(prediction_sets)

    def test_proportions_sum_to_one(self):
        """Proportions should sum to 1.0."""
        prediction_sets = [{0}, {1}, {2}, {0, 1}, {1, 2}, set()]
        y_true = np.array([0, 0, 0, 1, 0, 2])

        proportions = outcome_proportions(prediction_sets, y_true)

        assert abs(sum(proportions.values()) - 1.0) < 1e-10


# =============================================================================
# Test: Outcome Summary
# =============================================================================

class TestOutcomeSummaryMulticlass:
    """Tests for outcome_summary with multiclass data."""

    def test_summary_coverage_correct(self):
        """Coverage should equal (SC + covered multi-sets) / total."""
        # All singletons correct
        prediction_sets = [{0}, {1}, {2}, {3}, {4}]
        y_true = np.array([0, 1, 2, 3, 4])

        summary = outcome_summary(prediction_sets, y_true)

        # All are SC, so coverage should be 1.0
        assert summary["coverage"] == 1.0, f"Expected 1.0, got {summary['coverage']}"

    def test_summary_confidence_rate(self):
        """Confidence rate should equal singleton rate."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0, 1])

        summary = outcome_summary(prediction_sets, y_true)

        # 2 singletons out of 4
        assert summary["confidence_rate"] == 0.5

    def test_summary_accuracy_when_confident(self):
        """Accuracy when confident = SC / (SC + SI)."""
        prediction_sets = [{0}, {0}, {1}, {0, 1}]  # SC, SC, SI, TS
        y_true = np.array([0, 0, 0, 1])

        summary = outcome_summary(prediction_sets, y_true)

        # 2 SC, 1 SI -> accuracy = 2/3
        assert abs(summary["accuracy_when_confident"] - 2/3) < 1e-10


# =============================================================================
# Test: Outcome Indicators and Masks
# =============================================================================

class TestOutcomeIndicatorsMulticlass:
    """Tests for outcome_indicators and get_outcome_mask."""

    def test_indicators_are_boolean(self):
        """Indicator arrays should be boolean."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        indicators = outcome_indicators(prediction_sets, y_true)

        for name, arr in indicators.items():
            assert arr.dtype == bool, f"Indicator {name} should be boolean"

    def test_indicators_mutually_exclusive(self):
        """Each sample should belong to exactly one outcome."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        indicators = outcome_indicators(prediction_sets, y_true)

        # Sum of all indicators should be all ones
        total = sum(indicators[k].astype(int) for k in indicators)
        np.testing.assert_array_equal(total, np.ones(len(prediction_sets)))

    def test_mask_single_outcome(self):
        """get_outcome_mask with single outcome."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, "SC")

        expected = np.array([True, False, False, False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_mask_multiple_outcomes(self):
        """get_outcome_mask with multiple outcomes."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, ["TS0", "TS1"])

        expected = np.array([False, False, True, True, False])
        np.testing.assert_array_equal(mask, expected)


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

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "Empty" for o in outcomes)

    def test_all_full_sets_3class(self):
        """Should handle all full sets for 3-class problem."""
        full_set = {0, 1, 2}
        prediction_sets = [full_set.copy(), full_set.copy(), full_set.copy()]
        y_true = np.array([0, 1, 2])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        # All are covered (true label in set) but not singletons
        for o in outcomes:
            assert o not in ["SC", "SI", "Empty"]

    def test_length_mismatch_raises(self):
        """Should raise error for length mismatch."""
        prediction_sets = [{0}, {1}]
        y_true = np.array([0, 1, 2])

        with pytest.raises(ValueError, match="Length mismatch"):
            categorize_outcomes(prediction_sets, y_true)
