"""Tests for outcome categorization functions."""

import numpy as np
import pytest

from conformalpy.outcomes import (
    Outcome,
    categorize_outcomes,
    categorize_outcomes_vectorized,
    get_outcome_mask,
    outcome_counts,
    outcome_indicators,
    outcome_proportions,
    outcome_summary,
)


class TestCategorizeOutcomes:
    """Tests for categorize_outcomes function."""

    def test_all_outcomes_present(self):
        """Test categorization when all outcome types are present."""
        # SC: {0} with y=0 (correct singleton)
        # SI: {1} with y=0 (incorrect singleton)
        # TS0: {0,1} with y=0
        # TS1: {0,1} with y=1
        # Empty: {} with y=0
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC"
        assert outcomes[1] == "SI"
        assert outcomes[2] == "TS0"
        assert outcomes[3] == "TS1"
        assert outcomes[4] == "Empty"

    def test_sc_cases(self):
        """Test Single Correct (SC) categorization."""
        # SC when singleton contains true label
        prediction_sets = [{0}, {1}, {0}]
        y_true = np.array([0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "SC" for o in outcomes)

    def test_si_cases(self):
        """Test Single Incorrect (SI) categorization."""
        # SI when singleton does NOT contain true label
        prediction_sets = [{1}, {0}, {1}]
        y_true = np.array([0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "SI" for o in outcomes)

    def test_ts0_cases(self):
        """Test Two-Set with true=0 (TS0) categorization."""
        # TS0 when two-set and true label is 0
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "TS0" for o in outcomes)

    def test_ts1_cases(self):
        """Test Two-Set with true=1 (TS1) categorization."""
        # TS1 when two-set and true label is 1
        prediction_sets = [{0, 1}, {0, 1}, {0, 1}]
        y_true = np.array([1, 1, 1])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "TS1" for o in outcomes)

    def test_empty_cases(self):
        """Test Empty set categorization."""
        prediction_sets = [set(), set(), []]
        y_true = np.array([0, 1, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert all(o == "Empty" for o in outcomes)

    def test_list_input_converted_to_set(self):
        """Test that list inputs are properly converted to sets."""
        prediction_sets = [[0], [0, 1], []]
        y_true = np.array([0, 0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC"
        assert outcomes[1] == "TS0"
        assert outcomes[2] == "Empty"

    def test_returns_string_array_by_default(self):
        """Test that default return type is string array."""
        prediction_sets = [{0}, {0, 1}]
        y_true = np.array([0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes.dtype.kind == "U"  # Unicode string

    def test_enum_return_type(self):
        """Test enum return type."""
        prediction_sets = [{0}, {1}]
        y_true = np.array([0, 0])

        outcomes = categorize_outcomes(prediction_sets, y_true, return_type="enum")

        assert outcomes[0] == Outcome.SC
        assert outcomes[1] == Outcome.SI

    def test_length_mismatch_raises_error(self):
        """Test that mismatched lengths raise ValueError."""
        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 1])  # Wrong length

        with pytest.raises(ValueError, match="Length mismatch"):
            categorize_outcomes(prediction_sets, y_true)

    def test_y_true_as_list(self):
        """Test that y_true can be a list."""
        prediction_sets = [{0}, {1}]
        y_true = [0, 0]

        outcomes = categorize_outcomes(prediction_sets, y_true)

        assert outcomes[0] == "SC"
        assert outcomes[1] == "SI"


class TestCategorizeOutcomesVectorized:
    """Tests for vectorized version of categorize_outcomes."""

    def test_matches_non_vectorized(self):
        """Test that vectorized version matches non-vectorized."""
        np.random.seed(42)
        n = 100

        # Generate random prediction sets
        prediction_sets = []
        for _ in range(n):
            size = np.random.choice([0, 1, 2], p=[0.05, 0.6, 0.35])
            if size == 0:
                prediction_sets.append(set())
            elif size == 1:
                prediction_sets.append({np.random.randint(0, 2)})
            else:
                prediction_sets.append({0, 1})

        y_true = np.random.randint(0, 2, n)

        outcomes_loop = categorize_outcomes(prediction_sets, y_true)
        outcomes_vec = categorize_outcomes_vectorized(prediction_sets, y_true)

        np.testing.assert_array_equal(outcomes_loop, outcomes_vec)

    def test_returns_string_array(self):
        """Test that vectorized version returns string array."""
        prediction_sets = [{0}, {0, 1}]
        y_true = np.array([0, 0])

        outcomes = categorize_outcomes_vectorized(prediction_sets, y_true)

        assert outcomes.dtype.kind == "U"


class TestOutcomeCounts:
    """Tests for outcome_counts function."""

    def test_counts_all_outcomes(self):
        """Test that all outcomes are counted."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        counts = outcome_counts(prediction_sets, y_true)

        assert counts["SC"] == 1
        assert counts["SI"] == 1
        assert counts["TS0"] == 1
        assert counts["TS1"] == 1
        assert counts["Empty"] == 1

    def test_missing_outcomes_are_zero(self):
        """Test that missing outcomes have count 0."""
        # Only SC outcomes
        prediction_sets = [{0}, {1}, {0}]
        y_true = np.array([0, 1, 0])

        counts = outcome_counts(prediction_sets, y_true)

        assert counts["SC"] == 3
        assert counts["SI"] == 0
        assert counts["TS0"] == 0
        assert counts["TS1"] == 0
        assert counts["Empty"] == 0

    def test_sum_equals_total(self):
        """Test that counts sum to total samples."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        counts = outcome_counts(prediction_sets, y_true)

        assert sum(counts.values()) == len(prediction_sets)


class TestOutcomeProportions:
    """Tests for outcome_proportions function."""

    def test_proportions_sum_to_one(self):
        """Test that proportions sum to 1."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        props = outcome_proportions(prediction_sets, y_true)

        assert abs(sum(props.values()) - 1.0) < 1e-10

    def test_proportions_correct_values(self):
        """Test that proportions are correct."""
        # 2 SC, 1 SI, 1 TS0, 1 TS1 = 5 total
        prediction_sets = [{0}, {0}, {1}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 0, 0, 1])

        props = outcome_proportions(prediction_sets, y_true)

        assert props["SC"] == 0.4  # 2/5
        assert props["SI"] == 0.2  # 1/5
        assert props["TS0"] == 0.2  # 1/5
        assert props["TS1"] == 0.2  # 1/5
        assert props["Empty"] == 0.0


class TestOutcomeIndicators:
    """Tests for outcome_indicators function."""

    def test_indicator_shapes(self):
        """Test that indicators have correct shape."""
        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        indicators = outcome_indicators(prediction_sets, y_true)

        for outcome in ["SC", "SI", "TS0", "TS1", "Empty"]:
            assert len(indicators[outcome]) == 3
            assert indicators[outcome].dtype == bool

    def test_indicator_values(self):
        """Test that indicator values are correct."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        indicators = outcome_indicators(prediction_sets, y_true)

        np.testing.assert_array_equal(
            indicators["SC"], [True, False, False, False, False]
        )
        np.testing.assert_array_equal(
            indicators["SI"], [False, True, False, False, False]
        )
        np.testing.assert_array_equal(
            indicators["TS0"], [False, False, True, False, False]
        )
        np.testing.assert_array_equal(
            indicators["TS1"], [False, False, False, True, False]
        )
        np.testing.assert_array_equal(
            indicators["Empty"], [False, False, False, False, True]
        )

    def test_indicators_mutually_exclusive(self):
        """Test that each sample belongs to exactly one outcome."""
        np.random.seed(42)
        n = 50

        prediction_sets = []
        for _ in range(n):
            size = np.random.choice([0, 1, 2])
            if size == 0:
                prediction_sets.append(set())
            elif size == 1:
                prediction_sets.append({np.random.randint(0, 2)})
            else:
                prediction_sets.append({0, 1})

        y_true = np.random.randint(0, 2, n)

        indicators = outcome_indicators(prediction_sets, y_true)

        # Stack all indicators and check each sample has exactly one True
        all_indicators = np.stack([indicators[k] for k in indicators])
        assert np.all(all_indicators.sum(axis=0) == 1)


class TestOutcomeSummary:
    """Tests for outcome_summary function."""

    def test_summary_keys(self):
        """Test that summary has all expected keys."""
        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        summary = outcome_summary(prediction_sets, y_true)

        expected_keys = {
            "n_samples",
            "counts",
            "proportions",
            "confidence_rate",
            "uncertainty_rate",
            "accuracy_when_confident",
            "coverage",
        }
        assert set(summary.keys()) == expected_keys

    def test_confidence_rate(self):
        """Test confidence rate calculation."""
        # 2 confident (SC + SI), 1 uncertain (TS0)
        prediction_sets = [{0}, {1}, {0, 1}]
        y_true = np.array([0, 0, 0])

        summary = outcome_summary(prediction_sets, y_true)

        assert summary["confidence_rate"] == 2 / 3  # 2 singletons out of 3

    def test_uncertainty_rate(self):
        """Test uncertainty rate calculation."""
        # 1 confident, 2 uncertain
        prediction_sets = [{0}, {0, 1}, {0, 1}]
        y_true = np.array([0, 0, 1])

        summary = outcome_summary(prediction_sets, y_true)

        assert summary["uncertainty_rate"] == 2 / 3

    def test_accuracy_when_confident(self):
        """Test accuracy when confident calculation."""
        # 2 SC, 1 SI → accuracy = 2/3
        prediction_sets = [{0}, {0}, {1}]
        y_true = np.array([0, 0, 0])

        summary = outcome_summary(prediction_sets, y_true)

        assert summary["accuracy_when_confident"] == 2 / 3

    def test_accuracy_when_confident_all_uncertain(self):
        """Test accuracy when no confident predictions."""
        prediction_sets = [{0, 1}, {0, 1}]
        y_true = np.array([0, 1])

        summary = outcome_summary(prediction_sets, y_true)

        assert np.isnan(summary["accuracy_when_confident"])

    def test_coverage(self):
        """Test coverage calculation."""
        # Covered: SC, TS0, TS1. Not covered: SI, Empty
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        summary = outcome_summary(prediction_sets, y_true)

        # SC + TS0 + TS1 = 3 covered out of 5
        assert summary["coverage"] == 3 / 5


class TestGetOutcomeMask:
    """Tests for get_outcome_mask function."""

    def test_single_outcome(self):
        """Test mask for single outcome."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        mask = get_outcome_mask(prediction_sets, y_true, "SC")

        np.testing.assert_array_equal(mask, [True, False, False, False, False])

    def test_multiple_outcomes(self):
        """Test mask for multiple outcomes."""
        prediction_sets = [{0}, {1}, {0, 1}, {0, 1}, set()]
        y_true = np.array([0, 0, 0, 1, 0])

        # Get uncertain samples (TS0 + TS1)
        mask = get_outcome_mask(prediction_sets, y_true, ["TS0", "TS1"])

        np.testing.assert_array_equal(mask, [False, False, True, True, False])

    def test_string_converted_to_list(self):
        """Test that string input is converted to list."""
        prediction_sets = [{0}, {0}]
        y_true = np.array([0, 0])

        mask = get_outcome_mask(prediction_sets, y_true, "SC")

        assert mask.sum() == 2

    def test_invalid_outcome_raises_error(self):
        """Test that invalid outcome raises ValueError."""
        prediction_sets = [{0}]
        y_true = np.array([0])

        with pytest.raises(ValueError, match="Unknown outcome"):
            get_outcome_mask(prediction_sets, y_true, "INVALID")


class TestOutcomeEnum:
    """Tests for Outcome enum."""

    def test_enum_values(self):
        """Test that enum has correct values."""
        assert Outcome.SC.value == "SC"
        assert Outcome.SI.value == "SI"
        assert Outcome.TS0.value == "TS0"
        assert Outcome.TS1.value == "TS1"
        assert Outcome.EMPTY.value == "Empty"

    def test_enum_is_string(self):
        """Test that enum inherits from str."""
        assert isinstance(Outcome.SC, str)
        assert Outcome.SC == "SC"
