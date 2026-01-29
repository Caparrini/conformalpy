"""Tests for compare_prediction_methods function."""

import pytest

from conformalpy.evaluation import compare_prediction_methods


class TestComparePredictionMethods:
    """Tests for compare_prediction_methods."""

    def test_exact_agreement(self):
        """Test all exact agreements."""
        method_a = [{0}, {1}, {0, 1}]
        method_b = [{0}, {1}, {0, 1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreements"] == 3
        assert result["partial_agreements"] == 0
        assert result["complete_disagreements"] == 0

    def test_partial_agreement(self):
        """Test partial agreements (overlap but not identical)."""
        method_a = [{0, 1}, {0, 1}, {0, 1}]
        method_b = [{0}, {1}, {0, 1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreements"] == 1
        assert result["partial_agreements"] == 2
        assert result["complete_disagreements"] == 0

    def test_complete_disagreement(self):
        """Test complete disagreements (no overlap)."""
        method_a = [{0}, {0}]
        method_b = [{1}, {1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreements"] == 0
        assert result["partial_agreements"] == 0
        assert result["complete_disagreements"] == 2

    def test_percentages(self):
        """Test percentage calculations."""
        method_a = [{0}, {0, 1}, {1}]
        method_b = [{0}, {0}, {1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreement_pct"] == pytest.approx(66.666, rel=0.01)
        assert result["partial_agreement_pct"] == pytest.approx(33.333, rel=0.01)
        assert result["complete_disagreement_pct"] == 0

    def test_list_input(self):
        """Test that lists work as input."""
        method_a = [[0], [0, 1], [1]]
        method_b = [[0], [0], [1]]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreements"] == 2

    def test_mismatched_lengths_raises(self):
        """Test that mismatched lengths raise ValueError."""
        method_a = [{0}, {1}]
        method_b = [{0}]
        with pytest.raises(ValueError):
            compare_prediction_methods(method_a, method_b)

    def test_agreement_rates(self):
        """Test element-wise agreement rates."""
        method_a = [{0}, {0, 1}]
        method_b = [{0, 1}, {0, 1}]
        result = compare_prediction_methods(method_a, method_b)
        # Class 0: both present in sample 0 and 1
        assert result["agreement_rates"][0]["both_present"] == 2
        # Class 1: both present in sample 1, a_only in sample 0 is 0, b_only is 1
        assert result["agreement_rates"][1]["both_present"] == 1
        assert result["disagreement_types"][1]["b_only"] == 1

    def test_set_size_distribution(self):
        """Test set size distribution tracking."""
        method_a = [{0}, {0, 1}, {0, 1}]
        method_b = [{0}, {0}, {1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["set_size_distribution"]["method_a"][1] == 1
        assert result["set_size_distribution"]["method_a"][2] == 2
        assert result["set_size_distribution"]["method_b"][1] == 3

    def test_specific_disagreements(self):
        """Test that specific disagreements are recorded."""
        method_a = [{0}, {0, 1}]
        method_b = [{0}, {0}]
        result = compare_prediction_methods(method_a, method_b)
        assert len(result["specific_disagreements"]) == 1
        assert result["specific_disagreements"][0]["index"] == 1
        assert result["specific_disagreements"][0]["a_not_b"] == {1}

    def test_empty_sets(self):
        """Test handling of empty sets."""
        method_a = [set(), {0}]
        method_b = [set(), {1}]
        result = compare_prediction_methods(method_a, method_b)
        assert result["exact_agreements"] == 1
        assert result["complete_disagreements"] == 1
