import pytest
from conformalpy.evaluation.classification_metrics import (
    coverage_score,
    average_set_size,
    one_class_correct_score,
    one_class_incorrect_score,
    two_class_sets_score,
    empty_sets_score,
    conformal_classification_summary
)

@pytest.fixture
def dummy_prediction_sets():
    return [
        [0],        # correct
        [1],        # incorrect
        [0, 1],     # two-class
        [],         # empty
        [1],        # incorrect
        [0],        # correct
    ]

@pytest.fixture
def dummy_true_labels():
    return [0, 0, 1, 0, 0, 0]  # only [0, 2, 5] are covered

def test_coverage_score(dummy_prediction_sets, dummy_true_labels):
    assert coverage_score(dummy_prediction_sets, dummy_true_labels) == pytest.approx(0.5)

def test_average_set_size(dummy_prediction_sets):
    assert average_set_size(dummy_prediction_sets) == pytest.approx((1 + 1 + 2 + 0 + 1 + 1) / 6)

def test_one_class_correct_score(dummy_prediction_sets, dummy_true_labels):
    assert one_class_correct_score(dummy_prediction_sets, dummy_true_labels) == pytest.approx(2/6)

def test_one_class_incorrect_score(dummy_prediction_sets, dummy_true_labels):
    assert one_class_incorrect_score(dummy_prediction_sets, dummy_true_labels) == pytest.approx(2/6)

def test_two_class_sets_score(dummy_prediction_sets):
    assert two_class_sets_score(dummy_prediction_sets) == pytest.approx(1/6)

def test_empty_sets_score(dummy_prediction_sets):
    assert empty_sets_score(dummy_prediction_sets) == pytest.approx(1/6)

def test_summary_keys(dummy_prediction_sets, dummy_true_labels):
    summary = conformal_classification_summary(dummy_prediction_sets, dummy_true_labels)
    expected_keys = {
        'coverage',
        'avg_set_size',
        'one_class_correct',
        'one_class_incorrect',
        'two_class_sets',
        'empty_sets',
    }
    assert expected_keys.issubset(summary.keys())
    assert all(isinstance(val, float) for val in summary.values())
