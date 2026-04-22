"""
Mathematical verification utilities for conformal prediction algorithms.

This module provides reference implementations of key mathematical functions
used in conformal prediction, which can be used to verify the correctness
of the main implementations.
"""

import numpy as np
from typing import Tuple, Union, Callable
from scipy import stats


def reference_lac_nonconformity(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Reference implementation of LAC nonconformity scores.

    s(x, y) = 1 - P(y|x)

    Parameters
    ----------
    y_true : np.ndarray of shape (n_samples,)
        True class labels (integers from 0 to n_classes-1)
    y_prob : np.ndarray of shape (n_samples, n_classes)
        Predicted class probabilities

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # Get probability of the true class for each sample
    true_class_probs = y_prob[np.arange(len(y_true)), y_true.astype(int)]
    return 1.0 - true_class_probs


def reference_hinge_nonconformity(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Reference implementation of hinge nonconformity scores.

    s(x, y) = max_{j≠y} P(j|x) - P(y|x)

    Parameters
    ----------
    y_true : np.ndarray of shape (n_samples,)
        True class labels (integers from 0 to n_classes-1)
    y_prob : np.ndarray of shape (n_samples, n_classes)
        Predicted class probabilities

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Nonconformity scores
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob)

    n_samples, n_classes = y_prob.shape
    scores = np.zeros(n_samples)

    for i in range(n_samples):
        true_class = y_true[i]
        prob_true = y_prob[i, true_class]

        # Find max probability among other classes
        prob_other = np.delete(y_prob[i], true_class)
        max_other_prob = np.max(prob_other)

        scores[i] = max_other_prob - prob_true

    return scores


def reference_quantile_with_finite_sample_correction(
    scores: np.ndarray, alpha: float
) -> float:
    """
    Reference implementation of quantile computation with finite-sample correction.

    qhat = quantile(scores, ceil((n+1)(1-α))/n)

    Parameters
    ----------
    scores : np.ndarray
        Nonconformity scores
    alpha : float
        Significance level (0 < alpha < 1)

    Returns
    -------
    float
        Quantile threshold
    """
    scores = np.asarray(scores)
    n = len(scores)

    # Finite-sample correction: ceil((n+1)(1-α))/n
    quantile_level = np.ceil((n + 1) * (1 - alpha)) / n
    quantile_level = min(quantile_level, 1.0)  # Ensure <= 1.0

    return float(np.quantile(scores, quantile_level))


def reference_prediction_set_construction(
    nonconformity_scores: np.ndarray, qhat: float
) -> list[list[int]]:
    """
    Reference implementation of prediction set construction.

    A class is included in the prediction set if its nonconformity score
    is less than or equal to the threshold qhat.

    Parameters
    ----------
    nonconformity_scores : np.ndarray of shape (n_samples, n_classes)
        Nonconformity scores for each (sample, class) pair
    qhat : float
        Quantile threshold

    Returns
    -------
    list[list[int]]
        Prediction sets for each sample
    """
    nonconformity_scores = np.asarray(nonconformity_scores)
    n_samples, n_classes = nonconformity_scores.shape

    prediction_sets = []
    for i in range(n_samples):
        # Include classes where score <= qhat
        included_classes = np.where(nonconformity_scores[i] <= qhat)[0].tolist()
        prediction_sets.append(included_classes)

    return prediction_sets


def reference_mondrian_quantiles(
    scores: np.ndarray, y_calib: np.ndarray, alpha: float
) -> dict:
    """
    Reference implementation of Mondrian (class-conditional) quantiles.

    Computes separate quantiles for each class using finite-sample correction.

    Parameters
    ----------
    scores : np.ndarray
        Nonconformity scores for calibration set
    y_calib : np.ndarray
        Calibration labels
    alpha : float
        Significance level

    Returns
    -------
    dict
        Mapping from class label to quantile threshold
    """
    scores = np.asarray(scores)
    y_calib = np.asarray(y_calib, dtype=int)

    classes = np.unique(y_calib)
    qhat_per_class = {}

    for cls in classes:
        # Get scores for this class
        mask = y_calib == cls
        scores_cls = scores[mask]
        n_cls = len(scores_cls)

        if n_cls == 0:
            raise ValueError(f"Class {cls} has zero calibration samples")

        # Finite-sample correction per class
        quantile_level = np.ceil((n_cls + 1) * (1 - alpha)) / n_cls
        quantile_level = min(quantile_level, 1.0)

        qhat_per_class[cls] = float(np.quantile(scores_cls, quantile_level))

    return qhat_per_class


def verify_coverage_guarantee(
    prediction_sets: list[list[int]],
    true_labels: np.ndarray,
    alpha: float,
    n_trials: int = 1000
) -> dict:
    """
    Statistical verification of coverage guarantee.

    Uses bootstrap resampling to estimate coverage confidence intervals.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        Prediction sets for test samples
    true_labels : np.ndarray
        True labels for test samples
    alpha : float
        Target significance level
    n_trials : int
        Number of bootstrap trials

    Returns
    -------
    dict
        Coverage statistics including mean, confidence intervals
    """
    true_labels = np.asarray(true_labels)
    n_samples = len(prediction_sets)

    coverages = []

    for _ in range(n_trials):
        # Bootstrap sample
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_sets = [prediction_sets[i] for i in indices]
        bootstrap_labels = true_labels[indices]

        # Compute coverage for this bootstrap sample
        covered = np.array([
            bootstrap_labels[i] in bootstrap_sets[i]
            for i in range(n_samples)
        ])
        coverage = np.mean(covered)
        coverages.append(coverage)

    coverages = np.array(coverages)
    mean_coverage = np.mean(coverages)
    ci_lower = np.percentile(coverages, 2.5)
    ci_upper = np.percentile(coverages, 97.5)

    return {
        'mean_coverage': mean_coverage,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'target_coverage': 1 - alpha,
        'coverage_achieved': mean_coverage >= 1 - alpha
    }


# Mathematical Validation Framework

def validate_nonconformity_scores(
    implementation_func: Callable,
    reference_func: Callable,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    rtol: float = 1e-10,
    atol: float = 1e-10
) -> dict:
    """
    Validate nonconformity score implementation against reference.

    Parameters
    ----------
    implementation_func : callable
        The implementation function to test
    reference_func : callable
        The reference implementation
    y_true : np.ndarray
        True labels
    y_prob : np.ndarray
        Predicted probabilities
    rtol : float
        Relative tolerance for comparison
    atol : float
        Absolute tolerance for comparison

    Returns
    -------
    dict
        Validation results
    """
    try:
        impl_scores = implementation_func(y_true, y_prob)
        ref_scores = reference_func(y_true, y_prob)

        impl_scores = np.asarray(impl_scores)
        ref_scores = np.asarray(ref_scores)

        # Check shapes match
        if impl_scores.shape != ref_scores.shape:
            return {
                'valid': False,
                'error': f'Shape mismatch: implementation {impl_scores.shape} vs reference {ref_scores.shape}'
            }

        # Check numerical accuracy
        if not np.allclose(impl_scores, ref_scores, rtol=rtol, atol=atol):
            max_diff = np.max(np.abs(impl_scores - ref_scores))
            return {
                'valid': False,
                'error': f'Numerical mismatch: max difference {max_diff:.2e}'
            }

        return {
            'valid': True,
            'max_difference': np.max(np.abs(impl_scores - ref_scores))
        }

    except Exception as e:
        return {
            'valid': False,
            'error': f'Exception: {str(e)}'
        }


def validate_quantile_computation(
    scores: np.ndarray,
    alpha: float,
    implementation_qhat: float,
    rtol: float = 1e-10,
    atol: float = 1e-10
) -> dict:
    """
    Validate quantile computation against reference implementation.

    Parameters
    ----------
    scores : np.ndarray
        Nonconformity scores
    alpha : float
        Significance level
    implementation_qhat : float
        qhat from implementation
    rtol : float
        Relative tolerance
    atol : float
        Absolute tolerance

    Returns
    -------
    dict
        Validation results
    """
    try:
        reference_qhat = reference_quantile_with_finite_sample_correction(scores, alpha)

        if not np.isclose(implementation_qhat, reference_qhat, rtol=rtol, atol=atol):
            diff = abs(implementation_qhat - reference_qhat)
            return {
                'valid': False,
                'error': f'Quantile mismatch: implementation {implementation_qhat:.6f} vs reference {reference_qhat:.6f} (diff: {diff:.2e})'
            }

        return {
            'valid': True,
            'difference': abs(implementation_qhat - reference_qhat)
        }

    except Exception as e:
        return {
            'valid': False,
            'error': f'Exception: {str(e)}'
        }


def validate_prediction_sets(
    impl_sets: list[list[int]],
    nonconformity_scores: np.ndarray,
    qhat: float
) -> dict:
    """
    Validate prediction set construction against reference implementation.

    Parameters
    ----------
    impl_sets : list[list[int]]
        Prediction sets from implementation
    nonconformity_scores : np.ndarray
        Nonconformity scores for each (sample, class) pair
    qhat : float
        Quantile threshold

    Returns
    -------
    dict
        Validation results
    """
    try:
        ref_sets = reference_prediction_set_construction(nonconformity_scores, qhat)

        if len(impl_sets) != len(ref_sets):
            return {
                'valid': False,
                'error': f'Length mismatch: {len(impl_sets)} vs {len(ref_sets)}'
            }

        mismatches = 0
        for i, (impl_set, ref_set) in enumerate(zip(impl_sets, ref_sets)):
            if set(impl_set) != set(ref_set):
                mismatches += 1

        if mismatches > 0:
            return {
                'valid': False,
                'error': f'Set mismatches: {mismatches}/{len(impl_sets)} samples'
            }

        return {'valid': True}

    except Exception as e:
        return {
            'valid': False,
            'error': f'Exception: {str(e)}'
        }


def statistical_coverage_test(
    prediction_sets: list[list[int]],
    true_labels: np.ndarray,
    alpha: float,
    confidence_level: float = 0.95
) -> dict:
    """
    Perform statistical test to verify coverage guarantee.

    Uses binomial test to check if coverage meets the guarantee.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        Prediction sets
    true_labels : np.ndarray
        True labels
    alpha : float
        Significance level (target coverage = 1 - alpha)
    confidence_level : float
        Confidence level for the test

    Returns
    -------
    dict
        Test results
    """
    true_labels = np.asarray(true_labels)
    n_samples = len(prediction_sets)

    # Compute empirical coverage
    covered = np.array([
        true_labels[i] in prediction_sets[i]
        for i in range(n_samples)
    ])
    coverage = np.mean(covered)

    target_coverage = 1 - alpha

    # Perform binomial test: H0: coverage >= target_coverage
    # Use one-sided test
    p_value = stats.binomtest(
        int(coverage * n_samples),
        n_samples,
        target_coverage,
        alternative='less'
    ).pvalue

    # Confidence interval for coverage
    ci_lower, ci_upper = stats.beta.interval(
        confidence_level,
        int(coverage * n_samples) + 0.5,
        n_samples - int(coverage * n_samples) + 0.5
    )

    return {
        'empirical_coverage': coverage,
        'target_coverage': target_coverage,
        'coverage_achieved': coverage >= target_coverage,
        'p_value': p_value,
        'confidence_interval': (ci_lower, ci_upper),
        'confidence_level': confidence_level,
        'test_significant': p_value < (1 - confidence_level)
    }