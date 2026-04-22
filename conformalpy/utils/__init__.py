"""
Utility functions for conformal prediction.

This module provides helper functions for data inspection, validation,
and mathematical verification.
"""

from .data import check_class_balance
from .verification import (
    reference_lac_nonconformity,
    reference_hinge_nonconformity,
    reference_quantile_with_finite_sample_correction,
    reference_prediction_set_construction,
    reference_mondrian_quantiles,
    verify_coverage_guarantee,
    validate_nonconformity_scores,
    validate_quantile_computation,
    validate_prediction_sets,
    statistical_coverage_test,
)

__all__ = [
    "check_class_balance",
    "reference_lac_nonconformity",
    "reference_hinge_nonconformity",
    "reference_quantile_with_finite_sample_correction",
    "reference_prediction_set_construction",
    "reference_mondrian_quantiles",
    "verify_coverage_guarantee",
    "validate_nonconformity_scores",
    "validate_quantile_computation",
    "validate_prediction_sets",
    "statistical_coverage_test",
]
