"""Benchmarks comparing conformalpy vs MAPIE vs Crepes."""

from .benchmark_classification import (
    run_classification_benchmark,
    run_all_classification_benchmarks,
)
from .benchmark_regression import (
    run_regression_benchmark,
    run_all_regression_benchmarks,
)

__all__ = [
    "run_classification_benchmark",
    "run_all_classification_benchmarks",
    "run_regression_benchmark",
    "run_all_regression_benchmarks",
]
