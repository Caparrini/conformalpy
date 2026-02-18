"""Benchmarks comparing conformalpy vs MAPIE vs Crepes."""

from .benchmark_classification import (
    run_all_classification_benchmarks,
    run_classification_benchmark,
)
from .benchmark_regression import (
    run_all_regression_benchmarks,
    run_regression_benchmark,
)

__all__ = [
    "run_classification_benchmark",
    "run_all_classification_benchmarks",
    "run_regression_benchmark",
    "run_all_regression_benchmarks",
]
