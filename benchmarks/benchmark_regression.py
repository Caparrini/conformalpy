"""
Benchmark: Regression - conformalpy vs MAPIE vs Crepes
======================================================

Compares coverage, interval width, and execution time across libraries.
"""

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def benchmark_conformalpy_regression(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Benchmark conformalpy regression."""
    from conformalpy.regressor import ConformalRegressor

    # Calibration
    start = time.perf_counter()
    cr = ConformalRegressor(model=model, alpha=alpha)
    cr.calibrate(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    intervals = cr.predict_interval(X_test)
    pred_time = time.perf_counter() - start

    # Metrics
    coverage = np.mean((intervals[:, 0] <= y_test) & (y_test <= intervals[:, 1]))
    widths = intervals[:, 1] - intervals[:, 0]
    avg_width = np.mean(widths)
    median_width = np.median(widths)

    return {
        "library": "conformalpy",
        "method": "split",
        "coverage": coverage,
        "avg_width": avg_width,
        "median_width": median_width,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def benchmark_mapie_regression(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
    method: str = "split",
) -> dict:
    """Benchmark MAPIE regression (v1.2.0 API)."""
    from mapie.regression import SplitConformalRegressor

    # Calibration (MAPIE v1.2.0 uses conformalize() when prefit=True)
    start = time.perf_counter()
    mapie = SplitConformalRegressor(estimator=model, prefit=True)
    mapie.conformalize(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    intervals = mapie.predict(X_test, confidence_level=1 - alpha)
    pred_time = time.perf_counter() - start

    # intervals shape: (n_samples, 2)
    # Metrics
    coverage = np.mean((intervals[:, 0] <= y_test) & (y_test <= intervals[:, 1]))
    widths = intervals[:, 1] - intervals[:, 0]
    avg_width = np.mean(widths)
    median_width = np.median(widths)

    return {
        "library": "MAPIE",
        "method": method,
        "coverage": coverage,
        "avg_width": avg_width,
        "median_width": median_width,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def benchmark_crepes_regression(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Benchmark Crepes regression."""
    from crepes import WrapRegressor

    # Calibration
    start = time.perf_counter()
    wrapped = WrapRegressor(model)
    wrapped.calibrate(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    intervals = wrapped.predict_int(X_test, confidence=1 - alpha)
    pred_time = time.perf_counter() - start

    # intervals shape: (n_samples, 2)
    # Metrics
    coverage = np.mean((intervals[:, 0] <= y_test) & (y_test <= intervals[:, 1]))
    widths = intervals[:, 1] - intervals[:, 0]
    avg_width = np.mean(widths)
    median_width = np.median(widths)

    return {
        "library": "Crepes",
        "method": "split",
        "coverage": coverage,
        "avg_width": avg_width,
        "median_width": median_width,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def run_regression_benchmark(
    dataset: str = "synthetic",
    alpha: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Run regression benchmark across all libraries.

    Parameters
    ----------
    dataset : str
        "synthetic" or "california".
    alpha : float
        Miscoverage level.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    results : DataFrame
        Benchmark results for all libraries.
    """
    print(f"\n{'=' * 60}")
    print(f"Regression Benchmark: {dataset}, α={alpha}")
    print(f"{'=' * 60}")

    # Generate/load data
    if dataset == "synthetic":
        X, y = make_regression(
            n_samples=5000,
            n_features=10,
            noise=10.0,
            random_state=random_state,
        )
    elif dataset == "california":
        data = fetch_california_housing()
        X, y = data.data, data.target
        # Subsample for speed
        np.random.seed(random_state)
        idx = np.random.choice(len(X), size=min(10000, len(X)), replace=False)
        X, y = X[idx], y[idx]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Split: 60% train, 20% calibration, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=random_state)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=random_state)

    print(f"Train: {len(X_train)}, Calibration: {len(X_cal)}, Test: {len(X_test)}")

    # Train base model
    model = GradientBoostingRegressor(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    print(f"Base model R²: {model.score(X_test, y_test):.3f}")

    results = []

    # Benchmark each library
    print("\nRunning benchmarks...")

    # conformalpy
    try:
        result = benchmark_conformalpy_regression(model, X_cal, y_cal, X_test, y_test, alpha)
        result["dataset"] = dataset
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(
            f"  conformalpy: coverage={result['coverage']:.3f}, "
            f"width={result['avg_width']:.2f}, time={result['total_time']:.4f}s"
        )
    except Exception as e:
        print(f"  conformalpy: ERROR - {e}")

    # MAPIE (split conformal)
    try:
        result = benchmark_mapie_regression(model, X_cal, y_cal, X_test, y_test, alpha, method="split")
        result["dataset"] = dataset
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(
            f"  MAPIE:       coverage={result['coverage']:.3f}, "
            f"width={result['avg_width']:.2f}, time={result['total_time']:.4f}s"
        )
    except Exception as e:
        print(f"  MAPIE: ERROR - {e}")

    # Crepes
    try:
        result = benchmark_crepes_regression(model, X_cal, y_cal, X_test, y_test, alpha)
        result["dataset"] = dataset
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(
            f"  Crepes:      coverage={result['coverage']:.3f}, "
            f"width={result['avg_width']:.2f}, time={result['total_time']:.4f}s"
        )
    except Exception as e:
        print(f"  Crepes: ERROR - {e}")

    return pd.DataFrame(results)


def run_all_regression_benchmarks() -> pd.DataFrame:
    """Run benchmarks across multiple configurations."""
    all_results = []

    # Synthetic data
    for alpha in [0.05, 0.10, 0.20]:
        df = run_regression_benchmark(dataset="synthetic", alpha=alpha)
        all_results.append(df)

    # California housing
    for alpha in [0.05, 0.10, 0.20]:
        df = run_regression_benchmark(dataset="california", alpha=alpha)
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def print_summary_table(df: pd.DataFrame) -> str:
    """Generate markdown summary table."""
    lines = [
        "## Regression Benchmark Results",
        "",
        "| Library | Dataset | α | Coverage | Avg Width | Median Width | Time (s) |",
        "|---------|---------|---|----------|-----------|--------------|----------|",
    ]

    for _, row in df.iterrows():
        lines.append(
            f"| {row['library']} | {row['dataset']} | {row['alpha']:.2f} | "
            f"{row['coverage']:.3f} | {row['avg_width']:.2f} | "
            f"{row['median_width']:.2f} | {row['total_time']:.4f} |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    # Run all benchmarks
    results = run_all_regression_benchmarks()

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(print_summary_table(results))

    # Save results
    import os

    os.makedirs("benchmarks/results", exist_ok=True)
    results.to_csv("benchmarks/results/regression_benchmark.csv", index=False)

    with open("benchmarks/results/regression_benchmark.md", "w") as f:
        f.write(print_summary_table(results))

    print("\nResults saved to benchmarks/results/")
