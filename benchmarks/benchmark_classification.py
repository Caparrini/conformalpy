"""
Benchmark: Classification - conformalpy vs MAPIE vs Crepes
==========================================================

Compares coverage, set size, and execution time across libraries.
"""

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def benchmark_conformalpy(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Benchmark conformalpy."""
    from conformalpy.classifier import ConformalClassifier
    from conformalpy.nonconformity.classification import lac_nonconformity

    # Calibration
    start = time.perf_counter()
    cc = ConformalClassifier(
        model=model, alpha=alpha, nonconformity_function=lac_nonconformity
    )
    cc.calibrate(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    pred_sets = cc.predict(X_test)
    pred_time = time.perf_counter() - start

    # Metrics
    coverage = np.mean([y_test[i] in pred_sets[i] for i in range(len(y_test))])
    set_sizes = [len(s) for s in pred_sets]
    avg_set_size = np.mean(set_sizes)
    singleton_rate = np.mean([len(s) == 1 for s in pred_sets])

    return {
        "library": "conformalpy",
        "coverage": coverage,
        "avg_set_size": avg_set_size,
        "singleton_rate": singleton_rate,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def benchmark_mapie(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Benchmark MAPIE (v1.2.0 API)."""
    from mapie.classification import SplitConformalClassifier

    # Calibration (MAPIE v1.2.0 uses conformalize() when prefit=True)
    start = time.perf_counter()
    mapie = SplitConformalClassifier(estimator=model, prefit=True)
    mapie.conformalize(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    pred_sets = mapie.predict(X_test, confidence_level=1 - alpha)
    pred_time = time.perf_counter() - start

    # pred_sets shape: (n_samples, n_classes) boolean
    # Metrics
    coverage = np.mean([pred_sets[i, y_test[i]] for i in range(len(y_test))])
    set_sizes = pred_sets.sum(axis=1)
    avg_set_size = np.mean(set_sizes)
    singleton_rate = np.mean(set_sizes == 1)

    return {
        "library": "MAPIE",
        "coverage": coverage,
        "avg_set_size": avg_set_size,
        "singleton_rate": singleton_rate,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def benchmark_crepes(
    model: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
) -> dict:
    """Benchmark Crepes."""
    from crepes import WrapClassifier

    # Calibration
    start = time.perf_counter()
    wrapped = WrapClassifier(model)
    wrapped.calibrate(X_cal, y_cal)
    cal_time = time.perf_counter() - start

    # Prediction
    start = time.perf_counter()
    pred_sets = wrapped.predict_set(X_test, confidence=1 - alpha)
    pred_time = time.perf_counter() - start

    # pred_sets shape: (n_samples, n_classes) boolean
    # Metrics
    coverage = np.mean([pred_sets[i, y_test[i]] for i in range(len(y_test))])
    set_sizes = pred_sets.sum(axis=1)
    avg_set_size = np.mean(set_sizes)
    singleton_rate = np.mean(set_sizes == 1)

    return {
        "library": "Crepes",
        "coverage": coverage,
        "avg_set_size": avg_set_size,
        "singleton_rate": singleton_rate,
        "calibration_time": cal_time,
        "prediction_time": pred_time,
        "total_time": cal_time + pred_time,
    }


def run_classification_benchmark(
    n_samples: int = 5000,
    n_classes: int = 2,
    alpha: float = 0.1,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Run classification benchmark across all libraries.

    Parameters
    ----------
    n_samples : int
        Total number of samples.
    n_classes : int
        Number of classes (2 for binary, >2 for multiclass).
    alpha : float
        Miscoverage level.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    results : DataFrame
        Benchmark results for all libraries.
    """
    print(f"\n{'='*60}")
    print(f"Classification Benchmark: {n_classes} classes, α={alpha}")
    print(f"{'='*60}")

    # Generate data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=10,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=random_state,
    )

    # Split: 60% train, 20% calibration, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=random_state, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    print(f"Train: {len(X_train)}, Calibration: {len(X_cal)}, Test: {len(X_test)}")

    # Train base model
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    print(f"Base model accuracy: {model.score(X_test, y_test):.3f}")

    results = []

    # Benchmark each library
    print("\nRunning benchmarks...")

    # conformalpy
    try:
        result = benchmark_conformalpy(model, X_cal, y_cal, X_test, y_test, alpha)
        result["n_classes"] = n_classes
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(f"  conformalpy: coverage={result['coverage']:.3f}, "
              f"set_size={result['avg_set_size']:.2f}, time={result['total_time']:.4f}s")
    except Exception as e:
        print(f"  conformalpy: ERROR - {e}")

    # MAPIE
    try:
        result = benchmark_mapie(model, X_cal, y_cal, X_test, y_test, alpha)
        result["n_classes"] = n_classes
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(f"  MAPIE:       coverage={result['coverage']:.3f}, "
              f"set_size={result['avg_set_size']:.2f}, time={result['total_time']:.4f}s")
    except Exception as e:
        print(f"  MAPIE: ERROR - {e}")

    # Crepes
    try:
        result = benchmark_crepes(model, X_cal, y_cal, X_test, y_test, alpha)
        result["n_classes"] = n_classes
        result["alpha"] = alpha
        result["n_test"] = len(X_test)
        results.append(result)
        print(f"  Crepes:      coverage={result['coverage']:.3f}, "
              f"set_size={result['avg_set_size']:.2f}, time={result['total_time']:.4f}s")
    except Exception as e:
        print(f"  Crepes: ERROR - {e}")

    return pd.DataFrame(results)


def run_all_classification_benchmarks() -> pd.DataFrame:
    """Run benchmarks across multiple configurations."""
    all_results = []

    # Binary classification
    for alpha in [0.05, 0.10, 0.20]:
        df = run_classification_benchmark(n_samples=5000, n_classes=2, alpha=alpha)
        all_results.append(df)

    # Multiclass (3 classes)
    for alpha in [0.05, 0.10, 0.20]:
        df = run_classification_benchmark(n_samples=5000, n_classes=3, alpha=alpha)
        all_results.append(df)

    # Multiclass (5 classes)
    for alpha in [0.05, 0.10, 0.20]:
        df = run_classification_benchmark(n_samples=5000, n_classes=5, alpha=alpha)
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def print_summary_table(df: pd.DataFrame) -> str:
    """Generate markdown summary table."""
    lines = [
        "## Classification Benchmark Results",
        "",
        "| Library | Classes | α | Coverage | Avg Set Size | Singleton Rate | Time (s) |",
        "|---------|---------|---|----------|--------------|----------------|----------|",
    ]

    for _, row in df.iterrows():
        lines.append(
            f"| {row['library']} | {row['n_classes']} | {row['alpha']:.2f} | "
            f"{row['coverage']:.3f} | {row['avg_set_size']:.2f} | "
            f"{row['singleton_rate']:.3f} | {row['total_time']:.4f} |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    # Run all benchmarks
    results = run_all_classification_benchmarks()

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(print_summary_table(results))

    # Save results
    import os
    os.makedirs("benchmarks/results", exist_ok=True)
    results.to_csv("benchmarks/results/classification_benchmark.csv", index=False)

    with open("benchmarks/results/classification_benchmark.md", "w") as f:
        f.write(print_summary_table(results))

    print("\nResults saved to benchmarks/results/")
