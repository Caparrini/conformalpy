# Benchmarks: conformalpy vs MAPIE vs Crepes

This directory contains benchmarks comparing conformalpy against other conformal prediction libraries.

## Libraries Compared

| Library | Version | Focus |
|---------|---------|-------|
| **conformalpy** | 0.3.0 | Operational framework, outcomes |
| **MAPIE** | 1.2.0 | sklearn-contrib, breadth |
| **Crepes** | 0.9.0 | Academic, CPS |

## Metrics

### Classification
- **Coverage**: Proportion of true labels in prediction sets (target: 1-α)
- **Set Size**: Average prediction set size (smaller = more efficient)
- **Singleton Rate**: Proportion of single-class predictions
- **Time**: Calibration + prediction time

### Regression
- **Coverage**: Proportion of true values in intervals (target: 1-α)
- **Width**: Average interval width (smaller = sharper)
- **Winkler Score**: Combined coverage + width metric
- **Time**: Calibration + prediction time

## Running Benchmarks

```bash
cd /workspace/conformal_paper/conformalpy

# Run all benchmarks
uv run python benchmarks/run_all.py

# Run specific benchmarks
uv run python benchmarks/benchmark_classification.py
uv run python benchmarks/benchmark_regression.py
```

## Results

Results are saved to `benchmarks/results/` as CSV and markdown tables.
