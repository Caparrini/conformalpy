# conformalpy

[![codecov](https://codecov.io/github/Caparrini/conformalpy/graph/badge.svg?token=L2X3B66NTQ)](https://codecov.io/github/Caparrini/conformalpy)
[![CI](https://github.com/caparrini/conformalpy/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/caparrini/conformalpy/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://caparrini.github.io/conformalpy/)
![PyPI - Version](https://img.shields.io/pypi/v/conformalpy)
![Python Version](https://img.shields.io/pypi/pyversions/conformalpy)
[![Shield: Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-Support-yellow?logo=buymeacoffee)](https://www.buymeacoffee.com/caparrini)

A Python library for **Conformal Prediction** with a focus on operational deployment, visualization, and explainability.

## Features

- **Classification**: Binary and multiclass with ICP, CV+, and Mondrian methods
- **Regression**: Split conformal, CQR, Normalized, and Jackknife+ methods
- **Runtime Alpha**: Change confidence level at prediction time without recalibration
- **Operational Framework**: Outcome categorization (SC/SI/TS), decision rules, cost-benefit analysis
- **Rich Visualization**: Coverage analysis, prediction intervals, outcome PDPs
- **sklearn Compatible**: Follows scikit-learn API conventions

## Installation

```bash
pip install conformalpy
```

For development:

```bash
pip install conformalpy[dev]
```

## Quick Start

### Classification

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import lac_nonconformity

# Load data and split
X, y = load_iris(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Train your model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Create conformal classifier
conformal = ConformalClassifier(
    model=model,
    alpha=0.1,  # 90% coverage target
    nonconformity_function=lac_nonconformity
)

# Calibrate on held-out data
conformal.calibrate(X_calib, y_calib)

# Get prediction sets
prediction_sets = conformal.predict(X_test)
# Example output: [{0}, {1, 2}, {2}, ...]

# Runtime alpha: get sets at different confidence levels without recalibration
sets_95 = conformal.predict(X_test, alpha=0.05)  # 95% coverage
sets_80 = conformal.predict(X_test, alpha=0.20)  # 80% coverage
```

### Regression

```python
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor

from conformalpy.regressor import ConformalRegressor

# Load data
X, y = fetch_california_housing(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Train model
model = GradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

# Create conformal regressor
conformal = ConformalRegressor(model=model, alpha=0.1)
conformal.calibrate(X_calib, y_calib)

# Get prediction intervals
intervals = conformal.predict_interval(X_test)
# intervals.shape = (n_samples, 2) -> [lower, upper]

# Runtime alpha: multiple confidence levels at once
intervals_multi = conformal.predict_interval(X_test, alpha=[0.05, 0.10, 0.20])
# intervals_multi.shape = (n_samples, 2, 3)
```

## Main Components

### Classification

```python
from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import (
    lac_nonconformity,   # LAC (Least Ambiguous Classifier): smallest sets
    aps_nonconformity,   # APS (Adaptive Prediction Sets): no empty sets
    raps_nonconformity,  # RAPS (Regularized APS): balanced
)

# Standard ICP
icp = ConformalClassifier(model, alpha=0.1, nonconformity_function=lac_nonconformity)

# Mondrian (class-conditional coverage)
mondrian = ConformalClassifier(model, alpha=0.1, nonconformity_function=lac_nonconformity, mondrian=True)

# Flexible Mondrian (arbitrary groups)
conformal.calibrate(X_calib, y_calib, groups=group_labels)
conformal.predict(X_test, groups=test_groups)

# CV+ (cross-validation based)
from conformalpy.classifier import CVPlusClassifier
cv_plus = CVPlusClassifier(model, alpha=0.1, cv=5)
cv_plus.fit(X_train, y_train)  # No separate calibration needed
```

### Regression

```python
from conformalpy.regressor import ConformalRegressor, CQRRegressor, NormalizedConformalRegressor

# Split conformal (symmetric intervals)
split = ConformalRegressor(model, alpha=0.1)

# CQR (adaptive intervals via quantile regression)
cqr = CQRRegressor(quantile_model, alpha=0.1)

# Normalized (scaled by predicted uncertainty)
normalized = NormalizedConformalRegressor(model, sigma_model, alpha=0.1)
```

### Evaluation

```python
from conformalpy.evaluation import (
    coverage_score,
    average_set_size,
    class_conditional_coverage,
    interval_coverage_score,
    average_interval_width,
    winkler_score,
)

# Classification metrics
coverage = coverage_score(prediction_sets, y_test)
avg_size = average_set_size(prediction_sets)
class_cov = class_conditional_coverage(prediction_sets, y_test)

# Regression metrics
cov = interval_coverage_score(intervals, y_test)
width = average_interval_width(intervals)
winkler = winkler_score(intervals, y_test, alpha=0.1)
```

### Operational Framework

```python
from conformalpy.outcomes import categorize_outcomes, outcome_summary
from conformalpy.framework import classify_zones, compute_expected_cost

# Categorize predictions: SC (correct), SI (incorrect), TS (uncertain)
outcomes = categorize_outcomes(prediction_sets, y_test)

# Operational zones: Safe, Uncertain, Problematic
zones = classify_zones(prediction_sets, y_test)

# Cost-benefit analysis
cost = compute_expected_cost(outcomes, costs={'si': 100, 'review': 10})
```

## Score Function Comparison

| Method | Empty Sets | Set Size | Best For |
|--------|------------|----------|----------|
| LAC | Possible | Smallest | When empty sets are acceptable |
| APS | Never | Larger | When adaptiveness is important |
| RAPS | Never | Small | General use (recommended) |

## Documentation

Full documentation: [caparrini.github.io/conformalpy](https://caparrini.github.io/conformalpy/)

## Benchmarks

conformalpy achieves equivalent coverage to established libraries while being faster:

| Library | Avg Time (Classification) | Coverage |
|---------|---------------------------|----------|
| conformalpy | **0.04s** | Valid |
| Crepes | 0.11s | Valid |

See `benchmarks/` for full comparison.

## References

**Conformal Prediction:**
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in ML.

**Score Functions:**
- Sadinle, M., Lei, J., & Wasserman, L. (2019). *Least Ambiguous Set-Valued Classifiers*. JASA. (LAC)
- Romano, Y., Sesia, M., & Candès, E. J. (2020). *Classification with Valid and Adaptive Coverage*. NeurIPS. (APS)
- Angelopoulos, A. N., et al. (2021). *Uncertainty Sets for Image Classifiers using Conformal Prediction*. ICLR. (RAPS)
- Romano, Y., Patterson, E., & Candès, E. J. (2019). *Conformalized Quantile Regression*. NeurIPS. (CQR)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

```bash
# Clone the repository
git clone https://github.com/Caparrini/conformalpy.git
cd conformalpy

# Install with uv
uv sync --all-extras

# Run tests
uv run pytest tests/

# Build docs
cd docs && uv run sphinx-build -b html source _build/html
```

## License

This project is licensed under the [MIT License](https://github.com/Caparrini/conformalpy/blob/main/LICENSE).
