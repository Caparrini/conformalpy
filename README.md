# conformalpy

[![codecov](https://codecov.io/github/Caparrini/conformalpy/graph/badge.svg?token=L2X3B66NTQ)](https://codecov.io/github/Caparrini/conformalpy)
[![CI](https://github.com/caparrini/conformalpy/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/caparrini/conformalpy/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://caparrini.github.io/conformalpy/)
![PyPI - Version](https://img.shields.io/pypi/v/conformalpy)
![Python Version](https://img.shields.io/pypi/pyversions/conformalpy)
[![Shield: Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-Support-yellow?logo=buymeacoffee)](https://www.buymeacoffee.com/caparrini)

A Python library for **Conformal Prediction** with a focus on classification, visualization, and explainability.

## Features

- **Inductive Conformal Prediction (ICP)** for classification
- **Mondrian Conformal Prediction** for class-conditional coverage
- **Comprehensive evaluation metrics** for prediction sets
- **Rich visualization tools** for coverage analysis
- **CAP (Conformal Attribution for Prediction)** - reliability scores and feature attribution

## Installation

```bash
pip install conformalpy
```

For development:

```bash
pip install conformalpy[dev]
```

## Quick Start

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import prob_complement_nonconformity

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
    nonconformity_function=prob_complement_nonconformity
)

# Calibrate on held-out data
conformal.calibrate(X_calib, y_calib)

# Get prediction sets
prediction_sets = conformal.predict(X_test)
# Example output: [{0}, {1, 2}, {2}, ...]
```

## Main Components

### ConformalClassifier

The core class for conformal prediction. Supports both standard ICP and Mondrian conformal prediction.

```python
from conformalpy.classifier import ConformalClassifier

# Standard ICP
icp = ConformalClassifier(model, alpha=0.1, nonconformity_function=prob_complement_nonconformity)

# Mondrian (class-conditional)
mondrian = ConformalClassifier(model, alpha=0.1, nonconformity_function=prob_complement_nonconformity, mondrian=True)
```

### Nonconformity Functions

```python
from conformalpy.nonconformity.classification import prob_complement_nonconformity

# A(x, y) = 1 - P(y | x)
scores = prob_complement_nonconformity(y_true, y_prob)
```

### Evaluation Metrics

```python
from conformalpy.evaluation import (
    coverage_score,
    average_set_size,
    one_class_correct_score,
    one_class_incorrect_score,
    two_class_sets_score,
    empty_sets_score,
    conformal_classification_summary
)

# Get all metrics at once
summary = conformal_classification_summary(prediction_sets, y_test)
# {'coverage': 0.93, 'avg_set_size': 1.2, 'one_class_correct': 0.85, ...}
```

### Visualization

```python
from conformalpy.plots.classification import (
    plot_conformal_coverage_by_class,
    plot_balanced_conformal_coverage,
    plot_conformal_by_true_class
)

# Coverage analysis by class
plot_conformal_coverage_by_class(
    calibration_scores=conformal._calibration_scores,
    probs_test=model.predict_proba(X_test),
    y_test=y_test,
    cutoff_confidence=0.9
)

# Balanced view for imbalanced datasets
plot_balanced_conformal_coverage(
    calibration_scores=conformal._calibration_scores,
    probs_test=model.predict_proba(X_test),
    y_test=y_test
)

# Side-by-side comparison by true class
plot_conformal_by_true_class(
    calibration_scores=conformal._calibration_scores,
    probs_test=model.predict_proba(X_test),
    y_test=y_test,
    class_names=("Negative", "Positive")
)
```

### CAP: Conformal Attribution for Prediction

Understand **why** predictions are reliable (or not) through feature attribution.

#### Reliability Score

```python
from conformalpy.attribution import reliability_score

# r = c - λ(s-1) where c=coverage, s=set_size
r_scores = reliability_score(y_test, prediction_sets, lam=0.5)
```

#### CAP Basic (Univariate Analysis)

```python
from conformalpy.attribution import compute_cap_basic
from conformalpy.plots.cap import plot_cap_basic

# Measure feature impact on reliability
cap_scores, cap_bins = compute_cap_basic(X_test, r_scores, n_bins=10)
plot_cap_basic(cap_scores)
```

#### CAP Local Linear (SHAP-style Attribution)

```python
from conformalpy.attribution import compute_cap_local_linear
from conformalpy.plots.cap import plot_cap_summary_beeswarm

# Local contributions to reliability
cap_local, coef = compute_cap_local_linear(X_test, r_scores)
plot_cap_summary_beeswarm(X_test, cap_local)
```

#### Categorical Feature Analysis

```python
from conformalpy.plots import (
    plot_cap_by_category,
    plot_reliability_by_category,
    plot_category_bucket_distribution
)

plot_cap_by_category(X_test, cap_local, "category_column")
plot_reliability_by_category(X_test, r_scores, "category_column")
```

## Visualization Gallery

| Plot | Description |
|------|-------------|
| `plot_conformal_coverage_by_class` | Coverage and set composition across confidence levels |
| `plot_balanced_conformal_coverage` | Class-balanced view (50% each class) |
| `plot_conformal_by_true_class` | Side-by-side panels for each true class |
| `plot_cap_basic` | Global feature importance for reliability |
| `plot_cap_summary_beeswarm` | SHAP-style beeswarm for CAP values |

## Documentation

Full documentation is available at [caparrini.github.io/conformalpy](https://caparrini.github.io/conformalpy/)

## References

- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in ML.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

```bash
# Clone the repository
git clone https://github.com/Caparrini/conformalpy.git
cd conformalpy

# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run linting
ruff check .
```

## License

This project is licensed under the [MIT License](https://github.com/Caparrini/conformalpy/blob/main/LICENSE).
