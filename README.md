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
from conformalpy.nonconformity.classification import hinge_nonconformity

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
    nonconformity_function=hinge_nonconformity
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

# Standard ICP with Hinge score
icp = ConformalClassifier(model, alpha=0.1, nonconformity_function=hinge_nonconformity)

# Mondrian (class-conditional) - "Mondrian Hinge"
mondrian = ConformalClassifier(model, alpha=0.1, nonconformity_function=hinge_nonconformity, mondrian=True)
```

### Nonconformity Functions

Three score functions are available, each with different trade-offs:

```python
from conformalpy.nonconformity.classification import (
    hinge_nonconformity,   # Hinge (Inverse Probability): smallest sets, may be empty
    aps_nonconformity,     # APS: no empty sets, adaptive
    raps_nonconformity,    # RAPS: smaller than APS, recommended
)

# Hinge (Inverse Probability) - used in the LAC method (Sadinle et al. 2019)
scores_hinge = hinge_nonconformity(y_true, y_prob)

# APS (Adaptive Prediction Sets) - Romano et al. 2020
scores_aps = aps_nonconformity(y_true, y_prob, random_state=42)

# RAPS (Regularized APS) - Angelopoulos et al. 2021
scores_raps = raps_nonconformity(y_true, y_prob, k_reg=1, lambda_reg=0.1, random_state=42)
```

| Method | Empty Sets | Set Size | Best For |
|--------|------------|----------|----------|
| Hinge | Possible | Smallest | When empty sets are acceptable |
| APS | Never | Larger | When adaptiveness is important |
| RAPS | Never | Small | General use (recommended) |

**Terminology note:** The Hinge score (`1 - P(y|x)`) is also known as "Inverse Probability".
The LAC (Least Ambiguous set-valued Classifier) *method* from Sadinle et al. (2019) uses this score.

### Evaluation Metrics

**Marginal metrics:**

```python
from conformalpy.evaluation import (
    coverage_score,
    average_set_size,
    conformal_classification_summary
)

# Get all marginal metrics at once
summary = conformal_classification_summary(prediction_sets, y_test)
# {'coverage': 0.93, 'avg_set_size': 1.2, 'one_class_correct': 0.85, ...}
```

**Class-conditional metrics (fairness):**

```python
from conformalpy.evaluation import (
    class_conditional_coverage,  # Coverage per class
    worst_class_coverage,        # Minimum coverage (fairness floor)
    coverage_gap,                # Max - min coverage (disparity)
    conditional_coverage_summary # All conditional metrics
)

# Detect class-level disparities
class_cov = class_conditional_coverage(prediction_sets, y_test)
# {0: 0.95, 1: 0.72, 2: 0.98}  <- Class 1 is undercovered!

worst = worst_class_coverage(prediction_sets, y_test)  # 0.72
gap = coverage_gap(prediction_sets, y_test)            # 0.26
```

| Metric | Description | Use Case |
|--------|-------------|----------|
| `worst_class_coverage` | Minimum coverage | Fairness floor |
| `coverage_gap` | Max - min coverage | Disparity detection |
| `class_conditional_set_size` | Set size per class | Uncertainty analysis |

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

**Conformal Prediction:**
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in ML.

**Score Functions:**
- Johansson, U., et al. (2014). *Regression conformal prediction with random forests*. Machine Learning. (Hinge score analysis)
- Sadinle, M., Lei, J., & Wasserman, L. (2019). *Least Ambiguous Set-Valued Classifiers*. JASA. (LAC method using Hinge)
- Romano, Y., Sesia, M., & Candès, E. J. (2020). *Classification with Valid and Adaptive Coverage*. NeurIPS. (APS)
- Angelopoulos, A. N., et al. (2021). *Uncertainty Sets for Image Classifiers using Conformal Prediction*. ICLR. (RAPS)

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
