# conformalpy Development Roadmap

> **Philosophy:** Test-first, sklearn-compatible, efficient, practitioner-focused

---

## Guiding Principles

### 1. Test-Driven Development (TDD)
```
For each feature:
1. Write failing tests first
2. Implement minimal code to pass
3. Refactor for clarity and efficiency
4. Add documentation and examples
```

### 2. sklearn Compatibility
- Follow [sklearn API conventions](https://scikit-learn.org/stable/developers/develop.html)
- Use `fit()`, `predict()`, `score()` methods
- Implement `get_params()`, `set_params()` for pipeline compatibility
- Store fitted attributes with trailing underscore: `qhat_`, `n_classes_`
- Use keyword-only arguments after required positional args: `def func(X, y, *, alpha=0.1)`

### 3. Efficiency First
- Vectorize with NumPy (no Python loops over samples)
- Use `np.add.at()` for accumulation, `np.digitize()` for binning
- Parallelize with joblib only when overhead is justified (>100k samples)
- Profile before optimizing: `python -m cProfile -s cumtime`

### 4. Practitioner Focus
- Clear error messages with actionable suggestions
- Sensible defaults that work out-of-the-box
- Gallery examples for every major feature
- Operational outputs (not just statistical metrics)

---

## Version Milestones

| Version | Focus | Key Deliverable |
|---------|-------|-----------------|
| **0.1.0** | Multiclass Classification | `ConformalClassifier` works with K > 2 classes |
| **0.2.0** | Regression | `ConformalRegressor` with split conformal |
| **0.3.0** | Advanced Methods | CV+, CQR, flexible Mondrian |
| **1.0.0** | Production Ready | Full docs, benchmarks, PyPI stable |

---

## Version 0.1.0: Multiclass Classification

**Goal:** All existing functionality works with K > 2 classes.

### Priority Order (implement in sequence)

#### P0: Core Classifier (Week 1-2)

| Task | Test File | Implementation |
|------|-----------|----------------|
| Detect n_classes during calibration | `test_classifier_multiclass.py` | `classifier/conformal_classifier.py` |
| Mondrian with K classes | `test_classifier_multiclass.py` | `classifier/conformal_classifier.py` |
| Coverage guarantee for multiclass | `test_classifier_multiclass.py` | Verify, no code change needed |

**Tests to write first:**
```python
# tests/test_multiclass/test_classifier_multiclass.py

def test_calibrate_detects_n_classes():
    """n_classes_ should equal number of unique classes in y_cal."""

def test_coverage_multiclass_3_classes():
    """Coverage >= 1-alpha for 3-class problem."""

def test_coverage_multiclass_10_classes():
    """Coverage >= 1-alpha for 10-class problem."""

def test_mondrian_multiclass():
    """Mondrian produces per-class qhat for K classes."""

def test_prediction_sets_valid_classes():
    """All classes in prediction sets are in range [0, K-1]."""
```

#### P1: Outcome Categorization (Week 2-3)

| Task | Test File | Implementation |
|------|-----------|----------------|
| Generalized outcomes | `test_outcomes_multiclass.py` | `outcomes/categorization.py` |
| Backward-compatible for binary | `test_outcomes_multiclass.py` | `outcomes/categorization.py` |
| Outcome summary multiclass | `test_outcomes_multiclass.py` | `outcomes/categorization.py` |

**New outcome categories:**
```python
# Multiclass outcomes
SC = "SC"           # |S| = 1, y ∈ S (singleton correct)
SI = "SI"           # |S| = 1, y ∉ S (singleton incorrect)
COVERED = "Covered" # |S| > 1, y ∈ S (multi-set, covered)
UNCOVERED = "Uncovered"  # |S| > 1, y ∉ S (multi-set, uncovered)
FULL = "Full"       # |S| = K (all classes)
EMPTY = "Empty"     # |S| = 0

# Binary backward compatibility
TS0 = "TS0"  # Alias for Covered when true=0 (deprecated)
TS1 = "TS1"  # Alias for Covered when true=1 (deprecated)
```

**Tests to write first:**
```python
# tests/test_multiclass/test_outcomes_multiclass.py

def test_sc_multiclass():
    """SC when singleton and correct for any class."""

def test_si_multiclass():
    """SI when singleton and incorrect."""

def test_covered_multiclass():
    """Covered when multi-set contains true class."""

def test_uncovered_multiclass():
    """Uncovered when multi-set excludes true class."""

def test_full_set():
    """Full when set contains all K classes."""

def test_backward_compat_binary():
    """Binary data still produces TS0/TS1 outcomes."""
```

#### P2: Evaluation Metrics (Week 3-4)

| Task | Test File | Implementation |
|------|-----------|----------------|
| Coverage score multiclass | `test_evaluation_multiclass.py` | Already works (verify) |
| Class-conditional coverage | `test_evaluation_multiclass.py` | `evaluation/classification_metrics.py` |
| Efficiency metric | `test_evaluation_multiclass.py` | `evaluation/classification_metrics.py` |
| Coverage report multiclass | `test_evaluation_multiclass.py` | `evaluation/classification_metrics.py` |

**New metric: Efficiency**
```python
def efficiency_score(prediction_sets, n_classes):
    """
    Average efficiency of prediction sets.

    Efficiency = 1 - (|S| - 1) / (K - 1)

    - Efficiency = 1 when |S| = 1 (singleton)
    - Efficiency = 0 when |S| = K (full set)
    """
```

**Tests to write first:**
```python
# tests/test_multiclass/test_evaluation_multiclass.py

def test_coverage_score_multiclass():
    """Coverage computation works for K > 2."""

def test_class_conditional_coverage_multiclass():
    """Returns coverage dict for each of K classes."""

def test_efficiency_score_singletons():
    """Efficiency = 1.0 for all singletons."""

def test_efficiency_score_full_sets():
    """Efficiency = 0.0 for all full sets."""

def test_coverage_report_multiclass_format():
    """Report includes all K classes."""
```

#### P3: Framework & Visualization (Week 4-5)

| Task | Test File | Implementation |
|------|-----------|----------------|
| Zones for multiclass | `test_framework_multiclass.py` | `framework/zones.py` |
| Plots for multiclass | `test_plots_multiclass.py` | `plots/classification.py` |

**Tests to write first:**
```python
# tests/test_multiclass/test_framework_multiclass.py

def test_zones_multiclass():
    """Zone classification works for K > 2."""

def test_zone_safe_is_sc():
    """Safe zone contains only SC outcomes."""

def test_zone_problematic_is_si_or_uncovered():
    """Problematic includes SI and Uncovered."""
```

#### P4: Documentation & Examples (Week 5-6)

| Task | File |
|------|------|
| Update docstrings | All modified files |
| Multiclass user guide | `docs/source/multiclass.rst` |
| Gallery: Iris example | `examples/plot_multiclass_iris.py` |
| Gallery: Outcomes visualization | `examples/plot_multiclass_outcomes.py` |

---

## Version 0.2.0: Regression

**Goal:** Add `ConformalRegressor` with split conformal and basic CQR.

### Priority Order

#### P0: Core Regressor (Week 1-3)

| Task | Test File | Implementation |
|------|-----------|----------------|
| ConformalRegressor class | `test_conformal_regressor.py` | `regressor/conformal_regressor.py` |
| Split conformal method | `test_conformal_regressor.py` | `regressor/conformal_regressor.py` |
| Absolute residual score | `test_nonconformity_regression.py` | `regressor/nonconformity.py` |

**sklearn-compatible API:**
```python
class ConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Parameters
    ----------
    model : estimator
        Fitted regressor with predict() method.
    alpha : float, default=0.1
        Miscoverage level.
    method : {"split", "cqr"}, default="split"
        Conformal method.

    Attributes
    ----------
    qhat_ : float
        Calibrated quantile threshold.
    is_fitted_ : bool
        Whether calibrate() has been called.
    """

    def calibrate(self, X, y):
        """Calibrate on held-out data."""

    def predict_interval(self, X):
        """Return (n_samples, 2) array of [lower, upper]."""

    def predict(self, X):
        """Point prediction from base model."""

    def score(self, X, y):
        """Return coverage on test data."""
```

**Tests to write first:**
```python
# tests/regressor/test_conformal_regressor.py

def test_coverage_guarantee():
    """Coverage >= 1-alpha on test data."""

def test_interval_validity():
    """lower <= upper for all samples."""

def test_narrower_intervals_higher_alpha():
    """alpha=0.2 produces narrower intervals than alpha=0.05."""

def test_sklearn_compatible():
    """Works in sklearn Pipeline."""

def test_get_set_params():
    """get_params/set_params work correctly."""
```

#### P1: Evaluation Metrics (Week 3-4)

| Task | Test File | Implementation |
|------|-----------|----------------|
| interval_coverage | `test_evaluation_regression.py` | `regressor/evaluation.py` |
| average_interval_width | `test_evaluation_regression.py` | `regressor/evaluation.py` |
| winkler_score | `test_evaluation_regression.py` | `regressor/evaluation.py` |
| regression_coverage_report | `test_evaluation_regression.py` | `regressor/evaluation.py` |

**Tests to write first:**
```python
# tests/regressor/test_evaluation_regression.py

def test_interval_coverage_perfect():
    """Coverage = 1.0 when all points covered."""

def test_interval_coverage_none():
    """Coverage = 0.0 when no points covered."""

def test_average_width():
    """Correct width computation."""

def test_winkler_score_no_penalty():
    """Winkler = width when all covered."""

def test_winkler_score_with_penalty():
    """Winkler > width when some uncovered."""
```

#### P2: CQR Method (Week 4-5)

| Task | Test File | Implementation |
|------|-----------|----------------|
| CQR nonconformity | `test_nonconformity_regression.py` | `regressor/nonconformity.py` |
| CQR in ConformalRegressor | `test_conformal_regressor.py` | `regressor/conformal_regressor.py` |

**Tests to write first:**
```python
# tests/regressor/test_conformal_regressor.py

def test_cqr_coverage():
    """CQR achieves coverage guarantee."""

def test_cqr_adaptive_widths():
    """CQR produces narrower intervals in low-variance regions."""

def test_cqr_requires_quantile_model():
    """Raises error if model doesn't support quantiles."""
```

#### P3: Visualization (Week 5-6)

| Task | Test File | Implementation |
|------|-----------|----------------|
| plot_prediction_intervals | `test_plots_regression.py` | `regressor/plots.py` |
| plot_coverage_by_feature | `test_plots_regression.py` | `regressor/plots.py` |

#### P4: Documentation & Examples (Week 6-7)

| Task | File |
|------|------|
| Regression user guide | `docs/source/regression.rst` |
| Gallery: Basic intervals | `examples/plot_regression_intervals.py` |
| Gallery: CQR comparison | `examples/plot_cqr_comparison.py` |

---

## Version 0.3.0: Advanced Methods

**Goal:** Add CV+, flexible Mondrian, and polish.

### Features

| Feature | Priority | Effort |
|---------|----------|--------|
| CV+ for classification | P0 | Medium |
| Flexible Mondrian (any grouping variable) | P0 | Low |
| Jackknife+ for regression | P1 | Medium |
| Model persistence (save/load calibrated models) | P1 | Low |
| Calibration diagnostics | P2 | Low |

---

## Testing Strategy

### Directory Structure
```
tests/
├── conftest.py                    # Shared fixtures
├── test_multiclass/               # v0.1.0 tests
│   ├── __init__.py
│   ├── test_classifier_multiclass.py
│   ├── test_outcomes_multiclass.py
│   ├── test_evaluation_multiclass.py
│   └── test_framework_multiclass.py
├── regressor/                     # v0.2.0 tests
│   ├── __init__.py
│   ├── test_conformal_regressor.py
│   ├── test_nonconformity_regression.py
│   ├── test_evaluation_regression.py
│   └── test_plots_regression.py
└── integration/                   # Cross-module tests
    ├── test_sklearn_pipeline.py
    └── test_end_to_end.py
```

### Shared Fixtures (conftest.py)
```python
import pytest
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

@pytest.fixture
def binary_data():
    """Standard binary classification dataset."""
    X, y = make_classification(n_samples=1000, n_classes=2, random_state=42)
    return X, y

@pytest.fixture
def multiclass_data_3():
    """3-class classification dataset."""
    X, y = make_classification(
        n_samples=1500, n_classes=3, n_informative=6,
        n_clusters_per_class=1, random_state=42
    )
    return X, y

@pytest.fixture
def multiclass_data_10():
    """10-class classification dataset."""
    X, y = make_classification(
        n_samples=5000, n_classes=10, n_informative=15,
        n_clusters_per_class=1, random_state=42
    )
    return X, y

@pytest.fixture
def regression_data():
    """Standard regression dataset."""
    X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
    return X, y

@pytest.fixture
def heteroscedastic_data():
    """Regression with non-constant variance."""
    np.random.seed(42)
    X = np.random.randn(1000, 5)
    noise_scale = 1 + 2 * np.abs(X[:, 0])
    y = X[:, 0] * 3 + X[:, 1] * 2 + np.random.randn(1000) * noise_scale
    return X, y

@pytest.fixture
def fitted_logreg(binary_data):
    """Pre-fitted logistic regression."""
    X, y = binary_data
    model = LogisticRegression(random_state=42)
    model.fit(X[:600], y[:600])
    return model

@pytest.fixture
def fitted_logreg_multiclass(multiclass_data_3):
    """Pre-fitted multiclass logistic regression."""
    X, y = multiclass_data_3
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X[:900], y[:900])
    return model

@pytest.fixture
def fitted_ridge(regression_data):
    """Pre-fitted ridge regression."""
    X, y = regression_data
    model = Ridge(random_state=42)
    model.fit(X[:600], y[:600])
    return model
```

### Test Coverage Requirements
- **Unit tests:** All public functions
- **Integration tests:** sklearn pipeline compatibility
- **Property tests:** Coverage guarantees hold statistically
- **Edge cases:** Empty sets, full sets, single sample

### Running Tests
```bash
# Run all tests
cd /workspace/conformal_paper/conformalpy
.venv_new/bin/python -m pytest tests/ -v

# Run with coverage
.venv_new/bin/python -m pytest tests/ --cov=conformalpy --cov-report=html

# Run specific version tests
.venv_new/bin/python -m pytest tests/test_multiclass/ -v  # v0.1.0
.venv_new/bin/python -m pytest tests/regressor/ -v        # v0.2.0

# Run with profiling
.venv_new/bin/python -m pytest tests/ --profile
```

---

## sklearn Compatibility Checklist

### For ConformalClassifier (existing, verify)
- [x] `fit()` / `calibrate()` method
- [x] `predict()` returns prediction sets
- [x] `score()` returns coverage
- [ ] `get_params()` / `set_params()`
- [ ] `predict_proba()` equivalent (`predict_p_values()`)
- [ ] Works in `Pipeline`
- [ ] Works with `cross_val_score` (custom scorer)

### For ConformalRegressor (new)
- [ ] `fit()` / `calibrate()` method
- [ ] `predict()` returns point predictions
- [ ] `predict_interval()` returns intervals
- [ ] `score()` returns coverage
- [ ] `get_params()` / `set_params()`
- [ ] Works in `Pipeline`

### Naming Conventions
| sklearn Pattern | conformalpy Equivalent |
|-----------------|------------------------|
| `fit(X, y)` | `calibrate(X, y)` |
| `predict(X)` | `predict(X)` → sets/intervals |
| `predict_proba(X)` | `predict_p_values(X)` |
| `score(X, y)` | `score(X, y)` → coverage |
| `coef_` | `qhat_` |
| `n_features_in_` | `n_classes_` |

---

## Efficiency Guidelines

### Vectorization Patterns
```python
# BAD: Python loop
scores = []
for i in range(len(y_true)):
    scores.append(1 - y_prob[i, y_true[i]])
scores = np.array(scores)

# GOOD: Vectorized
scores = 1 - y_prob[np.arange(len(y_true)), y_true]
```

### Accumulation Patterns
```python
# BAD: Loop accumulation
counts = np.zeros(n_bins)
for i, bin_idx in enumerate(bin_indices):
    counts[bin_idx] += values[i]

# GOOD: np.add.at
counts = np.zeros(n_bins)
np.add.at(counts, bin_indices, values)
```

### Parallelization Rules
- Only parallelize when n_samples > 100,000
- Use `prefer="threads"` for NumPy operations
- Use `prefer="processes"` for sklearn model calls
- Always benchmark: parallelization has overhead

```python
from joblib import Parallel, delayed

# Only parallelize for large datasets
if parallel and n_samples > 100000:
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(func)(x) for x in data
    )
else:
    results = [func(x) for x in data]
```

---

## Documentation Requirements

### Docstring Template (NumPy format)
```python
def function_name(required_arg, optional_arg=default, *, keyword_only=None):
    """
    Short description (one line, imperative mood).

    Longer description if needed. Explain what, not how.

    Parameters
    ----------
    required_arg : type
        Description of parameter.

    optional_arg : type, default=default
        Description of parameter.

    keyword_only : type, optional
        Description of parameter.

    Returns
    -------
    result : type
        Description of return value.

    Raises
    ------
    ValueError
        When invalid input is provided.

    See Also
    --------
    related_function : Brief description.

    Notes
    -----
    Mathematical details or implementation notes.

    Examples
    --------
    >>> function_name(arg1, arg2)
    expected_output
    """
```

### Gallery Example Template
```python
"""
Title of Example
================

Short description of what this example demonstrates.

More detailed explanation if needed.
"""

# %%
# Section Header
# --------------
# Explanation of this section.

code_here()

# %%
# Next Section
# ------------

more_code()

# Display results
plt.show()
```

---

## Release Checklist

### Before Each Release
- [ ] All tests pass: `pytest tests/ -v`
- [ ] Coverage > 90%: `pytest --cov=conformalpy`
- [ ] Docs build: `sphinx-build -b html docs/source docs/_build/html`
- [ ] Examples run: `sphinx-build -b html docs/source docs/_build/html` (gallery)
- [ ] CHANGELOG.md updated
- [ ] Version bumped in `__init__.py`
- [ ] Type hints complete (run mypy)
- [ ] No deprecation warnings in tests

### Release Commands
```bash
# Bump version
# Edit conformalpy/__init__.py: __version__ = "0.1.0"

# Build
uv build

# Test PyPI
uv publish --repository testpypi

# Production PyPI
uv publish
```

---

## Current Status

| Component | Status | Next Action |
|-----------|--------|-------------|
| Binary classification | ✅ Complete | — |
| Multiclass classification | 🔴 Not started | Write tests for classifier |
| Regression | 🔴 Not started | — |
| CV+/Jackknife+ | 🔴 Not started | — |
| Documentation | ⚠️ Basic | Improve after v0.1.0 |

---

## Quick Start: First Task

**To begin v0.1.0, create the test file:**

```bash
mkdir -p tests/test_multiclass
touch tests/test_multiclass/__init__.py
```

Then write `tests/test_multiclass/test_classifier_multiclass.py` with the tests listed in P0 above.

Run with:
```bash
.venv_new/bin/python -m pytest tests/test_multiclass/test_classifier_multiclass.py -v
```

Tests will fail (TDD). Then implement the feature.

---

*Roadmap created: February 2026*
*conformalpy version: 0.0.3*
