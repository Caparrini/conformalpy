# conformalpy Extension Plan: Multiclass Classification & Regression

## Executive Summary

This document provides a detailed, phased plan for extending **conformalpy** from a binary classification library to a comprehensive conformal prediction framework supporting **multiclass classification** and **regression**. Each phase includes specific implementation details, tests, documentation, and gallery examples.

---

## Part 1: Current State Analysis

### Library Strengths (Unique Differentiators)

| Feature | Description | Competitors |
|---------|-------------|-------------|
| **Outcome Categorization** | SC/SI/TS0/TS1/Empty framework | None have this |
| **Operational Framework** | Zones, decision rules, cost-benefit | None have this |
| **PDP for Outcomes** | Visualize how outcomes vary with features | None have this |
| **Decision Rules** | Auto-approve/reject/manual review | None have this |
| **Value Analysis** | Breakeven accuracy, cost reduction | None have this |

### Current Limitations

| Limitation | Impact |
|------------|--------|
| Binary classification only | Cannot use for multiclass problems |
| No regression support | Major gap vs MAPIE, Crepes, PUNCC |
| No CV+/Jackknife+ | Less data-efficient calibration |
| No time series | Cannot handle temporal data |

### Competitor Landscape

| Library | Classification | Regression | Unique Focus |
|---------|---------------|------------|--------------|
| **MAPIE** | Binary + Multiclass | Full (CQR, CV+, etc.) | Breadth, sklearn-contrib |
| **Crepes** | Binary + Multiclass | Full + CPDs | Academic, Mondrian |
| **PUNCC** | Binary + Multiclass | Full + anomaly/object | DEEL-AI, multiple tasks |
| **TorchCP** | Multiclass | Basic | Deep learning, GPU, LLM |
| **conformalpy** | Binary only | None | **Operational framework** |

---

## Part 2: Extension Strategy

### Guiding Principles

1. **Maintain the operational focus** - Our unique value proposition
2. **Follow scikit-learn conventions** - Consistent API design
3. **Test-driven development** - Tests before implementation
4. **Documentation-first** - Every function documented with examples
5. **Incremental releases** - Ship working features, not vaporware

### Version Roadmap

| Version | Focus | Timeline |
|---------|-------|----------|
| **0.1.0** | Multiclass classification (Phase 1) | 4-6 weeks |
| **0.2.0** | Regression module (Phase 2) | 6-8 weeks |
| **0.3.0** | Advanced methods (CV+, CQR) | 8-10 weeks |
| **1.0.0** | Production-ready with full docs | 12+ weeks |

---

## Part 3: Phase 1 - Multiclass Classification

### 3.1 Overview

**Goal:** Extend all modules to support n_classes > 2 while preserving the operational framework.

**Key Changes:**
- Generalized outcome categorization
- Extended nonconformity functions
- Updated evaluation metrics
- New visualization functions

### 3.2 Outcome Categorization for Multiclass

#### Current (Binary)

```python
class Outcome(str, Enum):
    SC = "SC"      # Single Correct
    SI = "SI"      # Single Incorrect
    TS0 = "TS0"    # Two-Set, true=0
    TS1 = "TS1"    # Two-Set, true=1
    EMPTY = "Empty"
```

#### Proposed (Multiclass)

```python
class Outcome(str, Enum):
    # Core outcomes (maintained for backward compatibility)
    SINGLETON_CORRECT = "SC"     # |S| = 1, y ∈ S
    SINGLETON_INCORRECT = "SI"   # |S| = 1, y ∉ S

    # Multi-set outcomes (generalized)
    COVERED = "Covered"          # |S| > 1, y ∈ S (uncertain but covered)
    UNCOVERED = "Uncovered"      # |S| > 1, y ∉ S (uncertain and wrong)

    # Edge cases
    FULL = "Full"                # S = all classes (maximum uncertainty)
    EMPTY = "Empty"              # S = ∅ (no prediction)

# Backward compatibility aliases
SC = Outcome.SINGLETON_CORRECT
SI = Outcome.SINGLETON_INCORRECT
TS0 = "TS0"  # Deprecated, use Covered
TS1 = "TS1"  # Deprecated, use Covered
```

#### New Functions

```python
# File: conformalpy/outcomes/categorization.py

def categorize_outcomes_multiclass(
    prediction_sets: List[Set[int]],
    y_true: np.ndarray,
    n_classes: int = None,
) -> np.ndarray:
    """
    Categorize conformal prediction outcomes for multiclass problems.

    Parameters
    ----------
    prediction_sets : list of sets
        Prediction sets from conformal classifier.
    y_true : array-like of shape (n_samples,)
        True class labels.
    n_classes : int, optional
        Number of classes. Inferred from y_true if not provided.

    Returns
    -------
    outcomes : ndarray of shape (n_samples,)
        Outcome category for each sample.

    Examples
    --------
    >>> prediction_sets = [{0}, {1, 2}, {0, 1, 2}]
    >>> y_true = np.array([0, 1, 2])
    >>> categorize_outcomes_multiclass(prediction_sets, y_true)
    array(['SC', 'Covered', 'Full'], dtype='<U10')
    """

def outcome_details_multiclass(
    prediction_sets: List[Set[int]],
    y_true: np.ndarray,
    n_classes: int = None,
) -> dict:
    """
    Get detailed outcome information for multiclass problems.

    Returns
    -------
    details : dict
        - outcomes: array of outcome categories
        - set_sizes: array of prediction set sizes
        - coverage_flags: boolean array (y_true in set)
        - efficiency: array of 1 - (|S| - 1) / (K - 1)
        - true_class_ranks: position of true class in confidence order
    """

def outcome_summary_multiclass(
    prediction_sets: List[Set[int]],
    y_true: np.ndarray,
    n_classes: int = None,
) -> dict:
    """
    Summary statistics for multiclass conformal prediction.

    Returns
    -------
    summary : dict
        - n_samples: int
        - coverage: float (proportion where y ∈ S)
        - singleton_rate: float (|S| = 1)
        - accuracy_when_singleton: float
        - average_set_size: float
        - efficiency: float (average 1 - (|S|-1)/(K-1))
        - outcome_counts: dict
        - outcome_proportions: dict
        - set_size_distribution: dict
    """
```

### 3.3 Classifier Updates

```python
# File: conformalpy/classifier/conformal_classifier.py

class ConformalClassifier(BaseEstimator):
    """
    Conformal classifier for binary and multiclass classification.

    Parameters
    ----------
    model : estimator
        Fitted classifier with predict_proba() method.
    alpha : float, default=0.1
        Significance level. Prediction sets target 1-α coverage.
    nonconformity_function : callable, default=None
        Function to compute nonconformity scores.
        If None, uses LAC (Least Ambiguous Classifier).
    mondrian : bool, default=False
        Use class-conditional (Mondrian) conformal prediction.

    Attributes
    ----------
    n_classes_ : int
        Number of classes detected during calibration.
    classes_ : ndarray
        Unique class labels.
    qhat_ : float or dict
        Calibrated quantile threshold(s).
    is_fitted_ : bool
        Whether the classifier has been calibrated.
    """

    def calibrate(self, X_calib, y_calib):
        """
        Calibrate on held-out data.

        Now supports n_classes > 2.
        """
        # Detect number of classes
        self.classes_ = np.unique(y_calib)
        self.n_classes_ = len(self.classes_)

        # Compute nonconformity scores
        probs = self.model.predict_proba(X_calib)
        scores = self.nonconformity_function(y_calib, probs)

        # Compute quantile (standard or Mondrian)
        if self.mondrian:
            self.qhat_ = {}
            for c in self.classes_:
                mask = y_calib == c
                self.qhat_[c] = np.quantile(
                    scores[mask],
                    np.ceil((1 - self.alpha) * (mask.sum() + 1)) / mask.sum()
                )
        else:
            n = len(scores)
            self.qhat_ = np.quantile(
                scores,
                np.ceil((1 - self.alpha) * (n + 1)) / n
            )

        self.is_fitted_ = True
        return self
```

### 3.4 Nonconformity Functions Updates

```python
# File: conformalpy/nonconformity/classification.py

def lac_nonconformity(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Least Ambiguous Classifier nonconformity score.

    Score = 1 - P(true_class)

    Works for any number of classes.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True class labels (integers 0 to n_classes-1).
    y_prob : ndarray of shape (n_samples, n_classes)
        Predicted probabilities for each class.

    Returns
    -------
    scores : ndarray of shape (n_samples,)
        Nonconformity scores.
    """
    # Already works for multiclass - no changes needed
    n_samples = len(y_true)
    return 1.0 - y_prob[np.arange(n_samples), y_true]


def aps_nonconformity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    random_state: int = None,
    parallel: bool = False,
    n_jobs: int = -1,
) -> np.ndarray:
    """
    Adaptive Prediction Sets nonconformity score.

    Score = Σ P(class_i) for classes ranked higher than true class
            + U * P(true_class)

    where U ~ Uniform(0, 1) for tie-breaking.

    Works for any number of classes.
    """
    # Already works for multiclass - implementation handles arbitrary K
    pass


def raps_nonconformity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_reg: int = 1,
    lambda_reg: float = 0.1,
    random_state: int = None,
    parallel: bool = False,
    n_jobs: int = -1,
) -> np.ndarray:
    """
    Regularized Adaptive Prediction Sets nonconformity score.

    Score = APS + λ * max(0, rank - k_reg)

    Penalizes including more than k_reg classes in the prediction set.

    Works for any number of classes.
    """
    # Already works for multiclass - implementation handles arbitrary K
    pass
```

### 3.5 Evaluation Metrics Updates

```python
# File: conformalpy/evaluation/classification_metrics.py

def classification_coverage_report(
    prediction_sets: List[Set[int]],
    y_true: np.ndarray,
    *,
    alpha: float = 0.10,
    target_coverage: float = None,
    class_names: List[str] = None,
    sample_weight: np.ndarray = None,
    digits: int = 2,
    output_dict: bool = False,
) -> Union[str, dict]:
    """
    Build a text report showing conformal coverage metrics.

    Now supports multiclass problems.

    Examples
    --------
    >>> print(classification_coverage_report(pred_sets, y_true, class_names=['A', 'B', 'C']))
                      Coverage  Set Size  Efficiency  Support

    Class A              0.92      1.45        0.78      100
    Class B              0.89      1.62        0.69      100
    Class C              0.91      1.38        0.81      100

    Marginal             0.91      1.48        0.76      300
    Worst-class          0.89         -           -        -

    Target coverage: 0.90 | Actual: 0.91 | Alpha: 0.10
    """
```

### 3.6 Framework Updates for Multiclass

```python
# File: conformalpy/framework/zones.py

def classify_zones_multiclass(
    prediction_sets: List[Set[int]],
    y_true: np.ndarray,
    n_classes: int = None,
) -> np.ndarray:
    """
    Classify samples into operational zones for multiclass.

    Zones
    -----
    - SAFE: Singleton correct (SC)
    - UNCERTAIN_LOW: Small multi-set (2-3 classes), covered
    - UNCERTAIN_HIGH: Large multi-set (>3 classes), covered
    - PROBLEMATIC: Singleton incorrect or uncovered
    - FULL: All classes in set
    - EMPTY: No classes in set
    """


# File: conformalpy/framework/decision_rules.py

def create_multiclass_framework(
    auto_decide_on_singleton: bool = True,
    review_small_sets: bool = True,
    small_set_threshold: int = 3,
    audit_on_uncovered: bool = True,
) -> DecisionFramework:
    """
    Create decision framework for multiclass problems.

    Parameters
    ----------
    auto_decide_on_singleton : bool
        Automatically decide based on predicted class when |S| = 1.
    review_small_sets : bool
        Route small multi-sets (2-3 classes) to review.
    small_set_threshold : int
        Maximum set size for "small" multi-sets.
    audit_on_uncovered : bool
        Flag uncovered predictions for audit.
    """
```

### 3.7 Test Plan for Phase 1

```
tests/
├── test_multiclass/
│   ├── __init__.py
│   ├── test_classifier_multiclass.py      # ConformalClassifier with K > 2
│   ├── test_outcomes_multiclass.py        # Outcome categorization
│   ├── test_evaluation_multiclass.py      # Metrics for multiclass
│   ├── test_framework_multiclass.py       # Zones and decisions
│   └── test_nonconformity_multiclass.py   # Score functions with K > 2
└── conftest.py  # Shared fixtures (multiclass datasets)
```

#### Test Cases

```python
# tests/test_multiclass/test_classifier_multiclass.py

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import lac_nonconformity

@pytest.fixture
def multiclass_data():
    """Create 5-class classification problem."""
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=42,
    )
    return X, y

@pytest.fixture
def fitted_multiclass_model(multiclass_data):
    """Pre-fitted logistic regression for multiclass."""
    X, y = multiclass_data
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X[:600], y[:600])
    return model

class TestConformalClassifierMulticlass:
    """Tests for ConformalClassifier with multiclass data."""

    def test_calibration_detects_n_classes(self, multiclass_data, fitted_multiclass_model):
        """Classifier should detect number of classes during calibration."""
        X, y = multiclass_data
        clf = ConformalClassifier(
            model=fitted_multiclass_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X[600:800], y[600:800])

        assert clf.n_classes_ == 5
        assert len(clf.classes_) == 5

    def test_coverage_guarantee_multiclass(self, multiclass_data, fitted_multiclass_model):
        """Marginal coverage should be >= 1 - alpha."""
        X, y = multiclass_data
        clf = ConformalClassifier(
            model=fitted_multiclass_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X[600:800], y[600:800])
        pred_sets = clf.predict(X[800:])

        coverage = np.mean([y[800:][i] in pred_sets[i] for i in range(len(pred_sets))])
        assert coverage >= 0.88  # Allow small deviation

    def test_mondrian_multiclass(self, multiclass_data, fitted_multiclass_model):
        """Mondrian CP should provide per-class calibration."""
        X, y = multiclass_data
        clf = ConformalClassifier(
            model=fitted_multiclass_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
            mondrian=True,
        )
        clf.calibrate(X[600:800], y[600:800])

        assert isinstance(clf.qhat_, dict)
        assert len(clf.qhat_) == 5

    def test_prediction_sets_valid(self, multiclass_data, fitted_multiclass_model):
        """Prediction sets should be valid (subsets of classes)."""
        X, y = multiclass_data
        clf = ConformalClassifier(
            model=fitted_multiclass_model,
            alpha=0.1,
            nonconformity_function=lac_nonconformity,
        )
        clf.calibrate(X[600:800], y[600:800])
        pred_sets = clf.predict(X[800:])

        for ps in pred_sets:
            assert isinstance(ps, set)
            assert all(c in range(5) for c in ps)


# tests/test_multiclass/test_outcomes_multiclass.py

class TestOutcomesMulticlass:
    """Tests for outcome categorization with multiclass data."""

    def test_singleton_correct(self):
        """SC when |S| = 1 and y in S."""
        pred_sets = [{0}, {1}, {2}]
        y_true = np.array([0, 1, 2])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true)
        assert all(o == "SC" for o in outcomes)

    def test_singleton_incorrect(self):
        """SI when |S| = 1 and y not in S."""
        pred_sets = [{1}, {0}, {0}]
        y_true = np.array([0, 1, 2])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true)
        assert all(o == "SI" for o in outcomes)

    def test_covered_multiset(self):
        """Covered when |S| > 1 and y in S."""
        pred_sets = [{0, 1}, {1, 2, 3}, {0, 2, 4}]
        y_true = np.array([0, 2, 4])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true)
        assert all(o == "Covered" for o in outcomes)

    def test_uncovered_multiset(self):
        """Uncovered when |S| > 1 and y not in S."""
        pred_sets = [{0, 1}, {0, 2}, {1, 3}]
        y_true = np.array([2, 1, 0])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true)
        assert all(o == "Uncovered" for o in outcomes)

    def test_full_set(self):
        """Full when S = all classes."""
        pred_sets = [{0, 1, 2, 3, 4}]
        y_true = np.array([2])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true, n_classes=5)
        assert outcomes[0] == "Full"

    def test_empty_set(self):
        """Empty when S = {}."""
        pred_sets = [set()]
        y_true = np.array([0])
        outcomes = categorize_outcomes_multiclass(pred_sets, y_true)
        assert outcomes[0] == "Empty"
```

### 3.8 Documentation for Phase 1

#### API Documentation (docstrings)

All new functions follow NumPy docstring format with:
- Short description
- Extended description with mathematical notation
- Parameters section with types and defaults
- Returns section
- See Also references
- Examples with expected output

#### User Guide Addition

```rst
.. _multiclass:

Multiclass Classification
=========================

conformalpy fully supports multiclass classification problems with K > 2 classes.

Outcome Categories
------------------

For multiclass problems, outcomes are categorized as:

.. list-table::
   :header-rows: 1

   * - Outcome
     - Condition
     - Interpretation
   * - SC (Singleton Correct)
     - |S| = 1, y ∈ S
     - Confident and correct
   * - SI (Singleton Incorrect)
     - |S| = 1, y ∉ S
     - Confident but wrong
   * - Covered
     - |S| > 1, y ∈ S
     - Uncertain but covered
   * - Uncovered
     - |S| > 1, y ∉ S
     - Uncertain and wrong
   * - Full
     - S = all classes
     - Maximum uncertainty
   * - Empty
     - S = ∅
     - No prediction

Example
-------

.. code-block:: python

    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from conformalpy.classifier import ConformalClassifier
    from conformalpy.nonconformity.classification import lac_nonconformity
    from conformalpy.outcomes import outcome_summary_multiclass

    # Load multiclass data
    X, y = load_iris(return_X_y=True)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5)

    # Train base model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Create and calibrate conformal classifier
    conf_clf = ConformalClassifier(
        model=model,
        alpha=0.10,
        nonconformity_function=lac_nonconformity,
    )
    conf_clf.calibrate(X_cal, y_cal)

    # Predict
    pred_sets = conf_clf.predict(X_test)

    # Analyze outcomes
    summary = outcome_summary_multiclass(pred_sets, y_test)
    print(f"Coverage: {summary['coverage']:.1%}")
    print(f"Singleton rate: {summary['singleton_rate']:.1%}")
    print(f"Accuracy when singleton: {summary['accuracy_when_singleton']:.1%}")
```

### 3.9 Gallery Examples for Phase 1

```python
# examples/plot_multiclass_iris.py
"""
Multiclass Conformal Prediction with Iris Dataset
==================================================

This example demonstrates conformal prediction for a 3-class
classification problem using the classic Iris dataset.

We show how prediction set sizes and coverage vary across classes.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import lac_nonconformity
from conformalpy.evaluation import (
    coverage_score,
    class_conditional_coverage,
    classification_coverage_report,
)
from conformalpy.outcomes import outcome_summary_multiclass

# %%
# Load and split data
# -------------------
X, y = load_iris(return_X_y=True)
class_names = ["Setosa", "Versicolor", "Virginica"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)}, Calibration: {len(X_cal)}, Test: {len(X_test)}")

# %%
# Train base model
# ----------------
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print(f"Base model accuracy: {model.score(X_test, y_test):.1%}")

# %%
# Create conformal classifier
# ---------------------------
conf_clf = ConformalClassifier(
    model=model,
    alpha=0.10,  # Target 90% coverage
    nonconformity_function=lac_nonconformity,
)
conf_clf.calibrate(X_cal, y_cal)

# %%
# Generate prediction sets
# ------------------------
pred_sets = conf_clf.predict(X_test)

# Show some examples
for i in range(5):
    print(f"True: {class_names[y_test[i]]}, Prediction set: {[class_names[c] for c in pred_sets[i]]}")

# %%
# Coverage analysis
# -----------------
print("\n" + classification_coverage_report(
    pred_sets, y_test,
    alpha=0.10,
    class_names=class_names
))

# %%
# Outcome summary
# ---------------
summary = outcome_summary_multiclass(pred_sets, y_test)

print(f"\nOutcome Distribution:")
for outcome, prop in summary['outcome_proportions'].items():
    print(f"  {outcome}: {prop:.1%}")

# %%
# Visualize coverage by class
# ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Coverage by class
cond_cov = class_conditional_coverage(pred_sets, y_test)
ax = axes[0]
ax.bar(class_names, [cond_cov[i] for i in range(3)], color=['#2ecc71', '#3498db', '#9b59b6'])
ax.axhline(0.90, color='red', linestyle='--', label='Target (90%)')
ax.set_ylabel('Coverage')
ax.set_title('Class-Conditional Coverage')
ax.legend()

# Set size distribution
set_sizes = [len(ps) for ps in pred_sets]
ax = axes[1]
ax.hist(set_sizes, bins=range(1, 5), align='left', rwidth=0.8, color='#3498db')
ax.set_xlabel('Prediction Set Size')
ax.set_ylabel('Count')
ax.set_title('Set Size Distribution')
ax.set_xticks(range(1, 4))

plt.tight_layout()
plt.show()
```

```python
# examples/plot_multiclass_outcomes.py
"""
Outcome Categorization for Multiclass Problems
==============================================

This example shows how to use the outcome categorization
framework for multiclass conformal prediction.
"""

# ... implementation similar to binary examples but with multiclass data
```

```python
# examples/plot_multiclass_efficiency.py
"""
Efficiency Analysis: Set Size vs Coverage Trade-off
====================================================

This example explores how prediction set size relates to
coverage and efficiency in multiclass conformal prediction.
"""

# ... implementation showing efficiency metrics
```

---

## Part 4: Phase 2 - Regression Module

### 4.1 Overview

**Goal:** Add a complete regression module with split conformal prediction, CQR, and the operational framework adapted for intervals.

**Key Components:**
- `ConformalRegressor` class
- Nonconformity functions for regression
- Interval-based metrics
- Interval visualization

### 4.2 Core Classes

```python
# File: conformalpy/regressor/__init__.py

from .conformal_regressor import ConformalRegressor
from .nonconformity import (
    absolute_residual,
    scaled_residual,
    cqr_residual,
)

__all__ = [
    "ConformalRegressor",
    "absolute_residual",
    "scaled_residual",
    "cqr_residual",
]
```

```python
# File: conformalpy/regressor/conformal_regressor.py

from sklearn.base import BaseEstimator, RegressorMixin
import numpy as np
from typing import Callable, Optional, Tuple, Union

class ConformalRegressor(BaseEstimator, RegressorMixin):
    """
    Conformal prediction for regression tasks.

    Generates prediction intervals with guaranteed marginal coverage.

    Parameters
    ----------
    model : estimator
        Fitted model with `predict` method.
        For CQR: must return (lower_quantile, upper_quantile) tuple
        or have `predict_quantiles` method.

    alpha : float, default=0.1
        Miscoverage level. Intervals target 1-α coverage.

    method : str, default="split"
        Conformal prediction method:
        - "split": Split conformal with absolute residuals
        - "cqr": Conformalized Quantile Regression
        - "cqr_asymmetric": CQR with asymmetric conformity scores
        - "normalized": Split conformal with MAD normalization

    conformity_score : callable, optional
        Custom conformity score function.
        Signature: score(y_true, y_pred, **kwargs) -> scores

    symmetry : bool, default=True
        Whether to produce symmetric intervals around point prediction.
        Only applies to "split" and "normalized" methods.

    Attributes
    ----------
    qhat_ : float
        Calibrated quantile threshold.

    is_fitted_ : bool
        Whether calibration has been performed.

    calibration_scores_ : ndarray
        Conformity scores from calibration set.

    Examples
    --------
    >>> from sklearn.ensemble import GradientBoostingRegressor
    >>> from conformalpy.regressor import ConformalRegressor
    >>>
    >>> # Train base model
    >>> model = GradientBoostingRegressor()
    >>> model.fit(X_train, y_train)
    >>>
    >>> # Create conformal regressor
    >>> conf_reg = ConformalRegressor(model=model, alpha=0.1)
    >>> conf_reg.calibrate(X_cal, y_cal)
    >>>
    >>> # Predict intervals
    >>> intervals = conf_reg.predict_interval(X_test)
    >>> print(f"Interval for first sample: [{intervals[0, 0]:.2f}, {intervals[0, 1]:.2f}]")

    See Also
    --------
    ConformalClassifier : Conformal prediction for classification.

    References
    ----------
    .. [1] Romano, Y., Patterson, E., & Candès, E. (2019).
           "Conformalized Quantile Regression".
           Advances in Neural Information Processing Systems.
    """

    def __init__(
        self,
        model=None,
        alpha: float = 0.1,
        method: str = "split",
        conformity_score: Optional[Callable] = None,
        symmetry: bool = True,
    ):
        self.model = model
        self.alpha = alpha
        self.method = method
        self.conformity_score = conformity_score
        self.symmetry = symmetry

    def calibrate(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "ConformalRegressor":
        """
        Calibrate on held-out data.

        Parameters
        ----------
        X_calib : array-like of shape (n_samples, n_features)
            Calibration features.

        y_calib : array-like of shape (n_samples,)
            Calibration targets.

        Returns
        -------
        self : ConformalRegressor
            Fitted regressor.
        """
        X_calib = np.asarray(X_calib)
        y_calib = np.asarray(y_calib)
        n = len(y_calib)

        # Compute conformity scores
        if self.method == "split":
            y_pred = self.model.predict(X_calib)
            self.calibration_scores_ = np.abs(y_calib - y_pred)

        elif self.method == "cqr":
            # Model should return quantiles
            if hasattr(self.model, 'predict_quantiles'):
                lower, upper = self.model.predict_quantiles(
                    X_calib, quantiles=[self.alpha / 2, 1 - self.alpha / 2]
                )
            else:
                # Assume model.predict returns (lower, upper)
                lower, upper = self.model.predict(X_calib)

            # CQR conformity score: max(lower - y, y - upper)
            self.calibration_scores_ = np.maximum(lower - y_calib, y_calib - upper)

        elif self.method == "normalized":
            y_pred = self.model.predict(X_calib)
            residuals = np.abs(y_calib - y_pred)
            # Normalize by local scale estimate (e.g., k-NN variance)
            self.calibration_scores_ = residuals  # Can add normalization

        elif self.conformity_score is not None:
            self.calibration_scores_ = self.conformity_score(y_calib, self.model.predict(X_calib))

        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Compute quantile
        self.qhat_ = np.quantile(
            self.calibration_scores_,
            np.ceil((1 - self.alpha) * (n + 1)) / n,
            method="higher"
        )

        self.is_fitted_ = True
        return self

    def predict_interval(
        self,
        X: np.ndarray,
        alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        Predict intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        alpha : float, optional
            Miscoverage level. If None, uses self.alpha.
            Requires recalibration if different from training alpha.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Lower and upper bounds for each sample.
            intervals[:, 0] = lower bounds
            intervals[:, 1] = upper bounds
        """
        if not self.is_fitted_:
            raise RuntimeError("Regressor not calibrated. Call calibrate() first.")

        X = np.asarray(X)
        n_samples = X.shape[0]

        if alpha is not None and alpha != self.alpha:
            # Recalculate qhat for new alpha
            n = len(self.calibration_scores_)
            qhat = np.quantile(
                self.calibration_scores_,
                np.ceil((1 - alpha) * (n + 1)) / n,
                method="higher"
            )
        else:
            qhat = self.qhat_

        if self.method == "split" or self.method == "normalized":
            y_pred = self.model.predict(X)
            lower = y_pred - qhat
            upper = y_pred + qhat

        elif self.method == "cqr":
            if hasattr(self.model, 'predict_quantiles'):
                lower_q, upper_q = self.model.predict_quantiles(
                    X, quantiles=[self.alpha / 2, 1 - self.alpha / 2]
                )
            else:
                lower_q, upper_q = self.model.predict(X)

            lower = lower_q - qhat
            upper = upper_q + qhat

        intervals = np.column_stack([lower, upper])
        return intervals

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Point predictions from base model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Point predictions.
        """
        if self.method == "cqr":
            # Return median prediction
            if hasattr(self.model, 'predict_quantiles'):
                return self.model.predict_quantiles(X, quantiles=[0.5])[0]
            else:
                lower, upper = self.model.predict(X)
                return (lower + upper) / 2
        return self.model.predict(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Compute coverage on test data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test features.

        y : array-like of shape (n_samples,)
            True targets.

        Returns
        -------
        coverage : float
            Proportion of samples where y ∈ [lower, upper].
        """
        intervals = self.predict_interval(X)
        covered = (intervals[:, 0] <= y) & (y <= intervals[:, 1])
        return np.mean(covered)
```

### 4.3 Nonconformity Functions for Regression

```python
# File: conformalpy/regressor/nonconformity.py

import numpy as np
from typing import Optional

def absolute_residual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Absolute residual conformity score.

    Score = |y - ŷ|

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True target values.

    y_pred : ndarray of shape (n_samples,)
        Predicted values.

    Returns
    -------
    scores : ndarray of shape (n_samples,)
        Conformity scores.

    Notes
    -----
    Produces symmetric intervals around point prediction.
    Simple but may be inefficient for heteroscedastic data.
    """
    return np.abs(y_true - y_pred)


def scaled_residual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """
    Scaled residual conformity score.

    Score = |y - ŷ| / σ̂

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True target values.

    y_pred : ndarray of shape (n_samples,)
        Predicted values.

    scale : ndarray of shape (n_samples,)
        Estimated local scale (e.g., predicted std).

    Returns
    -------
    scores : ndarray of shape (n_samples,)
        Conformity scores.

    Notes
    -----
    Produces adaptive intervals that are wider where uncertainty is higher.
    Requires a model that estimates prediction uncertainty.
    """
    return np.abs(y_true - y_pred) / np.maximum(scale, 1e-8)


def cqr_residual(
    y_true: np.ndarray,
    lower_pred: np.ndarray,
    upper_pred: np.ndarray,
) -> np.ndarray:
    """
    Conformalized Quantile Regression conformity score.

    Score = max(q_lo - y, y - q_hi)

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True target values.

    lower_pred : ndarray of shape (n_samples,)
        Lower quantile predictions (e.g., α/2 quantile).

    upper_pred : ndarray of shape (n_samples,)
        Upper quantile predictions (e.g., 1-α/2 quantile).

    Returns
    -------
    scores : ndarray of shape (n_samples,)
        Conformity scores.

    Notes
    -----
    Produces adaptive intervals based on quantile regression.
    Handles heteroscedasticity well.

    References
    ----------
    .. [1] Romano, Y., Patterson, E., & Candès, E. (2019).
           "Conformalized Quantile Regression".
    """
    return np.maximum(lower_pred - y_true, y_true - upper_pred)


def gamma_conformity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_lower: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Gamma conformity score for positive targets.

    Score = max(y/ŷ, ŷ/y) - 1

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True target values (must be positive).

    y_pred : ndarray of shape (n_samples,)
        Predicted values (must be positive).

    Returns
    -------
    scores : ndarray of shape (n_samples,)
        Conformity scores.

    Notes
    -----
    Appropriate for positive targets like prices, counts.
    Produces multiplicative (rather than additive) intervals.
    """
    ratio = y_true / np.maximum(y_pred, 1e-8)
    return np.maximum(ratio, 1 / ratio) - 1
```

### 4.4 Regression Evaluation Metrics

```python
# File: conformalpy/regressor/evaluation.py

import numpy as np
from typing import List, Dict, Optional, Union

def interval_coverage(
    intervals: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """
    Compute marginal coverage of prediction intervals.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals [lower, upper].

    y_true : ndarray of shape (n_samples,)
        True target values.

    Returns
    -------
    coverage : float
        Proportion of samples covered by intervals.
    """
    covered = (intervals[:, 0] <= y_true) & (y_true <= intervals[:, 1])
    return np.mean(covered)


def average_interval_width(intervals: np.ndarray) -> float:
    """
    Compute average width of prediction intervals.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals [lower, upper].

    Returns
    -------
    width : float
        Average interval width.
    """
    widths = intervals[:, 1] - intervals[:, 0]
    return np.mean(widths)


def interval_width_distribution(
    intervals: np.ndarray,
    percentiles: List[float] = [25, 50, 75, 90, 95],
) -> Dict[str, float]:
    """
    Compute distribution of interval widths.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals.

    percentiles : list of float
        Percentiles to compute.

    Returns
    -------
    distribution : dict
        Keys: 'mean', 'std', 'min', 'max', 'p25', 'p50', etc.
    """
    widths = intervals[:, 1] - intervals[:, 0]
    result = {
        'mean': np.mean(widths),
        'std': np.std(widths),
        'min': np.min(widths),
        'max': np.max(widths),
    }
    for p in percentiles:
        result[f'p{int(p)}'] = np.percentile(widths, p)
    return result


def conditional_coverage(
    intervals: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
) -> Dict:
    """
    Compute coverage by group (conditional coverage).

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals.

    y_true : ndarray of shape (n_samples,)
        True target values.

    groups : ndarray of shape (n_samples,)
        Group labels for each sample.

    Returns
    -------
    coverage_by_group : dict
        Coverage for each unique group.
    """
    covered = (intervals[:, 0] <= y_true) & (y_true <= intervals[:, 1])
    unique_groups = np.unique(groups)
    return {g: np.mean(covered[groups == g]) for g in unique_groups}


def interval_sharpness(
    intervals: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """
    Compute sharpness (average width for covered samples).

    Measures how tight intervals are when they cover the true value.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals.

    y_true : ndarray of shape (n_samples,)
        True target values.

    Returns
    -------
    sharpness : float
        Average width for covered samples.
    """
    covered = (intervals[:, 0] <= y_true) & (y_true <= intervals[:, 1])
    if not np.any(covered):
        return np.inf
    widths = intervals[:, 1] - intervals[:, 0]
    return np.mean(widths[covered])


def winkler_score(
    intervals: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """
    Compute Winkler score for interval forecasts.

    Combines coverage and sharpness into a single metric.
    Lower is better.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals.

    y_true : ndarray of shape (n_samples,)
        True target values.

    alpha : float
        Nominal miscoverage level.

    Returns
    -------
    score : float
        Average Winkler score.

    Notes
    -----
    Score = width + (2/α) * (lower - y) if y < lower
                  + (2/α) * (y - upper) if y > upper
    """
    lower = intervals[:, 0]
    upper = intervals[:, 1]
    widths = upper - lower

    penalties = np.zeros_like(y_true, dtype=float)
    below = y_true < lower
    above = y_true > upper

    penalties[below] = (2 / alpha) * (lower[below] - y_true[below])
    penalties[above] = (2 / alpha) * (y_true[above] - upper[above])

    return np.mean(widths + penalties)


def regression_coverage_report(
    intervals: np.ndarray,
    y_true: np.ndarray,
    *,
    alpha: float = 0.10,
    groups: Optional[np.ndarray] = None,
    group_names: Optional[List[str]] = None,
    digits: int = 2,
    output_dict: bool = False,
) -> Union[str, dict]:
    """
    Build a text report showing regression interval metrics.

    Parameters
    ----------
    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals.

    y_true : ndarray of shape (n_samples,)
        True target values.

    alpha : float
        Nominal miscoverage level.

    groups : ndarray, optional
        Group labels for conditional coverage.

    digits : int
        Decimal places.

    output_dict : bool
        Return dict instead of string.

    Returns
    -------
    report : str or dict
        Formatted report or dictionary.

    Examples
    --------
    >>> print(regression_coverage_report(intervals, y_true, alpha=0.10))
                     Coverage  Width  Sharpness  Support

    Overall            0.91   12.34      11.89      500

    By group:
    Low income         0.89   14.21      13.56      150
    Mid income         0.92   11.45      10.98      200
    High income        0.91   10.89      10.45      150

    Target coverage: 0.90 | Actual: 0.91 | Alpha: 0.10
    Winkler score: 15.67
    """
    pass  # Implementation
```

### 4.5 Regression Visualization

```python
# File: conformalpy/regressor/plots.py

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple

def plot_prediction_intervals(
    X_plot: np.ndarray,
    y_true: np.ndarray,
    intervals: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
    *,
    sort_by_x: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 6),
    title: str = "Prediction Intervals",
    xlabel: str = "Sample",
    ylabel: str = "Target",
    show_coverage: bool = True,
    point_color: str = "#2ecc71",
    interval_color: str = "#3498db",
    uncovered_color: str = "#e74c3c",
) -> plt.Axes:
    """
    Plot prediction intervals with true values.

    Parameters
    ----------
    X_plot : ndarray of shape (n_samples,) or (n_samples, 1)
        Values for x-axis (e.g., feature or index).

    y_true : ndarray of shape (n_samples,)
        True target values.

    intervals : ndarray of shape (n_samples, 2)
        Prediction intervals [lower, upper].

    y_pred : ndarray, optional
        Point predictions to show.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    pass


def plot_interval_width_by_feature(
    feature_values: np.ndarray,
    intervals: np.ndarray,
    *,
    n_bins: int = 10,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 6),
    title: str = "Interval Width vs Feature",
    xlabel: str = "Feature",
    ylabel: str = "Average Interval Width",
) -> plt.Axes:
    """
    Plot how interval width varies with a feature.
    """
    pass


def plot_coverage_by_feature(
    feature_values: np.ndarray,
    intervals: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 10,
    target_coverage: float = 0.90,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 6),
    title: str = "Conditional Coverage",
) -> plt.Axes:
    """
    Plot coverage as a function of feature value.
    """
    pass


def plot_residual_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    intervals: np.ndarray,
    *,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Axes:
    """
    Plot distribution of residuals with interval context.
    """
    pass
```

### 4.6 Test Plan for Phase 2

```
tests/
├── regressor/
│   ├── __init__.py
│   ├── test_conformal_regressor.py
│   ├── test_nonconformity_regression.py
│   ├── test_evaluation_regression.py
│   └── test_plots_regression.py
└── conftest.py  # Shared regression fixtures
```

```python
# tests/regressor/test_conformal_regressor.py

import pytest
import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from conformalpy.regressor import ConformalRegressor

@pytest.fixture
def regression_data():
    """Create regression problem with heteroscedastic noise."""
    X, y = make_regression(
        n_samples=1000,
        n_features=10,
        noise=10.0,
        random_state=42,
    )
    # Add heteroscedasticity
    noise_scale = 1 + np.abs(X[:, 0])
    y = y + np.random.randn(len(y)) * noise_scale * 5
    return X, y

class TestConformalRegressor:
    """Tests for ConformalRegressor."""

    def test_coverage_guarantee(self, regression_data):
        """Coverage should be >= 1 - alpha."""
        X, y = regression_data
        model = GradientBoostingRegressor(random_state=42)
        model.fit(X[:600], y[:600])

        reg = ConformalRegressor(model=model, alpha=0.1)
        reg.calibrate(X[600:800], y[600:800])

        intervals = reg.predict_interval(X[800:])
        coverage = np.mean(
            (intervals[:, 0] <= y[800:]) & (y[800:] <= intervals[:, 1])
        )

        assert coverage >= 0.88  # Allow small deviation

    def test_interval_validity(self, regression_data):
        """Lower bound should be <= upper bound."""
        X, y = regression_data
        model = GradientBoostingRegressor(random_state=42)
        model.fit(X[:600], y[:600])

        reg = ConformalRegressor(model=model, alpha=0.1)
        reg.calibrate(X[600:800], y[600:800])

        intervals = reg.predict_interval(X[800:])
        assert np.all(intervals[:, 0] <= intervals[:, 1])

    def test_narrower_intervals_with_higher_alpha(self, regression_data):
        """Higher alpha should produce narrower intervals."""
        X, y = regression_data
        model = GradientBoostingRegressor(random_state=42)
        model.fit(X[:600], y[:600])

        reg1 = ConformalRegressor(model=model, alpha=0.05)
        reg1.calibrate(X[600:800], y[600:800])
        intervals1 = reg1.predict_interval(X[800:])

        reg2 = ConformalRegressor(model=model, alpha=0.20)
        reg2.calibrate(X[600:800], y[600:800])
        intervals2 = reg2.predict_interval(X[800:])

        width1 = np.mean(intervals1[:, 1] - intervals1[:, 0])
        width2 = np.mean(intervals2[:, 1] - intervals2[:, 0])

        assert width2 < width1
```

### 4.7 Gallery Examples for Phase 2

```python
# examples/plot_regression_intervals.py
"""
Prediction Intervals with Conformal Regression
===============================================

This example demonstrates how to generate prediction intervals
with guaranteed coverage using conformal prediction.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from conformalpy.regressor import ConformalRegressor
from conformalpy.regressor.evaluation import (
    interval_coverage,
    average_interval_width,
    regression_coverage_report,
)

# %%
# Generate synthetic data with heteroscedastic noise
# --------------------------------------------------
np.random.seed(42)
n_samples = 1000
X = np.random.randn(n_samples, 1) * 2
y = np.sin(X[:, 0]) * 3 + X[:, 0] + np.random.randn(n_samples) * (0.5 + np.abs(X[:, 0]) * 0.3)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# %%
# Train base model
# ----------------
model = GradientBoostingRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# %%
# Create conformal regressor
# --------------------------
conf_reg = ConformalRegressor(
    model=model,
    alpha=0.10,  # Target 90% coverage
    method="split",
)
conf_reg.calibrate(X_cal, y_cal)

# %%
# Generate prediction intervals
# -----------------------------
intervals = conf_reg.predict_interval(X_test)
y_pred = conf_reg.predict(X_test)

# %%
# Evaluate coverage
# -----------------
print(regression_coverage_report(intervals, y_test, alpha=0.10))

# %%
# Visualize intervals
# -------------------
# Sort by X for visualization
sort_idx = np.argsort(X_test[:, 0])
X_sorted = X_test[sort_idx, 0]
y_sorted = y_test[sort_idx]
intervals_sorted = intervals[sort_idx]
y_pred_sorted = y_pred[sort_idx]

fig, ax = plt.subplots(figsize=(12, 6))

# Plot intervals
ax.fill_between(
    X_sorted,
    intervals_sorted[:, 0],
    intervals_sorted[:, 1],
    alpha=0.3,
    color='#3498db',
    label='90% Prediction Interval'
)

# Plot predictions
ax.plot(X_sorted, y_pred_sorted, color='#2980b9', linewidth=2, label='Point Prediction')

# Plot true values
covered = (intervals_sorted[:, 0] <= y_sorted) & (y_sorted <= intervals_sorted[:, 1])
ax.scatter(X_sorted[covered], y_sorted[covered], s=20, c='#2ecc71', alpha=0.6, label='Covered')
ax.scatter(X_sorted[~covered], y_sorted[~covered], s=30, c='#e74c3c', marker='x', label='Uncovered')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_title(f'Conformal Prediction Intervals (Coverage: {interval_coverage(intervals, y_test):.1%})')
ax.legend()

plt.tight_layout()
plt.show()
```

```python
# examples/plot_cqr_comparison.py
"""
Comparing Split Conformal vs CQR
================================

This example compares standard split conformal prediction
with Conformalized Quantile Regression (CQR) on data with
heteroscedastic (non-constant) variance.
"""
# ... implementation showing CQR's advantage for heteroscedastic data
```

```python
# examples/plot_regression_conditional_coverage.py
"""
Conditional Coverage Analysis for Regression
============================================

This example shows how to analyze coverage across different
subgroups to ensure fairness in prediction intervals.
"""
# ... implementation
```

---

## Part 5: Implementation Checklist

### Phase 1: Multiclass Classification

| Task | File | Status |
|------|------|--------|
| **Outcomes** | | |
| [ ] Extend `Outcome` enum | `outcomes/categorization.py` | |
| [ ] `categorize_outcomes_multiclass()` | `outcomes/categorization.py` | |
| [ ] `outcome_summary_multiclass()` | `outcomes/categorization.py` | |
| [ ] Backward compatibility for binary | `outcomes/categorization.py` | |
| **Classifier** | | |
| [ ] Detect n_classes in calibrate | `classifier/conformal_classifier.py` | |
| [ ] Mondrian for multiclass | `classifier/conformal_classifier.py` | |
| [ ] Update predict for K > 2 | `classifier/conformal_classifier.py` | |
| **Evaluation** | | |
| [ ] Update `coverage_score` | `evaluation/classification_metrics.py` | |
| [ ] Update `class_conditional_coverage` | `evaluation/classification_metrics.py` | |
| [ ] Update `classification_coverage_report` | `evaluation/classification_metrics.py` | |
| [ ] Add efficiency metric | `evaluation/classification_metrics.py` | |
| **Framework** | | |
| [ ] `classify_zones_multiclass()` | `framework/zones.py` | |
| [ ] `create_multiclass_framework()` | `framework/decision_rules.py` | |
| **Visualization** | | |
| [ ] Update coverage plots | `plots/classification.py` | |
| [ ] Set size distribution multiclass | `plots/classification.py` | |
| **Tests** | | |
| [ ] Test classifier multiclass | `tests/test_multiclass/` | |
| [ ] Test outcomes multiclass | `tests/test_multiclass/` | |
| [ ] Test evaluation multiclass | `tests/test_multiclass/` | |
| [ ] Test framework multiclass | `tests/test_multiclass/` | |
| **Documentation** | | |
| [ ] API docstrings | All files | |
| [ ] User guide section | `docs/source/multiclass.rst` | |
| [ ] Add to toctree | `docs/source/index.rst` | |
| **Examples** | | |
| [ ] `plot_multiclass_iris.py` | `examples/` | |
| [ ] `plot_multiclass_outcomes.py` | `examples/` | |
| [ ] `plot_multiclass_efficiency.py` | `examples/` | |

### Phase 2: Regression

| Task | File | Status |
|------|------|--------|
| **Core Module** | | |
| [ ] Create `regressor/` package | `conformalpy/regressor/` | |
| [ ] `ConformalRegressor` class | `regressor/conformal_regressor.py` | |
| [ ] Split conformal method | `regressor/conformal_regressor.py` | |
| [ ] CQR method | `regressor/conformal_regressor.py` | |
| **Nonconformity** | | |
| [ ] `absolute_residual()` | `regressor/nonconformity.py` | |
| [ ] `scaled_residual()` | `regressor/nonconformity.py` | |
| [ ] `cqr_residual()` | `regressor/nonconformity.py` | |
| **Evaluation** | | |
| [ ] `interval_coverage()` | `regressor/evaluation.py` | |
| [ ] `average_interval_width()` | `regressor/evaluation.py` | |
| [ ] `winkler_score()` | `regressor/evaluation.py` | |
| [ ] `regression_coverage_report()` | `regressor/evaluation.py` | |
| **Visualization** | | |
| [ ] `plot_prediction_intervals()` | `regressor/plots.py` | |
| [ ] `plot_coverage_by_feature()` | `regressor/plots.py` | |
| [ ] `plot_interval_width_by_feature()` | `regressor/plots.py` | |
| **Tests** | | |
| [ ] Test ConformalRegressor | `tests/regressor/` | |
| [ ] Test nonconformity | `tests/regressor/` | |
| [ ] Test evaluation | `tests/regressor/` | |
| [ ] Test plots | `tests/regressor/` | |
| **Documentation** | | |
| [ ] API docstrings | All files | |
| [ ] User guide section | `docs/source/regression.rst` | |
| [ ] Add to toctree | `docs/source/index.rst` | |
| **Examples** | | |
| [ ] `plot_regression_intervals.py` | `examples/` | |
| [ ] `plot_cqr_comparison.py` | `examples/` | |
| [ ] `plot_regression_conditional_coverage.py` | `examples/` | |

---

## Part 6: Future Phases (After 0.2.0)

### Phase 3: Advanced Methods

| Feature | Priority | Effort |
|---------|----------|--------|
| CV+ for classification | High | Medium |
| Jackknife+ for regression | High | Medium |
| Mondrian for arbitrary groups | Medium | Low |
| CQR-r (symmetric residuals) | Medium | Low |

### Phase 4: Specialized Domains

| Feature | Priority | Effort |
|---------|----------|--------|
| Time series (ACI) | Low | High |
| Anomaly detection | Low | Medium |
| Conformal risk control | Low | High |

---

## Appendix: API Design Principles

### Naming Conventions (scikit-learn)

| Pattern | Usage | Example |
|---------|-------|---------|
| `*_score` | Returns numeric score | `coverage_score`, `winkler_score` |
| `*_report` | Returns formatted string | `classification_coverage_report` |
| `predict_*` | Returns predictions | `predict_interval`, `predict_p_values` |

### Function Signatures

```python
def function_name(
    required_arg1,
    required_arg2,
    *,  # Force keyword-only after this
    optional_param=default,
    output_dict=False,  # For reports
    digits=2,  # For formatting
):
    """NumPy-style docstring."""
```

### Backward Compatibility

- Maintain aliases for renamed functions
- Use deprecation warnings for 2 versions before removal
- Document breaking changes in CHANGELOG.md

---

*Document created: February 2025*
*conformalpy version: 0.0.3*
