"""
Balanced Coverage: Fair Visualization for Imbalanced Data
=========================================================

This example demonstrates ``plot_balanced_conformal_coverage``, which provides
a class-balanced view of conformal prediction performance. This is especially
useful when dealing with **imbalanced datasets**.

Key difference from ``plot_conformal_coverage_by_class``:

- Each class contributes **exactly 50%** to the visualization
- Coverage is computed as the **average of per-class coverages**
- Prevents the majority class from dominating the visual representation

When to use this plot:

- Your dataset has significant class imbalance
- You want to ensure fair representation of minority class performance
- You need to compare conformal prediction across classes on equal footing
"""

# %%
# Setup: Creating an Imbalanced Dataset
# -------------------------------------
# We'll use the breast cancer dataset but subsample to create imbalance.

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import prob_complement_nonconformity
from conformalpy.plots.classification import (
    plot_balanced_conformal_coverage,
    plot_conformal_coverage_by_class,
)

# Load data
X, y = load_breast_cancer(return_X_y=True)

# Create imbalanced dataset: keep all class 0, subsample class 1 to 20%
np.random.seed(42)
idx_0 = np.where(y == 0)[0]
idx_1 = np.where(y == 1)[0]
idx_1_subsampled = np.random.choice(idx_1, size=len(idx_1) // 5, replace=False)

idx_imbalanced = np.concatenate([idx_0, idx_1_subsampled])
X_imb, y_imb = X[idx_imbalanced], y[idx_imbalanced]

print(f"Imbalanced dataset: {len(y_imb)} samples")
print(f"Class distribution: 0={np.sum(y_imb == 0)}, 1={np.sum(y_imb == 1)}")
print(f"Imbalance ratio: {np.sum(y_imb == 0) / np.sum(y_imb == 1):.1f}:1")

# %%
# Train-Calibration-Test Split
# ----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(X_imb, y_imb, test_size=0.4, random_state=42, stratify=y_imb)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Test set class distribution: 0={np.sum(y_test == 0)}, 1={np.sum(y_test == 1)}")

# %%
# Train Model and Create Conformal Classifier
# --------------------------------------------

model = LogisticRegression(max_iter=5000, random_state=42)
model.fit(X_train, y_train)

conformal_clf = ConformalClassifier(
    model=model,
    alpha=0.1,
    nonconformity_function=prob_complement_nonconformity,
)
conformal_clf.calibrate(X_calib, y_calib)

calibration_scores = conformal_clf._calibration_scores
probs_test = model.predict_proba(X_test)

# %%
# Standard Plot: Majority Class Dominates
# ---------------------------------------
# With the standard plot, the majority class (0) dominates visually.

plot_conformal_coverage_by_class(
    calibration_scores=calibration_scores,
    probs_test=probs_test,
    y_test=y_test,
    alphas=np.arange(0.01, 1.0, 0.01),
    cutoff_confidence=0.9,
)

# %%
# Balanced Plot: Equal Class Representation
# -----------------------------------------
# The balanced plot gives each class 50% of the visual space,
# making it easier to assess performance on the minority class.

plot_balanced_conformal_coverage(
    calibration_scores=calibration_scores,
    probs_test=probs_test,
    y_test=y_test,
    alphas=np.arange(0.01, 1.0, 0.01),
    cutoff_confidence=0.9,
)

# %%
# Interpretation
# --------------
#
# Compare the two plots above:
#
# 1. **Standard plot**: Class 0 (majority) takes most of the visual space.
#    Hard to see how class 1 (minority) is performing.
#
# 2. **Balanced plot**: Both classes get equal representation (50% each).
#    The balanced coverage line shows the average per-class coverage,
#    giving equal weight to both classes regardless of their frequency.
#
# The balanced view is particularly important when:
#
# - Minority class errors are costly (e.g., medical diagnosis)
# - You need to ensure the model doesn't sacrifice minority class coverage
# - Stakeholders need to understand performance on all classes fairly

# %%
# Mondrian with Balanced Visualization
# ------------------------------------
# Combining Mondrian conformal prediction with balanced visualization
# provides the fairest assessment for imbalanced problems.

conformal_mondrian = ConformalClassifier(
    model=model,
    alpha=0.1,
    nonconformity_function=prob_complement_nonconformity,
    mondrian=True,
)
conformal_mondrian.calibrate(X_calib, y_calib)

plot_balanced_conformal_coverage(
    calibration_scores=conformal_mondrian._calibration_scores,
    probs_test=probs_test,
    y_test=y_test,
    alphas=np.arange(0.01, 1.0, 0.01),
    cutoff_confidence=0.9,
    mondrian=True,
    y_calib=y_calib,
)

# %%
# Summary
# -------
#
# +----------------------------------+-----------------------------------+
# | ``plot_conformal_coverage_by_class`` | ``plot_balanced_conformal_coverage`` |
# +==================================+===================================+
# | Raw proportions                  | Class-balanced (50% each)         |
# +----------------------------------+-----------------------------------+
# | Global coverage                  | Average per-class coverage        |
# +----------------------------------+-----------------------------------+
# | Good for balanced data           | Good for imbalanced data          |
# +----------------------------------+-----------------------------------+
# | Shows true distribution          | Shows fair comparison             |
# +----------------------------------+-----------------------------------+
