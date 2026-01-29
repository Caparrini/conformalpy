"""
CAP Score Distribution
======================

This example demonstrates ``plot_cap_distribution``, which visualizes
the distribution of the **CAP score** (Conformal Attribution of Predictability)
from conformal predictions.

The CAP score combines **coverage** and **efficiency** into a single
metric per sample:

.. math::

    \\text{CAP}_i = c_i - \\lambda(s_i - 1)

Where:

- :math:`c_i = 1` if the true label is in the prediction set, 0 otherwise
- :math:`s_i` is the size of the prediction set (0, 1, or 2 for binary)
- :math:`\\lambda` penalizes large prediction sets

This results in four possible values for binary classification:

+---------------------+----------+------+---------------+
| Prediction Set Type | Coverage | Size | CAP value     |
+=====================+==========+======+===============+
| One-set correct     | 1        | 1    | 1.0           |
+---------------------+----------+------+---------------+
| Two-set             | 1        | 2    | 1 - λ = 0.5   |
+---------------------+----------+------+---------------+
| One-set incorrect   | 0        | 1    | -λ = -0.5     |
+---------------------+----------+------+---------------+
| Empty set           | 0        | 0    | -μ = -1.0     |
+---------------------+----------+------+---------------+

"""

# %%
# Setup: Train a Model and Create Conformal Predictions
# ------------------------------------------------------

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import hinge_nonconformity
from conformalpy.attribution.reliability import discrete_cap_score
from conformalpy.plots.cap import plot_cap_distribution

# Load data and split
X, y = load_breast_cancer(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(y_train)}, Calibration: {len(y_calib)}, Test: {len(y_test)}")

# %%
# Train Model and Calibrate Conformal Classifier
# -----------------------------------------------

model = LogisticRegression(max_iter=5000, random_state=42)
model.fit(X_train, y_train)

# Standard ICP
conformal_clf = ConformalClassifier(
    model=model, alpha=0.1, nonconformity_function=hinge_nonconformity
)
conformal_clf.calibrate(X_calib, y_calib)

# Get prediction sets
prediction_sets = conformal_clf.predict(X_test)
print(f"Generated {len(prediction_sets)} prediction sets")

# %%
# Compute CAP Scores
# ------------------
# The CAP score summarizes each prediction's quality.

cap_scores = discrete_cap_score(y_test, prediction_sets, lam=0.5, mu=1.0)

print(f"CAP scores computed: {len(cap_scores)}")
print(f"Unique values: {np.unique(cap_scores)}")

# %%
# Basic Distribution Plot
# -----------------------
# The simplest usage shows the histogram and ECDF of CAP scores.

stats = plot_cap_distribution(cap_scores)

print("\nSummary Statistics:")
for key, value in stats.items():
    print(f"  {key}: {value:.4f}")

# %%
# Understanding the Distribution
# ------------------------------
# The peaks in the histogram correspond to the theoretical CAP values:
#
# - **Peak at 1.0**: One-set correct predictions (ideal)
# - **Peak at 0.5**: Two-set predictions (uncertain but covered)
# - **Peak at -0.5**: One-set incorrect predictions (errors)
#
# The ECDF shows the cumulative distribution, useful for understanding
# what proportion of samples fall below each CAP threshold.

# %%
# Distribution by Prediction Type
# -------------------------------
# For deeper analysis, we can stratify by prediction type.


def classify_prediction(y_true, pset):
    """Classify a prediction set into one of four types."""
    size = len(pset)
    covered = y_true in pset
    if size == 0:
        return "Empty"
    elif size == 1:
        return "One-set Correct" if covered else "One-set Incorrect"
    else:
        return "Two-set"


# Classify each prediction
pred_types = [
    classify_prediction(y, pset) for y, pset in zip(y_test, prediction_sets)
]

# Plot with stratification
stats = plot_cap_distribution(
    cap_scores, prediction_types=pred_types, lam=0.5, mu=1.0
)

# %%
# Interpretation
# --------------
# The third panel (boxplot) shows the distribution within each prediction type.
# This confirms that:
#
# - One-set Correct always has CAP = 1.0
# - Two-set always has CAP = 0.5 (with λ = 0.5)
# - One-set Incorrect always has CAP = -0.5
#
# The boxplot is useful when prediction types have some variation
# (e.g., when using the gamma parameter for margin-based adjustments).

# %%
# Comparing Different Alpha Levels
# --------------------------------
# Higher α (lower confidence) leads to more one-sets but also more errors.

for alpha in [0.05, 0.10, 0.20]:
    clf = ConformalClassifier(
        model=model, alpha=alpha, nonconformity_function=hinge_nonconformity
    )
    clf.calibrate(X_calib, y_calib)
    psets = clf.predict(X_test)
    cap = discrete_cap_score(y_test, psets)
    print(f"α={alpha}: mean(CAP)={np.mean(cap):.3f}, std(CAP)={np.std(cap):.3f}")

# %%
# Summary
# -------
#
# ``plot_cap_distribution`` provides:
#
# 1. **Histogram + KDE**: Overall distribution shape
# 2. **ECDF**: Cumulative view for threshold analysis
# 3. **Boxplot by type** (optional): Stratified analysis
# 4. **Reference lines**: Theoretical CAP values for interpretation
# 5. **Summary statistics**: Mean, std, median, quartiles
#
# Use this plot to:
#
# - Understand the quality distribution of your conformal predictions
# - Identify the proportion of ideal (CAP=1) vs uncertain (CAP=0.5) vs error (CAP<0) cases
# - Compare different models or calibration strategies
