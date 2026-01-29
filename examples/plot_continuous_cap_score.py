"""
Continuous CAP Score
====================

This example demonstrates the **continuous CAP score** based on conformal
p-values, which preserves more information than the discrete version.

The continuous CAP score is defined as:

.. math::

    r(x) = p_{\\text{true}}(x) - \\lambda \\cdot p_{\\text{other}}(x)

Where:

- :math:`p_{\\text{true}}` is the p-value of the true class (coverage proxy)
- :math:`p_{\\text{other}}` is the max p-value of incorrect classes (inefficiency proxy)
- :math:`\\lambda \\in [0, 1]` is the trade-off parameter

**Interpretation:**

- High :math:`r` (close to 1): Confident, correct prediction likely to be a singleton
- Low :math:`r` (close to :math:`-\\lambda`): True class may not be covered, uncertain prediction

**Advantages over discrete CAP score:**

- Preserves full information from conformal p-values (not just thresholded)
- Valid target for SHAP-based attribution analysis
- Higher granularity for ranking and decision-making
"""

# %%
# Setup: Train a Model and Create Conformal Predictions
# ------------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from conformalpy.attribution import continuous_cap_score, discrete_cap_score
from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import hinge_nonconformity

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
# We use Mondrian conformal prediction for class-conditional calibration.

model = LogisticRegression(max_iter=5000, random_state=42)
model.fit(X_train, y_train)

# Mondrian conformal classifier for class-conditional coverage
conformal_clf = ConformalClassifier(
    model=model,
    alpha=0.1,
    nonconformity_function=hinge_nonconformity,
    mondrian=True,  # Class-conditional calibration
)
conformal_clf.calibrate(X_calib, y_calib)

print("Model trained and conformal classifier calibrated")

# %%
# Compute P-values
# ----------------
# P-values indicate how conforming each class is for each sample.

p_values = conformal_clf.predict_p_values(X_test)
print(f"P-values shape: {p_values.shape}")
print(f"P-values range: [{p_values.min():.3f}, {p_values.max():.3f}]")

# %%
# Compute Continuous CAP Score
# ----------------------------
# The continuous CAP score uses p-values directly.

lam = 0.5  # Trade-off parameter
r_scores, p_true, p_other = continuous_cap_score(p_values, y_test, lam=lam)

print(f"\nContinuous CAP Score Statistics:")
print(f"  Range: [{r_scores.min():.3f}, {r_scores.max():.3f}]")
print(f"  Mean: {r_scores.mean():.3f}")
print(f"  Std: {r_scores.std():.3f}")
print(f"  Median: {np.median(r_scores):.3f}")

# %%
# Compare with Discrete CAP Score
# -------------------------------
# The discrete version only takes 4 values for binary classification.

prediction_sets = conformal_clf.predict(X_test)
discrete_scores = discrete_cap_score(y_test, prediction_sets, lam=lam)

print(f"\nDiscrete CAP Score:")
print(f"  Unique values: {np.unique(discrete_scores)}")
print(f"  Mean: {discrete_scores.mean():.3f}")

# %%
# Visualize Both Distributions
# ----------------------------

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Left: Continuous CAP histogram
axes[0].hist(r_scores, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
axes[0].axvline(r_scores.mean(), color="red", linestyle="--", label=f"Mean={r_scores.mean():.3f}")
axes[0].set_xlabel("Continuous CAP Score (r)")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Continuous CAP Score Distribution")
axes[0].legend()

# Middle: Discrete CAP histogram
unique_vals = np.unique(discrete_scores)
axes[1].hist(discrete_scores, bins=len(unique_vals) * 2, edgecolor="black", alpha=0.7, color="coral")
axes[1].set_xlabel("Discrete CAP Score")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Discrete CAP Score Distribution\n(Only 4 possible values)")

# Right: Scatter plot comparing both
axes[2].scatter(discrete_scores, r_scores, alpha=0.5, s=20)
axes[2].set_xlabel("Discrete CAP Score")
axes[2].set_ylabel("Continuous CAP Score (r)")
axes[2].set_title("Continuous vs Discrete")

# Add reference line
axes[2].plot([-1, 1.5], [-1, 1.5], "k--", alpha=0.3, label="y=x")
axes[2].legend()

plt.tight_layout()
plt.show()

# %%
# Interpretation of Continuous CAP Score
# --------------------------------------
# The continuous score reveals the "confidence" within each discrete category.

# Group by discrete score and show continuous distribution
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

discrete_labels = {
    1.0: "One-set Correct (ideal)",
    0.5: "Two-set (uncertain)",
    -0.5: "One-set Incorrect (error)",
    -1.0: "Empty set (failure)",
}

for ax, (disc_val, label) in zip(axes.flat, discrete_labels.items()):
    mask = discrete_scores == disc_val
    if mask.sum() > 0:
        ax.hist(r_scores[mask], bins=20, edgecolor="black", alpha=0.7)
        ax.axvline(r_scores[mask].mean(), color="red", linestyle="--")
        ax.set_title(f"{label}\n(n={mask.sum()}, mean r={r_scores[mask].mean():.3f})")
    else:
        ax.text(0.5, 0.5, "No samples", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{label}\n(n=0)")
    ax.set_xlabel("Continuous CAP Score (r)")
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# %%
# P-value Components
# ------------------
# Examine the two components of the continuous CAP score.

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# P-true distribution
axes[0].hist(p_true, bins=30, edgecolor="black", alpha=0.7, color="green")
axes[0].axvline(0.1, color="red", linestyle="--", label=f"α=0.1 threshold")
axes[0].set_xlabel("p_true (P-value of true class)")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Coverage Proxy")
axes[0].legend()

# P-other distribution
axes[1].hist(p_other, bins=30, edgecolor="black", alpha=0.7, color="orange")
axes[1].axvline(0.1, color="red", linestyle="--", label=f"α=0.1 threshold")
axes[1].set_xlabel("p_other (P-value of other class)")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Inefficiency Proxy")
axes[1].legend()

# Scatter: p_true vs p_other
scatter = axes[2].scatter(p_other, p_true, c=r_scores, cmap="RdYlGn", alpha=0.6, s=20)
axes[2].axhline(0.1, color="gray", linestyle="--", alpha=0.5)
axes[2].axvline(0.1, color="gray", linestyle="--", alpha=0.5)
axes[2].set_xlabel("p_other")
axes[2].set_ylabel("p_true")
axes[2].set_title("P-value Space (color = CAP score)")
plt.colorbar(scatter, ax=axes[2], label="r")

plt.tight_layout()
plt.show()

# %%
# Relationship with Model Confidence
# ----------------------------------
# Compare CAP score with the model's predicted probability.

prob_max = model.predict_proba(X_test).max(axis=1)
prob_true = model.predict_proba(X_test)[np.arange(len(y_test)), y_test]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# CAP score vs max probability
corr1 = np.corrcoef(r_scores, prob_max)[0, 1]
axes[0].scatter(prob_max, r_scores, alpha=0.5, s=20)
axes[0].set_xlabel("Model Confidence (max probability)")
axes[0].set_ylabel("Continuous CAP Score (r)")
axes[0].set_title(f"CAP Score vs Model Confidence\n(correlation = {corr1:.3f})")

# CAP score vs probability of true class
corr2 = np.corrcoef(r_scores, prob_true)[0, 1]
axes[1].scatter(prob_true, r_scores, alpha=0.5, s=20)
axes[1].set_xlabel("Probability of True Class")
axes[1].set_ylabel("Continuous CAP Score (r)")
axes[1].set_title(f"CAP Score vs P(true class)\n(correlation = {corr2:.3f})")

plt.tight_layout()
plt.show()

# %%
# Sensitivity to Lambda
# ---------------------
# Different λ values change the trade-off between coverage and efficiency.

lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
fig, ax = plt.subplots(figsize=(10, 5))

for lam_val in lambdas:
    r, _, _ = continuous_cap_score(p_values, y_test, lam=lam_val)
    ax.hist(r, bins=30, alpha=0.4, label=f"λ={lam_val}")

ax.set_xlabel("Continuous CAP Score (r)")
ax.set_ylabel("Frequency")
ax.set_title("Effect of λ on CAP Score Distribution")
ax.legend()
plt.show()

print("\nMean CAP score by λ:")
for lam_val in lambdas:
    r, _, _ = continuous_cap_score(p_values, y_test, lam=lam_val)
    print(f"  λ={lam_val}: mean={r.mean():.3f}, std={r.std():.3f}")

# %%
# Summary
# -------
#
# The **continuous CAP score** provides several advantages:
#
# 1. **Preserves information**: Uses p-values directly instead of thresholding
# 2. **SHAP-compatible**: Valid continuous target for attribution analysis
# 3. **Higher granularity**: Distinguishes quality within discrete categories
# 4. **Interpretable components**: Decomposes into coverage (p_true) and efficiency (p_other)
#
# Use continuous CAP score when:
#
# - Performing SHAP-based feature attribution on conformal predictions
# - Ranking predictions by quality for operational decisions
# - Analyzing the coverage-efficiency trade-off in detail
