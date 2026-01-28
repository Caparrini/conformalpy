"""
Score Functions: LAC vs APS vs RAPS
===================================

This example compares three nonconformity score functions for conformal
classification:

1. **LAC** (Least Ambiguous set-valued Classifier) - smallest sets, may be empty
2. **APS** (Adaptive Prediction Sets) - no empty sets, better adaptiveness
3. **RAPS** (Regularized APS) - smaller sets than APS, same coverage

Background
----------

Conformal prediction transforms any classifier into a set-valued predictor
with guaranteed coverage. The **nonconformity score** determines how prediction
sets are constructed. Different scores lead to different trade-offs:

+-------+------------------+------------------+------------------+
| Score | Empty Sets       | Set Size         | Adaptiveness     |
+=======+==================+==================+==================+
| LAC   | Yes (uncertain)  | Smallest         | Low              |
+-------+------------------+------------------+------------------+
| APS   | Never            | Largest          | High             |
+-------+------------------+------------------+------------------+
| RAPS  | Never            | 5-10x < APS      | High             |
+-------+------------------+------------------+------------------+

References
----------

- **LAC**: Sadinle, Lei & Wasserman (2019). "Least Ambiguous Set-Valued
  Classifiers With Bounded Error Levels." JASA.

- **APS**: Romano, Sesia & Candès (2020). "Classification with Valid and
  Adaptive Coverage." NeurIPS.

- **RAPS**: Angelopoulos, Bates, Malik & Jordan (2021). "Uncertainty Sets
  for Image Classifiers using Conformal Prediction." ICLR.
"""

# %%
# Setup and Data Loading
# ----------------------
# We use the Iris dataset for a 3-class classification problem.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.evaluation import conformal_classification_summary
from conformalpy.nonconformity.classification import (
    aps_nonconformity,
    prob_complement_nonconformity,
    raps_nonconformity,
)

# Load data
X, y = load_iris(return_X_y=True)
class_names = load_iris().target_names

# Split: train / calibration / test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(y_train)}, Calibration: {len(y_calib)}, Test: {len(y_test)}")
print(f"Classes: {class_names}")

# %%
# Train Classifier
# ----------------
# We train a Random Forest classifier to get probability predictions.

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Model accuracy: {model.score(X_test, y_test):.3f}")

# Get probability predictions for calibration and test sets
probs_calib = model.predict_proba(X_calib)
probs_test = model.predict_proba(X_test)

# %%
# Compare Nonconformity Scores
# ----------------------------
# Let's visualize how the three score functions differ.

# Compute scores for calibration data
scores_lac = prob_complement_nonconformity(y_calib, probs_calib)
scores_aps = aps_nonconformity(y_calib, probs_calib, random_state=42)
scores_raps = raps_nonconformity(y_calib, probs_calib, k_reg=1, lambda_reg=0.1, random_state=42)

# Plot score distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, scores, name, color in zip(
    axes,
    [scores_lac, scores_aps, scores_raps],
    ["LAC", "APS", "RAPS (k=1, λ=0.1)"],
    ["#2ecc71", "#3498db", "#e74c3c"],
):
    ax.hist(scores, bins=20, color=color, alpha=0.7, edgecolor="black")
    ax.axvline(np.mean(scores), color="black", linestyle="--", label=f"Mean: {np.mean(scores):.3f}")
    ax.set_xlabel("Nonconformity Score")
    ax.set_ylabel("Frequency")
    ax.set_title(name)
    ax.legend()

plt.suptitle("Nonconformity Score Distributions (Calibration Set)", fontsize=14)
plt.tight_layout()
plt.show()

# %%
# Create Conformal Classifiers
# ----------------------------
# Now we create conformal classifiers using each score function.

alpha = 0.1  # Target 90% coverage

# LAC (prob_complement)
cp_lac = ConformalClassifier(
    model=model,
    alpha=alpha,
    nonconformity_function=prob_complement_nonconformity,
)
cp_lac.calibrate(X_calib, y_calib)
sets_lac = cp_lac.predict(X_test)

# APS
cp_aps = ConformalClassifier(
    model=model,
    alpha=alpha,
    nonconformity_function=lambda y, p: aps_nonconformity(y, p, random_state=42),
)
cp_aps.calibrate(X_calib, y_calib)
sets_aps = cp_aps.predict(X_test)

# RAPS
cp_raps = ConformalClassifier(
    model=model,
    alpha=alpha,
    nonconformity_function=lambda y, p: raps_nonconformity(y, p, k_reg=1, lambda_reg=0.1, random_state=42),
)
cp_raps.calibrate(X_calib, y_calib)
sets_raps = cp_raps.predict(X_test)

# %%
# Compare Prediction Set Metrics
# ------------------------------
# Let's compare coverage, set size, and empty set rate.

results = []
for name, pred_sets in [("LAC", sets_lac), ("APS", sets_aps), ("RAPS", sets_raps)]:
    summary = conformal_classification_summary(pred_sets, y_test)
    summary["method"] = name
    results.append(summary)

# Print comparison table
print("=" * 70)
print(f"{'Method':<8} {'Coverage':>10} {'Avg Size':>10} {'Empty':>10} {'1-Correct':>12}")
print("=" * 70)
for r in results:
    print(
        f"{r['method']:<8} {r['coverage']:>10.3f} {r['avg_set_size']:>10.3f} "
        f"{r['empty_sets']:>10.3f} {r['one_class_correct']:>12.3f}"
    )
print("=" * 70)
print(f"Target coverage: {1 - alpha:.2f}")

# %%
# Visualize Set Size Distribution
# -------------------------------
# The key difference is in the set size distribution.

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, pred_sets, name, color in zip(
    axes,
    [sets_lac, sets_aps, sets_raps],
    ["LAC", "APS", "RAPS"],
    ["#2ecc71", "#3498db", "#e74c3c"],
):
    sizes = [len(s) for s in pred_sets]
    unique, counts = np.unique(sizes, return_counts=True)

    ax.bar(unique, counts / len(sizes), color=color, alpha=0.7, edgecolor="black")
    ax.set_xlabel("Prediction Set Size")
    ax.set_ylabel("Proportion")
    ax.set_title(f"{name}\nAvg size: {np.mean(sizes):.2f}")
    ax.set_xticks(range(4))

plt.suptitle("Prediction Set Size Distribution", fontsize=14)
plt.tight_layout()
plt.show()

# %%
# RAPS Parameter Sensitivity
# --------------------------
# RAPS has two parameters: ``k_reg`` (target size) and ``lambda_reg`` (penalty).
# Let's see how they affect set sizes.

lambda_values = [0.01, 0.05, 0.1, 0.2, 0.5]
k_values = [1, 2, 3]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Vary lambda with fixed k_reg=1
ax = axes[0]
avg_sizes = []
coverages = []
for lam in lambda_values:
    cp = ConformalClassifier(
        model=model,
        alpha=alpha,
        nonconformity_function=lambda y, p, lam_val=lam: raps_nonconformity(
            y, p, k_reg=1, lambda_reg=lam_val, random_state=42
        ),
    )
    cp.calibrate(X_calib, y_calib)
    pred_sets = cp.predict(X_test)
    summary = conformal_classification_summary(pred_sets, y_test)
    avg_sizes.append(summary["avg_set_size"])
    coverages.append(summary["coverage"])

ax.plot(lambda_values, avg_sizes, "o-", color="#e74c3c", linewidth=2, markersize=8)
ax.set_xlabel("λ (regularization strength)")
ax.set_ylabel("Average Set Size")
ax.set_title("Effect of λ on Set Size (k_reg=1)")
ax.grid(True, alpha=0.3)

# Add coverage as secondary info
for lam, size, cov in zip(lambda_values, avg_sizes, coverages):
    ax.annotate(f"cov={cov:.2f}", (lam, size), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)

# Vary k_reg with fixed lambda=0.1
ax = axes[1]
avg_sizes_k = []
for k in k_values:
    cp = ConformalClassifier(
        model=model,
        alpha=alpha,
        nonconformity_function=lambda y, p, k_val=k: raps_nonconformity(
            y, p, k_reg=k_val, lambda_reg=0.1, random_state=42
        ),
    )
    cp.calibrate(X_calib, y_calib)
    pred_sets = cp.predict(X_test)
    summary = conformal_classification_summary(pred_sets, y_test)
    avg_sizes_k.append(summary["avg_set_size"])

ax.bar(k_values, avg_sizes_k, color="#3498db", alpha=0.7, edgecolor="black")
ax.set_xlabel("k_reg (target set size)")
ax.set_ylabel("Average Set Size")
ax.set_title("Effect of k_reg on Set Size (λ=0.1)")
ax.set_xticks(k_values)

plt.tight_layout()
plt.show()

# %%
# When to Use Each Method
# -----------------------
#
# +-------+------------------------------------------------------------------+
# | Score | Best For                                                         |
# +=======+==================================================================+
# | LAC   | When empty sets are acceptable and smallest size is priority    |
# +-------+------------------------------------------------------------------+
# | APS   | When empty sets must be avoided and adaptiveness is important   |
# +-------+------------------------------------------------------------------+
# | RAPS  | When you want small sets without empty sets (recommended)       |
# +-------+------------------------------------------------------------------+
#
# **Recommended defaults for RAPS:**
#
# - Small problems (< 10 classes): ``k_reg=1``, ``lambda_reg=0.1``
# - Large problems (100+ classes): ``k_reg=5``, ``lambda_reg=0.01``
#
# Key Insight
# -----------
#
# From Angelopoulos et al. (2021):
#
#     "RAPS achieves coverage with sets 5-10x smaller than APS."
#
# This is because APS produces unnecessarily large sets for uncertain examples.
# RAPS penalizes large sets, achieving a better coverage-efficiency trade-off.

# %%
# Summary Statistics
# ------------------

print("\n=== Summary ===")
print(f"Dataset: Iris ({len(y)} samples, {len(class_names)} classes)")
print(f"Target coverage: {1 - alpha:.0%}")
print()
for r in results:
    print(f"{r['method']}:")
    print(f"  Coverage: {r['coverage']:.1%} (target: {1-alpha:.0%})")
    print(f"  Avg set size: {r['avg_set_size']:.2f}")
    print(f"  Empty sets: {r['empty_sets']:.1%}")
    print(f"  Single correct: {r['one_class_correct']:.1%}")
    print()
