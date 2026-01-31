"""
Class-Conditional Coverage: Fairness Analysis
==============================================

This example demonstrates how to analyze **class-conditional coverage**
in conformal prediction — a critical metric for fairness and reliability.

Why Class-Conditional Coverage Matters
--------------------------------------

Marginal coverage can hide significant disparities. From Ding et al. (2023):

    "Marginal coverage can be achieved by substantially undercovering
    some classes and overcovering others. For example, on ImageNet,
    'water jug' has 50.8% coverage while 'flamingo' has 99.2%."

In credit scoring, this could mean:

- **90% marginal coverage** sounds good, but...
- **99% coverage on low-risk customers** (easy to predict)
- **50% coverage on high-risk customers** (where uncertainty matters most!)

This example shows how to detect and analyze such disparities.

References
----------

- Ding, T., et al. (2023). "Class-Conditional Conformal Prediction with
  Many Classes." NeurIPS 2023.

- Romano, Y., et al. (2020). "With Malice Toward None: Assessing
  Uncertainty via Equalized Coverage." Harvard Data Science Review.
"""

# %%
# Setup: Create an Imbalanced Dataset
# -----------------------------------
# We'll use a synthetic dataset where one class is harder to predict.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.evaluation import (
    class_conditional_coverage,
    class_conditional_set_size,
    classification_coverage_report,
    conditional_coverage_summary,
    coverage_gap,
    coverage_score,
    size_stratified_coverage,
    worst_class_coverage,
)
from conformalpy.nonconformity.classification import raps_nonconformity

# Create a 3-class problem with class imbalance and difficulty differences
np.random.seed(42)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    n_classes=3,
    n_clusters_per_class=2,
    weights=[0.5, 0.3, 0.2],  # Class imbalance
    flip_y=0.1,  # Add noise (makes some classes harder)
    random_state=42,
)

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("Dataset Summary:")
print(f"  Train: {len(y_train)}, Calibration: {len(y_calib)}, Test: {len(y_test)}")
print("  Class distribution in test set:")
for c in np.unique(y_test):
    print(f"    Class {c}: {(y_test == c).sum()} samples ({(y_test == c).mean():.1%})")

# %%
# Train Model and Create Conformal Predictor
# ------------------------------------------

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"\nModel accuracy: {model.score(X_test, y_test):.3f}")

# Create conformal classifier with RAPS
alpha = 0.1  # Target 90% coverage

conformal = ConformalClassifier(
    model=model,
    alpha=alpha,
    nonconformity_function=lambda y, p: raps_nonconformity(
        y, p, k_reg=1, lambda_reg=0.1, random_state=42
    ),
)
conformal.calibrate(X_calib, y_calib)
prediction_sets = conformal.predict(X_test)

# %%
# Marginal vs Class-Conditional Coverage
# --------------------------------------
# Let's compare overall coverage with per-class coverage.

# Compute metrics
marginal_cov = coverage_score(prediction_sets, y_test)
class_cov = class_conditional_coverage(prediction_sets, y_test)
worst_cov = worst_class_coverage(prediction_sets, y_test)
gap = coverage_gap(prediction_sets, y_test)

print("=" * 60)
print("COVERAGE ANALYSIS")
print("=" * 60)
print(f"\nMarginal Coverage: {marginal_cov:.1%} (target: {1-alpha:.0%})")
print("\nClass-Conditional Coverage:")
for c, cov in sorted(class_cov.items()):
    n_samples = (y_test == c).sum()
    status = "✓" if cov >= (1 - alpha) else "✗ UNDERCOVERED"
    print(f"  Class {c}: {cov:.1%} (n={n_samples}) {status}")
print("\nFairness Metrics:")
print(f"  Worst-class coverage: {worst_cov:.1%}")
print(f"  Coverage gap: {gap:.1%}")
print("=" * 60)

# %%
# Visualize Class-Conditional Coverage
# ------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart of class coverage
ax = axes[0]
classes = sorted(class_cov.keys())
coverages = [class_cov[c] for c in classes]
colors = ["#2ecc71" if cov >= (1 - alpha) else "#e74c3c" for cov in coverages]

bars = ax.bar(classes, coverages, color=colors, alpha=0.7, edgecolor="black")
ax.axhline(1 - alpha, color="black", linestyle="--", linewidth=2, label=f"Target ({1-alpha:.0%})")
ax.axhline(marginal_cov, color="blue", linestyle=":", linewidth=2, label=f"Marginal ({marginal_cov:.1%})")
ax.set_xlabel("Class")
ax.set_ylabel("Coverage")
ax.set_title("Class-Conditional Coverage")
ax.set_ylim(0, 1.1)
ax.legend()

# Add value labels on bars
for bar, cov in zip(bars, coverages):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{cov:.0%}",
        ha="center",
        fontsize=10,
    )

# Coverage gap visualization
ax = axes[1]
ax.barh(["Coverage Gap"], [gap], color="#e74c3c" if gap > 0.1 else "#2ecc71", alpha=0.7)
ax.barh(["Worst Class"], [worst_cov], color="#3498db", alpha=0.7)
ax.barh(["Marginal"], [marginal_cov], color="#9b59b6", alpha=0.7)
ax.axvline(1 - alpha, color="black", linestyle="--", linewidth=2)
ax.set_xlim(0, 1.1)
ax.set_xlabel("Value")
ax.set_title("Fairness Metrics")

plt.tight_layout()
plt.show()

# %%
# Set Size Analysis by Class
# --------------------------
# Are some classes more uncertain than others?

class_sizes = class_conditional_set_size(prediction_sets, y_test)

print("\nAverage Set Size by Class:")
for c, size in sorted(class_sizes.items()):
    print(f"  Class {c}: {size:.2f}")

# Visualize
fig, ax = plt.subplots(figsize=(8, 4))

classes = sorted(class_sizes.keys())
sizes = [class_sizes[c] for c in classes]

ax.bar(classes, sizes, color="#3498db", alpha=0.7, edgecolor="black")
ax.axhline(np.mean(sizes), color="red", linestyle="--", label=f"Mean ({np.mean(sizes):.2f})")
ax.set_xlabel("Class")
ax.set_ylabel("Average Set Size")
ax.set_title("Set Size by Class (Higher = More Uncertainty)")
ax.legend()

plt.tight_layout()
plt.show()

# %%
# Size-Stratified Coverage
# ------------------------
# Does coverage vary with prediction set size?

size_cov = size_stratified_coverage(prediction_sets, y_test)

print("\nCoverage by Set Size:")
for size, cov in sorted(size_cov.items()):
    n = sum(1 for s in prediction_sets if len(s) == size)
    print(f"  Size {size}: {cov:.1%} (n={n})")

# Visualize
fig, ax = plt.subplots(figsize=(8, 4))

sizes = sorted(size_cov.keys())
coverages = [size_cov[s] for s in sizes]
counts = [sum(1 for ps in prediction_sets if len(ps) == s) for s in sizes]

bars = ax.bar(sizes, coverages, color="#9b59b6", alpha=0.7, edgecolor="black")
ax.axhline(1 - alpha, color="black", linestyle="--", linewidth=2, label=f"Target ({1-alpha:.0%})")
ax.set_xlabel("Prediction Set Size")
ax.set_ylabel("Coverage")
ax.set_title("Coverage by Set Size")
ax.set_xticks(sizes)
ax.legend()

# Add count labels
for bar, count in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"n={count}",
        ha="center",
        fontsize=9,
    )

plt.tight_layout()
plt.show()

# %%
# Complete Summary
# ----------------
# Get all conditional metrics at once.

summary = conditional_coverage_summary(prediction_sets, y_test)

print("\n" + "=" * 60)
print("COMPLETE CONDITIONAL COVERAGE SUMMARY")
print("=" * 60)
print(f"\nMarginal Coverage: {summary['marginal_coverage']:.1%}")
print(f"Worst-Class Coverage: {summary['worst_class_coverage']:.1%}")
print(f"Coverage Gap: {summary['coverage_gap']:.1%}")
print(f"\nPer-Class Coverage: {summary['class_coverage']}")
print(f"Per-Class Set Size: {summary['class_set_size']}")
print(f"Size-Stratified Coverage: {summary['size_stratified_coverage']}")

# %%
# Coverage Report (sklearn-style)
# --------------------------------
# Generate a formatted report of per-class coverage metrics,
# similar to sklearn's ``classification_report``.

print("\n")
print(classification_coverage_report(prediction_sets, y_test, alpha=alpha))

# %%
# Visualize Coverage Results
# --------------------------
# Get the report as a dictionary for visualization.

report = classification_coverage_report(
    prediction_sets, y_test, alpha=alpha, output_dict=True
)

fig, ax = plt.subplots(figsize=(10, 5))

classes = sorted([k for k in report.keys() if k.startswith("class")])
coverages = [report[c]["coverage"] for c in classes]
target = report["target_coverage"]

# Color based on whether coverage meets target
colors = ["#2ecc71" if cov >= target else "#e74c3c" for cov in coverages]

bars = ax.bar(range(len(classes)), coverages, color=colors, alpha=0.7, edgecolor="black")

ax.axhline(target, color="black", linestyle="-", linewidth=2, label=f"Target ({target:.0%})")
ax.axhspan(target - 0.05, target + 0.05, alpha=0.2, color="gray", label="±5% tolerance")

ax.set_xlabel("Class")
ax.set_ylabel("Coverage")
ax.set_title("Per-Class Coverage Analysis")
ax.set_xticks(range(len(classes)))
ax.set_xticklabels([c.replace("class ", "") for c in classes])
ax.set_ylim(0, 1.1)
ax.legend()

# Add value labels
for i, (bar, cov) in enumerate(zip(bars, coverages)):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{cov:.0%}",
        ha="center",
        fontsize=10,
    )

plt.tight_layout()
plt.show()

# %%
# Interpretation and Recommendations
# ----------------------------------
#
# **Key Metrics:**
#
# - ``worst_class_coverage``: Minimum coverage across classes (fairness floor)
# - ``coverage_gap``: Disparity between best and worst class (should be small)
# - ``class_set_size``: Uncertainty per class (identifies hard classes)
#
# **When to Take Action:**
#
# 1. **Worst-class coverage < target**: Consider using Mondrian conformal
#    prediction (``mondrian=True``) for class-conditional guarantees.
#
# 2. **Large coverage gap (> 10%)**: Model may be biased toward certain classes.
#    Consider rebalancing training data or using calibrated scores.
#
# 3. **High set size for specific class**: That class is inherently harder.
#    May need more features or a different model architecture.
#
# **Coverage Report:**
#
# - Use ``classification_coverage_report()`` for sklearn-style formatted output
# - Use ``output_dict=True`` to get results as a dictionary for further analysis
# - The report shows per-class coverage, deviations, and aggregate metrics
#
# **For Credit Scoring:**
#
# - Ensure coverage is equalized across risk segments
# - Monitor coverage gap for regulatory compliance
# - Use class-conditional metrics in model validation reports
# - Include coverage reports in model documentation
