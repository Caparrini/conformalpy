"""
Multiclass Conformal Prediction with Iris
==========================================

This example demonstrates conformal prediction for multiclass classification
using the classic Iris dataset (3 classes). It covers:

1. Setting up a conformal classifier for multiclass problems
2. Verifying coverage guarantees hold for K > 2 classes
3. Analyzing class-conditional coverage
4. Understanding outcome categorization for multiclass
5. Using the operational framework with multiclass data

Key Concepts
------------

For multiclass (K > 2) classification, conformal prediction:

- **Coverage guarantee**: P(y ∈ C(x)) ≥ 1 - α holds for any number of classes
- **Set sizes**: Range from 0 (empty) to K (all classes)
- **Outcomes**: SC (singleton correct), SI (singleton incorrect), or multi-sets

The library maintains backward compatibility with binary classification while
extending naturally to any number of classes.
"""

# %%
# Setup and Data Preparation
# --------------------------
# Load the Iris dataset and split into train/calibration/test sets.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.evaluation import (
    class_conditional_coverage,
    classification_coverage_report,
    conformal_classification_summary,
    efficiency_score,
)
from conformalpy.framework.zones import classify_zones, zone_summary
from conformalpy.nonconformity.classification import lac_nonconformity
from conformalpy.outcomes import categorize_outcomes, outcome_summary

# Load data
iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names

print(f"Dataset: {len(y)} samples, {len(class_names)} classes")
print(f"Classes: {list(class_names)}")

# Split: 60% train, 20% calibration, 20% test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print("\nSplit sizes:")
print(f"  Train: {len(y_train)}")
print(f"  Calibration: {len(y_calib)}")
print(f"  Test: {len(y_test)}")

# %%
# Train Base Classifier
# ---------------------
# Train a Random Forest classifier that provides probability estimates.

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Check base model accuracy
base_accuracy = model.score(X_test, y_test)
print(f"Base model test accuracy: {base_accuracy:.1%}")

# %%
# Create and Calibrate Conformal Classifier
# -----------------------------------------
# Wrap the trained model with conformal prediction.

alpha = 0.10  # Target coverage: 90%

cc = ConformalClassifier(
    model=model,
    alpha=alpha,
    nonconformity_function=lac_nonconformity,
)

# Calibrate on held-out calibration set
cc.calibrate(X_calib, y_calib)

# Check stored class information
print(f"Number of classes detected: {cc.n_classes_}")
print(f"Classes: {cc.classes_}")
print(f"Calibration threshold (qhat): {cc.get_qhat():.4f}")

# %%
# Generate Prediction Sets
# ------------------------
# Get conformal prediction sets for the test data.

prediction_sets = cc.predict(X_test)

# Show some examples
print("\nExample predictions (first 10 samples):")
print("-" * 50)
for i in range(10):
    pset = prediction_sets[i]
    true_label = y_test[i]
    pset_names = [str(class_names[c]) for c in sorted(pset)]
    true_name = str(class_names[true_label])
    covered = "✓" if true_label in pset else "✗"
    set_str = "{" + ", ".join(pset_names) + "}" if pset_names else "{}"
    print(f"  True: {true_name:12s} | Predicted: {set_str:30s} {covered}")

# %%
# Verify Coverage Guarantee
# -------------------------
# The key property of conformal prediction: coverage ≥ 1 - α.
# Note: With small samples (n=30), there can be variance around the target.
# The guarantee holds in expectation; larger samples give tighter results.

summary = conformal_classification_summary(prediction_sets, y_test)

print(f"\n{'=' * 50}")
print("COVERAGE METRICS")
print(f"{'=' * 50}")
print(f"Target coverage (1 - α): {1 - alpha:.1%}")
print(f"Empirical coverage:      {summary['coverage']:.1%}")
print(f"Average set size:        {summary['avg_set_size']:.2f}")
print(f"{'=' * 50}")

# Verify guarantee
if summary["coverage"] >= 1 - alpha - 0.01:  # Small tolerance for finite sample
    print("✓ Coverage guarantee satisfied!")
else:
    print("✗ Coverage below target (may happen with small samples)")

# %%
# Efficiency Metric
# -----------------
# Efficiency measures how informative the predictions are (1 = singleton, 1/K = full set).

eff = efficiency_score(prediction_sets, n_classes=cc.n_classes_)
print(f"\nEfficiency score: {eff:.3f}")
print(f"  (1.0 = all singletons, {1 / cc.n_classes_:.3f} = all full sets)")

# %%
# Class-Conditional Coverage
# --------------------------
# Check that coverage is balanced across all classes.

class_cov = class_conditional_coverage(prediction_sets, y_test)

print("\nClass-Conditional Coverage:")
print("-" * 40)
for cls, cov in class_cov.items():
    name = class_names[cls]
    status = "✓" if cov >= 1 - alpha - 0.05 else "⚠"
    print(f"  {name:12s}: {cov:.1%} {status}")

# %%
# Coverage Report (sklearn-style)
# -------------------------------
# A formatted report similar to sklearn's classification_report.

print("\n" + classification_coverage_report(prediction_sets, y_test, alpha=alpha))

# %%
# Outcome Analysis
# ----------------
# Categorize predictions into outcomes: SC, SI, or multi-sets.

outcomes = categorize_outcomes(prediction_sets, y_test)
outcome_stats = outcome_summary(prediction_sets, y_test)
proportions = outcome_stats["proportions"]

print("\nOutcome Distribution:")
print("-" * 40)
print(f"  SC (Singleton Correct):   {proportions['SC']:.1%}")
print(f"  SI (Singleton Incorrect): {proportions['SI']:.1%}")
print(f"  Multi-sets (TS0+TS1):     {outcome_stats['uncertainty_rate']:.1%}")
print(f"  Empty sets:               {proportions['Empty']:.1%}")

print(f"\nConfidence rate (singletons): {outcome_stats['confidence_rate']:.1%}")
if not np.isnan(outcome_stats["accuracy_when_confident"]):
    print(f"Accuracy when confident:      {outcome_stats['accuracy_when_confident']:.1%}")
else:
    print("Accuracy when confident:      N/A (no singletons)")

# %%
# Operational Zones
# -----------------
# Classify samples into decision zones for operational use.

zones = classify_zones(prediction_sets, y_test)
zone_stats = zone_summary(prediction_sets, y_test)

print("\nOperational Zone Distribution:")
print("-" * 40)
for zone, prop in zone_stats["proportions"].items():
    print(f"  {zone:15s}: {prop:.1%}")

# %%
# Visualize Set Size Distribution
# -------------------------------
# Plot the distribution of prediction set sizes.

from conformalpy.plots import plot_prediction_set_size_distribution

plot_prediction_set_size_distribution(prediction_sets, title="Prediction Set Size Distribution (Iris, 3-class)")
plt.tight_layout()
plt.show()

# %%
# Visualize Coverage by Class
# ---------------------------
# Bar chart showing coverage per class with target line.

fig, ax = plt.subplots(figsize=(8, 5))

classes = list(class_cov.keys())
coverages = [class_cov[c] for c in classes]
colors = ["#2ecc71" if c >= 1 - alpha else "#e74c3c" for c in coverages]

bars = ax.bar([class_names[c] for c in classes], coverages, color=colors, edgecolor="black")
ax.axhline(y=1 - alpha, color="red", linestyle="--", linewidth=2, label=f"Target (1-α = {1 - alpha:.0%})")
ax.set_xlabel("Class")
ax.set_ylabel("Coverage")
ax.set_title("Class-Conditional Coverage (Iris Dataset)")
ax.set_ylim(0, 1.1)
ax.legend()

# Add value labels on bars
for bar, cov in zip(bars, coverages):
    ax.text(
        bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{cov:.1%}", ha="center", va="bottom", fontsize=10
    )

plt.tight_layout()
plt.show()

# %%
# Visualize Outcome Distribution
# ------------------------------
# Pie chart of outcome categories.

fig, ax = plt.subplots(figsize=(8, 6))

# Count outcomes
from collections import Counter

outcome_counts = Counter(outcomes)

labels = []
sizes = []
colors_map = {
    "SC": "#2ecc71",  # Green - correct
    "SI": "#e74c3c",  # Red - incorrect
    "TS0": "#f7dc6f",  # Light yellow - uncertain covered
    "TS1": "#f39c12",  # Yellow-orange - uncertain covered
    "Empty": "#95a5a6",  # Gray - empty
}

# For multiclass, we may have outcomes like "TS0" for covered multi-sets
for outcome in ["SC", "SI", "TS0", "TS1", "Empty"]:
    count = outcome_counts.get(outcome, 0)
    if count > 0:
        labels.append(outcome)
        sizes.append(count)

colors = [colors_map.get(l, "#95a5a6") for l in labels]

wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90, explode=[0.02] * len(sizes)
)
ax.set_title("Outcome Distribution (Iris Dataset)")

plt.tight_layout()
plt.show()

# %%
# Summary
# -------
# Key takeaways from this multiclass conformal prediction example:
#
# 1. **Coverage guarantee holds**: Empirical coverage ≥ 1 - α for all classes
# 2. **Class-conditional coverage**: Each class achieves near-target coverage
# 3. **Efficiency**: Most predictions are singletons (high information)
# 4. **Operational zones**: Clear separation into safe/uncertain/problematic
#
# The conformalpy library handles multiclass classification naturally,
# extending all binary classification functionality to K > 2 classes.

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"Dataset:           Iris ({cc.n_classes_} classes)")
print(f"Target coverage:   {1 - alpha:.0%}")
print(f"Achieved coverage: {summary['coverage']:.1%}")
print(f"Efficiency:        {eff:.1%}")
print(f"Confidence rate:   {outcome_stats['confidence_rate']:.1%}")
print(f"Accuracy (conf.):  {outcome_stats['accuracy_when_confident']:.1%}")
print("=" * 50)
