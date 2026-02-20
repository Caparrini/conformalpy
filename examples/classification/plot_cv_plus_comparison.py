"""
CV+ vs Split Conformal: Efficiency Comparison
==============================================

This example compares CV+ (Cross-Validation+) with standard split
conformal prediction, demonstrating CV+'s advantage when data is limited.

**Key takeaways:**

- CV+ uses all data for both training and calibration
- CV+ typically produces smaller prediction sets (higher efficiency)
- Both methods achieve the same coverage guarantee
"""

# %%
# Setup and Data Generation
# -------------------------
# We use a binary classification problem with limited samples
# to highlight CV+'s efficiency advantage.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier, CVPlusClassifier
from conformalpy.evaluation import average_set_size, coverage_score
from conformalpy.nonconformity.classification import lac_nonconformity

# Generate classification data (limited samples)
np.random.seed(42)
X, y = make_classification(
    n_samples=500,  # Limited data
    n_features=10,
    n_classes=2,
    n_informative=5,
    random_state=42,
)

# For split conformal: train/calibrate/test split
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
X_train, X_calib, y_train, y_calib = train_test_split(X_train_full, y_train_full, test_size=0.4, random_state=42)

print("Split Conformal data sizes:")
print(f"  Train: {len(y_train)}, Calibrate: {len(y_calib)}, Test: {len(y_test)}")
print("\nCV+ data sizes:")
print(f"  Train+Calibrate: {len(y_train_full)}, Test: {len(y_test)}")

# %%
# Method 1: Split Conformal (ICP)
# -------------------------------
# Train on subset, calibrate on separate set.

# Train model on reduced training set
model_split = RandomForestClassifier(n_estimators=100, random_state=42)
model_split.fit(X_train, y_train)

# Calibrate on separate calibration set
cc_split = ConformalClassifier(
    model=model_split,
    alpha=0.10,
    nonconformity_function=lac_nonconformity,
)
cc_split.calibrate(X_calib, y_calib)

# Predict
pred_sets_split = cc_split.predict(X_test)
coverage_split = coverage_score(pred_sets_split, y_test)
avg_size_split = average_set_size(pred_sets_split)

print("\n=== Split Conformal ===")
print(f"Training samples: {len(y_train)}")
print(f"Calibration samples: {len(y_calib)}")
print(f"Coverage: {coverage_split:.1%}")
print(f"Avg set size: {avg_size_split:.3f}")
print(f"qhat: {cc_split.qhat_:.4f}")

# %%
# Method 2: CV+ (Cross-Validation+)
# ---------------------------------
# Uses all training data for both training and calibration.

cvp = CVPlusClassifier(
    base_estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    alpha=0.10,
    n_splits=5,
    nonconformity_function=lac_nonconformity,
    random_state=42,
)

# fit() handles everything
cvp.fit(X_train_full, y_train_full)

# Predict
pred_sets_cvp = cvp.predict(X_test)
coverage_cvp = coverage_score(pred_sets_cvp, y_test)
avg_size_cvp = average_set_size(pred_sets_cvp)

print("\n=== CV+ ===")
print(f"Training + calibration samples: {len(y_train_full)}")
print(f"Coverage: {coverage_cvp:.1%}")
print(f"Avg set size: {avg_size_cvp:.3f}")
print(f"qhat: {cvp.qhat_:.4f}")

# %%
# Compare Results
# ---------------
# Visualize the comparison between methods.

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Coverage comparison
methods = ["Split Conformal", "CV+"]
coverages = [coverage_split, coverage_cvp]
colors = ["steelblue", "coral"]

ax = axes[0]
bars = ax.bar(methods, coverages, color=colors, edgecolor="black", alpha=0.8)
ax.axhline(y=0.90, color="red", linestyle="--", linewidth=2, label="Target (90%)")
ax.set_ylabel("Coverage")
ax.set_title("Coverage Comparison")
ax.set_ylim(0.8, 1.0)
ax.legend()

for bar, cov in zip(bars, coverages):
    ax.annotate(
        f"{cov:.1%}",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12,
    )

# Set size comparison
set_sizes = [avg_size_split, avg_size_cvp]

ax2 = axes[1]
bars2 = ax2.bar(methods, set_sizes, color=colors, edgecolor="black", alpha=0.8)
ax2.axhline(y=1.0, color="green", linestyle="--", linewidth=2, label="Optimal (singleton)")
ax2.set_ylabel("Average Set Size")
ax2.set_title("Prediction Set Size")
ax2.set_ylim(0.9, 2.0)
ax2.legend()

for bar, size in zip(bars2, set_sizes):
    ax2.annotate(
        f"{size:.3f}",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12,
    )

plt.tight_layout()
plt.suptitle("CV+ vs Split Conformal Comparison", fontsize=14, y=1.02)
plt.show()

# %%
# Data Efficiency Comparison
# --------------------------
# Show how CV+ uses data more efficiently.

fig, ax = plt.subplots(figsize=(8, 5))

# Stacked bar chart showing data usage
labels = ["Split Conformal", "CV+"]
train_data = [len(y_train), len(y_train_full)]  # Training data
calib_data = [len(y_calib), len(y_train_full)]  # Calibration data (CV+ uses same for both)

x = np.arange(len(labels))
width = 0.35

# For split conformal, data is exclusive
# For CV+, data is shared (cross-validation)
ax.bar(x[0], len(y_train), width, label="Training only", color="steelblue", alpha=0.7)
ax.bar(x[0], len(y_calib), width, bottom=len(y_train), label="Calibration only", color="coral", alpha=0.7)
ax.bar(x[1], len(y_train_full), width, label="Training + Calibration (shared)", color="purple", alpha=0.7)

ax.set_ylabel("Number of Samples")
ax.set_title("Data Usage Comparison")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

# Add annotations
ax.annotate(f"{len(y_train)} train", xy=(x[0], len(y_train) / 2), ha="center", va="center", fontsize=10, color="white")
ax.annotate(
    f"{len(y_calib)} calib",
    xy=(x[0], len(y_train) + len(y_calib) / 2),
    ha="center",
    va="center",
    fontsize=10,
    color="white",
)
ax.annotate(
    f"{len(y_train_full)} both", xy=(x[1], len(y_train_full) / 2), ha="center", va="center", fontsize=10, color="white"
)

plt.tight_layout()
plt.show()

# %%
# Summary
# -------
#
# **Key findings:**
#
# 1. **Both achieve target coverage** (~90%)
# 2. **CV+ uses data more efficiently** (all samples for training AND calibration)
# 3. **CV+ often produces smaller sets** (more calibration samples → tighter threshold)
#
# **Trade-offs:**
#
# - CV+ requires training K models (one per fold), so it's slower
# - Split conformal allows swapping base models without recalibration
# - CV+ is ideal when data is limited

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"{'Method':<20} {'Coverage':>12} {'Avg Size':>12} {'Data Used':>12}")
print("-" * 50)
print(f"{'Split Conformal':<20} {coverage_split:>11.1%} {avg_size_split:>12.3f} {len(y_train) + len(y_calib):>12}")
print(f"{'CV+':<20} {coverage_cvp:>11.1%} {avg_size_cvp:>12.3f} {len(y_train_full):>12}")
print("=" * 50)
print(f"\nCV+ improvement in set size: {(avg_size_split - avg_size_cvp) / avg_size_split * 100:.1f}%")
