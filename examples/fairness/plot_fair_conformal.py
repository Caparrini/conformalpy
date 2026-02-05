"""
Fairness-Aware Conformal Prediction
=====================================

This example demonstrates how to use ``GroupBalancedConformalClassifier``
and fairness evaluation metrics to ensure equitable coverage across
sensitive groups.

Standard conformal prediction guarantees marginal coverage but may
undercover certain subpopulations. Group-balanced CP calibrates
separate thresholds per group, guaranteeing coverage for each group
independently.
"""

# %%
# Setup
# -----
# Create a synthetic binary classification dataset with a sensitive
# attribute that introduces different difficulty levels across groups.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier, GroupBalancedConformalClassifier
from conformalpy.evaluation import coverage_score
from conformalpy.evaluation.fairness import (
    coverage_parity_test,
    fairness_coverage_report,
    group_conditional_coverage,
)
from conformalpy.nonconformity.classification import lac_nonconformity

# Generate data with two informative features
X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=5,
    n_classes=2,
    flip_y=0.15,
    random_state=42,
)

# Create a sensitive attribute correlated with difficulty
rng = np.random.RandomState(42)
groups = np.where(X[:, 0] > 0, "A", "B")

# Split data
X_train, X_temp, y_train, y_temp, g_train, g_temp = train_test_split(
    X, y, groups, test_size=0.4, random_state=42
)
X_calib, X_test, y_calib, y_test, g_calib, g_test = train_test_split(
    X_temp, y_temp, g_temp, test_size=0.5, random_state=42
)

# Train base model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Train size: {len(X_train)}, Calib size: {len(X_calib)}, Test size: {len(X_test)}")
print(f"Groups in test: {np.unique(g_test, return_counts=True)}")

# %%
# Standard CP: Unequal Group Coverage
# ------------------------------------
# Standard conformal prediction may have unequal coverage across groups.

cc = ConformalClassifier(
    model=model,
    alpha=0.1,
    nonconformity_function=lac_nonconformity,
)
cc.calibrate(X_calib, y_calib)
pred_sets_standard = cc.predict(X_test)

# Check per-group coverage
standard_cov = group_conditional_coverage(pred_sets_standard, y_test, g_test)
print("\n--- Standard CP ---")
print(f"Marginal coverage: {coverage_score(pred_sets_standard, y_test):.3f}")
for g, cov in standard_cov.items():
    print(f"  Group {g}: {cov:.3f}")

# %%
# Group-Balanced CP: Per-Group Coverage
# --------------------------------------
# ``GroupBalancedConformalClassifier`` calibrates per-group thresholds.

gbcc = GroupBalancedConformalClassifier(model=model, alpha=0.1)
gbcc.calibrate(X_calib, y_calib, groups=g_calib)
pred_sets_fair = gbcc.predict(X_test, groups=g_test)

fair_cov = group_conditional_coverage(pred_sets_fair, y_test, g_test)
print("\n--- Group-Balanced CP (with groups) ---")
print(f"Marginal coverage: {coverage_score(pred_sets_fair, y_test):.3f}")
for g, cov in fair_cov.items():
    print(f"  Group {g}: {cov:.3f}")
print(f"Per-group qhats: {gbcc.qhat_per_group_}")

# %%
# Conservative Mode: No Group Labels at Test Time
# -------------------------------------------------
# When group labels are unavailable, the classifier uses the most
# conservative threshold, guaranteeing coverage for ALL groups.

pred_sets_conservative = gbcc.predict(X_test)  # No groups

conservative_cov = group_conditional_coverage(pred_sets_conservative, y_test, g_test)
print("\n--- Group-Balanced CP (conservative, no groups) ---")
print(f"Marginal coverage: {coverage_score(pred_sets_conservative, y_test):.3f}")
for g, cov in conservative_cov.items():
    print(f"  Group {g}: {cov:.3f}")
print(f"Global qhat (max): {gbcc.qhat_global_:.4f}")

# %%
# Comparison Plot
# ---------------

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
target = 0.9

for ax, title, cov_dict in zip(
    axes,
    ["Standard CP", "Group-Balanced\n(with groups)", "Group-Balanced\n(conservative)"],
    [standard_cov, fair_cov, conservative_cov],
):
    group_labels = sorted(cov_dict.keys(), key=str)
    coverages = [cov_dict[g] for g in group_labels]
    colors = ["#1f77b4", "#ff7f0e"]

    bars = ax.bar(group_labels, coverages, color=colors, edgecolor="black", width=0.5)
    ax.axhline(y=target, color="red", linestyle="--", linewidth=1.5, label=f"Target ({target})")
    ax.set_ylim(0.7, 1.05)
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Coverage")
    ax.legend(fontsize=9)

    for bar, cov in zip(bars, coverages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{cov:.3f}",
            ha="center",
            fontsize=10,
        )

fig.suptitle("Per-Group Coverage: Standard vs Group-Balanced CP", fontsize=14)
plt.tight_layout()
plt.show()

# %%
# Fairness Coverage Report
# -------------------------

print("\n--- Fairness Coverage Report ---")
print(fairness_coverage_report(pred_sets_fair, y_test, g_test, alpha=0.1))

# %%
# Statistical Test for Coverage Parity
# -------------------------------------
# Test whether coverage differs significantly across groups.

result = coverage_parity_test(pred_sets_standard, y_test, g_test)
print(f"\n--- Coverage Parity Test (Standard CP) ---")
print(f"Chi-squared statistic: {result['statistic']:.4f}")
print(f"P-value: {result['p_value']:.4f}")
print(f"Rejected at alpha=0.05: {result['rejected']}")

result_fair = coverage_parity_test(pred_sets_fair, y_test, g_test)
print(f"\n--- Coverage Parity Test (Group-Balanced CP) ---")
print(f"Chi-squared statistic: {result_fair['statistic']:.4f}")
print(f"P-value: {result_fair['p_value']:.4f}")
print(f"Rejected at alpha=0.05: {result_fair['rejected']}")
