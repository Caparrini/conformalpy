"""
Conformal Risk Control
======================

This example demonstrates Conformal Risk Control (CRC) for controlling
arbitrary loss functions beyond standard coverage guarantees.

**Key concepts:**

- Standard conformal prediction controls **coverage**: P(Y in C(X)) >= 1-alpha
- CRC controls **expected loss**: E[L(Y, C(X))] <= alpha
- Works with any monotone loss function

**Common use cases:**

- Control False Negative Rate (medical diagnosis, fraud detection)
- Control False Discovery Rate (scientific testing)
- Weighted costs for different error types

Reference:
    Angelopoulos et al. (2022). "Conformal Risk Control." ICLR 2024.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from conformalpy.risk_control import (
    ConformalRiskController,
    fnr_loss,
    fdr_loss,
    miscoverage_loss,
)
from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import lac_nonconformity
from conformalpy.evaluation import coverage_score, average_set_size

# %%
# Generate Imbalanced Binary Classification Data
# -----------------------------------------------
# We create an imbalanced dataset (30% positive class) typical of
# fraud detection or medical diagnosis scenarios.

np.random.seed(42)

X, y = make_classification(
    n_samples=2000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    n_classes=2,
    weights=[0.7, 0.3],  # 70% negative, 30% positive
    flip_y=0.05,
    random_state=42,
)

# Split: train / calibration / test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)}, Calibration: {len(X_calib)}, Test: {len(X_test)}")
print(f"Positive rate: {y_train.mean():.1%}")

# %%
# Train Base Model
# ----------------

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Model accuracy: {model.score(X_test, y_test):.1%}")

# %%
# Standard Conformal Prediction (Coverage Control)
# ------------------------------------------------
# First, let's see what standard conformal prediction gives us.

cc = ConformalClassifier(
    model=model,
    alpha=0.10,
    nonconformity_function=lac_nonconformity,
)
cc.calibrate(X_calib, y_calib)
pred_sets_cc = cc.predict(X_test)

coverage_cc = coverage_score(pred_sets_cc, y_test)
avg_size_cc = average_set_size(pred_sets_cc)

# Compute FNR (False Negative Rate among positives)
fnr_cc = fnr_loss(y_test, pred_sets_cc)[y_test == 1].mean()

print("\nStandard Conformal Prediction (alpha=0.10):")
print(f"  Coverage: {coverage_cc:.1%}")
print(f"  Avg set size: {avg_size_cc:.2f}")
print(f"  FNR: {fnr_cc:.1%}")

# %%
# Conformal Risk Control: FNR Control
# -----------------------------------
# Now we use CRC to directly control False Negative Rate.
# This is crucial when missing positive cases is costly
# (e.g., missing a disease, missing fraud).

crc_fnr = ConformalRiskController(
    model=model,
    loss_function=fnr_loss,
    alpha=0.05,  # Target: at most 5% FNR
)
crc_fnr.calibrate(X_calib, y_calib)
pred_sets_fnr = crc_fnr.predict(X_test)

coverage_fnr = coverage_score(pred_sets_fnr, y_test)
avg_size_fnr = average_set_size(pred_sets_fnr)
fnr_controlled = fnr_loss(y_test, pred_sets_fnr)[y_test == 1].mean()

print("\nConformal Risk Control (FNR <= 5%):")
print(f"  Coverage: {coverage_fnr:.1%}")
print(f"  Avg set size: {avg_size_fnr:.2f}")
print(f"  FNR: {fnr_controlled:.1%} (target: <= 5%)")

# %%
# Compare Results
# ---------------

results = {
    "Standard CP\n(coverage control)": {
        "coverage": coverage_cc,
        "avg_size": avg_size_cc,
        "fnr": fnr_cc,
    },
    "CRC\n(FNR control)": {
        "coverage": coverage_fnr,
        "avg_size": avg_size_fnr,
        "fnr": fnr_controlled,
    },
}

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

methods = list(results.keys())
colors = ["#3498db", "#e74c3c"]

# Coverage comparison
ax = axes[0]
coverages = [results[m]["coverage"] for m in methods]
bars = ax.bar(methods, coverages, color=colors)
ax.axhline(0.90, color="gray", linestyle="--", alpha=0.7, label="Target 90%")
ax.set_ylabel("Coverage")
ax.set_title("Coverage")
ax.set_ylim(0.7, 1.0)
for bar, cov in zip(bars, coverages):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{cov:.1%}", ha="center", fontsize=10)

# Set size comparison
ax = axes[1]
sizes = [results[m]["avg_size"] for m in methods]
bars = ax.bar(methods, sizes, color=colors)
ax.set_ylabel("Average Set Size")
ax.set_title("Prediction Set Size")
for bar, size in zip(bars, sizes):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{size:.2f}", ha="center", fontsize=10)

# FNR comparison
ax = axes[2]
fnrs = [results[m]["fnr"] for m in methods]
bars = ax.bar(methods, fnrs, color=colors)
ax.axhline(0.05, color="gray", linestyle="--", alpha=0.7, label="Target 5%")
ax.set_ylabel("False Negative Rate")
ax.set_title("FNR (lower is better)")
ax.set_ylim(0, 0.15)
for bar, fnr in zip(bars, fnrs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{fnr:.1%}", ha="center", fontsize=10)

plt.tight_layout()
plt.show()

# %%
# The Risk Curve
# --------------
# CRC works by finding the threshold lambda where the expected loss
# is at most alpha. We can visualize this "risk curve".

lambdas, risks = crc_fnr.get_risk_curve()

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(lambdas, risks, color="#e74c3c", linewidth=2, label="FNR Risk")
ax.axhline(0.05, color="gray", linestyle="--", alpha=0.7, label="Target alpha (0.05)")
ax.axvline(crc_fnr.lambda_, color="green", linestyle="-", linewidth=2,
           label=f"Calibrated lambda = {crc_fnr.lambda_:.3f}")

ax.set_xlabel("Lambda (threshold)")
ax.set_ylabel("Expected FNR")
ax.set_title("Risk Curve: Finding Optimal Lambda")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Controlling Different Losses
# ----------------------------
# CRC can control any monotone loss. Let's compare:
# - Miscoverage (standard)
# - FNR (miss rate for positives)
# - FDR (false discovery rate)

alpha = 0.10

# Miscoverage control
crc_misc = ConformalRiskController(
    model=model,
    loss_function=miscoverage_loss,
    alpha=alpha,
)
crc_misc.calibrate(X_calib, y_calib)

# FNR control
crc_fnr2 = ConformalRiskController(
    model=model,
    loss_function=fnr_loss,
    alpha=alpha,
)
crc_fnr2.calibrate(X_calib, y_calib)

# FDR control
crc_fdr = ConformalRiskController(
    model=model,
    loss_function=fdr_loss,
    alpha=alpha,
)
crc_fdr.calibrate(X_calib, y_calib)

# Evaluate all
methods_full = {
    "Miscoverage": crc_misc,
    "FNR": crc_fnr2,
    "FDR": crc_fdr,
}

print(f"\nComparison of Different Loss Controls (alpha={alpha}):")
print("-" * 60)
print(f"{'Loss Controlled':<20} {'Coverage':>10} {'Avg Size':>10} {'Lambda':>10}")
print("-" * 60)

for name, crc in methods_full.items():
    pred_sets = crc.predict(X_test)
    cov = coverage_score(pred_sets, y_test)
    size = average_set_size(pred_sets)
    print(f"{name:<20} {cov:>10.1%} {size:>10.2f} {crc.lambda_:>10.3f}")

# %%
# Runtime Alpha: Test Multiple Risk Levels
# ----------------------------------------
# Like standard conformal prediction, CRC supports runtime alpha.

alphas = [0.05, 0.10, 0.15, 0.20]
fnr_results = []
size_results = []

for alpha in alphas:
    pred_sets = crc_fnr2.predict(X_test, alpha=alpha)
    fnr = fnr_loss(y_test, pred_sets)[y_test == 1].mean()
    size = average_set_size(pred_sets)
    fnr_results.append(fnr)
    size_results.append(size)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# FNR vs alpha
ax = axes[0]
ax.plot(alphas, fnr_results, "o-", color="#e74c3c", linewidth=2, markersize=8)
ax.plot(alphas, alphas, "--", color="gray", alpha=0.7, label="Target (alpha)")
ax.set_xlabel("Alpha (risk bound)")
ax.set_ylabel("Actual FNR")
ax.set_title("FNR Control at Different Alpha Values")
ax.legend()
ax.grid(True, alpha=0.3)

# Set size vs alpha
ax = axes[1]
ax.plot(alphas, size_results, "o-", color="#3498db", linewidth=2, markersize=8)
ax.set_xlabel("Alpha (risk bound)")
ax.set_ylabel("Average Set Size")
ax.set_title("Set Size at Different Alpha Values")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# When to Use Conformal Risk Control
# ----------------------------------
#
# **Use CRC when:**
#
# - You need to control a specific loss (FNR, FDR, custom)
# - Some errors are more costly than others
# - Coverage alone doesn't capture your goals
# - You're in domains like medical diagnosis, fraud detection, safety-critical
#
# **Use standard conformal when:**
#
# - Coverage is your primary concern
# - All errors are equally important
# - You want simpler interpretation
#
# **Available loss functions:**
#
# - ``miscoverage_loss``: Standard 0/1 loss (equivalent to coverage)
# - ``fnr_loss``: False Negative Rate (miss rate for positives)
# - ``fdr_loss``: False Discovery Rate
# - ``precision_loss``: Same as FDR
# - ``recall_loss``: Same as FNR
# - ``weighted_loss``: Custom weights per class
#
# **Key guarantee:**
#
# For any monotone loss function L:
#     E[L(Y_{n+1}, C(X_{n+1}))] <= alpha
#
# This holds for exchangeable data with finite-sample correction.
