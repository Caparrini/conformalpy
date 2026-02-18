"""
Multi-Output Conformal Regression
==================================

This example demonstrates conformal prediction intervals for multi-output
regression, where we predict multiple targets simultaneously with coverage
guarantees.

Key Takeaways
-------------

- Three strategies: ``marginal``, ``bonferroni``, and ``max_residual``
- ``bonferroni`` provides conservative joint coverage via the union bound
- ``max_residual`` uses normalized max residuals for tighter joint regions
- ``marginal`` offers per-target coverage without joint guarantees
- All strategies support runtime alpha for multiple coverage levels
"""

# %%
# Setup and Data Generation
# -------------------------
# We create a multi-output regression problem where we predict three
# correlated targets.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from conformalpy.regressor import MultiOutputConformalRegressor

np.random.seed(42)

# Generate multi-target regression data
X, y = make_regression(
    n_samples=2000,
    n_features=10,
    n_targets=3,
    noise=15.0,
    random_state=42,
)

# Name the targets for better visualization
target_names = ["Temperature", "Humidity", "Pressure"]

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"Targets: {len(target_names)}")
print(f"Train: {len(y_train)}, Calibration: {len(y_calib)}, Test: {len(y_test)}")

# %%
# Train Multi-Output Model
# ------------------------

model = MultiOutputRegressor(
    RandomForestRegressor(n_estimators=100, random_state=42)
)
model.fit(X_train, y_train)

# Check base model performance
preds = model.predict(X_test)
for j, name in enumerate(target_names):
    rmse = np.sqrt(np.mean((y_test[:, j] - preds[:, j]) ** 2))
    print(f"  {name} RMSE: {rmse:.2f}")

# %%
# Compare Strategies
# ------------------
# We compare the three coverage strategies: marginal, bonferroni, and
# max_residual.

strategies = ["marginal", "bonferroni", "max_residual"]
results = {}

print(f"\n{'Strategy':<15} {'Joint Cov':>12} {'Target 1':>10} {'Target 2':>10} {'Target 3':>10}")
print("-" * 60)

for strategy in strategies:
    cr = MultiOutputConformalRegressor(
        model=model, alpha=0.1, strategy=strategy
    )
    cr.calibrate(X_calib, y_calib)

    joint_cov = cr.score(X_test, y_test)
    marginal_covs = cr.marginal_coverage(X_test, y_test)
    avg_widths = cr.average_interval_width(X_test)

    results[strategy] = {
        "cr": cr,
        "joint_coverage": joint_cov,
        "marginal_coverage": marginal_covs,
        "avg_widths": avg_widths,
    }

    print(
        f"{strategy:<15} {joint_cov:>12.1%}"
        + "".join(f" {c:>10.1%}" for c in marginal_covs)
    )

# %%
# Visualize Coverage Comparison
# -----------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

x = np.arange(len(target_names))
width = 0.25

# Plot marginal coverage per target
ax = axes[0]
for i, strategy in enumerate(strategies):
    covs = results[strategy]["marginal_coverage"]
    ax.bar(x + i * width, covs, width, label=strategy, edgecolor="black")
ax.axhline(y=0.90, color="red", linestyle="--", linewidth=2, label="Target (90%)")
ax.set_ylabel("Marginal Coverage")
ax.set_title("Per-Target Coverage")
ax.set_xticks(x + width)
ax.set_xticklabels(target_names, fontsize=9)
ax.set_ylim(0.80, 1.02)
ax.legend(fontsize=8)

# Plot joint coverage
ax = axes[1]
joint_covs = [results[s]["joint_coverage"] for s in strategies]
bars = ax.bar(strategies, joint_covs, color=["steelblue", "coral", "seagreen"],
              edgecolor="black")
ax.axhline(y=0.90, color="red", linestyle="--", linewidth=2, label="Target (90%)")
ax.set_ylabel("Joint Coverage")
ax.set_title("Joint Coverage (all targets)")
ax.set_ylim(0.80, 1.02)
for bar, cov in zip(bars, joint_covs):
    ax.annotate(f"{cov:.1%}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)
ax.legend(fontsize=8)

# Plot average interval width
ax = axes[2]
for i, strategy in enumerate(strategies):
    widths = results[strategy]["avg_widths"]
    ax.bar(x + i * width, widths, width, label=strategy, edgecolor="black")
ax.set_ylabel("Average Width")
ax.set_title("Interval Width per Target")
ax.set_xticks(x + width)
ax.set_xticklabels(target_names, fontsize=9)
ax.legend(fontsize=8)

plt.tight_layout()
plt.suptitle("Multi-Output Conformal Regression: Strategy Comparison",
             fontsize=13, y=1.02)
plt.show()

# %%
# Visualize Prediction Intervals
# -------------------------------
# Show prediction intervals for each target on a subset of test samples.

n_show = 30
idx = np.argsort(y_test[:n_show, 0])  # Sort by first target for clarity

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Use bonferroni strategy
cr = results["bonferroni"]["cr"]
intervals = cr.predict_interval(X_test[:n_show])

for j, (name, ax) in enumerate(zip(target_names, axes)):
    sorted_idx = np.argsort(y_test[:n_show, j])
    true_vals = y_test[:n_show, j][sorted_idx]
    lower = intervals[sorted_idx, 0, j]
    upper = intervals[sorted_idx, 1, j]

    x_pos = np.arange(n_show)
    ax.fill_between(x_pos, lower, upper, alpha=0.3, color="steelblue",
                    label="Prediction Interval")
    ax.scatter(x_pos, true_vals, color="red", s=20, zorder=5, label="True Value")
    covered = (true_vals >= lower) & (true_vals <= upper)
    if np.any(~covered):
        ax.scatter(x_pos[~covered], true_vals[~covered], color="black",
                   marker="x", s=40, zorder=6, label="Not Covered")
    ax.set_title(f"{name} (Bonferroni)")
    ax.set_xlabel("Sample (sorted)")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()

# %%
# Runtime Alpha Support
# ---------------------
# Compute intervals at multiple coverage levels without recalibration.

cr = MultiOutputConformalRegressor(
    model=model, alpha=0.1, strategy="bonferroni"
)
cr.calibrate(X_calib, y_calib)

alphas = [0.05, 0.10, 0.20]
intervals_multi = cr.predict_interval(X_test, alpha=alphas)
print(f"Multi-alpha intervals shape: {intervals_multi.shape}")
print(f"  (n_samples={len(X_test)}, bounds=2, n_targets=3, n_alphas=3)")

print(f"\n{'Alpha':<10} {'Joint Coverage':>15}")
print("-" * 30)
for a_idx, alpha in enumerate(alphas):
    lower = intervals_multi[:, 0, :, a_idx]
    upper = intervals_multi[:, 1, :, a_idx]
    covered = np.all((y_test >= lower) & (y_test <= upper), axis=1)
    joint_cov = np.mean(covered)
    print(f"{alpha:<10} {joint_cov:>15.1%}")

# %%
# Different Scale Targets
# -----------------------
# The ``max_residual`` strategy automatically normalizes by target scale,
# making it suitable for targets with very different magnitudes.

# Create targets with different scales
np.random.seed(42)
n = 1500
X_scaled = np.random.randn(n, 5)
y_scaled = np.column_stack([
    X_scaled[:, 0] + np.random.randn(n) * 0.5,        # scale ~1
    X_scaled[:, 1] * 100 + np.random.randn(n) * 50,    # scale ~100
    X_scaled[:, 2] * 10000 + np.random.randn(n) * 5000, # scale ~10000
])

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_scaled, y_scaled, test_size=0.4, random_state=42)
X_cal, X_ts, y_cal, y_ts = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)

model_scaled = MultiOutputRegressor(RandomForestRegressor(n_estimators=50, random_state=42))
model_scaled.fit(X_tr, y_tr)

print("\n=== Different Scale Targets ===")
print(f"Target scales: {np.std(y_scaled, axis=0).round(1)}")

for strategy in strategies:
    cr = MultiOutputConformalRegressor(
        model=model_scaled, alpha=0.1, strategy=strategy
    )
    cr.calibrate(X_cal, y_cal)

    joint_cov = cr.score(X_ts, y_ts)
    widths = cr.average_interval_width(X_ts)
    print(f"\n{strategy}:")
    print(f"  Joint coverage: {joint_cov:.1%}")
    print(f"  Avg widths: {widths.round(2)}")

# %%
# Summary
# -------
#
# ``MultiOutputConformalRegressor`` provides prediction intervals for
# multi-target regression with three strategies:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 15 30 25 30
#
#    * - Strategy
#      - Coverage
#      - Interval Width
#      - Best For
#    * - ``marginal``
#      - Per-target only
#      - Narrowest
#      - Independent targets
#    * - ``bonferroni``
#      - Joint (conservative)
#      - Medium
#      - Few targets, simple
#    * - ``max_residual``
#      - Joint (exact)
#      - Tightest joint
#      - Different scales
#
# **Key API:**
#
# .. code-block:: python
#
#    cr = MultiOutputConformalRegressor(model, alpha=0.1, strategy='bonferroni')
#    cr.calibrate(X_calib, y_calib)
#    intervals = cr.predict_interval(X_test)  # (n_samples, 2, n_targets)
#    joint_cov = cr.score(X_test, y_test)
#    marginal_covs = cr.marginal_coverage(X_test, y_test)
