"""
Basic Conformal Regression
==========================

This example demonstrates conformal prediction for regression using the
California Housing dataset. It covers:

1. Setting up a conformal regressor with a Random Forest model
2. Calibrating on held-out data
3. Generating prediction intervals with coverage guarantees
4. Evaluating interval quality using coverage and Winkler score

Key Concepts
------------

Conformal prediction for regression produces **prediction intervals** instead
of prediction sets. The coverage guarantee ensures:

.. math::

   P(Y_{test} \\in [\\hat{y} - \\hat{q}, \\hat{y} + \\hat{q}]) \\geq 1 - \\alpha

The split conformal method uses absolute residuals as nonconformity scores.
"""

# %%
# Setup and Data Preparation
# --------------------------
# Load the California Housing dataset and split into train/calibration/test sets.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from conformalpy.regressor import ConformalRegressor
from conformalpy.evaluation import (
    interval_coverage_score,
    average_interval_width,
    winkler_score,
    regression_summary,
)

# Load data
housing = fetch_california_housing()
X, y = housing.data, housing.target

print(f"Dataset: California Housing")
print(f"Samples: {len(y)}")
print(f"Features: {X.shape[1]}")
print(f"Target: Median house value (in $100k)")

# Split: 60% train, 20% calibration, 20% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"\nSplit sizes:")
print(f"  Train: {len(y_train)}")
print(f"  Calibration: {len(y_calib)}")
print(f"  Test: {len(y_test)}")

# %%
# Train Base Regressor
# --------------------
# Train a Random Forest regressor on the training data.

# Scale features for better RF performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_calib_scaled = scaler.transform(X_calib)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# Check base model performance
base_predictions = model.predict(X_test_scaled)
base_mse = np.mean((y_test - base_predictions) ** 2)
base_rmse = np.sqrt(base_mse)
print(f"\nBase model RMSE: ${base_rmse * 100:.0f}k")

# %%
# Create and Calibrate Conformal Regressor
# ----------------------------------------
# Wrap the trained model with conformal prediction.

alpha = 0.10  # Target coverage: 90%

cr = ConformalRegressor(model=model, alpha=alpha)
scores = cr.calibrate(X_calib_scaled, y_calib)

print(f"\nConformal Regressor calibrated:")
print(f"  Target coverage: {1 - alpha:.0%}")
print(f"  Calibration samples: {cr.n_calib_}")
print(f"  Quantile threshold (qhat): ${cr.qhat_ * 100:.0f}k")

# %%
# Generate Prediction Intervals
# -----------------------------
# Get prediction intervals for the test data.

intervals = cr.predict_interval(X_test_scaled)

print("\nExample predictions (first 10 samples):")
print("-" * 60)
print(f"{'True':>10s}  {'Lower':>10s}  {'Upper':>10s}  {'Width':>10s}  {'Covered':>8s}")
print("-" * 60)
for i in range(10):
    true_val = y_test[i]
    lower, upper = intervals[i]
    width = upper - lower
    covered = "✓" if lower <= true_val <= upper else "✗"
    print(f"{true_val:>10.2f}  {lower:>10.2f}  {upper:>10.2f}  {width:>10.2f}  {covered:>8s}")

# %%
# Evaluate Coverage Guarantee
# ---------------------------
# Verify that the empirical coverage meets the target.

summary = regression_summary(y_test, intervals, alpha=alpha)

print(f"\n{'='*50}")
print("EVALUATION METRICS")
print(f"{'='*50}")
print(f"Target coverage (1 - α):    {1 - alpha:.1%}")
print(f"Empirical coverage:         {summary['coverage']:.1%}")
print(f"Average interval width:     ${summary['avg_width'] * 100:.0f}k")
print(f"Winkler score:              {summary['winkler']:.4f}")
print(f"{'='*50}")

# Verify guarantee
if summary['coverage'] >= 1 - alpha - 0.01:
    print("✓ Coverage guarantee satisfied!")
else:
    print("✗ Coverage slightly below target (finite sample variance)")

# %%
# Visualize Prediction Intervals
# ------------------------------
# Plot prediction intervals for a subset of test samples.

# Sort by true value for visualization
n_show = 100
sort_idx = np.argsort(y_test[:n_show])

fig, ax = plt.subplots(figsize=(12, 6))

x_pos = np.arange(n_show)
y_sorted = y_test[:n_show][sort_idx]
intervals_sorted = intervals[:n_show][sort_idx]

# Plot intervals
ax.fill_between(
    x_pos,
    intervals_sorted[:, 0],
    intervals_sorted[:, 1],
    alpha=0.3,
    color='blue',
    label='Prediction interval'
)

# Plot true values
covered = (y_sorted >= intervals_sorted[:, 0]) & (y_sorted <= intervals_sorted[:, 1])
ax.scatter(
    x_pos[covered],
    y_sorted[covered],
    color='green',
    s=20,
    label='Covered',
    zorder=5
)
ax.scatter(
    x_pos[~covered],
    y_sorted[~covered],
    color='red',
    s=20,
    label='Not covered',
    zorder=5
)

ax.set_xlabel('Sample (sorted by true value)')
ax.set_ylabel('House value ($100k)')
ax.set_title(f'Conformal Prediction Intervals (α={alpha}, Coverage={summary["coverage"]:.1%})')
ax.legend()

plt.tight_layout()
plt.show()

# %%
# Compare Different Alpha Values
# ------------------------------
# See how changing alpha affects coverage and interval width.

alphas = [0.05, 0.10, 0.15, 0.20, 0.25]
results = []

print("\nSensitivity Analysis:")
print("-" * 60)
print(f"{'Alpha':>8s}  {'Target':>10s}  {'Coverage':>10s}  {'Width':>10s}")
print("-" * 60)

for a in alphas:
    cr_temp = ConformalRegressor(model=model, alpha=a)
    cr_temp.calibrate(X_calib_scaled, y_calib)
    intervals_temp = cr_temp.predict_interval(X_test_scaled)

    cov = interval_coverage_score(y_test, intervals_temp)
    width = average_interval_width(intervals_temp)

    results.append({'alpha': a, 'coverage': cov, 'width': width})
    print(f"{a:>8.2f}  {1-a:>10.1%}  {cov:>10.1%}  ${width*100:>8.0f}k")

# %%
# Plot Coverage vs Interval Width Trade-off
# -----------------------------------------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Coverage plot
ax1.plot([r['alpha'] for r in results], [r['coverage'] for r in results],
         'bo-', linewidth=2, markersize=8, label='Empirical')
ax1.plot([r['alpha'] for r in results], [1 - r['alpha'] for r in results],
         'r--', linewidth=2, label='Target (1-α)')
ax1.set_xlabel('Alpha (α)')
ax1.set_ylabel('Coverage')
ax1.set_title('Coverage vs Alpha')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Width plot
ax2.plot([r['alpha'] for r in results], [r['width'] * 100 for r in results],
         'go-', linewidth=2, markersize=8)
ax2.set_xlabel('Alpha (α)')
ax2.set_ylabel('Average Interval Width ($k)')
ax2.set_title('Interval Width vs Alpha')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Summary
# -------
# Key takeaways from this conformal regression example:
#
# 1. **Coverage guarantee holds**: Empirical coverage ≥ 1 - α
# 2. **Trade-off**: Lower α = wider intervals, higher coverage
# 3. **Practical value**: Intervals provide actionable uncertainty quantification
#
# The conformalpy library makes it easy to add prediction intervals with
# coverage guarantees to any sklearn-compatible regression model.

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Dataset:           California Housing")
print(f"Model:             Random Forest")
print(f"Target coverage:   {1-alpha:.0%}")
print(f"Achieved coverage: {summary['coverage']:.1%}")
print(f"Average width:     ${summary['avg_width']*100:.0f}k")
print("="*50)
