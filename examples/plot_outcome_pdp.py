"""
Partial Dependence Plots for Outcomes
=====================================

This example demonstrates how to create Partial Dependence Plots (PDPs)
showing how outcome proportions vary across feature values.

Unlike traditional PDPs that show expected predictions, these PDPs show
the proportion of each conformal outcome (SC, SI, TS0, TS1) as a function
of feature values, with bootstrap confidence intervals.

The smoothed PDP computation ensures that outcome proportions sum to 1.0
at every grid point, making stacked area plots interpretable.
"""

# %%
# Setup
# -----
# Create synthetic data with a clear feature-outcome relationship.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from conformalpy.classifier import ConformalClassifier
from conformalpy.nonconformity.classification import hinge_nonconformity
from conformalpy.pdp import (
    compute_outcome_pdp,
    compute_pdp_with_ci,
    plot_outcome_pdp,
    plot_stacked_outcome_pdp,
    plot_multi_feature_pdp,
    compute_multi_feature_pdp,
)

# Generate synthetic data
np.random.seed(42)
X, y = make_classification(
    n_samples=3000,
    n_features=5,
    n_informative=3,
    n_classes=2,
    weights=[0.6, 0.4],
    random_state=42,
)
feature_names = ["Feature_A", "Feature_B", "Feature_C", "Feature_D", "Feature_E"]

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Train model
model = GradientBoostingClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Conformal classifier
conf_clf = ConformalClassifier(
    model=model,
    alpha=0.10,
    nonconformity_function=hinge_nonconformity,
)
conf_clf.calibrate(X_cal, y_cal)

# Get prediction sets
prediction_sets = conf_clf.predict(X_test)

print(f"Test samples: {len(y_test)}")
print(f"Base model accuracy: {model.score(X_test, y_test):.3f}")

# %%
# Basic PDP Computation
# ---------------------
# Compute how outcomes vary with a single feature.

feature_idx = 0
feature_values = X_test[:, feature_idx]

pdp = compute_outcome_pdp(
    feature_values,
    prediction_sets,
    y_test,
    n_grid=30,
    method="binned"
)

print(f"Grid shape: {pdp['grid'].shape}")
print(f"SC range: [{pdp['SC'].min():.2f}, {pdp['SC'].max():.2f}]")

# %%
# Plot PDP with Confidence Intervals
# ----------------------------------
# Bootstrap confidence intervals show uncertainty in the estimates.

pdp_ci = compute_pdp_with_ci(
    feature_values,
    prediction_sets,
    y_test,
    n_bootstrap=100,
    n_grid=30,
    confidence_level=0.95,
)

fig, ax = plt.subplots(figsize=(10, 6))
plot_outcome_pdp(
    pdp_ci,
    ax=ax,
    show_ci=True,
    xlabel=feature_names[feature_idx],
    title=f"Outcome PDP: {feature_names[feature_idx]}",
)
plt.show()

# %%
# Stacked Area Plot
# -----------------
# Show how the full outcome distribution changes across the feature range.

fig, ax = plt.subplots(figsize=(10, 5))
plot_stacked_outcome_pdp(
    pdp_ci,
    ax=ax,
    xlabel=feature_names[feature_idx],
    title=f"Outcome Distribution: {feature_names[feature_idx]}",
)
plt.show()

# %%
# Multi-Feature PDPs
# ------------------
# Compute and plot PDPs for multiple features at once.

# Compute PDPs for all features
pdps = compute_multi_feature_pdp(
    X_test,
    feature_names,
    prediction_sets,
    y_test,
    n_grid=25,
    method="smoothed",
)

# Plot grid
fig = plot_multi_feature_pdp(
    pdps,
    outcomes=["SC", "SI", "TS0", "TS1"],
    n_cols=3,
    show_ci=False,  # No CI for quick visualization
    figsize_per_plot=(4, 3),
)
plt.suptitle("Outcome PDPs for All Features", y=1.02)
plt.show()

# %%
# Comparing Outcomes
# ------------------
# Focus on SC (confident correct) vs TS (uncertain) to identify
# feature regions where the model is reliable vs uncertain.

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot SC (confidence)
ax1 = axes[0]
for name, pdp in pdps.items():
    ax1.plot(pdp['grid'], pdp['SC'], label=name, linewidth=2)
ax1.set_xlabel("Feature Value (standardized)")
ax1.set_ylabel("SC Proportion")
ax1.set_title("Where is the model confident and correct?")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot TS (uncertainty)
ax2 = axes[1]
for name, pdp in pdps.items():
    ts = pdp['TS0'] + pdp['TS1']
    ax2.plot(pdp['grid'], ts, label=name, linewidth=2)
ax2.set_xlabel("Feature Value (standardized)")
ax2.set_ylabel("TS Proportion (TS0 + TS1)")
ax2.set_title("Where is the model uncertain?")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Feature Importance via PDP Variance
# -----------------------------------
# Features with high PDP variance are more influential on outcomes.

variances = {}
for name, pdp in pdps.items():
    variances[name] = {
        "SC_var": np.var(pdp['SC']),
        "TS_var": np.var(pdp['TS0'] + pdp['TS1']),
    }

print("Feature Importance (PDP Variance):")
print("-" * 40)
for name, var in sorted(variances.items(), key=lambda x: x[1]['SC_var'], reverse=True):
    print(f"{name}: SC var={var['SC_var']:.4f}, TS var={var['TS_var']:.4f}")

# %%
# Grid Trimming with Percentile Range
# -----------------------------------
# Feature extremes often have sparse data, leading to noisy estimates.
# Use ``percentile_range`` to focus on the data-rich region.

from conformalpy.pdp import compute_outcome_pdp_smoothed

# Full range (default)
pdp_full = compute_outcome_pdp_smoothed(
    feature_values, prediction_sets, y_test, n_grid=50
)

# Trimmed to 5th-95th percentile
pdp_trimmed = compute_outcome_pdp_smoothed(
    feature_values, prediction_sets, y_test, n_grid=50,
    percentile_range=(5, 95)
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Full range plot
ax1 = axes[0]
plot_stacked_outcome_pdp(pdp_full, ax=ax1, xlabel=feature_names[feature_idx])
ax1.set_title(f"Full Range: {feature_names[feature_idx]}")

# Trimmed plot
ax2 = axes[1]
plot_stacked_outcome_pdp(pdp_trimmed, ax=ax2, xlabel=feature_names[feature_idx])
ax2.set_title(f"5th-95th Percentile: {feature_names[feature_idx]}")

plt.tight_layout()
plt.show()

print(f"Full range: [{pdp_full['grid'].min():.2f}, {pdp_full['grid'].max():.2f}]")
print(f"Trimmed range: [{pdp_trimmed['grid'].min():.2f}, {pdp_trimmed['grid'].max():.2f}]")

# %%
# Data Density Visualization
# --------------------------
# PDPs can be misleading in regions with sparse data. Adding density
# visualization helps readers identify unreliable regions.
#
# Two options are available:
#
# - **Histogram**: Marginal histogram below the PDP showing data distribution
# - **Rug plot**: Vertical marks on the x-axis showing individual observations

# Histogram density (default)
fig_main, fig_density = plot_outcome_pdp(
    pdp_ci,
    show_density=True,
    density_type="histogram",
    feature_values=feature_values,
    xlabel=feature_names[feature_idx],
    title=f"PDP with Density Histogram: {feature_names[feature_idx]}",
)
plt.tight_layout()
plt.show()

# Rug plot density
fig, ax = plt.subplots(figsize=(10, 6))
plot_outcome_pdp(
    pdp_ci,
    ax=ax,
    show_density=True,
    density_type="rug",
    feature_values=feature_values,
    xlabel=feature_names[feature_idx],
    title=f"PDP with Rug Plot: {feature_names[feature_idx]}",
)
plt.show()

# Stacked area with density
fig_main, fig_density = plot_stacked_outcome_pdp(
    pdp_ci,
    show_density=True,
    density_type="histogram",
    feature_values=feature_values,
    xlabel=feature_names[feature_idx],
    title=f"Stacked PDP with Density: {feature_names[feature_idx]}",
)
plt.tight_layout()
plt.show()

# %%
# Interpretation
# --------------
# Key insights from outcome PDPs:
#
# - **Flat SC curve**: Model confidence is stable across feature range
# - **Rising SC curve**: Model becomes more reliable at higher values
# - **High TS region**: Feature range where model is uncertain
# - **SI spikes**: Dangerous regions where model is confidently wrong
# - **Low density regions**: PDP estimates may be unreliable
#
# Operational implications:
#
# - Identify feature ranges for automatic vs manual decisions
# - Detect regions needing more training data
# - Compare model behavior across features
# - Use density visualization to avoid over-interpreting sparse regions
