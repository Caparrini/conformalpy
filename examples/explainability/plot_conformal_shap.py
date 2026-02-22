"""
Explaining Conformal Predictions with SHAP
============================================

This example demonstrates how to explain conformal predictions using SHAP
values applied to conformal p-values, following Johansson et al. (2025).

The key insight: conformal p-values are computed independently per class and
do not sum to 1, so SHAP explanations of p-values carry richer information
than SHAP explanations of model probabilities.
"""

# %%
# Setup
# -----
# Generate synthetic binary classification data with named features,
# train a pipeline, and calibrate a conformal classifier.

import warnings

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conformalpy.classifier import ConformalClassifier
from conformalpy.explainability import (
    ConformalPValueFunction,
    derive_confidence_shap,
    derive_margin_shap,
)
from conformalpy.nonconformity.classification import lac_nonconformity

warnings.filterwarnings("ignore", message="X has feature names")

# Generate data with informative feature names
X, y = make_classification(
    n_samples=600,
    n_features=5,
    n_informative=3,
    n_redundant=1,
    n_clusters_per_class=1,
    random_state=42,
)
feature_names = ["income", "debt_ratio", "credit_age", "n_accounts", "noise"]

# Split into train / calibration / test
X_train_cal, X_test, y_train_cal, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
X_train, X_cal, y_train, y_cal = train_test_split(X_train_cal, y_train_cal, test_size=0.33, random_state=42)

# Train a simple pipeline
pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
pipeline.fit(X_train, y_train)

# Create and calibrate conformal classifier
conf_clf = ConformalClassifier(
    model=pipeline,
    nonconformity_function=lac_nonconformity,
)
conf_clf.calibrate(X_cal, y_cal)

# %%
# Compute SHAP Values for Conformal P-Values
# -------------------------------------------
# Wrap the conformal pipeline and create a KernelExplainer.

pv_func = ConformalPValueFunction(conf_clf, feature_names=feature_names)

# Use a small background set for speed
background = shap.kmeans(X_train, 30)
explainer = shap.KernelExplainer(pv_func, background)

# Explain a subset of test instances
n_explain = 20
X_explain = X_test[:n_explain]
y_explain = y_test[:n_explain]

# shap_values shape: (n_samples, n_features, n_outputs)
shap_values_3d = explainer.shap_values(X_explain)

# Extract per-class SHAP values: (n_samples, n_features)
shap_class0 = shap_values_3d[:, :, 0]
shap_class1 = shap_values_3d[:, :, 1]

# %%
# P-Values Are Not Probabilities
# --------------------------------
# The SHAP baselines (expected values) for conformal p-values do not sum to 1,
# confirming that these are genuinely conformal p-value explanations.

p_values = conf_clf.predict_p_values(X_explain)

print(f"SHAP base value class 0: {explainer.expected_value[0]:.4f}")
print(f"SHAP base value class 1: {explainer.expected_value[1]:.4f}")
print(f"Sum of base values:      {sum(explainer.expected_value):.4f}")
print("  (would be 1.0 for probabilities)")

# %%
# SHAP values for different classes are NOT negations
mean_abs_class0 = np.mean(np.abs(shap_class0), axis=0)
mean_abs_class1 = np.mean(np.abs(shap_class1), axis=0)

fig, ax = plt.subplots(figsize=(8, 4))
x_pos = np.arange(len(feature_names))
width = 0.35
ax.bar(x_pos - width / 2, mean_abs_class0, width, label="Class 0 p-value")
ax.bar(x_pos + width / 2, mean_abs_class1, width, label="Class 1 p-value")
ax.set_xticks(x_pos)
ax.set_xticklabels(feature_names, rotation=15)
ax.set_ylabel("Mean |SHAP value|")
ax.set_title("Per-Class P-Value SHAP (not negations of each other)")
ax.legend()
plt.tight_layout()
plt.show()

# %%
# Margin SHAP
# -----------
# Derive margin SHAP values: which features drive the gap between
# true-class and false-class p-value evidence.

# For each sample, select SHAP values of the true and false class
shap_p_true = np.where(y_explain[:, None] == 1, shap_class1, shap_class0)
shap_p_false = np.where(y_explain[:, None] == 1, shap_class0, shap_class1)

margin_shap = derive_margin_shap(shap_p_true, shap_p_false)

# Compare with 2 * SHAP(p_true) — they differ for conformal p-values
double_p_true = 2 * shap_p_true
max_diff = np.max(np.abs(margin_shap - double_p_true))
print(f"Max |margin_SHAP - 2*p_true_SHAP|: {max_diff:.6f}")
print("  (would be 0.0 if p-values were probabilities)")

# %%
# Visualize margin SHAP
mean_margin = np.mean(margin_shap, axis=0)
colors = ["#2ca02c" if v > 0 else "#d62728" for v in mean_margin]

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(feature_names, mean_margin, color=colors)
ax.set_xlabel("Mean Margin SHAP Value")
ax.set_title("Margin SHAP: Reliability Drivers (+) vs Risk Drivers (−)")
ax.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()

# %%
# Confidence SHAP
# ----------------
# Which features affect prediction set size (confidence = 1 − p_second).

# derive_confidence_shap expects a list of arrays, one per class
shap_per_class = [shap_class0, shap_class1]
confidence_shap = derive_confidence_shap(shap_per_class, p_values)

mean_conf = np.mean(confidence_shap, axis=0)

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(feature_names, mean_conf, color="#1f77b4")
ax.set_xlabel("Mean Confidence SHAP Value")
ax.set_title("Confidence SHAP: Effect on Prediction Set Size")
ax.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()
