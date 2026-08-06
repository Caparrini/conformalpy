"""
Explainability utilities for conformal prediction.

This module provides wrapper functions that expose the conformal prediction
pipeline as callable functions suitable for use with SHAP's KernelExplainer.
Instead of training surrogate models and explaining the surrogates, these
wrappers allow direct explanation of the actual conformal pipeline
(Johansson et al., 2025).

The key idea: wrap ``x -> model.predict_proba -> nonconformity scores -> p-values``
as a single callable, then pass it to ``shap.KernelExplainer``. Margin and
confidence SHAP values are derived from per-class p-value SHAP values by
linearity of Shapley values.

References
----------
Caparrini, A., Ariza-Garzón, M.-J., & Arroyo, J. (2026). Explaining Conformal
Prediction: Diagnosing Reliability through Feature-Conditioned Outcomes and
p-Value Margins. COPA, PMLR 329.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from conformalpy.classifier import ConformalClassifier


class ConformalPValueFunction:
    """Wrap a ConformalClassifier's p-value computation as a callable.

    This is intended for use with ``shap.KernelExplainer``. The callable
    accepts a 2-D numpy array and returns p-values for all classes.

    Parameters
    ----------
    conf_clf : ConformalClassifier
        A calibrated conformal classifier.
    feature_names : list[str]
        Column names expected by the underlying sklearn pipeline.

    Examples
    --------
    >>> func = ConformalPValueFunction(conf_clf, feature_names=X_train.columns.tolist())
    >>> explainer = shap.KernelExplainer(func, X_background)
    >>> shap_values = explainer.shap_values(X_explain)
    """

    def __init__(
        self,
        conf_clf: ConformalClassifier,
        feature_names: list[str],
    ) -> None:
        self.conf_clf = conf_clf
        self.feature_names = feature_names

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Compute p-values for the given input array.

        Parameters
        ----------
        X : np.ndarray
            Input features of shape ``(n_samples, n_features)``.

        Returns
        -------
        np.ndarray
            P-values of shape ``(n_samples, n_classes)``.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        df = pd.DataFrame(X, columns=self.feature_names)
        return self.conf_clf.predict_p_values(df)


class NumericOnlyPValueFunction:
    """Wrap p-value computation for a subset of numeric features.

    Categorical features are fixed at reference values (modes from the
    training data). Only numeric features vary, which makes the wrapper
    suitable for ``shap.KernelExplainer`` with a small number of features.

    Parameters
    ----------
    conf_clf : ConformalClassifier
        A calibrated conformal classifier.
    numeric_cols : list[str]
        Names of the numeric features that will be varied.
    all_feature_names : list[str]
        All column names expected by the underlying pipeline.
    reference_values : dict[str, object]
        Fixed values for non-numeric features (typically mode of training data).

    Examples
    --------
    >>> ref = {col: X_train[col].mode()[0] for col in categorical_cols}
    >>> func = NumericOnlyPValueFunction(conf_clf, numeric_cols, all_cols, ref)
    >>> explainer = shap.KernelExplainer(func, X_background_numeric)
    """

    def __init__(
        self,
        conf_clf: ConformalClassifier,
        numeric_cols: list[str],
        all_feature_names: list[str],
        reference_values: dict[str, object],
    ) -> None:
        self.conf_clf = conf_clf
        self.numeric_cols = numeric_cols
        self.all_feature_names = all_feature_names
        self.reference_values = reference_values

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Compute p-values from numeric features only.

        Parameters
        ----------
        X : np.ndarray
            Numeric features of shape ``(n_samples, len(numeric_cols))``.

        Returns
        -------
        np.ndarray
            P-values of shape ``(n_samples, n_classes)``.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n_samples = X.shape[0]

        # Build full DataFrame with reference values for non-numeric columns
        data = {
            col: [self.reference_values[col]] * n_samples
            for col in self.all_feature_names
            if col not in self.numeric_cols
        }
        for i, col in enumerate(self.numeric_cols):
            data[col] = X[:, i]

        df = pd.DataFrame(data, columns=self.all_feature_names)
        return self.conf_clf.predict_p_values(df)


def derive_margin_shap(
    shap_p_true: np.ndarray,
    shap_p_false: np.ndarray,
) -> np.ndarray:
    """Derive SHAP values for margin of correctness from p-value SHAP values.

    Margin = p_true - p_false. By linearity of Shapley values:
    SHAP(margin)_j = SHAP(p_true)_j - SHAP(p_false)_j

    Works for both binary and multiclass settings:

    - **Binary**: ``shap_p_false`` is the single competing class's SHAP values
      (shape ``(n_samples, n_features)``).
    - **Multiclass**: ``shap_p_false`` should be the strongest competitor's SHAP
      values, extracted per-sample from the 3-D array using `select_class_shap`.

    Parameters
    ----------
    shap_p_true : np.ndarray
        SHAP values for p-value of the true class, shape ``(n_samples, n_features)``.
    shap_p_false : np.ndarray
        SHAP values for p-value of the competing class, shape ``(n_samples, n_features)``.
        For multiclass, use `select_class_shap` to build this array by selecting
        the strongest competitor per sample from the 3-D SHAP array.

    Returns
    -------
    np.ndarray
        SHAP values for margin, shape ``(n_samples, n_features)``.
    """
    return shap_p_true - shap_p_false


def select_class_shap(
    shap_values: np.ndarray,
    class_indices: np.ndarray,
) -> np.ndarray:
    """Select per-sample SHAP values for given class indices.

    Converts a 3-D SHAP array to 2-D by picking, for each sample i,
    the slice ``shap_values[i, :, class_indices[i]]``.

    Parameters
    ----------
    shap_values : np.ndarray
        3-D array of shape ``(n_samples, n_features, n_classes)``.
    class_indices : np.ndarray
        Class index for each sample, shape ``(n_samples,)``.

    Returns
    -------
    np.ndarray
        2-D array of shape ``(n_samples, n_features)``.
    """
    return shap_values[np.arange(shap_values.shape[0]), :, class_indices]


def derive_confidence_shap(
    shap_p_values: list[np.ndarray],
    p_values: np.ndarray,
) -> np.ndarray:
    """Derive SHAP values for confidence from per-class p-value SHAP values.

    Confidence = 1 - p_second_largest, where ``p_second_largest`` is the
    p-value of the strongest competing class (second-highest p-value across
    all classes). By linearity of Shapley values:

    SHAP(confidence)_j = -SHAP(p_second_largest)_j

    Works for both binary and multiclass settings:

    - **Binary** (K=2): the second-largest p-value is the minimum, so this
      reduces to ``confidence = 1 - min(p_0, p_1)``.
    - **Multiclass** (K>2): the second-largest p-value is the highest p-value
      among all non-predicted classes; the formula is the same.

    Parameters
    ----------
    shap_p_values : list[np.ndarray]
        List of SHAP value arrays, one per class. Each has shape
        ``(n_samples, n_features)``.
    p_values : np.ndarray
        Actual p-values of shape ``(n_samples, n_classes)``.

    Returns
    -------
    np.ndarray
        SHAP values for confidence, shape ``(n_samples, n_features)``.
    """
    n_samples, n_features = shap_p_values[0].shape
    n_classes = len(shap_p_values)

    if n_classes < 2:
        raise ValueError("derive_confidence_shap requires at least 2 classes.")

    # For each sample, find the class with the second largest p-value
    second_class = np.argsort(p_values, axis=1)[:, -2]  # shape (n_samples,)

    result = np.zeros((n_samples, n_features))
    for i in range(n_samples):
        result[i] = -shap_p_values[second_class[i]][i]

    return result


def derive_margin_shap_multiclass(
    shap_per_class: list[np.ndarray],
    p_values: np.ndarray,
    y_true: np.ndarray,
) -> np.ndarray:
    """Derive SHAP values for margin in multiclass setting.

    Margin = p_true - p_best_false, where p_best_false is the highest
    p-value among non-true classes. By linearity of Shapley values:
    SHAP(margin)_j = SHAP(p_true)_j - SHAP(p_best_false)_j

    Parameters
    ----------
    shap_per_class : list[np.ndarray]
        SHAP values per class, each of shape (n_samples, n_features).
    p_values : np.ndarray
        Actual p-values, shape (n_samples, n_classes).
    y_true : np.ndarray
        True class indices, shape (n_samples,).

    Returns
    -------
    np.ndarray
        SHAP values for margin, shape (n_samples, n_features).
    """
    n_samples, n_features = shap_per_class[0].shape
    result = np.zeros((n_samples, n_features))
    for i in range(n_samples):
        k = int(y_true[i])
        p_other = p_values[i].copy()
        p_other[k] = -np.inf
        best_false = int(np.argmax(p_other))
        result[i] = shap_per_class[k][i] - shap_per_class[best_false][i]
    return result
