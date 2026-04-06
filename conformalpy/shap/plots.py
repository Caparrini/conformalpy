"""SHAP dependence plots with class-colored scatter and class proportion strips."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


_DEFAULT_CLASS_COLORS: dict[int, str] = {0: "#2ecc71", 1: "#e74c3c"}


def plot_shap_dependence_numeric(
    ax: plt.Axes,
    x_vals: np.ndarray,
    shap_vals: np.ndarray,
    y_true: np.ndarray,
    feature_name: str,
    shap_label: str = "SHAP",
    class_colors: dict[int, str] | None = None,
    show_ols: bool = True,
    show_class_ols: bool = True,
    show_class_proportion: bool = True,
    n_bins: int = 20,
    proportion_ax: plt.Axes | None = None,
) -> None:
    """Plot a SHAP dependence scatter for a numeric feature, colored by class.

    Parameters
    ----------
    ax : plt.Axes
        Main scatter axes.
    x_vals : np.ndarray
        Feature values for each sample.
    shap_vals : np.ndarray
        SHAP values for each sample.
    y_true : np.ndarray
        True class labels for each sample.
    feature_name : str
        Display name of the feature.
    shap_label : str
        Label prefix for the y-axis (e.g. "margin", "P-val class 0").
    class_colors : dict[int, str] or None
        Mapping from class int to hex color. Defaults to {0: red, 1: green}.
    show_ols : bool
        Whether to draw the global OLS trend line.
    show_class_ols : bool
        Whether to draw per-class OLS trend lines.
    show_class_proportion : bool
        Whether to draw the class proportion strip on proportion_ax.
        When False and proportion_ax is provided, the strip axes is hidden.
    n_bins : int
        Number of bins for the proportion strip histogram.
    proportion_ax : plt.Axes or None
        Axes for the proportion strip. Required when show_class_proportion=True.
    """
    if class_colors is None:
        class_colors = _DEFAULT_CLASS_COLORS

    unique_classes = np.unique(y_true)

    for cls in unique_classes:
        cls_mask = y_true == cls
        color = class_colors.get(int(cls), "steelblue")
        ax.scatter(
            x_vals[cls_mask],
            shap_vals[cls_mask],
            color=color,
            alpha=0.5,
            s=20,
            edgecolors="white",
            linewidths=0.3,
            label=f"Class {cls}",
            zorder=3,
        )

    ax.axhline(0, color="gray", lw=0.8, linestyle="--")

    if show_ols:
        x_range = np.linspace(x_vals.min(), x_vals.max(), 200)
        coeffs = np.polyfit(x_vals, shap_vals, 1)
        ax.plot(
            x_range, np.polyval(coeffs, x_range),
            color="gray", lw=1, label="Global OLS", zorder=5,
        )

    if show_class_ols:
        for cls in unique_classes:
            cls_mask = y_true == cls
            if cls_mask.sum() > 1:
                cx, cy = x_vals[cls_mask], shap_vals[cls_mask]
                c_coeffs = np.polyfit(cx, cy, 1)
                cx_range = np.linspace(cx.min(), cx.max(), 200)
                color = class_colors.get(int(cls), "steelblue")
                ax.plot(
                    cx_range, np.polyval(c_coeffs, cx_range),
                    color=color, lw=1.2, linestyle="-", zorder=5,
                )

    ax.set_ylabel(f"SHAP({shap_label}) — {feature_name}")
    ax.set_title(feature_name)
    ax.legend(fontsize=7, loc="best")

    if proportion_ax is not None:
        if show_class_proportion:
            _draw_numeric_proportion_strip(proportion_ax, x_vals, y_true, class_colors, n_bins)
            proportion_ax.set_xlabel(feature_name)
        else:
            proportion_ax.set_visible(False)
            ax.set_xlabel(feature_name)
    else:
        ax.set_xlabel(feature_name)


def plot_shap_dependence_categorical(
    ax: plt.Axes,
    int_codes: np.ndarray,
    shap_vals: np.ndarray,
    y_true: np.ndarray,
    category_labels: list[str],
    feature_name: str,
    shap_label: str = "SHAP",
    class_colors: dict[int, str] | None = None,
    show_class_proportion: bool = True,
    proportion_ax: plt.Axes | None = None,
) -> None:
    """Plot a SHAP dependence scatter for a categorical feature, colored by class.

    Parameters
    ----------
    ax : plt.Axes
        Main scatter axes.
    int_codes : np.ndarray
        Integer codes for each sample's category.
    shap_vals : np.ndarray
        SHAP values for each sample.
    y_true : np.ndarray
        True class labels for each sample.
    category_labels : list[str]
        String labels for each integer code (in code order).
    feature_name : str
        Display name of the feature.
    shap_label : str
        Label prefix for the y-axis.
    class_colors : dict[int, str] or None
        Mapping from class int to hex color. Defaults to {0: red, 1: green}.
    show_class_proportion : bool
        Whether to draw the class proportion strip on proportion_ax.
        When False and proportion_ax is provided, the strip axes is hidden.
    proportion_ax : plt.Axes or None
        Axes for the proportion strip.
    """
    if class_colors is None:
        class_colors = _DEFAULT_CLASS_COLORS

    unique_classes = np.unique(y_true)
    unique_codes = np.arange(len(category_labels))
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.2, 0.2, size=len(int_codes))

    for cls in unique_classes:
        cls_mask = y_true == cls
        color = class_colors.get(int(cls), "steelblue")
        ax.scatter(
            int_codes[cls_mask] + jitter[cls_mask],
            shap_vals[cls_mask],
            alpha=0.5,
            s=15,
            color=color,
            label=f"Class {cls}",
        )

    ax.axhline(0, color="gray", lw=0.8, linestyle="--")
    _set_categorical_tick_labels(ax, unique_codes, category_labels)
    ax.set_ylabel(f"SHAP({shap_label}) — {feature_name}")
    ax.set_title(feature_name)
    ax.legend(fontsize=7, loc="best")

    if proportion_ax is not None:
        if show_class_proportion:
            _draw_categorical_proportion_strip(
                proportion_ax, int_codes, y_true, class_colors, unique_codes,
            )
            proportion_ax.set_xlabel(feature_name)
            _set_categorical_tick_labels(proportion_ax, unique_codes, category_labels)
        else:
            proportion_ax.set_visible(False)
            ax.set_xlabel(feature_name)
    else:
        ax.set_xlabel(feature_name)


def make_dependence_grid(
    n_features: int,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    proportion_height_ratio: float = 0.15,
) -> tuple[plt.Figure, list[tuple[plt.Axes, plt.Axes]]]:
    """Create a figure with scatter + proportion-strip subplot pairs.

    Each subplot cell is split into a main scatter area and a narrow proportion
    strip below it using nested GridSpec.

    Parameters
    ----------
    n_features : int
        Number of feature subplots to create.
    ncols : int
        Number of subplot columns.
    figsize : tuple or None
        Figure size. Defaults to (6 * ncols, 4.5 * nrows).
    proportion_height_ratio : float
        Fraction of each subplot cell height devoted to the proportion strip.

    Returns
    -------
    fig : plt.Figure
    axes_pairs : list of (scatter_ax, proportion_ax) tuples
        One pair per feature, in row-major order.
    """
    nrows = math.ceil(n_features / ncols)

    if figsize is None:
        figsize = (6 * ncols, 4.5 * nrows)

    fig = plt.figure(figsize=figsize)
    outer_gs = GridSpec(nrows, ncols, figure=fig, hspace=0.55, wspace=0.35)

    axes_pairs: list[tuple[plt.Axes, plt.Axes]] = []
    for i in range(n_features):
        row = i // ncols
        col = i % ncols
        inner_gs = outer_gs[row, col].subgridspec(
            2, 1,
            height_ratios=[1 - proportion_height_ratio, proportion_height_ratio],
            hspace=0.04,
        )
        scatter_ax = fig.add_subplot(inner_gs[0])
        prop_ax = fig.add_subplot(inner_gs[1], sharex=scatter_ax)
        scatter_ax.tick_params(axis="x", labelbottom=False)
        axes_pairs.append((scatter_ax, prop_ax))

    return fig, axes_pairs


def _set_categorical_tick_labels(
    ax: plt.Axes,
    codes: np.ndarray,
    labels: list[str],
    fontsize: int = 7,
) -> None:
    """Set tick labels with adaptive rotation to avoid overlap."""
    max_len = max(len(lbl) for lbl in labels)
    n = len(labels)

    if n <= 5 and max_len <= 8:
        rotation, ha = 0, "center"
    elif n <= 10 and max_len <= 12:
        rotation, ha = 45, "right"
    else:
        rotation, ha = 90, "center"

    ax.set_xticks(codes)
    ax.set_xticklabels(labels, rotation=rotation, ha=ha, fontsize=fontsize)


def _draw_numeric_proportion_strip(
    proportion_ax: plt.Axes,
    x_vals: np.ndarray,
    y_true: np.ndarray,
    class_colors: dict[int, str],
    n_bins: int,
) -> None:
    """Draw stacked area class-proportion strip for a numeric feature."""
    color0 = class_colors.get(0, "#2ecc71")
    color1 = class_colors.get(1, "#e74c3c")

    bins = np.linspace(x_vals.min(), x_vals.max(), n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    frac1_arr = np.full(n_bins, np.nan)
    for k in range(n_bins):
        if k < n_bins - 1:
            mask = (x_vals >= bins[k]) & (x_vals < bins[k + 1])
        else:
            mask = (x_vals >= bins[k]) & (x_vals <= bins[k + 1])
        if mask.sum() > 0:
            frac1_arr[k] = float((y_true[mask] == 1).mean())

    # Keep only non-empty bins so the area stays continuous
    valid = ~np.isnan(frac1_arr)
    cx = bin_centers[valid]
    frac1 = frac1_arr[valid]

    proportion_ax.fill_between(cx, 0, frac1, color=color1, alpha=0.35)
    proportion_ax.fill_between(cx, frac1, 1, color=color0, alpha=0.35)

    proportion_ax.set_ylim(0, 1)
    proportion_ax.set_yticks([0, 1])
    proportion_ax.set_yticklabels(["0", "1"], fontsize=5)
    proportion_ax.tick_params(axis="x", length=2)
    proportion_ax.set_ylabel("cls1\nfrac", fontsize=5, labelpad=2)


def _draw_categorical_proportion_strip(
    proportion_ax: plt.Axes,
    int_codes: np.ndarray,
    y_true: np.ndarray,
    class_colors: dict[int, str],
    unique_codes: np.ndarray,
) -> None:
    """Draw stacked bar class-proportion strip for a categorical feature."""
    color0 = class_colors.get(0, "#2ecc71")
    color1 = class_colors.get(1, "#e74c3c")

    for code in unique_codes:
        mask = int_codes == code
        if mask.sum() == 0:
            continue
        frac1 = float((y_true[mask] == 1).mean())
        frac0 = 1.0 - frac1
        proportion_ax.bar(code, frac0, width=0.8, color=color0, alpha=0.35, bottom=0.0)
        proportion_ax.bar(code, frac1, width=0.8, color=color1, alpha=0.35, bottom=frac0)

    proportion_ax.set_ylim(0, 1)
    proportion_ax.set_yticks([0, 1])
    proportion_ax.set_yticklabels(["0", "1"], fontsize=5)
    proportion_ax.tick_params(axis="x", length=2)
    proportion_ax.set_ylabel("cls1\nfrac", fontsize=5, labelpad=2)


def plot_signed_importance_by_class(
    shap_values: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    class_names: dict[int, str] | None = None,
    title: str = "Signed SHAP Importance",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Create a diverging bar chart of signed SHAP importance by class.

    For each feature and each class, shows:
      - Positive bars (right): mean of positive SHAP values for that feature among samples where y == class
      - Negative bars (left): mean of negative SHAP values (stored as negative, shown left of zero)

    Features are sorted by total absolute importance (shared order across subplots).

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values array of shape (n_samples, n_features).
    y : np.ndarray
        True class labels of shape (n_samples,).
    feature_names : list[str]
        Names for each feature.
    class_names : dict[int, str] or None
        Mapping from class int to display name. If None and classes are 0/1,
        uses "Class 0", "Class 1"; otherwise uses "Class k".
    title : str
        Figure title.
    figsize : tuple or None
        Figure size. Defaults to (8, 5) for binary, auto-scaled for multiclass.

    Returns
    -------
    fig : plt.Figure
        The created figure.

    Notes
    -----
    For binary classification with classes 0 and 1:
      - Positive SHAP values: pushes toward that class
      - Negative SHAP values: pulls away from that class

    For multiclass (k > 2), this still shows signed importance but uses generic class names.
    """
    if shap_values.ndim == 3:
        shap_values = np.squeeze(shap_values, axis=-1)

    classes = np.unique(y)
    n_classes = len(classes)

    # Determine number of features from shap_values shape
    n_features = shap_values.shape[1]

    # Sort features by overall absolute importance (shared order across subplots)
    overall_importance = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(-overall_importance)
    sorted_features = [feature_names[i] for i in sorted_idx]

    # Determine number of columns (2 per row for readability, or 4 if classes <= 2)
    if n_classes <= 2:
        ncols = 2
        nrows = math.ceil(n_classes / ncols)
    else:
        ncols = math.ceil(math.sqrt(n_classes))
        nrows = math.ceil(n_classes / ncols)

    if figsize is None:
        base_w, base_h = 6, 4
        # Adjust width for more columns
        figsize = (base_w * ncols, base_h * nrows)

    fig, axes_arr = plt.subplots(nrows, ncols, figsize=figsize)
    # Handle different subplot configurations
    if nrows == 1 and ncols == 1:
        axes = axes_arr
    elif nrows == 1:
        axes = np.array(axes_arr).reshape(1, ncols)
    elif ncols == 1:
        axes = axes_arr.reshape(nrows, 1)
    else:
        axes = axes_arr

    # Determine class colors and default labels
    _default_cls_colors: dict[int, str] = {0: "#2ecc71", 1: "#e74c3c"}
    if class_names is None and n_classes == 2:
        class_colors = _default_cls_colors
        class_names = {0: "approved", 1: "default"}
    elif class_names is None:
        class_colors = {cls: "steelblue" for cls in classes}
        class_names = {cls: f"Class {cls}" for cls in classes}
    else:
        # Use provided class_names
        class_colors = {cls: "steelblue" for cls in classes}

    # Draw subplots only where we have data
    for row in range(nrows):
        for col in range(ncols):
            cls_idx = row * ncols + col
            if cls_idx >= n_classes:
                axes[row, col].axis("off")
                continue

            ax = axes[row, col]
            class_label = class_names.get(classes[cls_idx], f"Class {classes[cls_idx]}")
            cls_shap_vals = shap_values[y == classes[cls_idx]]

            # Compute per-feature mean SHAP (signed, no absolute value)
            mean_shap = cls_shap_vals.mean(axis=0)

            y_positions = list(range(n_features))
            vals = [mean_shap[j] for j in sorted_idx[::-1]]
            labels = [feature_names[j] for j in sorted_idx[::-1]]

            ax.barh(
                y_positions,
                vals,
                height=0.7,
                color=["#2ecc71" if v >= 0 else "#e74c3c" for v in vals],
                alpha=0.75,
            )
            ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Mean SHAP value")
            ax.set_title(f"Signed Importance — {class_label}")

    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout()
    return fig


def plot_signed_importance_heatmap(
    shap_values: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    class_names: dict[int, str] | None = None,
    title: str = "Per-Class Feature Importance",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Create a per-class feature importance heatmap.

    Shows mean absolute SHAP value per feature per class as a (n_features, n_classes) heatmap.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values array of shape (n_samples, n_features).
    y : np.ndarray
        True class labels of shape (n_samples,).
    feature_names : list[str]
        Names for each feature (rows of the heatmap).
    class_names : dict[int, str] | None
        Mapping from class int to display name.
    title : str
        Figure title.
    figsize : tuple or None
        Figure size. Auto-scaled if None.

    Returns
    -------
    fig : plt.Figure
        The created figure.
    """
    import seaborn as sns

    if shap_values.ndim == 3:
        shap_values = np.squeeze(shap_values, axis=-1)

    classes = np.unique(y)
    n_classes = len(classes)

    if class_names is None:
        class_names = {int(cls): f"Class {cls}" for cls in classes}

    # Build matrix: rows = features, columns = classes
    heatmap_matrix = np.column_stack([
        np.abs(shap_values[y == cls]).mean(axis=0) for cls in classes
    ])  # shape (n_features, n_classes)

    col_labels = [class_names.get(int(cls), f"Class {cls}") for cls in classes]

    if figsize is None:
        figsize = (max(4, n_classes * 2), max(4, len(feature_names) * 0.5))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        heatmap_matrix,
        ax=ax,
        xticklabels=col_labels,
        yticklabels=feature_names,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
    )
    ax.set_xlabel("Class")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    return fig