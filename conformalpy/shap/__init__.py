"""SHAP dependence plots with class coloring and proportion strips."""

from conformalpy.shap.plots import (
    make_dependence_grid,
    plot_shap_dependence_categorical,
    plot_shap_dependence_numeric,
    plot_signed_importance_by_class,
    plot_signed_importance_heatmap,
)

__all__ = [
    "make_dependence_grid",
    "plot_shap_dependence_categorical",
    "plot_shap_dependence_numeric",
    "plot_signed_importance_by_class",
    "plot_signed_importance_heatmap",
]
