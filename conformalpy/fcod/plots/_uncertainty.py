"""Uncertainty zones FCOD plot.

This module provides decision zone visualization based on outcome FCODs.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from conformalpy.plots._layout import get_or_create_axes
from conformalpy.plots._outcomes_taxonomy import OUTCOME_COLORS

ZONE_COLORS = {
    "safe": "#2ecc71",
    "uncertain": "#f39c12",
    "problematic": "#e74c3c",
}


def plot_uncertainty_zones(
    fcod_result: dict,
    *,
    ax: plt.Axes | None = None,
    safe_threshold: float = 0.7,
    uncertain_threshold: float = 0.3,
    colors: dict[str, str] | None = None,
    xlabel: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Visualize decision zones based on outcome FCODs.

    Shows regions where the model is confident (high SC), uncertain
    (high TS0+TS1), or problematic (high SI).

    Parameters
    ----------
    fcod_result : dict
        Result from compute_fcod with CI.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    safe_threshold : float, default=0.7
        SC proportion above which region is considered "safe".
    uncertain_threshold : float, default=0.3
        TS0+TS1 proportion above which region is "uncertain".
    colors : dict, optional
        Colors for zones: {"safe": ..., "uncertain": ..., "problematic": ...}
    xlabel : str, optional
        X-axis label.
    title : str, optional
        Plot title.
    figsize : tuple of float, optional
        Figure size.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    Raises
    ------
    ValueError
        If safe_threshold < uncertain_threshold.
    """
    if safe_threshold < uncertain_threshold:
        raise ValueError(
            f"safe_threshold ({safe_threshold}) must be >= uncertain_threshold ({uncertain_threshold})"
        )

    if figsize is None:
        figsize = (10, 4)

    fig, ax_main = get_or_create_axes(ax, figsize)

    if colors is None:
        colors = ZONE_COLORS

    grid = np.asarray(fcod_result["grid"])
    sc = np.asarray(fcod_result["SC"])
    si = np.asarray(fcod_result["SI"])

    if "TS" in fcod_result:
        ts = np.asarray(fcod_result["TS"])
        ts_label = "TS"
    elif "TS0" in fcod_result:
        ts = np.asarray(fcod_result["TS0"]) + np.asarray(fcod_result["TS1"])
        ts_label = "TS (0+1)"
    else:
        ts = np.asarray(fcod_result.get("MC", np.zeros_like(sc))) + np.asarray(
            fcod_result.get("MU", np.zeros_like(sc))
        )
        ts_label = "MC + MU"

    safe_mask = sc >= safe_threshold
    uncertain_mask = ts >= uncertain_threshold
    problematic_mask = si >= 0.1

    ax_main.fill_between(
        grid, 0, 1, where=safe_mask, color=colors["safe"], alpha=0.3, label="Safe zone"
    )
    ax_main.fill_between(
        grid,
        0,
        1,
        where=uncertain_mask & ~safe_mask,
        color=colors["uncertain"],
        alpha=0.3,
        label="Uncertain zone",
    )
    ax_main.fill_between(
        grid,
        0,
        1,
        where=problematic_mask & ~safe_mask & ~uncertain_mask,
        color=colors["problematic"],
        alpha=0.3,
        label="Problematic zone",
    )

    ax_main.plot(grid, sc, color=OUTCOME_COLORS["SC"], linewidth=2, label="SC")
    ax_main.plot(grid, si, color=OUTCOME_COLORS["SI"], linewidth=2, label="SI")
    ax_main.plot(grid, ts, color="#3498db", linewidth=2, linestyle="--", label=ts_label)

    if xlabel is None:
        xlabel = fcod_result.get("feature_name", "Feature Value")
    ax_main.set_xlabel(xlabel)
    ax_main.set_ylabel("Proportion")

    if title is None:
        feature_name = fcod_result.get("feature_name", "Feature")
        title = f"Decision Zones: {feature_name}"
    ax_main.set_title(title)

    ax_main.set_ylim(0, 1)
    ax_main.legend(loc="upper right", ncol=2)
    ax_main.grid(True, alpha=0.3)

    return fig, ax_main
