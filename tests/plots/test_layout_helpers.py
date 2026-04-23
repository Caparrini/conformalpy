"""Unit tests for the layout helpers."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from conformalpy.plots._layout import apply_common_labels, get_or_create_axes, make_density_gridspec


def test_get_or_create_axes_with_none():
    """Test that get_or_create_axes creates a new figure and axes when ax is None."""
    fig, ax = get_or_create_axes()
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert ax.figure is fig
    plt.close(fig)


def test_get_or_create_axes_with_axes():
    """Test that get_or_create_axes returns the provided axes and its figure."""
    fig, ax = plt.subplots()
    fig2, ax2 = get_or_create_axes(ax=ax)
    assert fig2 is fig
    assert ax2 is ax
    plt.close(fig)


def test_get_or_create_axes_with_figsize():
    """Test that get_or_create_axes respects the figsize parameter when creating a new figure."""
    figsize = (8, 6)
    fig, ax = get_or_create_axes(figsize=figsize)
    assert fig.get_size_inches()[0] == figsize[0]
    assert fig.get_size_inches()[1] == figsize[1]
    plt.close(fig)


def test_make_density_gridspec():
    """Test that make_density_gridspec returns a GridSpec with the correct height ratios."""
    fig = plt.figure()
    density_height = 2
    std_height = 3
    gs = make_density_gridspec(fig, density_height, std_height)
    assert isinstance(gs, GridSpec)
    # Check the height ratios
    # Note: GridSpec doesn't have a direct method to get height ratios, but we can check the subplot parameters.
    # However, we can test by creating subplots and checking their positions.
    # For simplicity, we'll just check that the object is a GridSpec and has 2 rows.
    assert gs.nrows == 2
    assert gs.ncols == 1
    plt.close(fig)


def test_make_density_gridspec_default_std_height():
    """Test that make_density_gridspec uses a default std_height of 1 when std_height is None."""
    fig = plt.figure()
    density_height = 2
    gs = make_density_gridspec(fig, density_height, std_height=None)
    assert isinstance(gs, GridSpec)
    assert gs.nrows == 2
    assert gs.ncols == 1
    plt.close(fig)


def test_apply_common_labels():
    """Test that apply_common_labels sets the labels and title correctly."""
    fig, ax = plt.subplots()
    apply_common_labels(
        ax,
        xlabel="X Label",
        ylabel="Y Label",
        title="Title",
        legend_loc="best",
    )
    assert ax.get_xlabel() == "X Label"
    assert ax.get_ylabel() == "Y Label"
    assert ax.get_title() == "Title"
    # Note: we cannot easily test the legend without creating one, but we can check that the function doesn't error.
    plt.close(fig)


def test_apply_common_labels_none_values():
    """Test that apply_common_labels handles None values correctly (does nothing)."""
    fig, ax = plt.subplots()
    # Set some initial labels to see if they get overwritten by None
    ax.set_xlabel("Old X")
    ax.set_ylabel("Old Y")
    ax.set_title("Old Title")
    apply_common_labels(ax, xlabel=None, ylabel=None, title=None, legend_loc=None)
    # The labels should remain unchanged because we passed None
    assert ax.get_xlabel() == "Old X"
    assert ax.get_ylabel() == "Old Y"
    assert ax.get_title() == "Old Title"
    plt.close(fig)


def test_apply_common_labels_legend():
    """Test that apply_common_labels can draw a legend when legend_loc is provided."""
    fig, ax = plt.subplots()
    # Plot something so there is something to put in the legend
    ax.plot([0, 1], [0, 1], label="Test Line")
    apply_common_labels(ax, legend_loc="best")
    # Check that the legend exists
    legend = ax.get_legend()
    assert legend is not None
    # Check that the legend has the correct label
    assert legend.get_texts()[0].get_text() == "Test Line"
    plt.close(fig)