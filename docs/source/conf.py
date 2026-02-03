import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
print("### [Sphinx] PROJECT_ROOT =", PROJECT_ROOT)
print("### [Sphinx] listing PROJECT_ROOT:", os.listdir(PROJECT_ROOT))

sys.path.insert(0, PROJECT_ROOT)

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'conformalpy'
copyright = '2025, Antonio Caparrini'
author = 'Antonio Caparrini'
release = '0.3.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",         # Google/NumPy style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]
autosummary_generate = True

templates_path = ['_templates']
exclude_patterns = []

# Suppress warnings for duplicate citations from re-exported functions
suppress_warnings = [
    'ref.citation',    # Suppress duplicate citation warnings
    'ref.footnote',    # Suppress duplicate footnote warnings
]



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Allow both .rst and .md
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

html_theme = "furo"
html_static_path = []  # No custom static files yet

from sphinx_gallery.sorting import ExampleTitleSortKey, ExplicitOrder

sphinx_gallery_conf = {
    # Where your example scripts live (relative to conf.py)
    "examples_dirs": ["../../examples"],
    # Where to put the generated gallery (relative to conf.py)
    "gallery_dirs": ["auto_examples"],

    # Order of subsections in the gallery
    "subsection_order": ExplicitOrder([
        "../../examples/getting_started",
        "../../examples/classification",
        "../../examples/regression",
        "../../examples/timeseries",
        "../../examples/risk_control",
        "../../examples/coverage",
        "../../examples/outcomes",
        "../../examples/pdp",
        "../../examples/operational",
        "../../examples/deep_learning",
        "../../examples/performance",
    ]),

    # Only build files that match this pattern
    "filename_pattern": r"\.py",

    # How to order examples inside sections
    "within_subsection_order": ExampleTitleSortKey,

    # Optional niceties:
    "download_all_examples": False,
    "remove_config_comments": True,
}

