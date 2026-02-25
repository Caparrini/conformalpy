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

project = "conformalpy"
copyright = "2025, Antonio Caparrini"
author = "Antonio Caparrini"
release = "0.3.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Google/NumPy style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
autosummary_generate = True

# Mock imports for optional dependencies (torch, tensorflow, mlflow, cupy)
# This allows documentation to build without these packages installed
autodoc_mock_imports = [
    "torch",
    "tensorflow",
    "keras",
    "mlflow",
    "cupy",
    "shap",
]

templates_path = ["_templates"]
exclude_patterns = [
    "readme_link.md",  # Exclude standalone readme link from toctree warning
]

# Suppress warnings for duplicate citations, re-exported functions, and duplicate autodoc
suppress_warnings = [
    "ref.citation",  # Suppress duplicate citation warnings
    "ref.footnote",  # Suppress duplicate footnote warnings
    "ref.python",  # Suppress ambiguous cross-reference warnings (re-exported classes)
    "ref.term",  # Suppress missing glossary term warnings (from sklearn docstrings)
    "ref.ref",  # Suppress undefined label warnings (from sklearn metadata_routing)
    "config.cache",  # Suppress unpickleable config warning (sphinx_gallery)
    "autodoc",  # Suppress duplicate object description warnings
]

# Also suppress docutils warnings about duplicate target names in references
nitpicky = False  # Don't be too strict about references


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
    "subsection_order": ExplicitOrder(
        [
            "../../examples/quickstart",
            "../../examples/classification",
            "../../examples/regression",
            "../../examples/decision_framework",
            "../../examples/fairness",
            "../../examples/advanced_methods",
            "../../examples/visualization",
            "../../examples/explainability",
            "../../examples/deep_learning",
            "../../examples/performance",
            "../../examples/production",
        ]
    ),
    # Only build files that match this pattern
    "filename_pattern": r"\.py",
    # How to order examples inside sections
    "within_subsection_order": ExampleTitleSortKey,
    # Optional niceties:
    "download_all_examples": False,
    "remove_config_comments": True,
}
