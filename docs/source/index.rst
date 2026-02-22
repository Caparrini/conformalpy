Welcome to conformalpy's documentation!
=======================================

**conformalpy** is a Python library for conformal prediction with support for
classification (binary and multiclass), regression, and a complete operational framework.

**Key Features:**

- **Classification**: ICP, CV+, Mondrian (class-conditional and flexible groups)
- **Regression**: Split conformal, CQR, Normalized, Jackknife+
- **Runtime Alpha**: Change confidence level at prediction time without recalibration
- **Operational Framework**: Outcome categorization, decision rules, cost-benefit analysis
- **Rich Visualization**: Coverage plots, prediction intervals, outcome FCODs
- **sklearn Compatible**: Follows scikit-learn API conventions

.. toctree::
   :maxdepth: 2
   :caption: Part I — Get Started:

   why_conformalpy
   introduction
   quickstart
   choose_method

.. toctree::
   :maxdepth: 2
   :caption: Part II — Core Workflows:

   guide/classification
   guide/regression
   guide/evaluation
   guide/advanced_classification

.. toctree::
   :maxdepth: 2
   :caption: Part III — Unique Features:

   guide/outcomes
   guide/fcod
   guide/explainability
   guide/operational_framework
   guide/fairness

.. toctree::
   :maxdepth: 2
   :caption: Part IV — Advanced Topics:

   guide/timeseries
   guide/risk_control
   guide/deep_learning
   guide/diagnostics

.. toctree::
   :maxdepth: 2
   :caption: Part V — Production & Reference:

   guide/production
   faq
   cheatsheet
   migration
   landscape
   references

.. toctree::
   :maxdepth: 2
   :caption: Examples:

   auto_examples/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference:

   api

.. toctree::
   :maxdepth: 1
   :caption: Developer:

   publishing

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
