Conformal Prediction Library Landscape
======================================

.. Last updated: 2025-01

This page compares **conformalpy** with other open-source Python libraries for
conformal prediction. It also highlights state-of-the-art papers that are not
yet implemented in any library.

Use this as a reference when choosing a library for your project or when
identifying research implementation opportunities.

.. contents:: On this page
   :local:
   :depth: 2

Libraries Compared
------------------

.. list-table::
   :header-rows: 1
   :widths: 15 15 50 20

   * - Library
     - Ecosystem
     - Focus
     - Status
   * - **conformalpy**
     - scikit-learn
     - Tabular ML with operational decision framework
     - Active
   * - `MAPIE <https://github.com/scikit-learn-contrib/MAPIE>`_
     - scikit-learn-contrib
     - Broad method coverage, multi-label, risk control
     - Active
   * - `Crepes <https://github.com/henrikbostrom/crepes>`_
     - scikit-learn
     - Conformal Predictive Systems, lightweight
     - Active
   * - `nonconformist <https://github.com/donlnz/nonconformist>`_
     - scikit-learn
     - Reference implementation of ICP/ACP
     - Maintenance
   * - `TorchCP <https://github.com/ml-stat-Sustech/TorchCP>`_
     - PyTorch
     - Deep learning, GNN, LLM, CP-aware training
     - Active
   * - `PUNCC <https://github.com/deel-ai/puncc>`_
     - scikit-learn / PyTorch
     - Anomaly detection, object detection
     - Active
   * - `ConformaSight <https://github.com/rabia174/ConformaSight>`_
     - scikit-learn
     - Explainability of conformal predictors
     - Niche

Feature Comparison Matrix
-------------------------

Classification Methods
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Method
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - Split Conformal (ICP)
     - Yes
     - Yes
     - Yes
     - Yes
     - Yes
     - Yes
   * - Mondrian CP (class-conditional)
     - Yes
     - Yes
     - Yes
     - Yes
     - \-
     - \-
   * - Flexible Mondrian (arbitrary groups)
     - Yes
     - Yes
     - Yes
     - \-
     - \-
     - \-
   * - CV+ (cross-validation)
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - Yes
   * - Jackknife+
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - Clustered CP (many classes)
     - Yes
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - Weighted CP (covariate shift)
     - Yes
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - Bootstrap Aggregated CP
     - \-
     - \-
     - \-
     - \-
     - \-
     - Yes

Classification Nonconformity Scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Score
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - LAC (1 - p_true)
     - Yes
     - Yes
     - \-
     - Yes
     - Yes
     - Yes
   * - APS (cumulative sorted)
     - Yes
     - Yes
     - \-
     - Yes
     - Yes
     - \-
   * - RAPS (regularized APS)
     - Yes
     - Yes
     - \-
     - Yes
     - Yes
     - \-
   * - SAPS (sorted adaptive)
     - Yes
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - Top-K
     - \-
     - Yes
     - \-
     - Yes
     - \-
     - \-
   * - Margin
     - \-
     - \-
     - \-
     - Yes
     - \-
     - Yes

Regression Methods
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Method
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - Split Conformal
     - Yes
     - Yes
     - Yes
     - Yes
     - Yes
     - Yes
   * - CQR (quantile regression)
     - Yes
     - Yes
     - \-
     - Yes
     - Yes
     - \-
   * - Normalized Conformal
     - Yes
     - \-
     - Yes
     - \-
     - Yes
     - Yes
   * - Jackknife+
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - CV+
     - \-
     - Yes
     - \-
     - \-
     - Yes
     - \-
   * - Jackknife+-after-Bootstrap
     - \-
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - Multi-output Regression
     - Yes
     - \-
     - \-
     - \-
     - \-
     - \-
   * - Conformal Predictive Distributions
     - Yes
     - Yes
     - Yes
     - \-
     - \-
     - \-

Time Series & Online Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Method
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - ACI (adaptive conformal)
     - Yes
     - Yes
     - \-
     - Yes
     - \-
     - \-
   * - EnbPI (ensemble batch)
     - \-
     - Yes
     - \-
     - Yes
     - Yes
     - \-
   * - Semi-online calibration
     - \-
     - \-
     - Yes
     - \-
     - \-
     - \-

Advanced Methods
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Method
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - Conformal Risk Control
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - Group Fairness (Equalized Coverage)
     - Yes
     - \-
     - \-
     - \-
     - \-
     - \-
   * - Multi-label (RCPS/LTT)
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - Exchangeability Testing
     - Yes
     - \-
     - Yes
     - \-
     - \-
     - \-
   * - Conformal Anomaly Detection
     - \-
     - \-
     - \-
     - \-
     - Yes
     - \-
   * - CP-aware Training (ConfTR)
     - \-
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - GNN Conformal (DAPS, SNAPS)
     - \-
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - LLM Conformal
     - \-
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - Object Detection CP
     - \-
     - \-
     - \-
     - \-
     - Yes
     - \-
   * - Semantic Segmentation CP
     - \-
     - Yes
     - \-
     - \-
     - \-
     - \-

Infrastructure & Tooling
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10

   * - Feature
     - conformalpy
     - MAPIE
     - Crepes
     - TorchCP
     - PUNCC
     - nonconformist
   * - scikit-learn API
     - Yes
     - Yes
     - Yes
     - \-
     - Yes
     - Yes
   * - PyTorch native
     - \-
     - \-
     - \-
     - Yes
     - Partial
     - \-
   * - Deep learning wrappers
     - Yes
     - \-
     - \-
     - Native
     - Yes
     - \-
   * - GPU acceleration
     - Yes
     - \-
     - \-
     - Yes
     - \-
     - \-
   * - Runtime alpha (no recalibration)
     - Yes
     - Yes
     - \-
     - \-
     - \-
     - \-
   * - Model persistence (save/load)
     - Yes
     - \-
     - \-
     - \-
     - \-
     - \-
   * - Calibration metrics (ECE)
     - \-
     - Yes
     - \-
     - \-
     - \-
     - \-

Unique to conformalpy
---------------------

The following capabilities are **not available in any other conformal prediction
library**:

Operational Decision Framework
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A complete pipeline from prediction sets to actionable decisions, designed for
production deployment in domains like P2P lending:

- **Zone classification**: Safe / Uncertain / Problematic / Empty zones based
  on prediction set composition
- **Decision rules**: Configurable approve / reject / review logic with the
  ``DecisionFramework`` engine
- **Cost-benefit analysis**: ``compute_expected_cost``, ``find_optimal_threshold``,
  and ``automation_accuracy_tradeoff``
- **CP value analysis**: Compare CP-augmented workflows against fully automated
  baselines with ``compute_cp_value_analysis`` and ``compute_breakeven_accuracy``

Outcome Categorization
~~~~~~~~~~~~~~~~~~~~~~

A systematic taxonomy of conformal prediction results for binary and multiclass
classification:

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Outcome
     - Definition
     - Operational meaning
   * - **SC**
     - Single prediction, correct
     - Safe to automate
   * - **SI**
     - Single prediction, incorrect
     - Failure mode requiring audit
   * - **TS0 / TS1**
     - Two-set (uncertain), stratified by true label
     - Route to manual review
   * - **Empty**
     - No class meets threshold
     - Edge case

Includes ``si_error_analysis``, ``singleton_confusion_matrix``, and vectorized
categorization for large datasets.

Partial Dependence Plots for Conformal Outcomes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Feature-level explanations of how conformal set composition varies across input
features:

- ``compute_outcome_pdp`` and ``compute_outcome_pdp_smoothed`` for individual
  and publication-ready PDPs
- ``compute_interaction_pdp`` for 2D feature interactions
- ``bootstrap_pdp_ci`` and ``pointwise_binomial_ci`` for confidence intervals
- Stacked area charts, model comparison plots, and uncertainty zone
  visualizations

Comprehensive Evaluation Suite
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Over 20 metrics organized by purpose:

- **Marginal**: ``coverage_score``, ``average_set_size``, ``efficiency_score``
- **Class-conditional**: ``class_conditional_coverage``, ``worst_class_coverage``,
  ``coverage_gap``
- **Set composition**: ``one_class_correct_score``, ``two_class_sets_score``,
  ``empty_sets_score``
- **Selective prediction**: ``compute_accuracy_coverage_curve``
- **Regression**: ``interval_coverage_score``, ``average_interval_width``,
  ``winkler_score``
- **Reports**: ``classification_coverage_report``, ``regression_summary``

When to Use Which Library
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Use case
     - Recommended library
   * - Tabular ML with operational decisions
     - **conformalpy** -- outcome categorization, decision rules, cost analysis
   * - Broadest method coverage (sklearn)
     - **MAPIE** -- most regression variants, multi-label, risk control
   * - Full predictive distributions (CDFs)
     - **Crepes** -- best CPS support, difficulty estimation
   * - Deep learning (PyTorch)
     - **TorchCP** -- CP-aware training, GNN, LLM support
   * - Anomaly / object detection
     - **PUNCC** -- SplitCAD, SplitBoxWise
   * - Explaining CP predictions
     - **ConformaSight** -- feature importance for conformal metrics
   * - Many-class classification (K > 20)
     - **conformalpy** or **TorchCP** -- Clustered CP
   * - Covariate shift
     - **conformalpy** or **TorchCP** -- Weighted CP
   * - Multi-output regression
     - **conformalpy** -- only sklearn-compatible option

SOTA Papers Not Yet Implemented in Any Library
----------------------------------------------

The following recent papers present methods that are **not available in any
Python library** as of early 2025. They represent opportunities for future
implementation.

High Priority (Tabular / General)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Paper
     - Venue
     - Why it matters
   * - Conformal Prediction with Conditional Guarantees
       (Gibbs & Cherian)
     - NeurIPS 2023
     - Multivalid CP with group-conditional and threshold-conditional
       coverage. Directly relevant to fairness.
   * - Boosted Conformal Prediction Intervals
     - NeurIPS 2024
     - Gradient boosting to optimize conformity scores for better
       conditional coverage.
   * - Kandinsky Conformal Prediction
     - 2024
     - Unifying framework for weighted, conditional, and Mondrian CP.
   * - Conformalized Survival Analysis
     - JMLR 2024
     - Conformal intervals for right-censored data (loan default timing,
       medical events).
   * - Conformal Fairness Framework
     - 2024
     - Equitable coverage across protected groups without requiring group
       membership at inference.

Medium Priority (Time Series / Online)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Paper
     - Venue
     - Why it matters
   * - CP for Time-series with Change Points (CPTC)
     - NeurIPS 2025
     - Integrates change-point detection with online CP.
   * - Copula CP for Multi-step Time Series (CopulaCPTS)
     - ICLR 2024
     - Joint uncertainty over future timesteps via copulas.
   * - Distribution-informed Online CP
     - 2024
     - Tighter prediction sets using distributional information.
   * - Conformal Online Model Aggregation (COMA)
     - 2024
     - Aggregates sets from multiple models with regret bounds.

Specialized (Deep Learning / Distributed)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Paper
     - Venue
     - Why it matters
   * - Verifiably Robust CP (VRCP)
     - NeurIPS 2024
     - Coverage guarantees under adversarial perturbations.
   * - CP for Continual Learning
     - ICML 2025
     - Uncertainty quantification for models that learn continuously.
   * - One-shot Federated CP
     - 2024
     - Quantile-of-quantiles estimator for federated settings.
   * - Strategic Conformal Prediction
     - AISTATS 2025
     - Robust CP under adversarial/strategic data manipulation.
   * - Conformal LLM Reasoning with Coherent Factuality
     - ICLR 2025
     - CP on deducibility graphs for LLM reasoning chains.

.. note::

   This page is maintained alongside development. When a new feature is
   implemented, update the comparison tables and move the corresponding paper
   from "Not Yet Implemented" to the feature matrix.
