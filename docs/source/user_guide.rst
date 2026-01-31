User Guide
==========

This guide explains the key concepts and modules in conformalpy.

.. contents:: Table of Contents
   :local:
   :depth: 2

Understanding Conformal Prediction
----------------------------------

The Coverage Guarantee
~~~~~~~~~~~~~~~~~~~~~~

Conformal prediction provides a **finite-sample coverage guarantee**:

.. math::

   P(Y_{test} \in C(X_{test})) \geq 1 - \alpha

This means: if you set ``alpha=0.10``, the prediction set will contain the
true label at least 90% of the time, regardless of the underlying distribution.

Inductive Conformal Prediction (ICP)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conformalpy uses the **split conformal** (ICP) approach:

1. **Train** a base classifier on training data
2. **Calibrate** nonconformity scores on held-out calibration data
3. **Predict** by including all classes with score below the threshold

The calibration step computes a threshold ``q`` such that ``1-α`` of
calibration samples have nonconformity scores below ``q``.

Nonconformity Functions
~~~~~~~~~~~~~~~~~~~~~~~

conformalpy provides three nonconformity functions:

**LAC (default)**

.. code-block:: python

   from conformalpy.nonconformity.classification import lac_nonconformity

The LAC (Least Ambiguous Classifier) score uses ``1 - p_y`` where ``p_y``
is the probability of the true class. Produces the smallest prediction sets
on average for well-calibrated models. Note: In binary classification,
LAC is equivalent to the Hinge score.

**APS (Adaptive Prediction Sets)**

.. code-block:: python

   from conformalpy.nonconformity.classification import aps_nonconformity

Cumulative probability approach that tends to produce smaller sets
when the model is confident.

**RAPS (Regularized APS)**

.. code-block:: python

   from conformalpy.nonconformity.classification import raps_nonconformity

APS with regularization to further reduce set sizes. Useful when
you want to minimize two-sets at the cost of slightly lower coverage.

Outcome Categorization
----------------------

The Five Outcomes
~~~~~~~~~~~~~~~~~

For binary classification, every prediction falls into one of five categories:

.. list-table::
   :header-rows: 1
   :widths: 15 25 30 30

   * - Outcome
     - Condition
     - Meaning
     - Action
   * - **SC**
     - Singleton, correct
     - Confident AND right
     - Safe to automate
   * - **SI**
     - Singleton, incorrect
     - Confident BUT wrong
     - Failure mode
   * - **TS0**
     - Two-set, true=0
     - Uncertain, actual was 0
     - Manual review
   * - **TS1**
     - Two-set, true=1
     - Uncertain, actual was 1
     - Manual review
   * - **Empty**
     - Empty set
     - No class passed threshold
     - Edge case

Using Outcomes
~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.outcomes import (
       categorize_outcomes,
       outcome_summary,
       outcome_proportions,
   )

   # Categorize each prediction
   outcomes = categorize_outcomes(prediction_sets, y_test)
   # Returns: ['SC', 'TS1', 'SI', 'SC', ...]

   # Get summary statistics
   summary = outcome_summary(prediction_sets, y_test)
   print(f"Coverage: {summary['coverage']:.1%}")
   print(f"Confidence rate: {summary['confidence_rate']:.1%}")

Singleton Confusion Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~

For singleton (confident) predictions, analyze the confusion matrix:

.. code-block:: python

   from conformalpy.outcomes import singleton_confusion_matrix

   cm = singleton_confusion_matrix(prediction_sets, y_test)
   # Returns TN, FP, FN, TP for singleton predictions only

This shows: among the predictions you would automate, how many are correct?

Operational Framework
---------------------

Zone Classification
~~~~~~~~~~~~~~~~~~~

Classify samples into operational zones based on outcomes:

- **Safe Zone**: SC predictions (automate with confidence)
- **Uncertain Zone**: TS predictions (need manual review)
- **Problematic Zone**: SI predictions (model failures)

.. code-block:: python

   from conformalpy.framework import classify_zones, zone_summary

   zones = classify_zones(prediction_sets, y_test)
   summary = zone_summary(prediction_sets, y_test)

Cost-Benefit Analysis
~~~~~~~~~~~~~~~~~~~~~

Quantify the value of using conformal prediction:

.. code-block:: python

   from conformalpy.framework import CostMatrix, compute_cp_value_analysis

   costs = CostMatrix(
       true_negative_cost=0,      # Correctly approved good loan
       true_positive_cost=0,      # Correctly rejected default
       false_negative_cost=1000,  # Approved a defaulter (BAD)
       false_positive_cost=100,   # Rejected a good borrower
       manual_review_cost=50,     # Cost to manually review
   )

   analysis = compute_cp_value_analysis(
       prediction_sets, y_test, y_pred, costs,
       human_accuracy=0.85
   )

   print(f"Cost savings: ${analysis['delta_cost']:,.0f}")
   print(f"Breakeven accuracy: {analysis['breakeven_accuracy']:.1%}")

The analysis compares:

1. **Baseline**: Full automation using point predictions
2. **CP + Perfect Review**: CP with human reviewers who are 100% accurate
3. **CP + Realistic Review**: CP with realistic human accuracy

Accuracy-Coverage Curve
~~~~~~~~~~~~~~~~~~~~~~~

Visualize the trade-off between automation and accuracy:

.. code-block:: python

   from conformalpy.evaluation import (
       compute_accuracy_coverage_curve,
       plot_accuracy_coverage_curve,
   )

   curve = compute_accuracy_coverage_curve(
       conf_clf, X_cal, y_cal, X_test, y_test,
       alpha_range=(0.01, 0.30),
   )

   fig, ax = plot_accuracy_coverage_curve(curve)

- **Coverage**: Proportion of singleton predictions (automation rate)
- **Accuracy**: Correctness among singletons only

Partial Dependence Plots
------------------------

Outcome PDPs show how outcome proportions vary with features:

.. code-block:: python

   from conformalpy.pdp import (
       compute_outcome_pdp_smoothed,
       plot_stacked_outcome_pdp,
   )

   pdp = compute_outcome_pdp_smoothed(
       feature_values,
       prediction_sets,
       y_test,
       n_grid=50,
       percentile_range=(5, 95),  # Trim sparse extremes
   )

   fig, ax = plt.subplots()
   plot_stacked_outcome_pdp(pdp, ax=ax)

**Key insight**: PDPs reveal feature ranges where:

- Model is consistently confident (high SC)
- Model is uncertain (high TS)
- Model is dangerously overconfident (high SI)

Grid Trimming
~~~~~~~~~~~~~

Use ``percentile_range`` to focus on data-rich regions:

.. code-block:: python

   # Full range (may be noisy at extremes)
   pdp_full = compute_outcome_pdp_smoothed(feature, pred_sets, y_test)

   # Trimmed to 5th-95th percentile (more stable)
   pdp_trimmed = compute_outcome_pdp_smoothed(
       feature, pred_sets, y_test,
       percentile_range=(5, 95)
   )

Evaluation Metrics
------------------

Coverage Metrics
~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.evaluation import (
       coverage_score,              # Marginal coverage
       class_conditional_coverage,  # Per-class coverage
       worst_class_coverage,        # Minimum class coverage
       coverage_gap,                # Max - min coverage
   )

   # Marginal coverage (should be ≥ 1-α)
   cov = coverage_score(prediction_sets, y_test)

   # Per-class coverage (for Mondrian fairness)
   class_cov = class_conditional_coverage(prediction_sets, y_test)

Set Size Metrics
~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.evaluation import (
       average_set_size,
       one_class_correct_score,   # SC rate
       one_class_incorrect_score, # SI rate
       two_class_sets_score,      # TS rate
       empty_sets_score,          # Empty rate
   )

Coverage Report
~~~~~~~~~~~~~~~

Generate a sklearn-style text report:

.. code-block:: python

   from conformalpy.evaluation import classification_coverage_report

   print(classification_coverage_report(prediction_sets, y_test))

Output::

                 coverage   n_samples   deviation

        class 0      0.92       280       +0.02
        class 1      0.88       120       -0.02

      macro avg      0.90       400       +0.00
   weighted avg      0.91       400       +0.01
       marginal      0.91       400       +0.01

   target: 0.90   worst class: 0.88

Mondrian Conformal Prediction
-----------------------------

For class-conditional coverage guarantees, use Mondrian mode:

.. code-block:: python

   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,
       nonconformity_function=lac_nonconformity,
       mondrian=True,  # Enable per-class calibration
   )

This ensures coverage is maintained for each class separately,
which is important for imbalanced datasets.
