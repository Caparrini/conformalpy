.. _guide_outcomes:

Understanding Prediction Outcomes
===================================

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

See the :ref:`sphx_glr_auto_examples_decision_framework_plot_outcome_distribution.py`
example for visualizing outcome distributions.
