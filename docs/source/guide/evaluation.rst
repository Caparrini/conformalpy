.. _guide_evaluation:

Evaluation Metrics and Reports
===============================

Coverage Metrics
~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.evaluation import (
       coverage_score,              # Marginal coverage
       class_conditional_coverage,  # Per-class coverage
       worst_class_coverage,        # Minimum class coverage
       coverage_gap,                # Max - min coverage
   )

   # Marginal coverage (should be >= 1-alpha)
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

For regression evaluation metrics, see :ref:`guide_regression`.
