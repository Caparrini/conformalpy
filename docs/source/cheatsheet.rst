.. _cheatsheet:

Cheatsheet
===========

Quick reference for the 10 most common conformal prediction tasks.

1. Basic Classification
------------------------

.. code-block:: python

   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   cc = ConformalClassifier(model=model, alpha=0.10, nonconformity_function=lac_nonconformity)
   cc.calibrate(X_cal, y_cal)
   prediction_sets = cc.predict(X_test)

:ref:`Full guide <guide_classification>`

2. Basic Regression
--------------------

.. code-block:: python

   from conformalpy.regressor import ConformalRegressor

   cr = ConformalRegressor(model=model, alpha=0.10)
   cr.calibrate(X_cal, y_cal)
   intervals = cr.predict_interval(X_test)

:ref:`Full guide <guide_regression>`

3. Check Coverage
------------------

.. code-block:: python

   from conformalpy.evaluation import coverage_score, classification_coverage_report

   print(f"Coverage: {coverage_score(prediction_sets, y_test):.1%}")
   print(classification_coverage_report(prediction_sets, y_test))

:ref:`Full guide <guide_evaluation>`

4. Categorize Outcomes
-----------------------

.. code-block:: python

   from conformalpy.outcomes import categorize_outcomes, outcome_summary

   outcomes = categorize_outcomes(prediction_sets, y_test)
   summary = outcome_summary(prediction_sets, y_test)

:ref:`Full guide <guide_outcomes>`

5. Classify Zones
------------------

.. code-block:: python

   from conformalpy.framework import classify_zones, zone_summary

   zones = classify_zones(prediction_sets, y_test)
   summary = zone_summary(prediction_sets, y_test)

:ref:`Full guide <guide_operational_framework>`

6. Runtime Alpha
-----------------

.. code-block:: python

   cc.calibrate(X_cal, y_cal)  # Calibrate once
   sets_95 = cc.predict(X_test, alpha=0.05)
   sets_90 = cc.predict(X_test, alpha=0.10)
   sets_80 = cc.predict(X_test, alpha=0.20)

:ref:`Full guide <guide_advanced_classification>`

7. Per-Group Coverage (Mondrian)
---------------------------------

.. code-block:: python

   cc.calibrate(X_cal, y_cal, groups=groups_cal)
   pred_sets = cc.predict(X_test, groups=groups_test)

:ref:`Full guide <guide_fairness>`

8. Adaptive Intervals (CQR)
-----------------------------

.. code-block:: python

   from conformalpy.regressor import CQR

   cqr = CQR(model_lower=model_lo, model_upper=model_hi, alpha=0.10)
   cqr.calibrate(X_cal, y_cal)
   intervals = cqr.predict_interval(X_test)

:ref:`Full guide <guide_regression>`

9. Save and Load
-----------------

.. code-block:: python

   from conformalpy import save_conformal_model, load_conformal_model

   save_conformal_model(cc, "model.pkl")
   loaded = load_conformal_model("model.pkl")

:ref:`Full guide <guide_production>`

10. Cost-Benefit Analysis
--------------------------

.. code-block:: python

   from conformalpy.framework import CostMatrix, compute_cp_value_analysis

   costs = CostMatrix(
       true_negative_cost=0, true_positive_cost=0,
       false_negative_cost=1000, false_positive_cost=100,
       manual_review_cost=50
   )
   analysis = compute_cp_value_analysis(prediction_sets, y_test, y_pred, costs)

:ref:`Full guide <guide_operational_framework>`
