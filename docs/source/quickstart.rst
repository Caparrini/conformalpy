Quickstart Guide
================

This guide walks through a complete conformal prediction workflow,
from training a model to making operational decisions.

Setup
-----

.. code-block:: python

   import numpy as np
   from sklearn.datasets import make_classification
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import train_test_split

   # Generate example data
   X, y = make_classification(
       n_samples=2000, n_features=10, n_informative=5,
       n_classes=2, weights=[0.7, 0.3], random_state=42
   )

   # Split: train / calibration / test
   X_train, X_temp, y_train, y_temp = train_test_split(
       X, y, test_size=0.4, random_state=42
   )
   X_cal, X_test, y_cal, y_test = train_test_split(
       X_temp, y_temp, test_size=0.5, random_state=42
   )

Step 1: Train Base Model
------------------------

Train any sklearn classifier as your base model:

.. code-block:: python

   model = LogisticRegression(random_state=42, max_iter=1000)
   model.fit(X_train, y_train)

   print(f"Base model accuracy: {model.score(X_test, y_test):.1%}")

Step 2: Create Conformal Classifier
-----------------------------------

Wrap the model in a ``ConformalClassifier``:

.. code-block:: python

   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,  # Target 90% coverage
       nonconformity_function=lac_nonconformity,
   )

Step 3: Calibrate
-----------------

Calibrate using held-out data (not used for training):

.. code-block:: python

   conf_clf.calibrate(X_cal, y_cal)

Step 4: Make Predictions
------------------------

Get prediction sets instead of point predictions:

.. code-block:: python

   prediction_sets = conf_clf.predict(X_test)

   # Example outputs:
   # {0}     - Confident prediction: class 0
   # {1}     - Confident prediction: class 1
   # {0, 1}  - Uncertain: could be either class

Step 5: Evaluate Coverage
-------------------------

Verify the coverage guarantee:

.. code-block:: python

   from conformalpy.evaluation import (
       coverage_score,
       average_set_size,
       classification_coverage_report,
   )

   print(f"Coverage: {coverage_score(prediction_sets, y_test):.1%}")
   print(f"Avg set size: {average_set_size(prediction_sets):.2f}")

   # Detailed report
   print(classification_coverage_report(prediction_sets, y_test))

Step 6: Analyze Outcomes
------------------------

Categorize predictions into operational outcomes:

.. code-block:: python

   from conformalpy.outcomes import outcome_summary

   summary = outcome_summary(prediction_sets, y_test)

   print(f"SC (confident + correct): {summary['counts']['SC']}")
   print(f"SI (confident + wrong): {summary['counts']['SI']}")
   print(f"TS (uncertain): {summary['counts']['TS0'] + summary['counts']['TS1']}")
   print(f"Accuracy when confident: {summary['accuracy_when_confident']:.1%}")

Step 7: Make Operational Decisions
----------------------------------

Use the framework for production decisions:

.. code-block:: python

   from conformalpy.framework import (
       CostMatrix,
       compute_cp_value_analysis,
   )

   # Define costs (e.g., for loan decisions)
   costs = CostMatrix(
       false_negative_cost=1000,  # Approved a defaulter
       false_positive_cost=100,   # Rejected a good borrower
       manual_review_cost=50,
   )

   # Get point predictions for baseline
   y_pred = model.predict(X_test)

   # Compare CP vs baseline
   analysis = compute_cp_value_analysis(
       prediction_sets, y_test, y_pred, costs,
       human_accuracy=0.85
   )

   print(f"Baseline cost: ${analysis['baseline'].total_cost:,.0f}")
   print(f"CP cost: ${analysis['realistic_review'].total_cost:,.0f}")
   print(f"Savings: ${analysis['delta_cost']:,.0f}")

Step 8: Visualize with PDPs
---------------------------

See how outcomes vary across features:

.. code-block:: python

   from conformalpy.pdp import compute_outcome_pdp_smoothed, plot_stacked_outcome_pdp
   import matplotlib.pyplot as plt

   pdp = compute_outcome_pdp_smoothed(
       X_test[:, 0],  # First feature
       prediction_sets,
       y_test,
       n_grid=50,
       percentile_range=(5, 95),  # Avoid sparse extremes
   )

   fig, ax = plt.subplots()
   plot_stacked_outcome_pdp(pdp, ax=ax, xlabel="Feature 0")
   plt.show()

Regression Quickstart
---------------------

For regression tasks, use ``ConformalRegressor``:

.. code-block:: python

   from sklearn.datasets import fetch_california_housing
   from sklearn.ensemble import GradientBoostingRegressor
   from conformalpy.regressor import ConformalRegressor
   from conformalpy.evaluation import interval_coverage_score, average_interval_width

   # Load data
   X, y = fetch_california_housing(return_X_y=True)
   X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4)
   X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5)

   # Train model
   model = GradientBoostingRegressor(n_estimators=100)
   model.fit(X_train, y_train)

   # Create and calibrate conformal regressor
   conf_reg = ConformalRegressor(model=model, alpha=0.10)
   conf_reg.calibrate(X_cal, y_cal)

   # Get prediction intervals
   intervals = conf_reg.predict_interval(X_test)

   # Evaluate
   print(f"Coverage: {interval_coverage_score(intervals, y_test):.1%}")
   print(f"Avg width: {average_interval_width(intervals):.2f}")

   # Runtime alpha: multiple confidence levels
   intervals_multi = conf_reg.predict_interval(X_test, alpha=[0.05, 0.10, 0.20])
   # Shape: (n_samples, 2, 3) for 3 alpha values

Next Steps
----------

- See the :doc:`auto_examples/index` for more detailed examples
- Read the :doc:`user_guide` for in-depth documentation
- Check the API reference for complete function documentation
