.. _guide_production:

Production Deployment
======================

Model Persistence
-----------------

Save and load calibrated conformal models for production deployment:

Saving Models
~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy import save_conformal_model

   # After calibrating your model
   cc.calibrate(X_calib, y_calib)

   # Save for later use
   save_conformal_model(cc, "models/my_conformal_model.pkl")

Loading Models
~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy import load_conformal_model

   # Load in production
   loaded_model = load_conformal_model("models/my_conformal_model.pkl")

   # Make predictions
   pred_sets = loaded_model.predict(X_new)

**What's saved:**

- Base model (with all fitted parameters)
- Calibration state (``qhat_``, ``calibration_scores_``, etc.)
- Configuration (alpha, nonconformity function, etc.)

**Works with all conformal predictors:**

- ConformalClassifier
- ConformalRegressor
- CVPlusClassifier
- JackknifePlusRegressor
- CQR
- NormalizedConformalRegressor
- AdaptiveConformalClassifier
- AdaptiveConformalRegressor

Deployment Checklist
--------------------

Before deploying a conformal model to production, verify:

1. **Coverage on held-out data**: Confirm empirical coverage meets target
2. **Exchangeability**: Run diagnostics to check calibration/production data similarity (see :ref:`guide_diagnostics`)
3. **Monitoring**: Set up coverage monitoring in production to detect drift
4. **Recalibration strategy**: Plan when and how to recalibrate (e.g., weekly, on drift detection)
5. **Fallback behavior**: Define what happens when prediction sets are empty or too large

Runtime Alpha in Production
---------------------------

Use runtime alpha to serve multiple confidence levels from a single calibrated model:

.. code-block:: python

   # Calibrate once at deployment
   cc.calibrate(X_calib, y_calib)

   # Serve different confidence levels per request
   conservative = cc.predict(X_new, alpha=0.05)  # 95% coverage
   standard = cc.predict(X_new, alpha=0.10)       # 90% coverage
   exploratory = cc.predict(X_new, alpha=0.20)    # 80% coverage

This avoids maintaining multiple calibrated models for different coverage targets.

Verbose Logging
---------------

All conformal estimators support a ``verbose`` parameter for logging progress:

.. code-block:: python

   from conformalpy.classifier import ConformalClassifier

   # Enable verbose output
   cc = ConformalClassifier(model, alpha=0.1, verbose=2)
   cc.calibrate(X_calib, y_calib)
   # [conformalpy.ConformalClassifier] Calibrating on 10000 samples, alpha=0.1
   # [conformalpy.ConformalClassifier] qhat=0.8234, score_mean=0.4521, score_std=0.2103

**Verbosity levels:**

+-------+--------------------------------------------------+
| Level | Output                                           |
+=======+==================================================+
| 0     | Silent (default)                                 |
+-------+--------------------------------------------------+
| 1     | Key events: calibration/prediction start/end     |
+-------+--------------------------------------------------+
| 2     | Statistics: qhat, score distributions, set sizes |
+-------+--------------------------------------------------+
| 3+    | Debug: per-class breakdowns, timing              |
+-------+--------------------------------------------------+

MLflow Integration
------------------

conformalpy provides optional MLflow integration for experiment tracking.
Install with:

.. code-block:: bash

   pip install conformalpy[mlflow]

Basic Usage
~~~~~~~~~~~

Use the ``ConformalMLflowCallback`` to automatically log metrics to MLflow:

.. code-block:: python

   import mlflow
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.integrations.mlflow import ConformalMLflowCallback
   from conformalpy.nonconformity.classification import lac_nonconformity

   mlflow.set_experiment("conformal_credit_scoring")

   with mlflow.start_run():
       # Create classifier with MLflow callback
       callback = ConformalMLflowCallback()
       cc = ConformalClassifier(
           model=model,
           alpha=0.1,
           nonconformity_function=lac_nonconformity,
           callbacks=[callback],
       )

       # Calibration automatically logs params and metrics
       cc.calibrate(X_calib, y_calib)

       # Prediction logs set size statistics
       pred_sets = cc.predict(X_test)

**Logged parameters:**

- ``alpha``: Significance level
- ``mondrian``: Whether Mondrian CP is used
- ``nonconformity_function``: Name of the score function

**Logged metrics:**

- ``qhat``: Calibrated quantile threshold
- ``calib_n_samples``: Number of calibration samples
- ``score_mean``, ``score_std``: Nonconformity score statistics
- ``avg_set_size``, ``singleton_rate``, ``empty_rate``: Prediction statistics
- ``coverage``: Empirical coverage (if y_true provided)

Custom Prefix
~~~~~~~~~~~~~

Use prefix to track multiple models in the same run:

.. code-block:: python

   with mlflow.start_run():
       # Track two models with different alphas
       cb_90 = ConformalMLflowCallback(prefix="alpha90_")
       cb_95 = ConformalMLflowCallback(prefix="alpha95_")

       cc_90 = ConformalClassifier(model, alpha=0.10, callbacks=[cb_90], ...)
       cc_95 = ConformalClassifier(model, alpha=0.05, callbacks=[cb_95], ...)

       cc_90.calibrate(X_calib, y_calib)
       cc_95.calibrate(X_calib, y_calib)
       # Logs: alpha90_qhat, alpha95_qhat, etc.

Manual Logging
~~~~~~~~~~~~~~

For more control, use the standalone logging functions:

.. code-block:: python

   from conformalpy.integrations.mlflow import log_calibration, log_prediction

   with mlflow.start_run():
       cc.calibrate(X_calib, y_calib)
       log_calibration(cc, cc._calibration_scores, prefix="train_")

       pred_sets = cc.predict(X_test)
       log_prediction(pred_sets, y_test, prefix="test_")

Works with mlflow.autolog()
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Since conformalpy estimators follow sklearn conventions with ``get_params()``/``set_params()``,
they work with MLflow's autolog:

.. code-block:: python

   mlflow.sklearn.autolog()  # Captures sklearn-compatible estimators

   cc = ConformalClassifier(model, alpha=0.1, ...)
   cc.calibrate(X_calib, y_calib)
   # MLflow captures all parameters via get_params()

Regression Example
~~~~~~~~~~~~~~~~~~

MLflow integration also works with regression:

.. code-block:: python

   from conformalpy.regressor import ConformalRegressor
   from conformalpy.integrations.mlflow import ConformalMLflowCallback

   with mlflow.start_run():
       callback = ConformalMLflowCallback()
       cr = ConformalRegressor(
           model=model,
           alpha=0.1,
           callbacks=[callback],
       )

       cr.calibrate(X_calib, y_calib)
       # Logs: qhat, score_mean, score_std

       intervals = cr.predict_interval(X_test)
       # Logs: avg_interval_width, interval_coverage (if y_true provided)
