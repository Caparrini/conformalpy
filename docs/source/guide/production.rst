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
