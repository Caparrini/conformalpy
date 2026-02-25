.. _guide_advanced_classification:

Advanced Classification Methods
=================================

Runtime Alpha (v0.3.0)
----------------------

Starting with v0.3.0, you can specify alpha at prediction time without
recalibrating. This is useful for:

- Comparing predictions at multiple confidence levels
- Building interactive applications
- Performing sensitivity analysis efficiently

Classification
~~~~~~~~~~~~~~

.. code-block:: python

   # Calibrate once
   cc = ConformalClassifier(
       model=model,
       alpha=0.1,  # Default alpha
       nonconformity_function=lac_nonconformity,
   )
   cc.calibrate(X_calib, y_calib)

   # Predict at different alphas without recalibrating
   sets_default = cc.predict(X_test)              # Uses alpha=0.1
   sets_strict = cc.predict(X_test, alpha=0.05)   # 95% coverage
   sets_loose = cc.predict(X_test, alpha=0.20)    # 80% coverage

   # Predict at multiple alphas simultaneously
   # Returns (n_samples, n_classes, n_alphas) boolean array
   result = cc.predict(X_test, alpha=[0.05, 0.10, 0.20])
   # result[i, k, a] = True means class k is in set for sample i at alpha a

Regression
~~~~~~~~~~

.. code-block:: python

   # Calibrate once
   cr = ConformalRegressor(model=model, alpha=0.1)
   cr.calibrate(X_calib, y_calib)

   # Predict at different alphas
   intervals = cr.predict_interval(X_test)              # Uses alpha=0.1
   intervals = cr.predict_interval(X_test, alpha=0.05)  # Wider intervals

   # Multiple alphas simultaneously
   # Returns (n_samples, 2, n_alphas) array
   intervals = cr.predict_interval(X_test, alpha=[0.05, 0.10, 0.20])
   # intervals[:, 0, i] = lower bounds for alpha[i]
   # intervals[:, 1, i] = upper bounds for alpha[i]

This works with: ConformalClassifier, ConformalRegressor, CQR,
NormalizedConformalRegressor, WeightedConformalClassifier, and
GroupBalancedConformalClassifier.

.. note::

   CVPlusClassifier does not currently support runtime alpha - you must
   specify alpha at instantiation time.

See the :ref:`sphx_glr_auto_examples_quickstart_plot_runtime_alpha.py` example for
a complete demonstration.

CV+ (Cross-Validation+)
------------------------

CV+ uses cross-validation to compute nonconformity scores, allowing
all data to be used for both training and calibration. This typically
produces tighter prediction sets than split conformal.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.classifier import CVPlusClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # No need to split data for calibration!
   cvp = CVPlusClassifier(
       base_estimator=RandomForestClassifier(n_estimators=100),
       alpha=0.10,
       n_splits=5,  # Number of CV folds
       nonconformity_function=lac_nonconformity,
   )

   # fit() handles CV and final model training
   cvp.fit(X_train, y_train)

   # Predict as usual
   pred_sets = cvp.predict(X_test)
   coverage = cvp.score(X_test, y_test)

Advantages over Split Conformal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Split Conformal (ICP):**

- Requires separate calibration set
- Less data for training model
- Fewer samples for calibration

**CV+:**

- Uses all data for training AND calibration
- Better model (more training data)
- Tighter prediction sets (more calibration samples)
- Same finite-sample coverage guarantee

When to Use CV+
~~~~~~~~~~~~~~~

Use CV+ when:

- You have limited data and want to maximize efficiency
- You prefer a single ``fit()`` call over train/calibrate workflow
- sklearn API compatibility is important (works in pipelines)

Use split conformal when:

- Training is expensive (CV trains K models)
- You have abundant data
- You need to swap base models without recalibration

See the :ref:`sphx_glr_auto_examples_classification_plot_cv_plus_comparison.py`
example for a comparison of CV+ vs split conformal.
