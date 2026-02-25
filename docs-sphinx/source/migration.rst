.. _migration:

Migration Guide
================

From MAPIE
----------

MAPIE and conformalpy share the conformal prediction foundations but differ
in API design and feature scope.

**Classification**

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - MAPIE
     - conformalpy
   * - ``MapieClassifier(estimator=model, method="lac")``
     - ``ConformalClassifier(model=model, nonconformity_function=lac_nonconformity)``
   * - ``mapie_clf.fit(X_train, y_train)``
     - ``model.fit(X_train, y_train)``
   * - (fit handles calibration internally)
     - ``cc.calibrate(X_cal, y_cal)``
   * - ``pred_sets, y_ps = mapie_clf.predict(X_test, alpha=0.1)``
     - ``pred_sets = cc.predict(X_test, alpha=0.1)``

**Regression**

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - MAPIE
     - conformalpy
   * - ``MapieRegressor(estimator=model, method="plus")``
     - ``ConformalRegressor(model=model, alpha=0.1)``
   * - ``mapie_reg.fit(X_train, y_train)``
     - ``model.fit(X_train, y_train)``
   * - (fit handles calibration internally)
     - ``cr.calibrate(X_cal, y_cal)``
   * - ``y_pred, intervals = mapie_reg.predict(X_test, alpha=0.1)``
     - ``intervals = cr.predict_interval(X_test, alpha=0.1)``

**Key Differences:**

1. conformalpy separates training from calibration (explicit ``calibrate()`` step)
2. conformalpy provides outcome categorization, operational framework, FCODs
3. conformalpy supports runtime alpha natively
4. Nonconformity functions are passed as callable arguments

From Manual Calibration
------------------------

If you're currently implementing conformal prediction manually:

**Before (manual):**

.. code-block:: python

   # Manual calibration
   probas_cal = model.predict_proba(X_cal)
   scores = 1 - probas_cal[range(len(y_cal)), y_cal]
   qhat = np.quantile(scores, np.ceil((len(scores)+1)*(1-alpha)) / len(scores))

   # Manual prediction
   probas_test = model.predict_proba(X_test)
   prediction_sets = [
       {c for c in range(n_classes) if 1 - probas_test[i, c] <= qhat}
       for i in range(len(X_test))
   ]

**After (conformalpy):**

.. code-block:: python

   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   cc = ConformalClassifier(model=model, alpha=alpha, nonconformity_function=lac_nonconformity)
   cc.calibrate(X_cal, y_cal)
   prediction_sets = cc.predict(X_test)

   # Plus: outcomes, zones, coverage metrics, FCODs -- all built in
   from conformalpy.outcomes import outcome_summary
   summary = outcome_summary(prediction_sets, y_test)

From nonconformist
-------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - nonconformist
     - conformalpy
   * - ``IcpClassifier(nc_function)``
     - ``ConformalClassifier(model, nonconformity_function=func)``
   * - ``icp.calibrate(X_cal, y_cal)``
     - ``cc.calibrate(X_cal, y_cal)``
   * - ``icp.predict(X_test, significance=0.1)``
     - ``cc.predict(X_test, alpha=0.1)``
   * - ``InverseProbabilityErrFunc()``
     - ``lac_nonconformity``
   * - ``MarginErrFunc()``
     - ``aps_nonconformity``

**Note**: nonconformist uses ``significance`` where conformalpy uses ``alpha``.
Both represent the same parameter (target error rate).
