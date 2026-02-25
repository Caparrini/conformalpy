.. _introduction:

Introduction
============

**conformalpy** is a Python library for conformal prediction with support for
classification (binary and multiclass), regression, and a complete operational
framework for real-world decision systems.

.. tip::

   New to conformalpy? See :doc:`why_conformalpy` for what makes this library
   different from alternatives like MAPIE and Crepes.

What is Conformal Prediction?
-----------------------------

Conformal prediction creates **prediction sets** (classification) or **intervals**
(regression) with guaranteed coverage. Instead of a single prediction, conformal
methods output a *set of classes* or an *interval* guaranteed to contain the true
value with probability at least ``1 - α``.

- **Classification** (``α = 0.10``): A set ``{0}`` → confident; a set ``{0, 1}`` → uncertain.
  The true label is in the set ≥90% of the time.
- **Regression** (``α = 0.10``): An interval ``[2.3, 4.7]`` containing the true value
  ≥90% of the time.

Theoretical Foundation
~~~~~~~~~~~~~~~~~~~~~~

The finite-sample coverage guarantee for split (inductive) conformal prediction
is stated as follows :cite:`vovk2005algorithmic`:

**Theorem** (Coverage guarantee). *Let* :math:`(X_1, Y_1), \dots, (X_n, Y_n), (X_{n+1}, Y_{n+1})`
*be exchangeable random variables. For any nonconformity function* :math:`s`
*and any miscoverage level* :math:`\alpha \in (0, 1)`, *the prediction set*

.. math::

   C(X_{n+1}) = \{y : s(X_{n+1}, y) \leq \hat{q}\}

*where*

.. math::

   \hat{q} = \text{Quantile}\left(s_1, \dots, s_n;\;
   \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)

*satisfies*

.. math::

   P(Y_{n+1} \in C(X_{n+1})) \geq 1 - \alpha

This guarantee is **distribution-free** (no distributional assumptions),
**model-agnostic** (works with any fitted predictor), and holds in
**finite samples** (not just asymptotically).

For a comprehensive treatment, see :cite:`shafer2008tutorial` and
:cite:`angelopoulos2023gentle`.

Installation
------------

.. code-block:: bash

   pip install conformalpy

Quick Example
-------------

**Classification:**

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   model = RandomForestClassifier()
   model.fit(X_train, y_train)

   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,
       nonconformity_function=lac_nonconformity,
   )
   conf_clf.calibrate(X_cal, y_cal)

   prediction_sets = conf_clf.predict(X_test)
   # Returns: [{0}, {1}, {0, 1}, {0}, ...]

**Regression:**

.. code-block:: python

   from sklearn.ensemble import GradientBoostingRegressor
   from conformalpy.regressor import ConformalRegressor

   model = GradientBoostingRegressor()
   model.fit(X_train, y_train)

   conf_reg = ConformalRegressor(model=model, alpha=0.10)
   conf_reg.calibrate(X_cal, y_cal)

   intervals = conf_reg.predict_interval(X_test)
   # Returns: array of shape (n_samples, 2) with [lower, upper]

Next Steps
----------

- :doc:`quickstart` — Hands-on walkthrough
- :doc:`choose_method` — Pick the right method for your problem
- :doc:`guide/classification` — Full classification guide
- :doc:`guide/regression` — Full regression guide
