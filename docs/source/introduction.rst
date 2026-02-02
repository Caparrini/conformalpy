Introduction
============

**conformalpy** is a Python library for conformal prediction with support for
classification (binary and multiclass), regression, and a complete operational
framework for real-world decision systems.

What is Conformal Prediction?
-----------------------------

Conformal prediction is a framework for creating prediction sets (classification)
or intervals (regression) with guaranteed coverage. Instead of outputting a single
prediction, conformal methods output a *set of classes* or an *interval* that is
guaranteed to contain the true value with probability at least ``1 - α``.

**Classification Example** (with ``α = 0.10``):

- A **singleton set** ``{0}`` means the model is confident the label is 0
- A **two-set** ``{0, 1}`` means the model is uncertain between classes
- The true label is guaranteed to be in the set ~90% of the time

**Regression Example** (with ``α = 0.10``):

- An interval ``[2.3, 4.7]`` means the true value is likely between these bounds
- The true value is guaranteed to be in the interval ~90% of the time

Key Features
------------

**Multiple Methods**

Classification:

- **ICP** (Inductive Conformal Prediction): Standard split conformal
- **CV+**: Cross-validation based, more data-efficient
- **Mondrian**: Class-conditional or arbitrary group-conditional coverage

Regression:

- **Split Conformal**: Symmetric intervals around point prediction
- **CQR**: Conformalized Quantile Regression for adaptive intervals
- **Normalized**: Intervals scaled by predicted uncertainty
- **Jackknife+**: Leave-one-out based, no calibration set needed

**Runtime Alpha**

Change the confidence level at prediction time without recalibration:

.. code-block:: python

   # Calibrate once
   conformal.calibrate(X_cal, y_cal)

   # Predict at multiple confidence levels
   sets_95 = conformal.predict(X_test, alpha=0.05)  # 95% coverage
   sets_90 = conformal.predict(X_test, alpha=0.10)  # 90% coverage
   sets_80 = conformal.predict(X_test, alpha=0.20)  # 80% coverage

**Outcome Categorization**

conformalpy uniquely categorizes predictions into operational outcomes:

- **SC (Single Correct)**: Confident AND correct → safe to automate
- **SI (Single Incorrect)**: Confident but wrong → failure mode
- **TS (Two-Set)**: Uncertain predictions → need manual review
- **Empty**: No class meets threshold → edge case

**Operational Framework**

Built-in tools for production deployment:

- **Zone classification**: Safe, Uncertain, Problematic zones
- **Decision rules**: Auto-approve, auto-reject, manual review
- **Cost-benefit analysis**: Quantify the value of using CP
- **Accuracy-coverage curves**: Visualize automation vs accuracy trade-off

**Interpretability**

Understand *why* predictions are confident or uncertain:

- **Partial Dependence Plots**: How outcomes vary with features
- **Singleton Confusion Matrix**: Breakdown of confident predictions

**Evaluation Metrics**

Comprehensive metrics following sklearn conventions:

- Classification: coverage, set size, class-conditional coverage, efficiency
- Regression: interval coverage, width, Winkler score

Installation
------------

.. code-block:: bash

   pip install conformalpy

Quick Example
-------------

**Classification:**

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from sklearn.model_selection import train_test_split
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Train a base model
   model = RandomForestClassifier()
   model.fit(X_train, y_train)

   # Create conformal classifier
   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,  # 90% coverage target
       nonconformity_function=lac_nonconformity,
   )

   # Calibrate on held-out data
   conf_clf.calibrate(X_cal, y_cal)

   # Get prediction sets
   prediction_sets = conf_clf.predict(X_test)
   # Returns: [{0}, {1}, {0, 1}, {0}, ...]

**Regression:**

.. code-block:: python

   from sklearn.ensemble import GradientBoostingRegressor
   from conformalpy.regressor import ConformalRegressor

   # Train a base model
   model = GradientBoostingRegressor()
   model.fit(X_train, y_train)

   # Create conformal regressor
   conf_reg = ConformalRegressor(model=model, alpha=0.10)
   conf_reg.calibrate(X_cal, y_cal)

   # Get prediction intervals
   intervals = conf_reg.predict_interval(X_test)
   # Returns: array of shape (n_samples, 2) with [lower, upper]

When to Use conformalpy
-----------------------

conformalpy is ideal for:

- **Classification and regression** with coverage guarantees
- **Human-AI collaboration** where uncertain cases go to manual review
- **Production systems** needing reliable uncertainty quantification
- **Interpretable ML** where you need to explain prediction uncertainty
- **Cost-sensitive applications** like credit scoring, medical diagnosis

Library Structure
-----------------

.. code-block:: text

   conformalpy/
   ├── classifier/      # ConformalClassifier, CVPlusClassifier
   ├── regressor/       # ConformalRegressor, CQRRegressor, NormalizedConformalRegressor
   ├── nonconformity/   # Score functions (LAC, APS, RAPS)
   ├── evaluation/      # Metrics (coverage, set size, intervals, reports)
   ├── outcomes/        # Outcome categorization (SC, SI, TS, Empty)
   ├── framework/       # Operational decisions, zones, costs
   ├── pdp/             # Partial Dependence Plots
   └── plots/           # Visualization functions
