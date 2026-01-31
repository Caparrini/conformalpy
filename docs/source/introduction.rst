Introduction
============

**conformalpy** is a Python library for conformal prediction focused on
binary classification with a complete operational framework for real-world
decision systems like P2P lending platforms.

What is Conformal Prediction?
-----------------------------

Conformal prediction is a framework for creating prediction sets with
guaranteed coverage. Instead of outputting a single predicted class,
conformal classifiers output a *set of classes* that is guaranteed to
contain the true label with probability at least ``1 - α``.

For example, with ``α = 0.10``:

- A **singleton set** ``{0}`` means the model is confident the label is 0
- A **two-set** ``{0, 1}`` means the model is uncertain between classes
- The true label is guaranteed to be in the set ~90% of the time

Key Features
------------

**Outcome Categorization**

conformalpy uniquely categorizes predictions into operational outcomes:

- **SC (Single Correct)**: Confident AND correct → safe to automate
- **SI (Single Incorrect)**: Confident but wrong → failure mode
- **TS0/TS1 (Two-Set)**: Uncertain predictions → need manual review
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
- **CAP Scores**: Feature attribution for conformal predictions
- **Singleton Confusion Matrix**: Breakdown of confident predictions

**Evaluation Metrics**

Comprehensive metrics following sklearn conventions:

- Marginal and class-conditional coverage
- Set size distributions
- Coverage reports (``classification_coverage_report``)

Installation
------------

.. code-block:: bash

   pip install conformalpy

Quick Example
-------------

.. code-block:: python

   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import train_test_split
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import hinge_nonconformity
   from conformalpy.outcomes import outcome_summary

   # Train a base model
   model = LogisticRegression()
   model.fit(X_train, y_train)

   # Create conformal classifier
   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,  # 90% coverage target
       nonconformity_function=hinge_nonconformity,
   )

   # Calibrate on held-out data
   conf_clf.calibrate(X_cal, y_cal)

   # Get prediction sets
   prediction_sets = conf_clf.predict(X_test)
   # Returns: [{0}, {1}, {0, 1}, {0}, ...]

   # Analyze outcomes
   summary = outcome_summary(prediction_sets, y_test)
   print(f"Coverage: {summary['coverage']:.1%}")
   print(f"Confidence rate: {summary['confidence_rate']:.1%}")
   print(f"Accuracy when confident: {summary['accuracy_when_confident']:.1%}")

When to Use conformalpy
-----------------------

conformalpy is ideal for:

- **Binary classification** with asymmetric costs (e.g., loan default prediction)
- **Human-AI collaboration** where uncertain cases go to manual review
- **Production systems** needing reliable coverage guarantees
- **Interpretable ML** where you need to explain prediction uncertainty

For multiclass, regression, or time series conformal prediction,
consider `MAPIE <https://mapie.readthedocs.io/>`_.

Library Structure
-----------------

.. code-block:: text

   conformalpy/
   ├── classifier/      # ConformalClassifier (ICP + Mondrian)
   ├── nonconformity/   # Score functions (hinge, APS, RAPS)
   ├── evaluation/      # Metrics (coverage, set size, reports)
   ├── outcomes/        # Outcome categorization (SC, SI, TS, Empty)
   ├── framework/       # Operational decisions, zones, costs
   ├── attribution/     # CAP scores (feature importance)
   ├── pdp/             # Partial Dependence Plots
   └── plots/           # Visualization functions
