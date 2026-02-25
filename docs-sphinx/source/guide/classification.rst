.. _guide_classification:

Classification with Conformal Prediction
=========================================

Understanding Conformal Prediction
-----------------------------------

The Coverage Guarantee
~~~~~~~~~~~~~~~~~~~~~~

Conformal prediction provides a **finite-sample coverage guarantee**:

.. math::

   P(Y_{test} \in C(X_{test})) \geq 1 - \alpha

This means: if you set ``alpha=0.10``, the prediction set will contain the
true label at least 90% of the time, regardless of the underlying distribution.

Inductive Conformal Prediction (ICP)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conformalpy uses the **split conformal** (ICP) approach:

1. **Train** a base classifier on training data
2. **Calibrate** nonconformity scores on held-out calibration data
3. **Predict** by including all classes with score below the threshold

The calibration step computes a threshold ``q`` such that ``1-α`` of
calibration samples have nonconformity scores below ``q``.

Nonconformity Functions
~~~~~~~~~~~~~~~~~~~~~~~

conformalpy provides four nonconformity functions for classification:

**LAC (default)**

.. code-block:: python

   from conformalpy.nonconformity.classification import lac_nonconformity

The LAC (Least Ambiguous Classifier) score uses ``1 - p_y`` where ``p_y``
is the probability of the true class. Produces the smallest prediction sets
on average for well-calibrated models. Note: In binary classification,
LAC is equivalent to the Hinge score.

**APS (Adaptive Prediction Sets)**

.. code-block:: python

   from conformalpy.nonconformity.classification import aps_nonconformity

Cumulative probability approach that never produces empty sets.
Sums probabilities from highest to lowest until the true class is reached.

**RAPS (Regularized APS)**

.. code-block:: python

   from conformalpy.nonconformity.classification import raps_nonconformity

APS with regularization to further reduce set sizes. Useful when
you want to minimize two-sets at the cost of slightly lower coverage.

**SAPS (Sorted Adaptive Prediction Sets)**

.. code-block:: python

   from conformalpy.nonconformity.classification import saps_nonconformity

SAPS uses only the maximum probability and the rank of the true class,
making it more robust to probability miscalibration common in deep learning
models. Recommended for neural networks and large-scale classification.

.. code-block:: python

   # SAPS formula:
   # If true class is rank 1: score = u * max_prob
   # Otherwise: score = max_prob + (rank - 2 + u) * lambda

   def saps_func(y, p):
       return saps_nonconformity(y, p, lambda_reg=0.01, random_state=42)

   cc = ConformalClassifier(
       model=model,
       alpha=0.1,
       nonconformity_function=saps_func,
   )

**Choosing a Score Function:**

.. list-table::
   :header-rows: 1
   :widths: 15 25 30 30

   * - Score
     - Best For
     - Pros
     - Cons
   * - LAC
     - Well-calibrated models
     - Smallest sets
     - May produce empty sets
   * - APS
     - General use
     - No empty sets
     - Larger sets for uncertain samples
   * - RAPS
     - Reducing set size
     - Smaller than APS
     - Requires tuning k_reg, lambda
   * - SAPS
     - Deep learning models
     - Robust to miscalibration
     - Requires tuning lambda

See the :ref:`sphx_glr_auto_examples_classification_plot_score_functions_comparison.py`
example for a detailed comparison, and
:ref:`sphx_glr_auto_examples_classification_plot_saps_comparison.py`
for SAPS-specific analysis.

Multiclass Classification
--------------------------

conformalpy fully supports multiclass classification (K > 2 classes).
All features work seamlessly with any number of classes.

Basic Usage
~~~~~~~~~~~

The API is identical to binary classification:

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.model_selection import train_test_split
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Load and split data
   X, y = load_iris(return_X_y=True)
   X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
   X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

   # Train base classifier
   model = RandomForestClassifier().fit(X_train, y_train)

   # Create conformal classifier (same as binary)
   cc = ConformalClassifier(
       model=model,
       alpha=0.10,
       nonconformity_function=lac_nonconformity,
   )

   # Calibrate and predict
   cc.calibrate(X_calib, y_calib)
   prediction_sets = cc.predict(X_test)

   # Access class information
   print(f"Number of classes: {cc.n_classes_}")
   print(f"Classes: {cc.classes_}")

Coverage Guarantee
~~~~~~~~~~~~~~~~~~

The coverage guarantee holds for any number of classes:

.. math::

   P(Y_{test} \in C(X_{test})) \geq 1 - \alpha

Verify with:

.. code-block:: python

   from conformalpy.evaluation import coverage_score, class_conditional_coverage

   # Marginal coverage
   print(f"Coverage: {coverage_score(prediction_sets, y_test):.1%}")

   # Per-class coverage
   for cls, cov in class_conditional_coverage(prediction_sets, y_test).items():
       print(f"  Class {cls}: {cov:.1%}")

Outcomes for Multiclass
~~~~~~~~~~~~~~~~~~~~~~~

For multiclass, prediction sets are categorized as:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Outcome
     - Condition
     - Meaning
   * - **SC**
     - Singleton containing true class
     - Confident and correct
   * - **SI**
     - Singleton NOT containing true class
     - Confident but wrong
   * - **MC**
     - Multi-set containing true class
     - Uncertain but covered
   * - **MU**
     - Multi-set NOT containing true class
     - Uncertain and uncovered (coverage failure)
   * - **Empty**
     - Empty set
     - No class passed threshold

For binary classification (K=2), multi-sets use TS0 (true=0) and TS1 (true=1) instead of MC/MU.

.. code-block:: python

   from conformalpy.outcomes import categorize_outcomes, outcome_summary

   outcomes = categorize_outcomes(prediction_sets, y_test)
   summary = outcome_summary(prediction_sets, y_test)

   print(f"SC rate: {summary['proportions']['SC']:.1%}")
   print(f"SI rate: {summary['proportions']['SI']:.1%}")
   print(f"Confidence rate: {summary['confidence_rate']:.1%}")

Efficiency Metric
~~~~~~~~~~~~~~~~~

For multiclass, the **efficiency score** measures how informative predictions are:

.. code-block:: python

   from conformalpy.evaluation import efficiency_score

   eff = efficiency_score(prediction_sets, n_classes=cc.n_classes_)
   print(f"Efficiency: {eff:.1%}")

- Efficiency = 1.0 when all predictions are singletons
- Efficiency = 1/K when all predictions are full sets (K classes)

High coverage with high efficiency indicates a well-calibrated predictor.

Zones for Multiclass
~~~~~~~~~~~~~~~~~~~~

The operational framework works identically for multiclass:

.. code-block:: python

   from conformalpy.framework import classify_zones, zone_summary

   zones = classify_zones(prediction_sets, y_test)
   summary = zone_summary(prediction_sets, y_test)

   for zone, prop in summary['proportions'].items():
       print(f"  {zone}: {prop:.1%}")

Zone assignments:

- **Safe**: SC predictions (singleton, correct)
- **Uncertain**: Multi-set predictions (2+ classes)
- **Problematic**: SI predictions (singleton, incorrect)
- **Unclassified**: Empty predictions

See the :ref:`sphx_glr_auto_examples_quickstart_plot_multiclass_iris.py` example for
a complete multiclass workflow with the Iris dataset.

References
----------

- **Split conformal (ICP)**: Vovk et al. (2005) :cite:`vovk2005algorithmic`,
  Papadopoulos et al. (2002) :cite:`papadopoulos2002inductive`
- **LAC**: Sadinle et al. (2019) :cite:`sadinle2019least`
- **APS**: Romano et al. (2020) :cite:`romano2020classification`
- **RAPS**: Angelopoulos et al. (2021) :cite:`angelopoulos2021uncertainty`
- **SAPS**: Huang et al. (2024) :cite:`huang2024conformal`
- **Mondrian (class-conditional)**: Vovk et al. (2005) :cite:`vovk2005algorithmic` Section 4.1
