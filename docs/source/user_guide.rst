User Guide
==========

This guide explains the key concepts and modules in conformalpy.

Understanding Conformal Prediction
----------------------------------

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

Outcome Categorization
----------------------

The Five Outcomes
~~~~~~~~~~~~~~~~~

For binary classification, every prediction falls into one of five categories:

.. list-table::
   :header-rows: 1
   :widths: 15 25 30 30

   * - Outcome
     - Condition
     - Meaning
     - Action
   * - **SC**
     - Singleton, correct
     - Confident AND right
     - Safe to automate
   * - **SI**
     - Singleton, incorrect
     - Confident BUT wrong
     - Failure mode
   * - **TS0**
     - Two-set, true=0
     - Uncertain, actual was 0
     - Manual review
   * - **TS1**
     - Two-set, true=1
     - Uncertain, actual was 1
     - Manual review
   * - **Empty**
     - Empty set
     - No class passed threshold
     - Edge case

Using Outcomes
~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.outcomes import (
       categorize_outcomes,
       outcome_summary,
       outcome_proportions,
   )

   # Categorize each prediction
   outcomes = categorize_outcomes(prediction_sets, y_test)
   # Returns: ['SC', 'TS1', 'SI', 'SC', ...]

   # Get summary statistics
   summary = outcome_summary(prediction_sets, y_test)
   print(f"Coverage: {summary['coverage']:.1%}")
   print(f"Confidence rate: {summary['confidence_rate']:.1%}")

Singleton Confusion Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~

For singleton (confident) predictions, analyze the confusion matrix:

.. code-block:: python

   from conformalpy.outcomes import singleton_confusion_matrix

   cm = singleton_confusion_matrix(prediction_sets, y_test)
   # Returns TN, FP, FN, TP for singleton predictions only

This shows: among the predictions you would automate, how many are correct?

See the :ref:`sphx_glr_auto_examples_outcomes_plot_outcome_distribution.py`
example for visualizing outcome distributions.

Operational Framework
---------------------

Zone Classification
~~~~~~~~~~~~~~~~~~~

Classify samples into operational zones based on outcomes:

- **Safe Zone**: SC predictions (automate with confidence)
- **Uncertain Zone**: TS predictions (need manual review)
- **Problematic Zone**: SI predictions (model failures)

.. code-block:: python

   from conformalpy.framework import classify_zones, zone_summary

   zones = classify_zones(prediction_sets, y_test)
   summary = zone_summary(prediction_sets, y_test)

Cost-Benefit Analysis
~~~~~~~~~~~~~~~~~~~~~

Quantify the value of using conformal prediction:

.. code-block:: python

   from conformalpy.framework import CostMatrix, compute_cp_value_analysis

   costs = CostMatrix(
       true_negative_cost=0,      # Correctly approved good loan
       true_positive_cost=0,      # Correctly rejected default
       false_negative_cost=1000,  # Approved a defaulter (BAD)
       false_positive_cost=100,   # Rejected a good borrower
       manual_review_cost=50,     # Cost to manually review
   )

   analysis = compute_cp_value_analysis(
       prediction_sets, y_test, y_pred, costs,
       human_accuracy=0.85
   )

   print(f"Cost savings: ${analysis['delta_cost']:,.0f}")
   print(f"Breakeven accuracy: {analysis['breakeven_accuracy']:.1%}")

The analysis compares:

1. **Baseline**: Full automation using point predictions
2. **CP + Perfect Review**: CP with human reviewers who are 100% accurate
3. **CP + Realistic Review**: CP with realistic human accuracy

See the :ref:`sphx_glr_auto_examples_operational_plot_cp_value_analysis.py`
example for a complete cost-benefit analysis workflow.

Accuracy-Coverage Curve
~~~~~~~~~~~~~~~~~~~~~~~

Visualize the trade-off between automation and accuracy:

.. code-block:: python

   from conformalpy.evaluation import (
       compute_accuracy_coverage_curve,
       plot_accuracy_coverage_curve,
   )

   curve = compute_accuracy_coverage_curve(
       conf_clf, X_cal, y_cal, X_test, y_test,
       alpha_range=(0.01, 0.30),
   )

   fig, ax = plot_accuracy_coverage_curve(curve)

- **Coverage**: Proportion of singleton predictions (automation rate)
- **Accuracy**: Correctness among singletons only

Partial Dependence Plots
------------------------

Outcome PDPs show how outcome proportions vary with features:

.. code-block:: python

   from conformalpy.pdp import (
       compute_outcome_pdp_smoothed,
       plot_stacked_outcome_pdp,
   )

   pdp = compute_outcome_pdp_smoothed(
       feature_values,
       prediction_sets,
       y_test,
       n_grid=50,
       percentile_range=(5, 95),  # Trim sparse extremes
   )

   fig, ax = plt.subplots()
   plot_stacked_outcome_pdp(pdp, ax=ax)

**Key insight**: PDPs reveal feature ranges where:

- Model is consistently confident (high SC)
- Model is uncertain (high TS)
- Model is dangerously overconfident (high SI)

Grid Trimming
~~~~~~~~~~~~~

Use ``percentile_range`` to focus on data-rich regions:

.. code-block:: python

   # Full range (may be noisy at extremes)
   pdp_full = compute_outcome_pdp_smoothed(feature, pred_sets, y_test)

   # Trimmed to 5th-95th percentile (more stable)
   pdp_trimmed = compute_outcome_pdp_smoothed(
       feature, pred_sets, y_test,
       percentile_range=(5, 95)
   )

See the :ref:`sphx_glr_auto_examples_pdp_plot_outcome_pdp.py` example for
PDP visualizations and :ref:`sphx_glr_auto_examples_pdp_plot_pdp_model_comparison.py`
for comparing models.

Evaluation Metrics
------------------

Coverage Metrics
~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.evaluation import (
       coverage_score,              # Marginal coverage
       class_conditional_coverage,  # Per-class coverage
       worst_class_coverage,        # Minimum class coverage
       coverage_gap,                # Max - min coverage
   )

   # Marginal coverage (should be ≥ 1-α)
   cov = coverage_score(prediction_sets, y_test)

   # Per-class coverage (for Mondrian fairness)
   class_cov = class_conditional_coverage(prediction_sets, y_test)

Set Size Metrics
~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.evaluation import (
       average_set_size,
       one_class_correct_score,   # SC rate
       one_class_incorrect_score, # SI rate
       two_class_sets_score,      # TS rate
       empty_sets_score,          # Empty rate
   )

Coverage Report
~~~~~~~~~~~~~~~

Generate a sklearn-style text report:

.. code-block:: python

   from conformalpy.evaluation import classification_coverage_report

   print(classification_coverage_report(prediction_sets, y_test))

Output::

                 coverage   n_samples   deviation

        class 0      0.92       280       +0.02
        class 1      0.88       120       -0.02

      macro avg      0.90       400       +0.00
   weighted avg      0.91       400       +0.01
       marginal      0.91       400       +0.01

   target: 0.90   worst class: 0.88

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

This works with all conformal predictors: ConformalClassifier, ConformalRegressor,
CQR, and NormalizedConformalRegressor.

See the :ref:`sphx_glr_auto_examples_getting_started_plot_runtime_alpha.py` example for
a complete demonstration.

Mondrian Conformal Prediction
-----------------------------

For class-conditional coverage guarantees, use Mondrian mode:

.. code-block:: python

   conf_clf = ConformalClassifier(
       model=model,
       alpha=0.10,
       nonconformity_function=lac_nonconformity,
       mondrian=True,  # Enable per-class calibration
   )

This ensures coverage is maintained for each class separately,
which is important for imbalanced datasets.

Flexible Mondrian (Per-Group Coverage)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Beyond class-conditional coverage, you can achieve coverage guarantees
for **any grouping variable** using Flexible Mondrian:

.. code-block:: python

   # Calibrate with groups (e.g., geographic regions)
   cc = ConformalClassifier(
       model=model,
       alpha=0.10,
       nonconformity_function=lac_nonconformity,
   )

   # Groups can be any categorical variable
   regions = np.array(['north', 'south', 'west', ...])

   cc.calibrate(X_calib, y_calib, groups=regions)

   # Predict using group-specific thresholds
   pred_sets = cc.predict(X_test, groups=regions_test)

   # Access per-group quantiles
   print(cc.qhat_per_group_)  # {'north': 0.23, 'south': 0.19, 'west': 0.21}
   print(cc.groups_)          # ['north', 'south', 'west']

This is useful when you need coverage guarantees within subpopulations,
such as:

- **Geographic regions**: Ensure equal coverage across locations
- **Demographic groups**: Fairness-aware prediction sets
- **Time periods**: Handle temporal drift
- **Risk categories**: Different thresholds for high/low risk groups

For unseen groups at prediction time, the global (pooled) threshold is used
as a fallback.

See the :ref:`sphx_glr_auto_examples_classification_plot_flexible_mondrian.py`
example for a complete Flexible Mondrian workflow.

Clustered Conformal Prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For problems with **many classes** (K > 20) and limited calibration data per
class, standard Mondrian CP may under-cover due to high variance in per-class
quantile estimates. Clustered CP addresses this by grouping similar classes
into clusters and computing cluster-level quantiles.

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.classifier import ClusteredConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Train base model on many-class problem
   model = RandomForestClassifier(n_estimators=100)
   model.fit(X_train, y_train)

   # Create clustered conformal classifier
   ccc = ClusteredConformalClassifier(
       model=model,
       alpha=0.1,
       nonconformity_function=lac_nonconformity,
       n_clusters="auto",  # Uses min(K//2, 10) clusters
       gamma="auto",       # Uses K/(K+75) for split ratio
   )

   # Calibrate and predict
   ccc.calibrate(X_calib, y_calib)
   pred_sets = ccc.predict(X_test)

   # Inspect clustering
   print(f"Number of clusters: {ccc.n_clusters_}")
   print(f"Cluster assignments: {ccc.cluster_assignments_}")
   print(f"Null cluster classes: {ccc.null_cluster_classes_}")

**How Clustered CP Works:**

1. **Split calibration data**: D1 (γ fraction for clustering) and D2 (1-γ for quantiles)
2. **Compute quantile embeddings**: For each class, compute a vector of quantiles
3. **Cluster classes**: Weighted k-means groups classes with similar score distributions
4. **Compute cluster quantiles**: Pool samples in each cluster for more stable estimates

**Key Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``n_clusters``
     - "auto"
     - Number of clusters. Auto uses min(K//2, 10)
   * - ``gamma``
     - "auto"
     - Clustering split ratio. Auto uses K/(K+75)
   * - ``min_samples_per_class``
     - 5
     - Classes with fewer samples go to null cluster

**Null Cluster:**

Classes with insufficient samples in D1 are assigned to a special "null cluster"
(ID = -1), which uses a conservative global quantile. Check which classes are
affected:

.. code-block:: python

   # Classes with insufficient data
   print(f"Null cluster: {ccc.null_cluster_classes_}")

   # Get detailed cluster information
   info = ccc.get_cluster_info()
   for cluster_id, classes in info["classes_per_cluster"].items():
       print(f"Cluster {cluster_id}: {len(classes)} classes")

**When to Use Clustered CP:**

- Many classes (K > 20) where Mondrian CP is unstable
- Limited calibration samples per class (< 50)
- Need class-conditional coverage guarantees
- Want to balance efficiency and coverage stability

**Comparison:**

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Method
     - Coverage Guarantee
     - Best For
   * - Standard CP
     - Marginal only
     - Few classes, simple use case
   * - Mondrian CP
     - Per-class
     - Few classes, many samples/class
   * - Clustered CP
     - Per-cluster
     - Many classes, limited samples/class

**Reference:**

    Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I., & Tibshirani, R. J. (2023).
    "Class-Conditional Conformal Prediction with Many Classes." NeurIPS.

See the :ref:`sphx_glr_auto_examples_classification_plot_clustered_conformal.py`
example for a complete Clustered CP workflow.

Weighted Conformal Prediction
-----------------------------

Weighted Conformal Prediction handles **covariate shift** - when the test
distribution differs from the calibration distribution. This is common in:

- Deploying models to new populations
- Temporal drift in data over time
- Domain adaptation scenarios

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.classifier import WeightedConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Train base model
   model = RandomForestClassifier(n_estimators=100)
   model.fit(X_train, y_train)

   # Create weighted conformal classifier
   wcc = WeightedConformalClassifier(
       model=model,
       alpha=0.1,
       nonconformity_function=lac_nonconformity,
   )

   # Estimate importance weights (density ratio P_test / P_cal)
   # Example: using logistic regression
   weights = estimate_importance_weights(X_calib, X_test)

   # Calibrate with weights
   wcc.calibrate(X_calib, y_calib, weights=weights)

   # Predict
   pred_sets = wcc.predict(X_test)

**How It Works:**

Standard conformal prediction assumes calibration and test data are exchangeable
(same distribution). When this assumption is violated, coverage may be incorrect.

Weighted CP corrects for distribution shift by:

1. Estimating importance weights: ``w_i = P_test(x_i) / P_cal(x_i)``
2. Computing weighted quantile of calibration scores
3. The weights upweight calibration samples that are more "test-like"

**Estimating Importance Weights:**

Several methods can estimate density ratios:

- **Logistic regression**: Classify calibration vs test samples
- **Kernel density estimation**: Estimate P_cal and P_test directly
- **KLIEP/uLSIF**: Density ratio estimation methods

.. code-block:: python

   def estimate_weights_logistic(X_cal, X_test):
       """Estimate weights using logistic regression."""
       from sklearn.linear_model import LogisticRegression

       X = np.vstack([X_cal, X_test])
       y = np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_test))])

       clf = LogisticRegression()
       clf.fit(X, y)

       p = clf.predict_proba(X_cal)[:, 1]
       p = np.clip(p, 0.01, 0.99)  # Avoid extreme weights
       return p / (1 - p)

**Important Considerations:**

1. **Weight quality matters**: Poorly estimated weights can worsen coverage
2. **Clip extreme weights**: Values > 10 or < 0.1 can cause instability
3. **Distribution overlap**: Distributions must overlap sufficiently
4. **Effective sample size**: High weight variance reduces precision

**When to Use:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Situation
     - Recommendation
   * - Same distribution
     - Use standard CP (no weights needed)
   * - Mild shift, good overlap
     - Weighted CP can help
   * - Severe shift, little overlap
     - Collect new calibration data

**Reference:**

    Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019).
    "Conformal Prediction Under Covariate Shift." NeurIPS.

See the :ref:`sphx_glr_auto_examples_classification_plot_weighted_conformal.py`
example for a complete Weighted CP workflow.

CV+ (Cross-Validation+)
-----------------------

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

Multiclass Classification
-------------------------

conformalpy fully supports multiclass classification (K > 2 classes).
All features work seamlessly with any number of classes.

Basic Usage
~~~~~~~~~~~

The API is identical to binary classification:

.. code-block:: python

   from sklearn.datasets import load_iris
   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Load multiclass data (3 classes)
   X, y = load_iris(return_X_y=True)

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
   * - **TS0/TS1**
     - Multi-set (2+ classes)
     - Uncertain (hedged prediction)
   * - **Empty**
     - Empty set
     - No class passed threshold

For backward compatibility, multi-sets use TS0 when true=0 and TS1 otherwise.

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

See the :ref:`sphx_glr_auto_examples_getting_started_plot_multiclass_iris.py` example for
a complete multiclass workflow with the Iris dataset.

Conformal Regression
--------------------

conformalpy also supports conformal prediction for regression tasks,
producing **prediction intervals** with coverage guarantees.

The Coverage Guarantee (Regression)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For regression, the coverage guarantee ensures:

.. math::

   P(Y_{test} \in [\hat{y} - \hat{q}, \hat{y} + \hat{q}]) \geq 1 - \alpha

This means: if you set ``alpha=0.10``, the prediction interval will contain
the true value at least 90% of the time.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from conformalpy.regressor import ConformalRegressor

   # Train base model
   model = RandomForestRegressor().fit(X_train, y_train)

   # Create conformal regressor
   cr = ConformalRegressor(model=model, alpha=0.10)

   # Calibrate on held-out data
   cr.calibrate(X_calib, y_calib)

   # Get prediction intervals
   intervals = cr.predict_interval(X_test)
   # intervals[:, 0] = lower bounds
   # intervals[:, 1] = upper bounds

   # Check coverage
   print(f"Coverage: {cr.score(X_test, y_test):.1%}")

The Split Conformal Method
~~~~~~~~~~~~~~~~~~~~~~~~~~

ConformalRegressor uses **absolute residuals** as nonconformity scores:

.. math::

   s_i = |y_i - \hat{y}_i|

The quantile threshold is computed to ensure finite-sample coverage:

.. math::

   \hat{q} = \text{Quantile}(s_1, ..., s_n; \lceil (n+1)(1-\alpha) \rceil / n)

Prediction intervals are then symmetric around the point prediction:

.. math::

   C(x) = [\hat{y}(x) - \hat{q}, \hat{y}(x) + \hat{q}]

Regression Evaluation Metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conformalpy provides metrics for evaluating prediction intervals:

.. code-block:: python

   from conformalpy.evaluation import (
       interval_coverage_score,  # Proportion of true values in intervals
       average_interval_width,   # Mean interval width
       winkler_score,            # Penalized interval score
       regression_summary,       # All metrics combined
   )

   # Evaluate intervals
   coverage = interval_coverage_score(y_test, intervals)
   width = average_interval_width(intervals)
   winkler = winkler_score(y_test, intervals, alpha=0.1)

   # Or get everything at once
   summary = regression_summary(y_test, intervals, alpha=0.1)
   print(f"Coverage: {summary['coverage']:.1%}")
   print(f"Width: {summary['avg_width']:.2f}")

**Winkler Score**

The Winkler score penalizes both interval width and coverage failures:

- When the true value is covered: score = interval width
- When below the interval: score = width + (2/α) × distance below
- When above the interval: score = width + (2/α) × distance above

Lower Winkler score is better.

Comparing Alpha Values
~~~~~~~~~~~~~~~~~~~~~~

The choice of alpha affects the trade-off between coverage and interval width:

.. list-table::
   :header-rows: 1
   :widths: 15 20 25 40

   * - Alpha
     - Target Coverage
     - Interval Width
     - Use Case
   * - 0.05
     - 95%
     - Wider
     - High-stakes decisions
   * - 0.10
     - 90%
     - Medium
     - Default choice
   * - 0.20
     - 80%
     - Narrower
     - Exploratory analysis

Conformalized Quantile Regression (CQR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For **adaptive prediction intervals** that are narrower where the model is
confident, use CQR:

.. code-block:: python

   from sklearn.ensemble import GradientBoostingRegressor
   from conformalpy.regressor import CQR

   # Train quantile regression models (5th and 95th percentiles)
   model_lo = GradientBoostingRegressor(loss='quantile', alpha=0.05)
   model_hi = GradientBoostingRegressor(loss='quantile', alpha=0.95)
   model_lo.fit(X_train, y_train)
   model_hi.fit(X_train, y_train)

   # Create and calibrate CQR
   cqr = CQR(model_lower=model_lo, model_upper=model_hi, alpha=0.10)
   cqr.calibrate(X_calib, y_calib)

   # Get adaptive intervals
   intervals = cqr.predict_interval(X_test)

**CQR vs Split Conformal:**

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Method
     - Interval Width
     - Best For
   * - Split Conformal
     - Fixed (same for all samples)
     - Simple, any base model
   * - CQR
     - Adaptive (varies by sample)
     - Heteroscedastic data

CQR uses the nonconformity score:

.. math::

   E_i = \max(\hat{q}_{lo}(X_i) - Y_i, Y_i - \hat{q}_{hi}(X_i))

This captures how much the true value exceeds the predicted quantile interval.

See the :ref:`sphx_glr_auto_examples_regression_plot_regression_methods_comparison.py`
example for a comparison of Split Conformal, CQR, and Normalized CP.

Normalized Conformal Prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For adaptive intervals **without quantile regression**, use NormalizedConformalRegressor.
It scales residuals by a learned uncertainty estimate (sigma):

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from conformalpy.regressor import NormalizedConformalRegressor

   # Train main model
   model = RandomForestRegressor().fit(X_train, y_train)

   # Train sigma model on absolute residuals
   train_preds = model.predict(X_train)
   abs_residuals = np.abs(y_train - train_preds)
   sigma_model = RandomForestRegressor().fit(X_train, abs_residuals)

   # Create and calibrate
   ncr = NormalizedConformalRegressor(
       model=model, sigma_model=sigma_model, alpha=0.10
   )
   ncr.calibrate(X_calib, y_calib)

   # Get adaptive intervals
   intervals = ncr.predict_interval(X_test)

**Comparison of Regression Methods:**

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Method
     - Intervals
     - Requirements
     - Use Case
   * - ConformalRegressor
     - Fixed width
     - Any regressor
     - Simple, homoscedastic
   * - CQR
     - Adaptive
     - Quantile regression
     - Best efficiency
   * - NormalizedConformalRegressor
     - Adaptive
     - Sigma model
     - No quantile regression
   * - JackknifePlusRegressor
     - Fixed width
     - Any regressor
     - Limited data (no calibration set)
   * - ConformalPredictiveDistribution
     - Full CDF
     - Any regressor
     - Complete uncertainty quantification

Conformal Predictive Distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Unlike standard conformal regression which outputs prediction intervals,
Conformal Predictive Distributions (CPD) provide a **full probability
distribution** for each prediction. This enables:

- Computing P(Y <= threshold) for any threshold
- Extracting any quantile (not just symmetric intervals)
- Asymmetric prediction intervals
- Complete uncertainty characterization

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from conformalpy.regressor import ConformalPredictiveDistribution

   # Train base model
   model = RandomForestRegressor().fit(X_train, y_train)

   # Create CPD
   cpd = ConformalPredictiveDistribution(model=model, alpha=0.1)
   cpd.calibrate(X_calib, y_calib)

   # Get predictive distribution for a test sample
   distributions = cpd.predict_distribution(X_test[0:1])
   dist = distributions[0]

   # Evaluate CDF: What's P(Y <= 100)?
   prob = dist.cdf(100.0)

   # Get any quantile
   median = dist.quantile(0.5)
   q95 = dist.quantile(0.95)

   # Get prediction interval
   lower, upper = dist.interval(alpha=0.1)

**Batch operations:**

.. code-block:: python

   # Evaluate CDF at multiple thresholds
   thresholds = np.array([50, 100, 150])
   cdf_matrix = cpd.predict_cdf(X_test, thresholds)  # (n_samples, 3)

   # Get multiple quantiles
   quantiles = cpd.predict_quantile(X_test, [0.25, 0.5, 0.75])  # (n_samples, 3)

   # Standard prediction intervals
   intervals = cpd.predict_interval(X_test, alpha=0.1)  # (n_samples, 2)

**When to use CPD:**

- Need complete uncertainty quantification
- Decision-making based on probability thresholds
- Want asymmetric prediction intervals
- Need to communicate uncertainty to stakeholders

**Reference:**

    Vovk, V., Shen, J., Manokhin, V., & Xie, M. (2017).
    "Nonparametric Predictive Distributions Based on Conformal Prediction."
    Machine Learning.

See the :ref:`sphx_glr_auto_examples_regression_plot_conformal_predictive.py`
example for a complete CPD workflow.

Jackknife+ (LOO/CV+)
~~~~~~~~~~~~~~~~~~~~

Jackknife+ uses leave-one-out (LOO) cross-validation to compute residuals,
allowing all data to be used for both training and calibration:

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from conformalpy.regressor import JackknifePlusRegressor

   # No separate calibration set needed!
   jp = JackknifePlusRegressor(
       base_estimator=RandomForestRegressor(n_estimators=100),
       alpha=0.10,
   )

   jp.fit(X_train, y_train)  # Uses LOO internally
   intervals = jp.predict_interval(X_test)

For large datasets, use K-fold CV mode for faster computation:

.. code-block:: python

   # Use 5-fold CV instead of LOO (faster for large datasets)
   jp = JackknifePlusRegressor(
       base_estimator=RandomForestRegressor(n_estimators=100),
       alpha=0.10,
       cv=5,  # Use K-fold instead of LOO
   )

See the :ref:`sphx_glr_auto_examples_regression_plot_jackknife_plus.py`
example for a complete Jackknife+ workflow.

Regression Nonconformity Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

conformalpy provides several nonconformity score functions for regression:

.. code-block:: python

   from conformalpy.nonconformity.regression import (
       absolute_residual,      # |y - y_pred| (standard)
       signed_residual,        # y - y_pred (asymmetric)
       normalized_residual,    # |y - y_pred| / sigma
       gamma_residual,         # |y - y_pred| / |y_pred| (proportional)
       compute_conformal_quantile,  # Quantile with finite-sample correction
   )

**When to use each:**

- ``absolute_residual``: Default choice, symmetric intervals
- ``signed_residual``: When errors are asymmetric (e.g., always positive)
- ``normalized_residual``: For adaptive intervals with NormalizedConformalRegressor
- ``gamma_residual``: When relative error matters (e.g., prices, counts)

Regression Visualization
~~~~~~~~~~~~~~~~~~~~~~~~

Visualize prediction intervals and coverage:

.. code-block:: python

   from conformalpy.plots import (
       plot_prediction_intervals,  # Intervals with true values
       plot_interval_widths,       # Width distribution histogram
       plot_coverage_by_alpha,     # Coverage vs alpha trade-off
       plot_residuals_vs_intervals,  # Residuals vs interval bounds
   )

   # Plot intervals sorted by true value
   fig, ax = plot_prediction_intervals(y_test, intervals, sort_by='y_true')

   # Coverage vs alpha sensitivity analysis
   fig, ax = plot_coverage_by_alpha(
       alphas=[0.05, 0.10, 0.15, 0.20],
       coverages=[0.96, 0.91, 0.87, 0.82],
       widths=[2.5, 2.0, 1.7, 1.4],  # Optional: show width on secondary axis
   )

See the :ref:`sphx_glr_auto_examples_getting_started_plot_regression_basic.py` example for
a complete regression workflow with the California Housing dataset.

Multi-Output Conformal Regression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When predicting multiple targets simultaneously, ``MultiOutputConformalRegressor``
provides prediction intervals with joint or marginal coverage guarantees.

.. code-block:: python

   from conformalpy.regressor import MultiOutputConformalRegressor

   cr = MultiOutputConformalRegressor(
       model=multi_output_model,  # sklearn-compatible multi-output model
       alpha=0.1,
       strategy='bonferroni',  # 'marginal', 'bonferroni', or 'max_residual'
   )
   cr.calibrate(X_calib, y_calib)  # y_calib shape: (n_samples, n_targets)

   # Prediction intervals: shape (n_samples, 2, n_targets)
   intervals = cr.predict_interval(X_test)

   # Joint coverage (all targets simultaneously)
   joint_cov = cr.score(X_test, y_test)

   # Per-target marginal coverage
   marginal_covs = cr.marginal_coverage(X_test, y_test)

**Coverage Strategies:**

.. list-table::
   :header-rows: 1
   :widths: 15 30 25 30

   * - Strategy
     - Coverage Guarantee
     - Interval Width
     - Best For
   * - ``marginal``
     - Per-target only
     - Narrowest
     - Independent targets
   * - ``bonferroni``
     - Joint (conservative)
     - Medium
     - Few targets, simple
   * - ``max_residual``
     - Joint (exact)
     - Tightest joint
     - Different scales

The ``max_residual`` strategy normalizes residuals by each target's MAD
(Median Absolute Deviation), making it scale-invariant and suitable for
targets with very different magnitudes.

See :ref:`sphx_glr_auto_examples_regression_plot_multi_output.py` for a
complete multi-output regression example.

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

Time Series and Online Conformal Prediction
-------------------------------------------

Standard conformal prediction assumes **exchangeable** data, but many
real-world scenarios involve non-exchangeable data such as:

- Time series forecasting
- Streaming data with distribution shift
- Online learning settings

**Adaptive Conformal Inference (ACI)** addresses these scenarios by dynamically
adjusting the significance level (alpha) based on observed coverage.

The ACI Update Rule
~~~~~~~~~~~~~~~~~~~

ACI maintains target coverage by adjusting alpha after each observation:

.. math::

   \alpha_{t+1} = \alpha_t + \gamma \cdot (e_t - \alpha_{target})

where:

- :math:`e_t = 1` if the true value was NOT covered, :math:`0` otherwise
- :math:`\gamma` is the learning rate (controls adaptation speed)
- :math:`\alpha_{target} = 1 - \text{target\_coverage}`

This rule increases alpha when coverage is too low (making sets larger)
and decreases it when coverage exceeds the target.

Classification with ACI
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.timeseries import AdaptiveConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Train base model
   model = RandomForestClassifier().fit(X_train, y_train)

   # Create ACI classifier
   aci = AdaptiveConformalClassifier(
       model=model,
       nonconformity_function=lac_nonconformity,
       target_coverage=0.9,  # Desired coverage
       gamma=0.02,           # Learning rate
   )

   # Calibrate on initial data
   aci.calibrate(X_calib, y_calib)

   # Online prediction and update loop
   for X_new, y_true in streaming_data:
       # Get prediction sets using current alpha
       pred_sets = aci.predict(X_new)

       # After observing true label, update alpha
       aci.update(X_new, y_true)

   # Check final coverage
   print(f"Final coverage: {aci.current_coverage:.1%}")

Regression with ACI
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from conformalpy.timeseries import AdaptiveConformalRegressor

   # Train base model
   model = RandomForestRegressor().fit(X_train, y_train)

   # Create ACI regressor
   acr = AdaptiveConformalRegressor(
       model=model,
       target_coverage=0.9,
       gamma=0.02,
   )

   # Calibrate on initial data
   acr.calibrate(X_calib, y_calib)

   # Online prediction and update loop
   for X_new, y_true in streaming_data:
       # Get prediction intervals
       intervals = acr.predict_interval(X_new)

       # After observing true value, update alpha
       acr.update(X_new, y_true)

Choosing the Learning Rate (gamma)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The learning rate :math:`\gamma` controls how quickly ACI adapts:

.. list-table::
   :header-rows: 1
   :widths: 15 30 55

   * - Gamma
     - Adaptation
     - Use Case
   * - 0.001-0.01
     - Slow, stable
     - Gradual distribution shift
   * - 0.01-0.05
     - Moderate
     - Typical time series (recommended)
   * - 0.05-0.1
     - Fast, may oscillate
     - Rapid distribution shift

**Tip**: Start with ``gamma=0.01`` and increase if coverage doesn't converge.

Alpha Bounds
~~~~~~~~~~~~

ACI clips alpha to prevent extreme values:

.. code-block:: python

   aci = AdaptiveConformalClassifier(
       model=model,
       nonconformity_function=lac_nonconformity,
       target_coverage=0.9,
       gamma=0.02,
       alpha_min=0.001,  # Maximum coverage (prevents alpha → 0)
       alpha_max=0.5,    # Minimum coverage (prevents tiny sets)
   )

Tracking History
~~~~~~~~~~~~~~~~

ACI tracks history for visualization and analysis:

.. code-block:: python

   # After running online updates
   print(f"Updates performed: {aci.n_updates_}")
   print(f"Current alpha: {aci.alpha_:.4f}")
   print(f"Current coverage: {aci.current_coverage:.1%}")

   # Access full history
   alpha_history = aci.alpha_history_      # List of alpha values
   coverage_history = aci.coverage_history_  # Cumulative coverage over time
   error_history = aci.error_history_      # 1 if not covered, 0 if covered

   # Visualize adaptation
   import matplotlib.pyplot as plt

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))
   axes[0].plot(alpha_history)
   axes[0].axhline(0.1, color='red', linestyle='--', label='Target alpha')
   axes[0].set_xlabel('Time step')
   axes[0].set_ylabel('Alpha')

   axes[1].plot(coverage_history)
   axes[1].axhline(0.9, color='red', linestyle='--', label='Target coverage')
   axes[1].set_xlabel('Time step')
   axes[1].set_ylabel('Cumulative coverage')
   plt.show()

Runtime Alpha Override
~~~~~~~~~~~~~~~~~~~~~~

Like other conformal predictors, ACI supports runtime alpha:

.. code-block:: python

   # Use current adaptive alpha
   pred_sets = aci.predict(X_test)

   # Override with specific alpha
   pred_sets = aci.predict(X_test, alpha=0.05)  # Stricter threshold

Reset State
~~~~~~~~~~~

Reset the adaptive state while keeping calibration:

.. code-block:: python

   # After some updates
   print(f"Updates: {aci.n_updates_}")

   # Reset to initial state
   aci.reset()

   print(f"After reset: {aci.n_updates_}")  # 0

When to Use ACI
~~~~~~~~~~~~~~~

**Use ACI when:**

- Data is non-exchangeable (time series, streaming)
- Distribution shift is expected over time
- You need online/adaptive prediction
- Coverage guarantee is important despite non-exchangeability

**Use standard conformal (split/CV+) when:**

- Data is exchangeable (i.i.d.)
- No distribution shift expected
- Batch prediction is sufficient
- Computational efficiency is critical

Coverage Guarantee
~~~~~~~~~~~~~~~~~~

ACI provides an **asymptotic** coverage guarantee:

.. math::

   \lim_{T \to \infty} \frac{1}{T} \sum_{t=1}^{T} \mathbf{1}\{Y_t \in C_t(X_t)\} \geq 1 - \alpha

This guarantee holds even under distribution shift, as long as the shift is
not too rapid relative to the learning rate :math:`\gamma`.

**Reference**:

    Gibbs, I., & Candes, E. (2021).
    "Adaptive Conformal Inference Under Distribution Shift."
    Advances in Neural Information Processing Systems (NeurIPS).

See the :ref:`sphx_glr_auto_examples_timeseries_plot_adaptive_conformal.py`
example for a complete ACI workflow with visualization.

Fairness-Aware Conformal Prediction
------------------------------------

Standard conformal prediction guarantees **marginal** coverage, but this can
mask disparities across sensitive groups (race, gender, income bracket, etc.).
conformalpy provides both evaluation metrics and a fairness-aware classifier.

Fairness Evaluation Metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluate coverage across arbitrary groups:

.. code-block:: python

   from conformalpy.evaluation import (
       group_conditional_coverage,
       worst_group_coverage,
       coverage_disparity,
       equalized_coverage_score,
       group_conditional_set_size,
       fairness_coverage_report,
       coverage_parity_test,
   )

   # Per-group coverage
   group_cov = group_conditional_coverage(prediction_sets, y_test, groups)
   # {'male': 0.92, 'female': 0.85}

   # Worst-case coverage
   worst = worst_group_coverage(prediction_sets, y_test, groups)  # 0.85

   # Disparity (max - min coverage)
   gap = coverage_disparity(prediction_sets, y_test, groups)  # 0.07

   # Equality score (1 = perfect parity)
   eq_score = equalized_coverage_score(prediction_sets, y_test, groups)

   # Statistical test for equal coverage
   result = coverage_parity_test(prediction_sets, y_test, groups)
   if result['rejected']:
       print("Coverage differs significantly across groups!")

   # Formatted report
   print(fairness_coverage_report(prediction_sets, y_test, groups))

GroupBalancedConformalClassifier
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For guaranteed per-group coverage, use ``GroupBalancedConformalClassifier``.
It calibrates separate thresholds per group and uses the most conservative
threshold when group labels are unavailable at prediction time.

.. code-block:: python

   from conformalpy.classifier import GroupBalancedConformalClassifier

   gbcc = GroupBalancedConformalClassifier(model=model, alpha=0.1)
   gbcc.calibrate(X_calib, y_calib, groups=groups_calib)

   # With group labels: per-group coverage guarantees
   pred_sets = gbcc.predict(X_test, groups=groups_test)

   # Without group labels: conservative (covers ALL groups)
   pred_sets = gbcc.predict(X_test)

   # Inspect per-group thresholds
   print(gbcc.qhat_per_group_)   # {'A': 0.23, 'B': 0.31}
   print(gbcc.qhat_global_)      # 0.31 (max of per-group)

**Key design decision**: When group labels are unavailable at test time,
the classifier uses ``max(qhat_per_group)``, which is the most conservative
threshold. This guarantees coverage for every group simultaneously, at the
cost of larger prediction sets.

**When to use:**

- Regulatory compliance (fair lending, healthcare)
- When group labels may not be available at deployment time
- When you need auditable per-group coverage guarantees

**Reference**:

    Romano, Y., Sesia, M., & Candès, E. J. (2020).
    "With Malice Toward None: Assessing Uncertainty via Equalized Coverage."

See the :ref:`sphx_glr_auto_examples_classification_plot_fair_conformal.py`
example for a complete fairness-aware workflow.

Conformal Risk Control
----------------------

Standard conformal prediction controls **coverage**: P(Y in C(X)) >= 1-alpha.
Conformal Risk Control (CRC) extends this to control **expected loss**:
E[L(Y, C(X))] <= alpha for any monotone loss function L.

The Risk Control Guarantee
~~~~~~~~~~~~~~~~~~~~~~~~~~

For any monotone loss function L (where larger sets reduce loss):

.. math::

   \mathbb{E}[L(Y_{n+1}, C(X_{n+1}))] \leq \alpha

This holds with finite-sample correction for exchangeable data.

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   from conformalpy.risk_control import ConformalRiskController, fnr_loss

   # Train base model
   model = RandomForestClassifier().fit(X_train, y_train)

   # Control False Negative Rate at 5%
   crc = ConformalRiskController(
       model=model,
       loss_function=fnr_loss,
       alpha=0.05,  # Target: E[FNR] <= 5%
   )
   crc.calibrate(X_calib, y_calib)

   # Get prediction sets with controlled FNR
   pred_sets = crc.predict(X_test)

   # Verify: FNR should be <= 5%
   from conformalpy.risk_control import fnr_loss
   fnr = fnr_loss(y_test, pred_sets)[y_test == 1].mean()
   print(f"FNR: {fnr:.1%}")

Available Loss Functions
~~~~~~~~~~~~~~~~~~~~~~~~

conformalpy provides several loss functions:

.. code-block:: python

   from conformalpy.risk_control import (
       miscoverage_loss,  # Standard 0/1 loss (equivalent to coverage)
       fnr_loss,          # False Negative Rate
       fdr_loss,          # False Discovery Rate
       precision_loss,    # Same as FDR
       recall_loss,       # Same as FNR
   )

**When to use each:**

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Loss
     - Controls
     - Use Case
   * - miscoverage_loss
     - P(Y not in C(X))
     - Standard coverage
   * - fnr_loss
     - Miss rate for positives
     - Medical diagnosis, fraud detection
   * - fdr_loss
     - False discovery rate
     - Scientific testing, precision-critical

The Monotonicity Requirement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Loss functions must be **monotone non-increasing** in set size:

- As prediction sets grow, loss should decrease
- This ensures the optimization is well-behaved

For example, FNR decreases when we include more classes (larger sets
are less likely to miss the positive class).

Custom Loss Functions
~~~~~~~~~~~~~~~~~~~~~

You can define custom loss functions:

.. code-block:: python

   def custom_loss(y_true, prediction_sets, **kwargs):
       """
       Compute loss for each sample.

       Parameters
       ----------
       y_true : ndarray
           True labels.
       prediction_sets : list of list of int
           Prediction sets.

       Returns
       -------
       losses : ndarray
           Loss value for each sample.
       """
       losses = np.zeros(len(y_true))
       for i, (y, s) in enumerate(zip(y_true, prediction_sets)):
           # Your loss logic here
           if y not in s:
               losses[i] = some_cost[y]
       return losses

   # Use custom loss
   crc = ConformalRiskController(
       model=model,
       loss_function=custom_loss,
       alpha=0.1,
   )

When to Use CRC
~~~~~~~~~~~~~~~

**Use CRC when:**

- You need to control a specific loss (FNR, FDR, custom)
- Some errors are more costly than others
- Coverage alone doesn't capture your goals
- Safety-critical domains (medical, fraud, security)

**Use standard conformal when:**

- Coverage is your primary concern
- All errors are equally important
- Simpler interpretation needed

CRC vs Standard CP: Key Difference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Aspect
     - Standard CP
     - Conformal Risk Control
   * - Target
     - P(Y in C(X)) >= 1-alpha
     - E[L(Y, C(X))] <= alpha
   * - Loss
     - Miscoverage (implicit)
     - Any monotone loss
   * - Use case
     - General coverage
     - Domain-specific risk

See the :ref:`sphx_glr_auto_examples_risk_control_plot_risk_control.py`
example for a complete CRC workflow with FNR control.

Multi-Label Risk Control
------------------------

For **multi-label classification** (document tagging, medical diagnosis
with comorbidities, etc.), conformalpy provides ``MultiLabelConformalClassifier``
with three calibration methods:

Methods
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 30 25 30

   * - Method
     - Guarantee
     - Loss Requirement
     - Best For
   * - **CRC**
     - E[L] <= alpha
     - Monotone only
     - Tightest sets
   * - **RCPS**
     - P(R <= alpha) >= 1-delta
     - Monotone only
     - Strongest guarantee
   * - **LTT**
     - Hypothesis testing
     - Any bounded loss
     - Non-monotone losses

Loss Functions
~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.risk_control import (
       multilabel_recall_loss,     # 1 - recall (MONOTONE)
       multilabel_precision_loss,  # 1 - precision (non-monotone)
       multilabel_hamming_loss,    # symmetric diff / K (non-monotone)
       multilabel_f1_loss,         # 1 - F1 (non-monotone)
   )

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from conformalpy.risk_control import MultiLabelConformalClassifier

   # CRC: control recall at 10% loss
   mlcc = MultiLabelConformalClassifier(
       model=multilabel_model,  # must have predict_proba()
       alpha=0.1,
       method='crc',
       loss='recall',
   )
   mlcc.calibrate(X_calib, y_calib)  # y_calib: (n_samples, n_labels) binary
   pred = mlcc.predict(X_test)        # returns (n_samples, n_labels) binary

   # Verify risk is controlled
   risk = mlcc.compute_risk(X_test, y_test)
   print(f"Empirical recall: {1 - risk:.3f}")

   # RCPS: stronger guarantee with delta parameter
   rcps = MultiLabelConformalClassifier(
       model=model, alpha=0.1, method='rcps', delta=0.1
   )

   # LTT: control precision (non-monotone loss!)
   ltt = MultiLabelConformalClassifier(
       model=model, alpha=0.2, method='ltt', loss='precision'
   )

Risk Curves
~~~~~~~~~~~

Visualize how risk varies with the threshold:

.. code-block:: python

   lambdas, risks = mlcc.get_risk_curve()
   plt.plot(lambdas, risks)
   plt.axhline(y=alpha, color='red', linestyle='--')
   plt.axvline(x=mlcc.lambda_, color='blue', linestyle='--')

**References:**

    Angelopoulos et al. (2022). "Conformal Risk Control." ICLR 2024.
    Bates et al. (2021). "Distribution-Free, Risk-Controlling Prediction Sets." JASA.

See the :ref:`sphx_glr_auto_examples_risk_control_plot_multilabel_risk_control.py`
example for a complete multi-label risk control workflow.

GPU Acceleration (Optional)
---------------------------

conformalpy supports optional GPU acceleration using CuPy for
large-scale applications where performance is critical.

Installation
~~~~~~~~~~~~

CuPy is an optional dependency:

.. code-block:: bash

   # Install conformalpy with GPU support
   pip install conformalpy[gpu]

   # Or install CuPy directly for your CUDA version
   pip install cupy-cuda12x  # CUDA 12.x
   pip install cupy-cuda11x  # CUDA 11.x

Check GPU Availability
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.backends import is_gpu_available, get_device_info

   # Check if GPU is available
   if is_gpu_available():
       print("GPU acceleration available!")

   # Get detailed device info
   info = get_device_info()
   print(f"GPU: {info['gpu_name']}")
   print(f"Memory: {info['gpu_memory'] / 1e9:.1f} GB")

Backend Configuration
~~~~~~~~~~~~~~~~~~~~~

Configure the compute backend globally:

.. code-block:: python

   from conformalpy.backends import set_backend, get_backend

   # Force CPU (useful for testing)
   set_backend("cpu")

   # Force GPU (raises error if unavailable)
   set_backend("gpu")

   # Auto-detect (default): uses GPU if available
   set_backend("auto")

   # Check current backend
   print(get_backend())

Using the Array Module
~~~~~~~~~~~~~~~~~~~~~~

The array module provides a unified interface for NumPy/CuPy:

.. code-block:: python

   from conformalpy.backends import get_array_module, to_numpy

   # Get the appropriate module (numpy or cupy)
   xp = get_array_module()

   # Create arrays using the selected backend
   arr = xp.array([1.0, 2.0, 3.0])

   # Perform operations
   result = xp.sum(arr)

   # Convert back to NumPy (always works)
   np_arr = to_numpy(arr)

GPU Accelerator
~~~~~~~~~~~~~~~

For optimized conformal prediction operations:

.. code-block:: python

   from conformalpy.backends.array_backend import GPUAccelerator

   # Initialize (falls back to CPU if no GPU)
   accel = GPUAccelerator(use_gpu=True)

   # Compute LAC scores
   scores = accel.compute_lac_scores(y_true, probas)

   # Compute quantile
   qhat = accel.compute_quantile(scores, alpha=0.1)

   # Generate prediction sets
   pred_sets = accel.predict_sets_batch(probas_test, qhat)

When to Use GPU
~~~~~~~~~~~~~~~

**GPU acceleration helps with:**

- Large calibration sets (>10,000 samples)
- Large batch predictions
- Repeated operations (hyperparameter tuning)
- Real-time applications

**CPU is sufficient for:**

- Small to medium datasets (<10,000 samples)
- One-time calibration and prediction
- Development and prototyping

For most use cases, the standard NumPy-based implementation is
fast enough. Consider GPU for production systems with high throughput
requirements.

See the :ref:`sphx_glr_auto_examples_performance_plot_gpu_acceleration.py`
example for performance benchmarks.

Deep Learning Integration (Optional)
------------------------------------

conformalpy supports PyTorch and Keras/TensorFlow models through
wrapper classes that adapt them to the sklearn-like interface.

Installation
~~~~~~~~~~~~

PyTorch and Keras are optional dependencies:

.. code-block:: bash

   # PyTorch support
   pip install conformalpy[torch]
   # or: pip install torch

   # Keras/TensorFlow support
   pip install conformalpy[keras]
   # or: pip install tensorflow

   # Both
   pip install conformalpy[deep-learning]

Check Availability
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from conformalpy.deep_learning import is_torch_available, is_keras_available

   print(f"PyTorch available: {is_torch_available()}")
   print(f"Keras available: {is_keras_available()}")

PyTorch Wrappers
~~~~~~~~~~~~~~~~

For PyTorch models, use TorchClassifierWrapper or TorchRegressorWrapper:

.. code-block:: python

   import torch
   import torch.nn as nn
   from conformalpy.deep_learning import TorchClassifierWrapper
   from conformalpy.classifier import ConformalClassifier
   from conformalpy.nonconformity.classification import lac_nonconformity

   # Define your PyTorch model
   class Classifier(nn.Module):
       def __init__(self, n_features, n_classes):
           super().__init__()
           self.fc1 = nn.Linear(n_features, 64)
           self.fc2 = nn.Linear(64, n_classes)

       def forward(self, x):
           x = torch.relu(self.fc1(x))
           return self.fc2(x)

   # Create and train model
   model = Classifier(20, 3)
   # ... train the model ...
   model.eval()

   # Wrap for conformal prediction
   wrapped = TorchClassifierWrapper(
       model,
       output_activation="softmax",  # Apply softmax to outputs
       device="cuda",                # Use GPU if available
       batch_size=256,               # Batch size for inference
   )

   # Use with ConformalClassifier
   cc = ConformalClassifier(
       model=wrapped,
       alpha=0.1,
       nonconformity_function=lac_nonconformity,
   )
   cc.calibrate(X_calib, y_calib)
   pred_sets = cc.predict(X_test)

For regression:

.. code-block:: python

   from conformalpy.deep_learning import TorchRegressorWrapper
   from conformalpy.regressor import ConformalRegressor

   wrapped = TorchRegressorWrapper(
       pytorch_regressor,
       device="cuda",
       batch_size=256,
   )

   cr = ConformalRegressor(model=wrapped, alpha=0.1)
   cr.calibrate(X_calib, y_calib)
   intervals = cr.predict_interval(X_test)

Keras Wrappers
~~~~~~~~~~~~~~

For Keras/TensorFlow models, use KerasClassifierWrapper or KerasRegressorWrapper:

.. code-block:: python

   from keras.models import Sequential
   from keras.layers import Dense
   from conformalpy.deep_learning import KerasClassifierWrapper
   from conformalpy.classifier import ConformalClassifier

   # Build Keras model
   keras_model = Sequential([
       Dense(64, activation='relu', input_shape=(20,)),
       Dense(32, activation='relu'),
       Dense(3, activation='softmax'),
   ])
   keras_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
   # keras_model.fit(X_train, y_train, epochs=50)

   # Wrap for conformal prediction
   wrapped = KerasClassifierWrapper(
       keras_model,
       batch_size=256,
       output_activation="auto",  # Auto-detect from final layer
   )

   # Use with ConformalClassifier
   cc = ConformalClassifier(model=wrapped, alpha=0.1)
   cc.calibrate(X_calib, y_calib)
   pred_sets = cc.predict(X_test)

Output Activation Options
~~~~~~~~~~~~~~~~~~~~~~~~~

The wrappers handle different model output formats:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Setting
     - Behavior
     - Use When
   * - "auto"
     - Detect from model architecture
     - Default choice
   * - "softmax"
     - Apply softmax (classification)
     - Logits output
   * - "sigmoid"
     - Apply sigmoid (binary)
     - Binary logits
   * - "none"
     - No transformation
     - Already probabilities

Key Features
~~~~~~~~~~~~

**Lazy Loading**: PyTorch and Keras are only imported when you use
the corresponding wrapper, not when importing conformalpy.

.. code-block:: python

   import conformalpy  # Does NOT require PyTorch/Keras

   # Only imports PyTorch when you need it
   from conformalpy.deep_learning import TorchClassifierWrapper

**sklearn Compatibility**: Wrappers implement ``__sklearn_is_fitted__``
to pass sklearn's fitted checks.

**Batch Processing**: Both wrappers support configurable ``batch_size``
for efficient inference on large datasets.

**Device Management**: PyTorch wrapper supports GPU acceleration
via the ``device`` parameter.

When to Use Wrappers
~~~~~~~~~~~~~~~~~~~~

**Use wrappers when:**

- You have a trained deep learning model
- You want conformal prediction guarantees
- You need the sklearn-like interface

**No wrapper needed if:**

- Your model already has ``predict_proba`` method
- You're using sklearn-compatible deep learning (e.g., skorch, scikeras)

See the :ref:`sphx_glr_auto_examples_deep_learning_plot_deep_learning.py`
example for a complete deep learning workflow.

Exchangeability Testing (Diagnostics)
--------------------------------------

Conformal prediction assumes **exchangeability** between calibration and
test data. The ``diagnostics`` module provides martingale-based tests to
validate this assumption.

The Core Idea
~~~~~~~~~~~~~

Under exchangeability, conformal p-values are uniformly distributed on
``[0, 1]``. Martingales are betting schemes that detect deviations from
uniformity. If the martingale value exceeds a threshold ``c``, the
probability of this under exchangeability is at most ``1/c``
(Ville's inequality).

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from conformalpy.diagnostics import ExchangeabilityTest

   # Test exchangeability between calibration and test scores
   et = ExchangeabilityTest(method='simple_jumper', threshold=100)
   result = et.test(calibration_scores, test_scores)

   if result['rejected']:
       print("Warning: exchangeability may be violated!")
       print(f"Max martingale: {result['max_martingale']:.2f}")
   else:
       print("No evidence against exchangeability")

**Available Methods:**

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Method
     - Description
     - Use Case
   * - ``simple_jumper``
     - Adaptive grid over epsilon values
     - General use (recommended)
   * - ``power``
     - Fixed epsilon power martingale
     - When you know the best epsilon

**Common Thresholds:**

.. list-table::
   :header-rows: 1
   :widths: 15 20 30

   * - Threshold
     - Significance
     - Interpretation
   * - 20
     - ~5%
     - Moderate evidence
   * - 100
     - ~1%
     - Strong evidence
   * - 1000
     - ~0.1%
     - Very strong evidence

Lower-Level API
~~~~~~~~~~~~~~~

For more control, use the martingale classes directly:

.. code-block:: python

   from conformalpy.diagnostics import (
       compute_conformal_p_values,
       PowerMartingale,
       SimpleJumper,
   )

   # Step 1: Compute p-values
   p_values = compute_conformal_p_values(calib_scores, test_scores)

   # Step 2: Run martingale test
   sj = SimpleJumper()
   values = sj.update(p_values)

   # Step 3: Check threshold
   if sj.exceeds_threshold(100):
       print(f"Exchangeability violated! Best epsilon: {sj.best_epsilon()}")

See :ref:`sphx_glr_auto_examples_getting_started_plot_exchangeability_test.py` for
a complete exchangeability testing example with drift detection.
