.. _guide_fairness:

Fairness and Group Coverage
============================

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
   regions = np.array(['north', 'south', 'west', 'east'])  # Example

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

See the :ref:`sphx_glr_auto_examples_fairness_plot_flexible_mondrian.py`
example for a complete Flexible Mondrian workflow.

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
   # Defined below — see "Estimating Weights" section
   weights = estimate_weights_logistic(X_calib, X_test)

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

    Tibshirani, R. J., Barber, R. F., Candes, E. J., & Ramdas, A. (2019).
    "Conformal Prediction Under Covariate Shift." NeurIPS.

See the :ref:`sphx_glr_auto_examples_fairness_plot_weighted_conformal.py`
example for a complete Weighted CP workflow.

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

    Romano, Y., Sesia, M., & Candes, E. J. (2020).
    "With Malice Toward None: Assessing Uncertainty via Equalized Coverage."

See the :ref:`sphx_glr_auto_examples_fairness_plot_fair_conformal.py`
example for a complete fairness-aware workflow.
