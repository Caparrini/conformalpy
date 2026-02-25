.. _guide_regression:

Regression with Conformal Prediction
======================================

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

   import numpy as np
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

See the :ref:`sphx_glr_auto_examples_quickstart_plot_regression_basic.py` example for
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

References
----------

- **Split conformal regression**: Lei et al. (2018) :cite:`lei2018distribution`,
  Vovk et al. (2005) :cite:`vovk2005algorithmic`
- **CQR**: Romano et al. (2019) :cite:`romano2019conformalized`
- **Normalized CP**: Papadopoulos & Haralambous (2011) :cite:`papadopoulos2011normalized`,
  Lei et al. (2018) :cite:`lei2018distribution`
- **Jackknife+**: Barber et al. (2021) :cite:`barber2021predictive`,
  Vovk (2015) :cite:`vovk2015cross`
- **CPD**: Vovk et al. (2017) :cite:`vovk2017nonparametric`
- **Multi-output**: Lei & Wasserman (2014) :cite:`lei2014distribution`,
  Messoudi et al. (2021) :cite:`messoudi2021copula`
- **Winkler score**: Winkler (1972) :cite:`winkler1972scoring`
