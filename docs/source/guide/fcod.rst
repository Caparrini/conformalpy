.. _guide_fcod:

Feature-Conditioned Outcome Distributions (FCODs)
===================================================

FCODs are an original contribution of conformalpy. They show how prediction
outcomes (SC, SI, MC, MU, etc.) vary as a function of input features,
revealing where a model is confident, uncertain, or prone to failure.

Unlike Partial Dependence Plots (PDPs) that show how *predictions* change
with features, FCODs show how *conformal outcomes* change — making them
directly actionable for operational decision-making.

Outcome Keys
~~~~~~~~~~~~~

FCODs use the outcome categories from :ref:`guide_outcomes`:

**Binary (K=2):** SC, SI, TS0, TS1

**Multiclass (K>2):** SC, SI, MC, MU

Prerequisites
~~~~~~~~~~~~~~

All FCOD functions require the prediction sets and true labels from a
conformal classifier evaluated on a test set:

.. code-block:: python

   # Assuming conf_clf is a calibrated ConformalClassifier
   prediction_sets = conf_clf.predict(X_test)  # list of sets
   # y_test is the array of true labels for the test set

Computing FCODs
~~~~~~~~~~~~~~~~

The simplest way to compute an FCOD is with ``compute_fcod``, which bins
a feature and calculates outcome proportions per bin:

.. code-block:: python

   from conformalpy.fcod import compute_fcod

   fcod = compute_fcod(
       feature_values=X_test[:, 0],
       prediction_sets=prediction_sets,
       y_true=y_test,
       n_grid=10,
   )
   # Returns a dict mapping outcome keys to arrays of proportions per bin

For smoother curves, use kernel-smoothed FCODs:

.. code-block:: python

   from conformalpy.fcod import compute_fcod_smoothed

   fcod_smooth = compute_fcod_smoothed(
       feature_values=X_test[:, 0],
       prediction_sets=prediction_sets,
       y_true=y_test,
       n_grid=100,
   )

Confidence Intervals
~~~~~~~~~~~~~~~~~~~~~

FCODs support both bootstrap and pointwise binomial confidence intervals:

.. code-block:: python

   from conformalpy.fcod import compute_fcod_with_ci, bootstrap_fcod_ci

   # Bootstrap CI
   fcod_ci = compute_fcod_with_ci(
       feature_values=X_test[:, 0],
       prediction_sets=prediction_sets,
       y_true=y_test,
       n_bootstrap=1000,
   )

   # Pointwise binomial CI
   from conformalpy.fcod import pointwise_binomial_ci
   ci = pointwise_binomial_ci(counts, totals, alpha=0.05)

Multi-Feature Analysis
~~~~~~~~~~~~~~~~~~~~~~~

Compute FCODs for multiple features at once:

.. code-block:: python

   from conformalpy.fcod import compute_multi_feature_fcod

   multi_fcod = compute_multi_feature_fcod(
       X=X_test,
       feature_names=feature_names,
       prediction_sets=prediction_sets,
       y_true=y_test,
       n_grid=10,
   )

For interaction effects between two features:

.. code-block:: python

   from conformalpy.fcod import compute_interaction_fcod

   interaction = compute_interaction_fcod(
       feature1_values=X_test[:, 0],
       feature2_values=X_test[:, 1],
       prediction_sets=prediction_sets,
       y_true=y_test,
       n_grid1=5,
       n_grid2=5,
   )

Visualization
~~~~~~~~~~~~~~

conformalpy provides several plotting functions for FCODs:

.. code-block:: python

   from conformalpy.fcod import plot_fcod, plot_stacked_fcod

   # Line plot showing outcome proportions vs feature
   plot_fcod(fcod, feature_name="income")

   # Stacked area plot
   plot_stacked_fcod(fcod, feature_name="income")

For comparing models side by side:

.. code-block:: python

   from conformalpy.fcod import plot_model_comparison_fcod

   plot_model_comparison_fcod(
       fcods={"RF": fcod_rf, "XGB": fcod_xgb},
       feature_name="income",
   )

Multi-feature grid and interaction plots:

.. code-block:: python

   from conformalpy.fcod import plot_multi_feature_fcod, plot_interaction_fcod

   plot_multi_feature_fcod(multi_fcod, feature_names=feature_names)
   plot_interaction_fcod(interaction, feature_names=("income", "age"))

Uncertainty zone visualization highlights regions of high uncertainty:

.. code-block:: python

   from conformalpy.fcod import plot_uncertainty_zones

   plot_uncertainty_zones(fcod, feature_name="income")

Practical Interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~

- **High SC proportion**: The model is confident and correct in this region.
  Automation-friendly.
- **High SI proportion**: The model is confident but wrong — a failure mode.
  Investigate model behavior in this feature range.
- **High MC/TS proportion**: The model is uncertain. Consider routing to human
  review or collecting more training data in this region.
- **High MU proportion** (multiclass): Multi-set predictions that miss the true
  label — a coverage failure. May indicate distribution shift or
  underrepresented subgroups.

See Also
~~~~~~~~~

- :ref:`guide_outcomes` — Outcome categorization details
- :ref:`sphx_glr_auto_examples_visualization_plot_outcome_fcod.py` — FCOD visualization example
- :ref:`sphx_glr_auto_examples_visualization_plot_fcod_model_comparison.py` — Model comparison example
