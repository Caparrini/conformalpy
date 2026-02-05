.. _guide_risk_control:

Conformal Risk Control
========================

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
   losses = fnr_loss(y_test, pred_sets)
   fnr = losses[y_test == 1].mean()  # FNR only applies to positives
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
       # Define class-specific costs
       class_costs = {0: 10, 1: 100}  # Cost of missing each class
       losses = np.zeros(len(y_true))
       for i, (y, s) in enumerate(zip(y_true, prediction_sets)):
           if y not in s:
               losses[i] = class_costs.get(y, 1)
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

See the :ref:`sphx_glr_auto_examples_advanced_methods_plot_risk_control.py`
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

See the :ref:`sphx_glr_auto_examples_advanced_methods_plot_multilabel_risk_control.py`
example for a complete multi-label risk control workflow.
