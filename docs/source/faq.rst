.. _faq:

Frequently Asked Questions
============================

Coverage and Calibration
-------------------------

**Why is my empirical coverage below the target?**

With finite calibration data, coverage will fluctuate around the target.
The guarantee is *probabilistic*: over repeated random splits, average
coverage will meet the target. With n calibration samples, expect
fluctuations of roughly :math:`\pm 1/\sqrt{n}`. Use more calibration
data for tighter coverage.

**How much calibration data do I need?**

As a rule of thumb, aim for at least 500 calibration samples for
reliable coverage. For class-conditional (Mondrian) coverage, you need
500+ samples *per class*. For Clustered CP with many classes, the
``gamma`` parameter controls the calibration split.

**What happens if I recalibrate with new data?**

Recalibration is safe and recommended when you get fresh data. The
coverage guarantee applies to the calibration set used most recently.
There's no "warm start" -- each calibration is independent.

Methods
-------

**What's the difference between LAC and APS?**

LAC uses ``1 - p_y`` (probability of true class). APS uses cumulative
probabilities sorted by rank. LAC produces smaller sets on average but
may produce empty sets. APS never produces empty sets but may produce
larger sets for uncertain samples. **Default: LAC.**

See the score functions comparison example in the gallery.

**When should I use CV+ instead of split conformal?**

Use CV+ when data is limited and you can't afford to "waste" samples on
a calibration set. CV+ uses all data for both training and calibration
via cross-validation. The trade-off: CV+ trains K models (one per fold),
so it's slower for expensive base models.

**Can I use conformalpy with PyTorch or Keras models?**

Yes. Use ``TorchClassifierWrapper`` / ``TorchRegressorWrapper`` for PyTorch,
or ``KerasClassifierWrapper`` / ``KerasRegressorWrapper`` for Keras. These
wrappers adapt deep learning models to the sklearn-like interface.
See :ref:`guide_deep_learning`.

**How do I handle distribution shift?**

Three options:

1. **Mild shift**: Use ``WeightedConformalClassifier`` with importance weights
2. **Temporal shift**: Use ``AdaptiveConformalClassifier`` (ACI) for online adaptation
3. **Severe shift**: Recalibrate on data from the new distribution

Practical Usage
----------------

**How do I save and load a calibrated model?**

.. code-block:: python

   from conformalpy import save_conformal_model, load_conformal_model
   save_conformal_model(cc, "model.pkl")
   cc = load_conformal_model("model.pkl")

See :ref:`guide_production`.

**Can I get prediction sets at multiple confidence levels?**

Yes, use runtime alpha:

.. code-block:: python

   cc.calibrate(X_cal, y_cal)  # Calibrate once
   sets_90 = cc.predict(X_test, alpha=0.10)  # 90% coverage
   sets_95 = cc.predict(X_test, alpha=0.05)  # 95% coverage

**How do I control False Negative Rate instead of coverage?**

Use Conformal Risk Control:

.. code-block:: python

   from conformalpy.risk_control import ConformalRiskController, fnr_loss
   crc = ConformalRiskController(model=model, loss_function=fnr_loss, alpha=0.05)

See :ref:`guide_risk_control`.

**What if my prediction sets are too large?**

Large prediction sets indicate high model uncertainty. Options:

1. Use a better base model (higher accuracy = smaller sets)
2. Try a different nonconformity function (RAPS produces smaller sets)
3. Increase alpha (accept lower coverage for smaller sets)
4. Use Mondrian CP to get class-conditional calibration

**How does conformalpy compare to MAPIE?**

conformalpy provides the operational framework (outcomes, zones, FCODs,
cost-benefit analysis) that MAPIE doesn't. MAPIE focuses on the
statistical methods. For migration guidance, see :ref:`migration`.
