# Conformalpy: Deep Analysis and Strategic Roadmap

> **Note (Feb 2026):** The CAP (Conformal Attribution of Predictability) module has been removed from the library as the methodology was scientifically invalidated.

## Related Documents

| Document | Purpose |
|----------|---------|
| `CP_LIBRARIES.md` | Comprehensive comparison of CP libraries in the Python ecosystem |
| `EXTENSION_PLAN.md` | Detailed implementation plan for multiclass and regression support |
| `CLAUDE.md` | Developer guidelines and project context |

## Executive Summary

**conformalpy** is a specialized Python library for conformal prediction focused on **binary classification** with a complete operational framework for P2P lending. While it excels in its niche (outcome categorization, operational decision framework), it lacks features standard in competitor libraries like [MAPIE](https://github.com/scikit-learn-contrib/MAPIE), [crepes](https://github.com/henrikbostrom/crepes), and [TorchCP](https://github.com/ml-stat-Sustech/TorchCP).

**Unique value proposition:** conformalpy is the only CP library with:
- Outcome categorization (SC/SI/TS0/TS1/Empty)
- Operational decision framework (zones, rules, cost-benefit)
- Outcome PDPs (visualize how outcomes vary with features)

---

## Part 1: Current State of conformalpy

### Strengths

| Category | Features | Assessment |
|----------|----------|------------|
| **Outcome Framework** | SC/SI/TS0/TS1/Empty categorization | **Unique** - No other library has this |
| **Operational Framework** | Zones, Decision Rules, Cost-Benefit | **Unique** - Production-ready decisions |
| **PDPs** | Outcome PDPs with bootstrap CIs | **Unique** - Visualize reliability by feature |
| **Visualization** | 20+ plot functions | **Strong** - Publication-ready |
| **Nonconformity** | LAC, APS, RAPS | **Standard** - Core methods covered |

### Current Limitations

| Limitation | Impact | Competitor Comparison |
|------------|--------|----------------------|
| **Binary classification only** | Cannot use for multiclass | MAPIE: Full multiclass support |
| **No regression support** | Major gap | MAPIE/Crepes: Full regression with CQR |
| **No time series** | Cannot handle temporal data | MAPIE: EnbPI, ACI methods |
| **No GPU acceleration** | Slow on large datasets | TorchCP: 90% faster inference |
| **No online/adaptive CP** | Cannot handle distribution shift | MAPIE: ACI, Conformal PID |
| **No multi-output** | Cannot handle multi-label | MAPIE: Risk control for multi-label |
| **scikit-learn only** | No deep learning | TorchCP: PyTorch native |

### Module Inventory (~95 functions)

```
conformalpy/
├── classifier/           # 1 class: ConformalClassifier
├── nonconformity/        # 3 functions: LAC, APS, RAPS
├── evaluation/           # 17+ metrics and reports
├── outcomes/             # 12 functions: categorization, SI analysis
├── framework/            # 30+ functions: zones, decisions, impact, value analysis
├── pdp/                  # 14+ functions: PDPs with CIs
├── plots/                # 17+ visualization functions
└── utils/                # 1 function: check_class_balance
```

---

## Part 2: Competitor Analysis

### MAPIE (sklearn-contrib) - Market Leader

**Version:** 1.2.0 | **Stars:** 1,400+ | **Status:** Active development

| Feature | MAPIE | conformalpy |
|---------|-------|-------------|
| Classification | ✅ Full (ICP, CV+, Mondrian) | ✅ ICP + Mondrian |
| Regression | ✅ Full (Naive, Jackknife+, CQR, CQR-r) | ❌ None |
| Time Series | ✅ EnbPI, ACI, MAPIE-TS | ❌ None |
| Multi-label | ✅ Risk Control | ❌ None |
| Mondrian | ✅ Per-group calibration | ✅ Per-class only |
| GPU | ❌ No | ❌ No |
| Documentation | ✅ Excellent | ⚠️ Basic |

**MAPIE v1 Key Features:**
- Conformal Risk Control (beyond just coverage)
- Local/subgroup guarantees via Mondrian
- 2025 roadmap: LLM uncertainty quantification

### Crepes - Academic Focus

**Status:** Active (COPA 2024 paper)

| Feature | Crepes | conformalpy |
|---------|--------|-------------|
| P-values | ✅ Full support | ✅ `predict_p_values` |
| CPD (Conformal Predictive Distributions) | ✅ Yes | ❌ No |
| Mondrian categories | ✅ Flexible | ⚠️ Class-only |
| Speed | ⚠️ Slower (compares against all calibration) | ✅ Faster (quantile-based) |

### TorchCP - Deep Learning

**Status:** New (2024)

| Feature | TorchCP | conformalpy |
|---------|---------|-------------|
| Backend | PyTorch | NumPy/sklearn |
| GPU | ✅ Yes | ❌ No |
| GNN support | ✅ Yes | ❌ No |
| LLM support | ✅ Yes | ❌ No |
| Training integration | ✅ CP-aware training | ❌ Post-hoc only |

### nonconformist - Legacy

**Status:** Unmaintained since 2017, incompatible with modern sklearn

---

## Part 3: State-of-the-Art Methods (2024-2025)

### Regression Methods

| Method | Description | Implemented? |
|--------|-------------|--------------|
| **CQR** (Conformalized Quantile Regression) | Combines quantile regression + CP for adaptive intervals | ❌ |
| **CQR-r** | CQR with symmetric residuals | ❌ |
| **UACQR** | Uncertainty-aware CQR (2024) | ❌ |
| **CCQR** | Composite CQR averaging multiple quantile pairs | ❌ |
| **LCMQR** | Localized Conformal Multi-Quantile Regression | ❌ |

### Time Series Methods

| Method | Description | Implemented? |
|--------|-------------|--------------|
| **ACI** (Adaptive Conformal Inference) | Online adjustment for non-exchangeable data | ❌ |
| **AgACI** | Aggregated ACI | ❌ |
| **DtACI** | Distribution-tracking ACI | ❌ |
| **Conformal PID** | Generalized ACI with PID control | ❌ |
| **EnbPI** | Ensemble Batch Prediction Intervals | ❌ |
| **SPCI** | Sequential Predictive Conformal Inference | ❌ |
| **CopulaCPTS** | Copula-based multi-step ahead | ❌ |

### Classification Methods (Beyond Current)

| Method | Description | Implemented? |
|--------|-------------|--------------|
| **LAC** (Least Ambiguous Classifier) | Threshold on softmax (1 - P(y)) | ✅ `lac_nonconformity` |
| **APS** (Adaptive Prediction Sets) | Cumulative probability scoring | ✅ `aps_nonconformity` |
| **RAPS** (Regularized APS) | APS + set size penalty | ✅ `raps_nonconformity` |
| **Class-conditional (Mondrian)** | Per-class calibration | ✅ `mondrian=True` |
| **CV+** | Cross-validation+ for smaller calibration sets | ❌ |
| **Jackknife+** | Leave-one-out approximation | ❌ |
| **Top-K** | Fixed-size prediction sets | ❌ |

### Risk Control Methods

| Method | Description | Implemented? |
|--------|-------------|--------------|
| **Conformal Risk Control** | Generalized loss functions beyond miscoverage | ❌ |
| **Learn Then Test** | Calibrate to control any loss | ❌ |
| **Multi-label Risk** | Control FNR, precision, recall | ❌ |
| **CRA** (Conformal Risk Adaptation) | Conditional risk for segmentation | ❌ |

### Deep Learning Integration

| Method | Description | Implemented? |
|--------|-------------|--------------|
| **ConfTr** | Conformal training (differentiable) | ❌ |
| **Regularized Adaptive Prediction Sets** | Training with CP loss | ❌ |
| **Conformal LLM** | Uncertainty for language models | ❌ |

---

## Part 4: Gap Analysis

### Critical Gaps (Must Have)

| Gap | Business Impact | Effort |
|-----|-----------------|--------|
| **Regression support** | Cannot use for continuous outcomes | High |
| **Multiclass classification** | Limited to binary problems | Medium |
| **CV+ / Jackknife+** | Need more data for calibration | Medium |

### Important Gaps (Should Have)

| Gap | Business Impact | Effort |
|-----|-----------------|--------|
| **Time series (ACI)** | Cannot handle distribution shift | High |
| **CQR for regression** | Adaptive intervals for heteroscedasticity | Medium |
| **Better Mondrian** | Group-based calibration (not just class) | Low |
| **Conformal Risk Control** | Beyond just coverage guarantees | Medium |

### Nice-to-Have Gaps

| Gap | Business Impact | Effort |
|-----|-----------------|--------|
| **GPU acceleration** | Faster inference on large datasets | High |
| **Deep learning backend** | PyTorch/TensorFlow integration | High |
| **Multi-label support** | Complex prediction tasks | Medium |
| **LLM integration** | GenAI uncertainty | High |

---

## Part 5: Strategic Roadmap

### Phase 1: Foundation Strengthening (Q1 2025)
**Goal:** Make conformalpy a complete classification library

| Task | Priority | Effort | Dependencies |
|------|----------|--------|--------------|
| 1.1 Multiclass outcome categorization | P0 | Medium | None |
| 1.2 CV+ implementation | P0 | Medium | None |
| 1.3 Jackknife+ implementation | P1 | Medium | None |
| 1.4 Flexible Mondrian (any grouping variable) | P1 | Low | None |
| 1.5 Top-K prediction sets | P2 | Low | None |
| 1.6 LAC (Least Ambiguous Classifier) | P2 | Low | None |

**Deliverables:**
- `ConformalClassifier` supports n_classes > 2
- `Outcome` enum extended for multiclass (SC, SI, TS_k for each class)
- New `cv_plus=True` and `jackknife_plus=True` options
- `mondrian_groups` parameter for arbitrary grouping

### Phase 2: Regression Module (Q2 2025)
**Goal:** Add full regression support with SOTA methods

| Task | Priority | Effort | Dependencies |
|------|----------|--------|--------------|
| 2.1 `ConformalRegressor` base class | P0 | Medium | None |
| 2.2 Naive conformal regression | P0 | Low | 2.1 |
| 2.3 CQR (Conformalized Quantile Regression) | P0 | Medium | 2.1 |
| 2.4 CQR-r (symmetric) | P1 | Low | 2.3 |
| 2.5 Jackknife+ for regression | P1 | Medium | 2.1 |
| 2.6 CV+ for regression | P1 | Medium | 2.1 |
| 2.7 Regression evaluation metrics | P0 | Low | 2.1 |
| 2.8 Regression visualization | P1 | Medium | 2.1 |

**Deliverables:**
- New `conformalpy.regressor` module
- `ConformalRegressor` class with `predict_interval(X)` method
- Nonconformity functions: `absolute_residual`, `scaled_residual`, `quantile_residual`
- Metrics: `coverage_score`, `average_width`, `conditional_coverage`
- Plots: `plot_prediction_intervals`, `plot_coverage_by_feature`

### Phase 3: Time Series & Online Learning (Q3 2025)
**Goal:** Handle temporal data and distribution shift

| Task | Priority | Effort | Dependencies |
|------|----------|--------|--------------|
| 3.1 `ConformalTimeSeries` base class | P0 | High | 2.1 |
| 3.2 ACI (Adaptive Conformal Inference) | P0 | High | 3.1 |
| 3.3 EnbPI for time series | P1 | Medium | 3.1 |
| 3.4 Online learning interface | P1 | Medium | 3.1 |
| 3.5 DtACI (distribution-tracking) | P2 | Medium | 3.2 |
| 3.6 Conformal PID control | P2 | Medium | 3.2 |
| 3.7 Multi-step ahead forecasting | P1 | High | 3.1 |

**Deliverables:**
- New `conformalpy.timeseries` module
- `ConformalTimeSeries` with `update(y_new)` for online learning
- `ACIClassifier`, `ACIRegressor` for adaptive inference
- Coverage tracking over time

### Phase 4: Advanced Features (Q4 2025)
**Goal:** Add advanced SOTA methods

| Task | Priority | Effort | Dependencies |
|------|----------|--------|--------------|
| 4.1 Conformal Risk Control framework | P1 | High | None |
| 4.2 Multi-label classification | P2 | Medium | 4.1 |
| 4.3 UACQR (Uncertainty-Aware CQR) | P2 | Medium | 2.3 |
| 4.4 Localized conformal prediction | P2 | Medium | None |
| 4.5 Conditional coverage metrics | P1 | Low | None |
| 4.6 Calibration diagnostics | P1 | Low | None |

### Phase 5: Performance & Ecosystem (2026)
**Goal:** Scale and integrate

| Task | Priority | Effort | Dependencies |
|------|----------|--------|--------------|
| 5.1 GPU acceleration (optional CuPy backend) | P2 | High | None |
| 5.2 PyTorch wrapper | P2 | High | None |
| 5.3 Parallel bootstrap | P1 | Medium | None |
| 5.4 Model persistence improvements | P2 | Low | None |
| 5.5 Integration tests with real datasets | P1 | Medium | All |

---

## Part 6: Detailed Implementation Specifications

### 6.1 Multiclass Outcome Extension

```python
# Current (binary only)
class Outcome(str, Enum):
    SC = "SC"      # Single Correct
    SI = "SI"      # Single Incorrect
    TS0 = "TS0"    # Two-Set, true=0
    TS1 = "TS1"    # Two-Set, true=1
    EMPTY = "Empty"

# Proposed (multiclass)
class Outcome(str, Enum):
    SC = "SC"           # Single Correct (any class)
    SI = "SI"           # Single Incorrect (singleton, wrong)
    PARTIAL = "Partial" # Multi-set containing true label
    MISSING = "Missing" # Multi-set NOT containing true label
    FULL = "Full"       # All classes included
    EMPTY = "Empty"     # No classes

def categorize_outcomes_multiclass(prediction_sets, y_true, n_classes):
    """
    Multiclass outcome categorization.

    Returns
    -------
    outcomes : array of Outcome
    details : dict with
        - true_class_rank: position of true class in set (1=best)
        - set_size: size of prediction set
        - efficiency: 1 - (set_size - 1) / (n_classes - 1)
    """
```

### 6.2 Conformal Regressor API

```python
class ConformalRegressor:
    """
    Conformal prediction for regression.

    Parameters
    ----------
    model : estimator
        Fitted model with `predict` method.
        For CQR: must have `predict` returning (lower, upper) quantiles.

    method : str, default="naive"
        One of: "naive", "cqr", "cqr_r", "jackknife_plus", "cv_plus"

    alpha : float, default=0.1
        Miscoverage level. Prediction intervals target 1-α coverage.

    conformity_score : callable, optional
        Custom nonconformity score function.

    cv : int or CV splitter, default=None
        For cv_plus method.
    """

    def calibrate(self, X_calib, y_calib):
        """Calibrate on held-out data."""

    def predict_interval(self, X, alpha=None):
        """
        Predict intervals.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2)
            Lower and upper bounds for each sample.
        """

    def predict_quantiles(self, X, quantiles=[0.05, 0.5, 0.95]):
        """Predict arbitrary quantiles (for CQR)."""
```

### 6.3 ACI (Adaptive Conformal Inference)

```python
class AdaptiveConformalClassifier:
    """
    Adaptive Conformal Inference for non-exchangeable data.

    Dynamically adjusts alpha based on observed coverage.

    Parameters
    ----------
    model : estimator
        Base classifier with predict_proba.

    target_coverage : float, default=0.9
        Target coverage level.

    gamma : float, default=0.005
        Learning rate for alpha adjustment.

    method : str, default="aci"
        One of: "aci", "dt_aci", "conformal_pid"
    """

    def update(self, X_new, y_new):
        """
        Update with new observation.

        Adjusts internal alpha based on whether prediction set
        contained the true label.
        """

    def predict(self, X):
        """Predict with current adaptive alpha."""

    @property
    def coverage_history(self):
        """Track coverage over time."""

    @property
    def alpha_history(self):
        """Track alpha adjustments over time."""
```

### 6.4 Conformal Risk Control

```python
class ConformalRiskController:
    """
    Conformal Risk Control for general loss functions.

    Extends conformal prediction beyond miscoverage to control
    arbitrary loss functions (FNR, precision, custom losses).

    Parameters
    ----------
    model : estimator
        Base model.

    loss_fn : callable
        Loss function: loss(y_true, prediction_set) -> float

    target_risk : float
        Maximum acceptable expected loss.

    Examples
    --------
    # Control false negative rate
    def fnr_loss(y_true, pred_set):
        return int(y_true not in pred_set and y_true == 1)

    crc = ConformalRiskController(model, loss_fn=fnr_loss, target_risk=0.05)
    """

    def calibrate(self, X_calib, y_calib):
        """Find threshold that controls risk."""

    def predict(self, X):
        """Predict with risk-controlled sets."""
```

---

## Part 7: Competitive Positioning

### Current Position
- **Niche leader** in operational conformal prediction for credit scoring
- **Unique** in outcome categorization and decision framework
- **Limited** to binary classification, no regression/time series

### Target Position (End of 2025)
- **Full-featured** conformal prediction library
- **Operational focus** remains differentiator
- **Research-grade** with SOTA methods
- **Production-ready** with comprehensive testing

### Differentiation Strategy

| Competitor | Their Focus | Our Differentiation |
|------------|-------------|---------------------|
| MAPIE | Breadth, sklearn-contrib | Depth in explainability, operational framework |
| Crepes | Academic, CPD | Production-ready, decision support |
| TorchCP | Deep learning, speed | sklearn compatibility, interpretability |

### Recommended Tagline
> "conformalpy: From prediction uncertainty to operational decisions"

---

## Part 8: Resource Estimates

### Development Effort

| Phase | Duration | Developer Months |
|-------|----------|------------------|
| Phase 1: Foundation | 3 months | 2-3 |
| Phase 2: Regression | 3 months | 3-4 |
| Phase 3: Time Series | 3 months | 4-5 |
| Phase 4: Advanced | 3 months | 3-4 |
| Phase 5: Performance | 3 months | 2-3 |
| **Total** | **15 months** | **14-19** |

### Testing Requirements
- Unit tests for all new functions (pytest)
- Integration tests with real datasets
- Benchmark comparisons vs MAPIE/Crepes
- Documentation with Sphinx examples

---

## Part 9: Quick Wins (Can Implement Now)

These improvements require minimal effort but add significant value:

1. **Flexible Mondrian** - Allow any grouping variable, not just y_true
2. **Coverage calibration plot** - Show calibration curve (expected vs observed)
3. **Efficiency metrics** - Average set size, conditional efficiency
4. **Model comparison utilities** - Side-by-side comparison helper
5. **Export utilities** - Save/load calibrated conformal predictors
6. **Parallel bootstrap** - Use joblib for CI computation
7. **Better error messages** - More informative validation errors
8. **Type hints** - Full typing for IDE support

---

## References

### Core Papers
1. Romano, Patterson, Candès (2019). "Conformalized Quantile Regression" [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)
2. Gibbs & Candès (2021). "Adaptive Conformal Inference Under Distribution Shift"
3. Angelopoulos et al. (2024). "Conformal Risk Control" [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)
4. Bostrom (2024). "Conformal Prediction in Python with crepes" [COPA 2024](https://proceedings.mlr.press/v230/bostrom24a.html)

### Libraries
- [MAPIE Documentation](https://mapie.readthedocs.io/)
- [Crepes GitHub](https://github.com/henrikbostrom/crepes)
- [TorchCP Paper](https://arxiv.org/abs/2402.12683)
- [nonconformist GitHub](https://github.com/donlnz/nonconformist)

---

*Document revised: February 2026*
*conformalpy version: 0.0.3*

See `CP_LIBRARIES.md` for full competitor comparison and `EXTENSION_PLAN.md` for implementation details.
