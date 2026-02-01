# State of the Art: Conformal Prediction Libraries (Python)

*Analysis as of February 2026*

---

## 1. Overview of the Landscape

The conformal prediction (CP) software ecosystem in Python has matured significantly since 2021, driven by growing academic interest and real-world demand for distribution-free uncertainty quantification. The landscape comprises roughly **8 actively maintained libraries** plus several niche or legacy projects.

### Community Traction (GitHub stars, early 2026)

| Library | Stars | First Release | Active Maint. | sklearn Integration |
|---------|-------|---------------|---------------|---------------------|
| **MAPIE** | ~1,600+ | 2021 | ✅ Very active | ⭐⭐⭐⭐⭐ (scikit-learn-contrib) |
| **conformal-prediction** (Angelopoulos) | ~1,300+ | 2022 | ⚠️ Educational repo | ⭐ (notebooks, not a library) |
| **crepes** | ~400+ | 2022 | ✅ Active | ⭐⭐⭐⭐ (Wrapper pattern) |
| **TorchCP** | ~350+ | 2023 | ✅ Active | ⭐ (PyTorch-native) |
| **PUNCC** | ~300+ | 2022 | ✅ Active | ⭐⭐⭐ (BasePredictor wrapper) |
| **nonconformist** | ~480+ | 2015 | ❌ Unmaintained | ⭐⭐⭐⭐ (designed for sklearn) |
| **venn-abers** | ~200+ | 2021 | ⚠️ Low activity | ⭐⭐⭐ (sklearn estimator wrapper) |
| **conformal-tights** | ~120+ | 2024 | ✅ Active | ⭐⭐⭐ (sklearn meta-estimator) |
| **conformalpy** | New | 2025 | ✅ Active | ⭐⭐⭐⭐ (sklearn conventions) |

### Library Focus Areas

```
                        Classification                    Regression
                    Binary      Multiclass           Split    CQR/Quantile
    ┌──────────────────────────────────────────────────────────────────────┐
    │  MAPIE         ✅           ✅                  ✅          ✅        │
    │  crepes        ✅           ✅                  ✅          ❌        │
    │  PUNCC         ✅           ✅                  ✅          ❌        │
    │  TorchCP       ✅           ✅                  ✅          ❌        │
    │  conformalpy   ✅           ❌ (planned)        ❌ (planned) ❌       │
    │  venn-abers    ✅           ✅                  ❌          ❌        │
    │  conf-tights   ❌           ❌                  ✅          ✅        │
    └──────────────────────────────────────────────────────────────────────┘

                        Unique Capabilities
    ┌──────────────────────────────────────────────────────────────────────┐
    │  MAPIE         Time series, Risk control, Mondrian, CV+/Jackknife+  │
    │  crepes        CPS (full distributions), p-values, OOB calibration  │
    │  PUNCC         Object detection, Anomaly detection, Dual API        │
    │  TorchCP       GPU acceleration, GNNs, LLMs, Conformal training     │
    │  conformalpy   Outcome framework, Operational decisions, PDPs       │
    │  venn-abers    Venn-ABERS calibration (probability intervals)       │
    │  conf-tights   Coherent quantiles, Time series (Darts)              │
    └──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Library-by-Library Analysis

### 2.1 MAPIE — The Market Leader

**Origin:** Quantmetry / Capgemini Invent, part of scikit-learn-contrib since 2021. MAPIE v1 released mid-2025.

**Strong points:**
- **Best sklearn integration.** Native `fit()`/`predict()` API. Works in sklearn pipelines.
- **Broadest method coverage:** 20+ methods spanning regression (Jackknife+, CV+, CQR), classification (LAC, APS, RAPS), time series (EnbPI), and risk control (RCPS).
- **Mondrian conformal prediction** in v1: group-conditional coverage.
- **Multi-framework wrapping:** TensorFlow and PyTorch models can be wrapped.
- **Best documentation:** Extensive gallery, well-structured API docs.
- **Active community:** Capgemini, confiance.ai, INRIA. Peer-reviewed at COPA 2023.

**Weak points:**
- No Venn-ABERS predictors or conformal predictive systems (CPS).
- No native p-value output or exchangeability testing.
- No explicit covariate shift handling (weighted CP).
- Computation can be slow for CV+/Jackknife+ with large datasets.
- v1 API breaking changes from earlier versions.

**Best for:** General-purpose CP with sklearn models, time series, risk control.

---

### 2.2 crepes — Theoretically Rich

**Origin:** Henrik Boström (KTH), COPA 2022. Version 0.9.x.

**Strong points:**
- **Conformal Predictive Systems (CPS):** Complete cumulative distributions, not just intervals. Unique capability.
- **Mondrian conformal:** Built-in support for conditional coverage.
- **p-value output:** Stays closer to original Vovk/Gammerman framework.
- **Out-of-bag (OOB) calibration:** Use OOB predictions from bagging models.
- **Exchangeability testing** via conformal martingales.
- **Lightweight and fast:** 10x faster than MAPIE for basic tasks.
- **Semi-online conformal predictors:** Update calibration incrementally.

**Weak points:**
- Smaller community and less documentation than MAPIE.
- No CQR, no time series methods, no risk control.
- Classification support less mature than regression.
- No deep learning wrappers.

**Best for:** Academic research, CPS output, OOB calibration, exchangeability testing.

---

### 2.3 PUNCC — Clean Architecture

**Origin:** IRT Saint-Exupéry / DEEL project, COPA 2023.

**Strong points:**
- **Dual API:** High-level for standard procedures + low-level for customization.
- **Broad task coverage:** Regression, classification, anomaly detection, **object detection** (unique).
- **Framework agnostic:** BasePredictor wraps any model.
- **Built-in metrics and plotting.**
- **HuggingFace NLP tutorial.**

**Weak points:**
- Smaller community than MAPIE.
- No Venn-ABERS, CPS, p-values, or Mondrian CP.
- sklearn integration is indirect (requires wrapping).
- No CQR out of the box.

**Best for:** Object detection, anomaly detection, custom nonconformity research.

---

### 2.4 TorchCP — Deep Learning Native

**Origin:** SUSTech (Hongxin Wei), 2024. PyTorch-native.

**Strong points:**
- **GPU acceleration:** Full batch processing, significantly faster for deep learning.
- **Broadest DL task coverage:** Classification, regression, GNNs, **LLMs** (unique).
- **Rich score functions:** LAC, APS, SAPS, RAPS, SNAPS for GNNs.
- **Training methods:** ConfTr (Conformal Training) for tighter prediction sets.
- **p-value computation** and CPS supported in recent versions.
- **100% test coverage.**

**Weak points:**
- Not sklearn-compatible. Pure PyTorch.
- Requires PyTorch ecosystem.
- No tabular data focus.
- No Mondrian CP, CQR, or time series methods.

**Best for:** Deep learning (images, NLP, graphs), GPU-accelerated inference.

---

### 2.5 conformalpy — Operational Focus (This Library)

**Origin:** Research library for P2P lending applications, 2025. Version 0.0.3.

**Strong points:**
- **Outcome categorization framework:** SC/SI/TS0/TS1/Empty — unique decomposition of prediction outcomes. No other library has this.
- **Operational decision framework:** Zones (Safe/Uncertain/Problematic), decision rules (auto-approve/reject/manual review), cost-benefit analysis. Production-ready.
- **Value analysis:** Breakeven accuracy calculation, CP value scenarios, cost reduction metrics.
- **Outcome PDPs:** Visualize how outcomes vary with features using partial dependence plots with bootstrap CIs. Unique capability.
- **Rich visualization:** 20+ plot functions, publication-ready.
- **SI error analysis:** Detailed breakdown of singleton incorrect predictions with confusion matrices.
- **sklearn conventions:** NumPy docstrings, scikit-learn API patterns.

**Weak points:**
- **Binary classification only** (multiclass planned for v0.1.0).
- **No regression support** (planned for v0.2.0).
- No CV+/Jackknife+, no time series, no CPS.
- Smaller community (new library).

**Best for:** Binary classification with operational deployment, P2P lending, credit scoring, human-AI collaboration systems.

**Unique differentiators vs competitors:**

| Feature | conformalpy | MAPIE | crepes | PUNCC |
|---------|-------------|-------|--------|-------|
| Outcome categorization (SC/SI/TS) | ✅ | ❌ | ❌ | ❌ |
| Operational zones | ✅ | ❌ | ❌ | ❌ |
| Decision rules framework | ✅ | ❌ | ❌ | ❌ |
| Cost-benefit analysis | ✅ | ❌ | ❌ | ❌ |
| CP value analysis | ✅ | ❌ | ❌ | ❌ |
| Outcome PDPs | ✅ | ❌ | ❌ | ❌ |
| SI error analysis | ✅ | ❌ | ❌ | ❌ |

---

### 2.6 conformal-tights — Coherent Quantiles

**Origin:** Radix AI, 2024. Focused on regression.

**Strong points:**
- **Coherent quantile predictions:** Solves quantile crossing problem.
- **Two-level conformal calibration:** Absolute + relative residuals.
- **Darts integration:** Time series forecasting support.
- **Data efficient:** Works with small calibration sets.
- **Pandas-friendly output.**

**Weak points:**
- **Regression only.** No classification support.
- Narrow scope compared to MAPIE.

**Best for:** Regression with quantile models, time series with Darts.

---

### 2.7 venn-abers — Probability Calibration

**Origin:** Ivan Petej, implements original VA paper with Vovk.

**Strong points:**
- **Only dedicated Venn-ABERS implementation.**
- **Both binary and multi-class** (Manokhin's multi-class IVAP).
- **Inductive and cross-conformal modes.**
- **Theoretically grounded:** Distribution-free calibrated probabilities.
- **Outputs probability intervals [p0, p1].**

**Weak points:**
- **Narrow scope:** Only probability calibration, no prediction intervals.
- Low maintenance activity.
- No Mondrian Venn-ABERS.

**Best for:** Calibrated probability of default (PD) estimation, regulatory compliance.

---

### 2.8 nonconformist — Legacy Pioneer

**Origin:** Henrik Linusson et al., 2015-2020. First proper CP library for Python.

**Status:** ❌ **Unmaintained.** Incompatible with recent sklearn versions.

**Historical significance:** Many current libraries drew inspiration from it. Implemented both ICP and TCP (Transductive CP, rare elsewhere).

**Recommendation:** Avoid for new projects. Migrate to MAPIE or crepes.

---

## 3. Feature Comparison Matrix

| Feature | MAPIE | crepes | PUNCC | TorchCP | conformalpy | venn-abers | conf-tights |
|---------|:-----:|:------:|:-----:|:-------:|:-----------:|:----------:|:-----------:|
| **Classification** |
| Binary | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| Multiclass | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ |
| LAC/Hinge | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ |
| APS | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| RAPS | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| **Regression** |
| Split conformal | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ✅ |
| CQR | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| Jackknife+/CV+ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Advanced** |
| Mondrian CP | ✅ | ✅ | ❌ | ❌ | ✅ | ❌ | ❌ |
| Time series | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ | ✅ |
| Risk control | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| CPS (full distributions) | ❌ | ✅ | ❌ | Partial | ❌ | ❌ | ❌ |
| p-value output | ❌ | ✅ | ❌ | ✅ | ✅ | ❌ | ❌ |
| OOB calibration | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Exchangeability testing | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Operational** |
| Outcome categorization | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| Decision rules | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| Cost-benefit analysis | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| Outcome PDPs | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| **Infrastructure** |
| GPU acceleration | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Object detection | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| LLM support | Planned | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Anomaly detection | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| sklearn fit/predict | ✅ | ✅ | Indirect | ❌ | ✅ | ✅ | ✅ |
| Venn-ABERS | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |

---

## 4. What Is Lacking Across the Ecosystem

These are significant gaps that no single library fully addresses:

### 4.1 Conditional Coverage
The **holy grail** of CP. Marginal coverage is easy; ensuring coverage holds conditional on features is theoretically impossible without assumptions. MAPIE's Mondrian CP is a step forward but requires predefined groups.

### 4.2 Covariate Shift
Despite Tibshirani et al. (2019) providing a framework for weighted CP under covariate shift, **no major library natively implements it** (only crepes-weighted as extension).

### 4.3 Unified CP + Calibration
No library combines conformal prediction sets with Venn-ABERS calibration in a single pipeline. Requires manual integration.

### 4.4 Operational Frameworks
**conformalpy is unique** in providing operational decision support (zones, rules, cost-benefit). Other libraries focus purely on the statistical methodology.

### 4.5 Conformal Explanations
The intersection of CP and XAI is barely addressed. Why is a prediction set large? Why is coverage poor for certain subgroups? conformalpy's outcome PDPs are a step toward addressing this.

### 4.6 Multi-output / Multivariate CP
Most libraries handle single-output problems. Multivariate prediction regions (e.g., joint PD + LGD prediction) are absent.

### 4.7 Conformal Prediction for Survival Analysis
Time-to-event prediction with CP bands is not available in any production library.

### 4.8 Streaming / Online CP
Only crepes has semi-online support. True online CP with ACI (Adaptive Conformal Inference) is not in production libraries.

---

## 5. Positioning conformalpy

### Current Niche
**Operational conformal prediction for binary classification**, specifically targeting:
- P2P lending / credit scoring
- Human-AI collaboration systems
- Production deployment with decision rules

### Competitive Advantages

| Advantage | Description |
|-----------|-------------|
| **Outcome Framework** | Only library that decomposes predictions into SC/SI/TS outcomes |
| **Decision Support** | Zones, rules, cost-benefit — ready for production |
| **Interpretability** | Outcome PDPs explain *why* CP behaves as it does |
| **Practitioner Focus** | Designed for deployment, not just research |

### Current Gaps vs Competitors

| Gap | Impact | Planned |
|-----|--------|---------|
| Binary only | Cannot use for multiclass | v0.1.0 |
| No regression | Major gap | v0.2.0 |
| No CV+/Jackknife+ | Less data-efficient | v0.3.0 |
| No time series | Cannot handle temporal | Future |

### Strategic Position

```
                    Research Focus ◄─────────────────────► Production Focus
                           │                                      │
                           │         crepes                       │
                           │           │                          │
    Theoretical   ─────────┼───────────┼──────────────────────────┼───── Operational
    (methods)              │           │                          │      (deployment)
                           │        MAPIE                         │
                           │           │                    conformalpy
                           │         PUNCC                        │
                           │           │                          │
                           │        TorchCP                       │
                           │                                      │
                    Deep Learning ◄─────────────────────► Tabular/sklearn
```

**conformalpy occupies a unique position:** production-focused, operational, sklearn-compatible, with unique interpretability features.

---

## 6. Recommendations by Use Case

| Use Case | Primary | Secondary |
|----------|---------|-----------|
| **Quick prediction intervals (sklearn)** | MAPIE | crepes |
| **Binary classification with operations** | **conformalpy** | MAPIE |
| **Calibrated PD probabilities** | venn-abers | — |
| **Full conformal predictive distributions** | crepes | — |
| **Deep learning (images, NLP, GNNs)** | TorchCP | PUNCC |
| **Custom nonconformity scores** | PUNCC | crepes |
| **Mondrian / group-conditional CP** | MAPIE | crepes |
| **Time series forecasting** | MAPIE | conf-tights |
| **Object detection** | PUNCC | — |
| **Human-AI collaboration** | **conformalpy** | — |
| **Cost-benefit analysis** | **conformalpy** | — |

---

## 7. conformalpy Extension Roadmap

### Version 0.1.0 — Multiclass Classification
- Generalized outcome categorization (SC, SI, Covered, Uncovered, Full, Empty)
- ConformalClassifier for n_classes > 2
- Updated evaluation metrics with efficiency measures
- Multiclass operational framework

### Version 0.2.0 — Regression Module
- ConformalRegressor class (split, CQR methods)
- Nonconformity functions: absolute_residual, scaled_residual, cqr_residual
- Interval metrics: coverage, width, Winkler score
- Interval visualization

### Version 0.3.0 — Advanced Methods
- CV+ for classification and regression
- Jackknife+ for regression
- Flexible Mondrian (arbitrary grouping variables)

See `EXTENSION_PLAN.md` for detailed implementation specifications.

---

## 8. Key References

### Core Papers
1. Vovk, Gammerman, Shafer (2005). *Algorithmic Learning in a Random World*
2. Romano, Patterson, Candès (2019). "Conformalized Quantile Regression"
3. Angelopoulos, Bates (2021). "A Gentle Introduction to Conformal Prediction"
4. Barber et al. (2021). "Predictive Inference with the Jackknife+"
5. Gibbs, Candès (2021). "Adaptive Conformal Inference Under Distribution Shift"

### Library Papers
- MAPIE: Taquet et al. (2022), COPA 2023
- crepes: Boström (2022), COPA 2022
- PUNCC: Music et al. (2023), COPA 2023
- TorchCP: Wei et al. (2024)

### Repositories
- [MAPIE](https://github.com/scikit-learn-contrib/MAPIE)
- [crepes](https://github.com/henrikbostrom/crepes)
- [PUNCC](https://github.com/deel-ai/puncc)
- [TorchCP](https://github.com/ml-stat-Sustech/TorchCP)
- [venn-abers](https://github.com/ip200/venn-abers)
- [conformal-tights](https://github.com/radix-ai/conformal-tights)

---

*Document revised: February 2026*
*conformalpy version: 0.0.3*
