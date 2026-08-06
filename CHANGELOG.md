# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-08-06

First public release.

- Conformal classification: ICP, Mondrian, CV+, Jackknife+, clustered, weighted,
  and group-balanced classifiers, with runtime alpha support.
- Conformal regression: split conformal, CQR, normalized, Jackknife+, multi-output,
  and conformal predictive distributions.
- Operational framework: outcome categorization, zones, decision rules, and
  cost-benefit / value analysis.
- Feature-Conditioned Outcome Distributions (FCOD) and SHAP-based explainability
  for conformal p-values.
- Time series (Adaptive Conformal Inference) and risk control (CRC, multi-label).
- Evaluation metrics including fairness and conditional coverage diagnostics.
- Optional deep learning (PyTorch/Keras), GPU (CuPy), and MLflow integrations.
- Model persistence and exchangeability diagnostics.
