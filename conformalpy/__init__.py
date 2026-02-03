"""
conformalpy - Conformal Prediction for Classification and Regression.

A Python library for conformal prediction with focus on classification,
regression, visualization, and operational decision-making.

Modules
-------
classifier
    Conformal classifiers (ICP, Mondrian, CV+, Jackknife+)
regressor
    Conformal regressors (split conformal, CQR, Jackknife+)
timeseries
    Time series and online conformal prediction (ACI)
nonconformity
    Nonconformity score functions (LAC, APS, RAPS)
evaluation
    Evaluation metrics (coverage, set size, fairness)
outcomes
    Outcome categorization (SC, SI, TS0, TS1)
pdp
    Partial Dependence Plots for outcomes
framework
    Operational decision framework (zones, rules, impact)
plots
    Visualization functions
persistence
    Save/load calibrated models
"""

__version__ = "0.3.0"

from . import (
    classifier,
    evaluation,
    framework,
    nonconformity,
    outcomes,
    pdp,
    plots,
    regressor,
    timeseries,
)

from .persistence import save_conformal_model, load_conformal_model
