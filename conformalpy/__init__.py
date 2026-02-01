"""
conformalpy - Conformal Prediction for Classification and Regression.

A Python library for conformal prediction with focus on classification,
regression, visualization, and operational decision-making.

Modules
-------
classifier
    Conformal classifiers (ICP, Mondrian)
regressor
    Conformal regressors (split conformal)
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
"""

__version__ = "0.2.0"

from . import (
    classifier,
    evaluation,
    framework,
    nonconformity,
    outcomes,
    pdp,
    plots,
    regressor,
)
