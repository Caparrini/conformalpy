"""
conformalpy - Conformal Prediction for Classification.

A Python library for conformal prediction with focus on classification,
visualization, and explainability.

Modules
-------
classifier
    Conformal classifiers (ICP, Mondrian)
nonconformity
    Nonconformity score functions (Hinge, APS, RAPS)
evaluation
    Evaluation metrics (coverage, set size, fairness)
outcomes
    Outcome categorization (SC, SI, TS0, TS1)
pdp
    Partial Dependence Plots for outcomes
framework
    Operational decision framework (zones, rules, impact)
attribution
    Feature attribution for conformal predictions
plots
    Visualization functions
"""

__version__ = "0.0.2"

from . import attribution, classifier, evaluation, framework, nonconformity, outcomes, pdp, plots
