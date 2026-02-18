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
risk_control
    Conformal Risk Control for arbitrary loss functions
deep_learning
    PyTorch and Keras model wrappers (optional)
backends
    GPU acceleration with CuPy (optional)
diagnostics
    Exchangeability testing and conformal diagnostics
nonconformity
    Nonconformity score functions (LAC, APS, RAPS, SAPS)
evaluation
    Evaluation metrics (coverage, set size, fairness)
outcomes
    Outcome categorization (SC, SI, TS0, TS1)
fcod
    Feature-Conditioned Outcome Distribution
pdp
    Deprecated alias for fcod (backward compatibility)
framework
    Operational decision framework (zones, rules, impact)
plots
    Visualization functions
persistence
    Save/load calibrated models
logging
    Logging infrastructure with verbose parameter support
integrations
    Optional integrations (MLflow, etc.)
"""

__version__ = "0.3.0"

from . import (
    backends,
    classifier,
    deep_learning,
    diagnostics,
    evaluation,
    fcod,
    framework,
    integrations,
    logging,
    nonconformity,
    outcomes,
    pdp,
    plots,
    regressor,
    risk_control,
    timeseries,
)
from .logging import VerboseMixin, get_logger
from .persistence import load_conformal_model, save_conformal_model

__all__ = [
    "backends",
    "classifier",
    "deep_learning",
    "diagnostics",
    "evaluation",
    "framework",
    "integrations",
    "logging",
    "nonconformity",
    "outcomes",
    "fcod",
    "pdp",
    "plots",
    "regressor",
    "risk_control",
    "timeseries",
    "VerboseMixin",
    "get_logger",
    "load_conformal_model",
    "save_conformal_model",
]
