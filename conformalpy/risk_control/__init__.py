"""
Conformal Risk Control.

This module provides tools for controlling arbitrary loss functions
beyond standard coverage guarantees, following the framework of
Angelopoulos et al. (2022).

Instead of controlling coverage P(Y ∈ C(X)) ≥ 1-α, Conformal Risk Control
allows you to control expected loss: E[L(Y, C(X))] ≤ α for any monotone
loss function L.

Classes
-------
ConformalRiskController
    Main class for calibrating and applying risk control.

Functions
---------
fnr_loss
    False Negative Rate loss for binary classification.
fdr_loss
    False Discovery Rate loss.
precision_loss
    1 - precision as a loss function.
recall_loss
    1 - recall (same as FNR for binary).
miscoverage_loss
    Standard conformal miscoverage (1 if not covered, 0 otherwise).

References
----------
.. [1] Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L.
       (2022). "Conformal Risk Control." ICLR 2024.
       https://arxiv.org/abs/2208.02814
"""

from .risk_controller import ConformalRiskController
from .losses import (
    fnr_loss,
    fdr_loss,
    precision_loss,
    recall_loss,
    miscoverage_loss,
    set_size_loss,
)

__all__ = [
    "ConformalRiskController",
    "fnr_loss",
    "fdr_loss",
    "precision_loss",
    "recall_loss",
    "miscoverage_loss",
    "set_size_loss",
]
