# File: conformalpy/diagnostics/__init__.py
"""
Diagnostic tools for conformal prediction.

This module provides tools for validating the assumptions underlying
conformal prediction, primarily the exchangeability assumption.

Provided classes
----------------
ExchangeabilityTest
    Test exchangeability using martingale-based methods.
PowerMartingale
    Fixed-epsilon power martingale for online testing.
SimpleJumper
    Adaptive martingale that jumps between epsilon values.
"""

from conformalpy.diagnostics.exchangeability import (
    ExchangeabilityTest,
    PowerMartingale,
    SimpleJumper,
    compute_conformal_p_values,
)

__all__ = [
    "ExchangeabilityTest",
    "PowerMartingale",
    "SimpleJumper",
    "compute_conformal_p_values",
]
