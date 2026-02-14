"""
Logging utilities for conformalpy.

This module provides a configurable logger that integrates with the
`verbose` parameter following scikit-learn conventions.

Verbosity Levels
----------------
0 : Silent (default) - Only warnings and errors
1 : Key events - Calibration start/end, prediction start/end
2 : Statistics - qhat, score distributions, set sizes
3 : Debug - Per-class breakdowns, timing information

Examples
--------
>>> from conformalpy.logging import get_logger
>>> logger = get_logger("conformalpy", verbose=2)
>>> logger.info("Calibrating on 10000 samples")
[conformalpy] Calibrating on 10000 samples
"""

import logging
import sys
from typing import Optional


def get_logger(
    name: str = "conformalpy",
    verbose: int = 0,
    *,
    force_reconfigure: bool = False,
) -> logging.Logger:
    """
    Get a logger configured based on verbose level.

    Parameters
    ----------
    name : str, default="conformalpy"
        Logger name. Use module-specific names for fine-grained control.
    verbose : int, default=0
        Verbosity level:
        - 0: WARNING and above (silent for normal operation)
        - 1: INFO (key events)
        - 2: INFO (key events + statistics)
        - 3+: DEBUG (detailed per-class/per-sample info)
    force_reconfigure : bool, default=False
        If True, reconfigure existing handlers even if already set up.
        Useful when changing verbose level mid-session.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Examples
    --------
    >>> logger = get_logger("conformalpy.classifier", verbose=1)
    >>> logger.info("Calibrating with 5000 samples")
    [conformalpy.classifier] Calibrating with 5000 samples
    """
    logger = logging.getLogger(name)

    # Map verbose to logging level
    level_map = {
        0: logging.WARNING,
        1: logging.INFO,
        2: logging.INFO,
    }
    level = level_map.get(verbose, logging.DEBUG if verbose >= 3 else logging.WARNING)

    # Configure handler if not already set or if force_reconfigure
    if not logger.handlers or force_reconfigure:
        # Remove existing handlers if reconfiguring
        if force_reconfigure:
            logger.handlers.clear()

        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("[%(name)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level)

    # Prevent propagation to root logger to avoid duplicate messages
    logger.propagate = False

    return logger


class VerboseMixin:
    """
    Mixin class providing verbose logging support for estimators.

    Add this mixin to estimator classes to enable consistent verbose
    logging across the library.

    Attributes
    ----------
    verbose : int
        Verbosity level (0=silent, 1=key events, 2=stats, 3+=debug).
    _logger : logging.Logger
        Logger instance, created lazily on first access.

    Examples
    --------
    >>> class MyEstimator(VerboseMixin, BaseEstimator):
    ...     def __init__(self, verbose=0):
    ...         self.verbose = verbose
    ...
    ...     def fit(self, X, y):
    ...         self._log(1, f"Fitting on {len(y)} samples")
    ...         # ... fitting logic ...
    ...         self._log(2, f"Fitted, score_mean={np.mean(scores):.4f}")
    """

    _logger: Optional[logging.Logger] = None

    def _get_logger(self) -> logging.Logger:
        """Get or create the logger for this estimator."""
        if self._logger is None:
            verbose = getattr(self, "verbose", 0)
            # Use class name as logger suffix
            logger_name = f"conformalpy.{self.__class__.__name__}"
            self._logger = get_logger(logger_name, verbose)
        return self._logger

    def _log(self, level: int, message: str) -> None:
        """
        Log a message if verbose level is sufficient.

        Parameters
        ----------
        level : int
            Minimum verbose level required to emit this message.
            1 = key events, 2 = statistics, 3 = debug.
        message : str
            Message to log.
        """
        verbose = getattr(self, "verbose", 0)
        if verbose >= level:
            logger = self._get_logger()
            if level >= 3:
                logger.debug(message)
            else:
                logger.info(message)

    def _refresh_logger(self) -> None:
        """
        Refresh the logger configuration.

        Call this if verbose level changes after initialization.
        """
        verbose = getattr(self, "verbose", 0)
        logger_name = f"conformalpy.{self.__class__.__name__}"
        self._logger = get_logger(logger_name, verbose, force_reconfigure=True)
