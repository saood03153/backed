"""
Centralized logging configuration for JobScout AI.

Provides a consistent log format used across all modules and agent nodes.
Format: "timestamp | LEVEL | module_name | message"

Every agent node prefixes its messages with its node name in brackets,
e.g. [INGEST], [STRATEGIST], [SEARCHER], [EVALUATOR], [CATEGORIZER], [CHAT].
"""

import logging
import sys


def get_logger(name: str = "jobscout_ai") -> logging.Logger:
    """
    Create or retrieve a logger with the standard JobScout AI format.

    Args:
        name: Logger name (typically the module name).

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger


# Module-level default logger instance
logger = get_logger("jobscout_ai")
