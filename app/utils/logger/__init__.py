"""
logger/__init__.py
------------------
Structured application logger.
Exposes a single `get_logger(name)` factory used across all modules
to ensure consistent log formatting and level control.
"""

import logging
import sys
from app.utils.config.settings import settings

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger configured with the application log level.

    Args:
        name: Typically __name__ of the calling module.

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)

    level = logging.DEBUG if settings.DEBUG else logging.INFO
    logger.setLevel(level)
    logger.propagate = False

    return logger
