"""Centralized application logging configuration.

Writes structured rotating logs to logs/app.log and mirrors warnings/info to console
without duplicating handlers across Streamlit reruns.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import LOGS_DIR, LOG_FILE_PATH

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "cba", log_file: Path = LOG_FILE_PATH) -> logging.Logger:
    """Return a configured logger that avoids duplicate handlers on reruns."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Fallback cleanly to console handler if log file is not writable.
        pass

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger
