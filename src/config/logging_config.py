"""Logging configuration and safe execution helpers."""

import logging
from pathlib import Path
from typing import Optional

from src.config.settings import AppPaths


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Configure root logger for console and optional file output."""
    if log_file is None:
        paths = AppPaths()
        paths.ensure_directories()
        log_file = paths.logs_dir / "application.log"

    root_logger = logging.getLogger("c_access_sentiment")
    root_logger.setLevel(level)

    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except OSError as exc:
        root_logger.warning("Could not initialize file logger at %s: %s", log_file, exc)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the application namespace."""
    setup_logging()
    return logging.getLogger(f"c_access_sentiment.{name}")
