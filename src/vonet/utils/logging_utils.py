"""Logging utilities."""

from __future__ import annotations

import logging
from pathlib import Path


_LOGGING_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure root logging once and return the root logger."""
    global _LOGGING_CONFIGURED

    if _LOGGING_CONFIGURED:
        logger = logging.getLogger()
        logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
        return logger

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )
    _LOGGING_CONFIGURED = True
    return logging.getLogger()


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)

