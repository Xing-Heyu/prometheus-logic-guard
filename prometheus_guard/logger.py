"""
logger.py - Prometheus LogicGuard
Centralized logging configuration.
"""
import logging
import sys
import threading
from typing import Optional

_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_logger_cache = {}
_cache_lock = threading.Lock()


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    with _cache_lock:
        if name in _logger_cache:
            logger = logging.getLogger(name)
            if level is not None:
                logger.setLevel(level)
            return logger
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    elif not logger.handlers:
        logger.setLevel(logging.WARNING)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        logger.addHandler(handler)
    with _cache_lock:
        _logger_cache[name] = True
    return logger


def configure_logging(level: int = logging.WARNING,
                      log_file: Optional[str] = None,
                      verbose: bool = False):
    if verbose:
        level = logging.DEBUG
    root = logging.getLogger("prometheus_guard")
    root.setLevel(level)
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(level)
    root.addHandler(stream_handler)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        root.addHandler(file_handler)
