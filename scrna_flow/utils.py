"""Utility helpers used across the scRNA-Flow pipeline.

This module centralizes logging configuration, output-directory management, and
JSON-safe serialization of NumPy/pandas types so the rest of the pipeline can
stay focused on analysis logic.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Union

import numpy as np
import pandas as pd

PathLike = Union[str, os.PathLike]

_LOGGER_NAME = "scrna_flow"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the ``scrna_flow`` namespace.

    Parameters
    ----------
    name
        Optional submodule name. If given, the returned logger is
        ``scrna_flow.<name>``; otherwise the root pipeline logger is returned.
    """
    if name is None:
        return logging.getLogger(_LOGGER_NAME)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")


def configure_logging(level: int | str = logging.INFO, log_file: PathLike | None = None) -> logging.Logger:
    """Configure the package logger with a console (and optional file) handler.

    Idempotent: calling more than once will not duplicate handlers.

    Parameters
    ----------
    level
        Logging level (e.g. ``"INFO"`` or ``logging.DEBUG``).
    log_file
        If given, also write logs to this file in addition to stderr.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    has_stream = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
                     for h in logger.handlers)
    if not has_stream:
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        stream.setLevel(level)
        logger.addHandler(stream)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        already_attached = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path.resolve()
            for h in logger.handlers
        )
        if not already_attached:
            file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
            file_handler.setLevel(level)
            logger.addHandler(file_handler)

    return logger


def ensure_outdir(outdir: PathLike) -> Path:
    """Create the output directory (and a ``figures/`` subfolder) if needed."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return out


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy / pandas values into JSON-serializable types."""
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (pd.Series, pd.Index)):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return _to_jsonable(obj.to_dict(orient="list"))
    if isinstance(obj, (np.datetime64, pd.Timestamp)):
        return str(obj)
    return obj


def write_json(data: Mapping[str, Any], path: PathLike, *, indent: int = 2) -> Path:
    """Serialize ``data`` to JSON, coercing NumPy/pandas types to Python natives."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(data), fh, indent=indent, sort_keys=True)
    return out
