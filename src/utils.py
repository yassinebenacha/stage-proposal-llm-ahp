"""
Utility helpers for reproducibility, logging, and formatting.
"""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def set_seed(seed: int | None) -> None:
    """
    Set seeds for Python's random and numpy to improve reproducibility.
    """
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """
    Ensure a directory exists and return its Path.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, obj: Any) -> None:
    """
    Save an object to JSON with UTF-8 encoding.
    """
    p = Path(path)
    if p.parent and not p.parent.exists():
        ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    """
    Load a JSON file and return the parsed object.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def simple_logger(name: str) -> logging.Logger:
    """
    Create a clean console logger (no duplicate handlers).
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def format_rankings(rankings: Sequence[tuple[str, float]] | Mapping[str, float]) -> str:
    """
    Format rankings into a readable string.

    Accepts a list of (name, score) or a dict of scores.
    """
    if isinstance(rankings, Mapping):
        items = sorted(rankings.items(), key=lambda item: (-item[1], item[0]))
    else:
        items = list(rankings)
    lines = []
    for idx, (name, score) in enumerate(items, start=1):
        lines.append(f"{idx}. {name} ({score:.3f})")
    return os.linesep.join(lines)
