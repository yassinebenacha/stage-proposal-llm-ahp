"""
Small helpers for formatting and normalization.
"""
from __future__ import annotations

from typing import Dict


def normalize_dict(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(d.values())
    if s == 0:
        return d
    return {k: v / s for k, v in d.items()}


def format_weights(d: Dict[str, float]) -> str:
    items = [f"{k}={v:.3f}" for k, v in d.items()]
    return ", ".join(items)
