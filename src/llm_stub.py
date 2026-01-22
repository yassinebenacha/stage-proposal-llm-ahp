"""
LLM stub: deterministic heuristic that mimics criteria extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class LLMOutput:
    criteria: List[str]
    weights: Dict[str, float]


def extract_criteria(prompt: str) -> LLMOutput:
    # Simple heuristic: fixed criteria for repeatability in demos.
    criteria = ["performance", "cout", "risque", "explicabilite"]
    raw = {
        "performance": 0.35,
        "cout": 0.20,
        "risque": 0.25,
        "explicabilite": 0.20,
    }
    return LLMOutput(criteria=criteria, weights=raw)
