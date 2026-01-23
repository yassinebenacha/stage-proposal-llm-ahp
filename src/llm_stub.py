"""
LLM stub: deterministic JSON generator for criteria weights and ratings.
"""
from __future__ import annotations

from dataclasses import dataclass
import ast
import hashlib
import json
import random
import re
from typing import Dict, List, Mapping, Sequence

DEFAULT_CRITERIA = ["performance", "cout", "risque", "explicabilite"]
DEFAULT_ALTERNATIVES = ["A", "B", "C"]


@dataclass(frozen=True)
class LLMOutput:
    criteria: List[str]
    weights: Dict[str, float]


def _extract_list(prompt: str, labels: Sequence[str]) -> List[str]:
    for label in labels:
        pattern = rf"{label}\s*:\s*([^\n]+)"
        match = re.search(pattern, prompt, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1).strip()
        raw = raw.strip("[](){}")
        parts = re.split(r"[,;]\s*|\s+", raw)
        items = [p.strip() for p in parts if p.strip()]
        if items:
            return items
    return []


def _stable_seed(prompt: str, seed: int | None) -> int:
    base = 0 if seed is None else seed
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return base ^ int(digest[:8], 16)


def _apply_noise_weights(values: List[float], rng: random.Random, noise: float) -> List[float]:
    if noise <= 0:
        return values
    noisy = []
    for value in values:
        delta = rng.uniform(-noise, noise)
        noisy.append(max(value * (1.0 + delta), 1e-6))
    total = sum(noisy)
    return [v / total for v in noisy]


def _apply_noise_scores(value: float, rng: random.Random, noise: float) -> float:
    if noise <= 0:
        return value
    delta = rng.uniform(-noise, noise)
    return max(0.0, min(1.0, value + delta))


def _wants_weights(prompt: str) -> bool:
    return bool(re.search(r"\b(weights|poids|criteria_weights)\b", prompt, re.IGNORECASE))


def _wants_ratings(prompt: str) -> bool:
    return bool(re.search(r"\b(ratings|scores|alternative_scores)\b", prompt, re.IGNORECASE))


class LLMStub:
    """
    Simple LLM stub that returns deterministic JSON with optional noise.

    Args:
        noise: float in [0, 1], adds random perturbations to weights/scores.
        seed: optional integer seed to keep outputs stable.
    """

    def __init__(self, noise: float = 0.0, seed: int | None = 0) -> None:
        if noise < 0:
            raise ValueError("noise must be non-negative")
        self.noise = noise
        self.seed = seed

    def generate(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        criteria = _extract_list(prompt, ["criteria", "criteres", "criteres", "crit"])
        alternatives = _extract_list(prompt, ["alternatives", "options", "candidates"])
        if not criteria:
            criteria = list(DEFAULT_CRITERIA)
        if not alternatives:
            alternatives = list(DEFAULT_ALTERNATIVES)

        rng = random.Random(_stable_seed(prompt, self.seed))

        base_weights = [0.35, 0.25, 0.20, 0.20]
        if len(criteria) != len(base_weights):
            base_weights = [1.0 / len(criteria)] * len(criteria)
        weights = _apply_noise_weights(base_weights, rng, self.noise)
        criteria_weights = {c: round(w, 4) for c, w in zip(criteria, weights)}

        base_scores = {
            "performance": {"A": 0.8, "B": 0.6, "C": 0.9},
            "cout": {"A": 0.4, "B": 0.8, "C": 0.5},
            "risque": {"A": 0.6, "B": 0.7, "C": 0.3},
            "explicabilite": {"A": 0.5, "B": 0.4, "C": 0.9},
        }

        alternative_scores: Dict[str, Dict[str, float]] = {}
        for crit in criteria:
            per_alt: Dict[str, float] = {}
            for alt in alternatives:
                if crit in base_scores and alt in base_scores[crit]:
                    score = base_scores[crit][alt]
                else:
                    score = rng.uniform(0.3, 0.9)
                per_alt[alt] = round(_apply_noise_scores(score, rng, self.noise), 4)
            alternative_scores[crit] = per_alt

        wants_weights = _wants_weights(prompt)
        wants_ratings = _wants_ratings(prompt)
        if not wants_weights and not wants_ratings:
            wants_weights = True
            wants_ratings = True

        payload: Dict[str, object] = {}
        if wants_weights:
            payload["criteria_weights"] = criteria_weights
        if wants_ratings:
            payload["alternative_scores"] = alternative_scores

        return json.dumps(payload, ensure_ascii=False)


def parse_llm_json(text: str) -> Dict[str, object]:
    """
    Parse a JSON-like string returned by the stub (robust to wrappers).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    cleaned = text.strip()

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in text")
        snippet = cleaned[start : end + 1]
        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            try:
                data = ast.literal_eval(snippet)
            except (SyntaxError, ValueError) as exc:
                raise ValueError("Failed to parse JSON content") from exc

    if not isinstance(data, dict):
        raise ValueError("Parsed content is not a JSON object")
    return data


def extract_criteria(prompt: str) -> LLMOutput:
    """
    Backward-compatible helper for existing demos.
    """
    stub = LLMStub()
    data = parse_llm_json(stub.generate(prompt))
    weights = data.get("criteria_weights", {})
    if not isinstance(weights, dict):
        raise ValueError("criteria_weights must be a JSON object")
    criteria = list(weights.keys())
    return LLMOutput(criteria=criteria, weights=weights)
