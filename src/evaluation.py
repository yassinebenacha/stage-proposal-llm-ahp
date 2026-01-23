"""
Evaluation utilities for LLM vs LLM + AHP pipelines.
"""
from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, List, Mapping, Sequence

from .ahp import (
    ahp_score,
    build_pairwise_matrix_from_weights,
    consistency_ratio,
)
from .llm_stub import LLMStub, parse_llm_json


def _extract_ranking(result: Any) -> List[str]:
    if isinstance(result, dict):
        if "ranking" in result:
            ranking = result["ranking"]
        elif "scores" in result:
            scores = result["scores"]
            if not isinstance(scores, Mapping):
                raise ValueError("scores must be a mapping")
            ranking = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        else:
            raise ValueError("result dict must contain 'ranking' or 'scores'")
    else:
        ranking = result

    if not isinstance(ranking, Sequence):
        raise ValueError("ranking must be a sequence")
    if not ranking:
        raise ValueError("ranking is empty")

    if isinstance(ranking[0], (tuple, list)):
        return [str(item[0]) for item in ranking]
    return [str(item) for item in ranking]


def _call_run_fn(run_fn: Callable[..., Any], prompt: str, seed: int) -> Any:
    signature = inspect.signature(run_fn)
    params = signature.parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return run_fn(prompt=prompt, seed=seed)
    kwargs: Dict[str, Any] = {}
    if "prompt" in params:
        kwargs["prompt"] = prompt
    if "seed" in params:
        kwargs["seed"] = seed
    if kwargs:
        return run_fn(**kwargs)
    if len(params) == 1:
        return run_fn(prompt)
    if len(params) == 2:
        return run_fn(prompt, seed)
    return run_fn()


def stability_test(run_fn: Callable[..., Any], n_runs: int = 10) -> Dict[str, Any]:
    """
    Run a decision function multiple times and measure top-1/top-2 stability.

    The run_fn should return a ranking list or a dict with a "ranking" or "scores" key.

    Example:
        def run_fn(prompt: str, seed: int) -> dict:
            return {"ranking": [("A", 0.6), ("B", 0.3), ("C", 0.1)]}

        result = stability_test(run_fn, n_runs=5)
    """
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")

    base_prompt = "Choisir la meilleure alternative A/B/C selon plusieurs criteres."
    base_seed = 42
    baseline: List[str] | None = None
    top1_hits = 0
    top2_hits = 0
    runs: List[List[str]] = []

    for i in range(n_runs):
        prompt = f"{base_prompt} Variation {i + 1}"
        seed = base_seed + i
        result = _call_run_fn(run_fn, prompt, seed)
        ranking = _extract_ranking(result)
        if len(ranking) < 2:
            raise ValueError("ranking must contain at least two alternatives")
        runs.append(ranking)
        if baseline is None:
            baseline = ranking
        if ranking[0] == baseline[0]:
            top1_hits += 1
        if ranking[:2] == baseline[:2]:
            top2_hits += 1

    return {
        "top1_stability": top1_hits / n_runs,
        "top2_stability": top2_hits / n_runs,
        "baseline": baseline,
        "n_runs": n_runs,
        "runs": runs,
    }


def justification_quality_heuristic(justification_text: str) -> float:
    """
    Heuristic score (0-1) based on structure, criteria mention, and weights.

    Example:
        score = justification_quality_heuristic(
            "Criteres: performance, cout. Poids: 0.6/0.4. Donc A > B."
        )
    """
    if not isinstance(justification_text, str) or not justification_text.strip():
        return 0.0

    text = justification_text.strip()
    lower = text.lower()

    criteria_hits = 0
    for token in ["performance", "cout", "risque", "explicabilite", "criter", "critere"]:
        if token in lower:
            criteria_hits += 1

    has_structure = bool(re.search(r"(^|\n)\s*([-*]|\d+[.)])\s+", text))
    has_weights = bool(re.search(r"\b(0\.[0-9]+|\d+%|poids|weight)\b", lower))
    has_connectors = bool(re.search(r"\b(car|donc|parce que|ainsi|en raison)\b", lower))

    length_score = min(len(text) / 300.0, 1.0) * 0.25
    criteria_score = min(criteria_hits / 3.0, 1.0) * 0.25
    structure_score = 0.2 if has_structure else 0.0
    weight_score = 0.2 if has_weights else 0.0
    connector_score = 0.1 if has_connectors else 0.0

    total = length_score + criteria_score + structure_score + weight_score + connector_score
    return min(max(total, 0.0), 1.0)


def compare_llm_vs_llm_ahp(
    results_llm: Mapping[str, Any],
    results_llm_ahp: Mapping[str, Any],
) -> str:
    """
    Build a comparison table between LLM-only and LLM+AHP results.

    Example:
        table = compare_llm_vs_llm_ahp(
            {"top1_stability": 0.6, "justification": 0.4},
            {"top1_stability": 0.9, "justification": 0.7},
        )
    """
    keys = sorted(set(results_llm.keys()) | set(results_llm_ahp.keys()))
    rows = []
    for key in keys:
        left = results_llm.get(key, "-")
        right = results_llm_ahp.get(key, "-")
        rows.append((key, left, right))

    col1 = max(len("Metric"), max(len(str(r[0])) for r in rows))
    col2 = max(len("LLM"), max(len(str(r[1])) for r in rows))
    col3 = max(len("LLM+AHP"), max(len(str(r[2])) for r in rows))

    def format_cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    lines = []
    header = f"{'Metric'.ljust(col1)} | {'LLM'.ljust(col2)} | {'LLM+AHP'.ljust(col3)}"
    sep = f"{'-' * col1}-+-{'-' * col2}-+-{'-' * col3}"
    lines.append(header)
    lines.append(sep)
    for metric, left, right in rows:
        lines.append(
            f"{str(metric).ljust(col1)} | {format_cell(left).ljust(col2)} | {format_cell(right).ljust(col3)}"
        )
    return "\n".join(lines)


def demo() -> None:
    """
    Simple end-to-end demo using the LLM stub.
    """
    prompt = "Donne les weights et ratings pour A/B/C sur performance, cout, risque, explicabilite."
    stub = LLMStub(noise=0.0, seed=7)
    data = parse_llm_json(stub.generate(prompt))

    criteria_weights = data.get("criteria_weights", {})
    alternative_scores = data.get("alternative_scores", {})
    alternatives = list(next(iter(alternative_scores.values())).keys())

    scoring = ahp_score(alternatives, criteria_weights, alternative_scores)
    matrix = build_pairwise_matrix_from_weights(criteria_weights)
    cr = consistency_ratio(matrix)

    print("Ranking:", scoring.ranking)
    print("Consistency ratio:", round(cr.cr, 4))


if __name__ == "__main__":
    demo()
