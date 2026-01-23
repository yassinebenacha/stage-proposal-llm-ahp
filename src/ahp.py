"""
Minimal AHP utilities for pairwise matrices, priorities, and scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, List, Tuple

import numpy as np

RI_TABLE: Dict[int, float] = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


@dataclass(frozen=True)
class ConsistencyResult:
    weights: np.ndarray
    lambda_max: float
    ci: float
    cr: float
    ri: float


@dataclass(frozen=True)
class ScoreResult:
    ranking: List[Tuple[str, float]]
    scores: Dict[str, float]
    criteria_weights: Dict[str, float]
    alternative_scores: Dict[str, Dict[str, float]]


def _validate_square_matrix(matrix: np.ndarray) -> None:
    if matrix.ndim != 2:
        raise ValueError("Matrix must be 2D")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix contains NaN or infinite values")


def _validate_vector(vector: np.ndarray, name: str) -> None:
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} contains NaN or infinite values")


def build_pairwise_matrix_from_weights(weights_dict: Mapping[str, float]) -> np.ndarray:
    """
    Build a pairwise comparison matrix from approximate weights or ratios.

    The matrix order follows the insertion order of the input mapping.
    """
    if not weights_dict:
        raise ValueError("weights_dict must not be empty")
    weights = np.array(list(weights_dict.values()), dtype=float)
    _validate_vector(weights, "weights")
    if np.any(weights <= 0):
        raise ValueError("All weights must be strictly positive")
    matrix = weights[:, None] / weights[None, :]
    return matrix


def pairwise_matrix(judgments: Sequence[Sequence[float]]) -> np.ndarray:
    """
    Build a pairwise comparison matrix from explicit judgments.
    """
    matrix = np.array(judgments, dtype=float)
    _validate_square_matrix(matrix)
    return matrix


def ahp_priority_vector(matrix: np.ndarray) -> np.ndarray:
    """
    Compute the AHP priority vector using the principal eigenvector method.
    """
    _validate_square_matrix(matrix)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    idx = int(np.argmax(np.real(eigenvalues)))
    principal = np.real(eigenvectors[:, idx])
    if np.all(principal == 0):
        raise ValueError("Principal eigenvector is zero; check matrix values")
    if np.any(principal < 0):
        principal = np.abs(principal)
    total = float(np.sum(principal))
    if total <= 0:
        raise ValueError("Priority vector cannot be normalized")
    return principal / total


def ahp_weights(matrix: np.ndarray) -> np.ndarray:
    """
    Backward-compatible alias for ahp_priority_vector.
    """
    return ahp_priority_vector(matrix)


def consistency_ratio(matrix: np.ndarray, weights: np.ndarray | None = None) -> ConsistencyResult:
    """
    Compute consistency ratio (CR) for a pairwise matrix.
    """
    _validate_square_matrix(matrix)
    n = matrix.shape[0]
    if n > 10:
        raise ValueError("RI values are only defined up to n=10")
    if weights is None:
        weights = ahp_priority_vector(matrix)
    _validate_vector(weights, "weights")
    if weights.shape[0] != n:
        raise ValueError("weights size must match matrix dimension")
    if np.any(weights <= 0):
        raise ValueError("weights must be strictly positive")
    weighted_sum = matrix @ weights
    lambda_max = float(np.mean(weighted_sum / weights))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE[n]
    cr = ci / ri if ri > 0 else 0.0
    return ConsistencyResult(weights=weights, lambda_max=lambda_max, ci=ci, cr=cr, ri=ri)


def ahp_score(
    alternatives: Sequence[str],
    criteria_weights: Mapping[str, float],
    alternative_scores: Mapping[str, Mapping[str, float]],
) -> ScoreResult:
    """
    Compute final AHP scores for alternatives with per-criterion scores.
    """
    alt_list = list(alternatives)
    if not alt_list:
        raise ValueError("alternatives must not be empty")
    if len(set(alt_list)) != len(alt_list):
        raise ValueError("alternatives must be unique")
    if not criteria_weights:
        raise ValueError("criteria_weights must not be empty")

    crit_names = list(criteria_weights.keys())
    crit_values = np.array([criteria_weights[c] for c in crit_names], dtype=float)
    _validate_vector(crit_values, "criteria_weights")
    if np.any(crit_values <= 0):
        raise ValueError("criteria_weights must be strictly positive")
    crit_total = float(np.sum(crit_values))
    if crit_total <= 0:
        raise ValueError("criteria_weights cannot be normalized")
    crit_norm = crit_values / crit_total
    crit_norm_map = {c: float(w) for c, w in zip(crit_names, crit_norm)}

    scores: Dict[str, float] = {alt: 0.0 for alt in alt_list}
    alt_norm_scores: Dict[str, Dict[str, float]] = {}

    for crit, weight in crit_norm_map.items():
        if crit not in alternative_scores:
            raise ValueError(f"Missing alternative scores for criterion: {crit}")
        per_alt = alternative_scores[crit]
        values = []
        for alt in alt_list:
            if alt not in per_alt:
                raise ValueError(f"Missing score for alternative '{alt}' under '{crit}'")
            values.append(per_alt[alt])
        values_arr = np.array(values, dtype=float)
        _validate_vector(values_arr, f"alternative_scores[{crit}]")
        if np.any(values_arr < 0):
            raise ValueError(f"Scores must be non-negative for criterion: {crit}")
        total = float(np.sum(values_arr))
        if total <= 0:
            raise ValueError(f"Scores for criterion '{crit}' cannot be all zero")
        norm_values = values_arr / total
        alt_norm_scores[crit] = {alt: float(val) for alt, val in zip(alt_list, norm_values)}
        for alt, val in zip(alt_list, norm_values):
            scores[alt] += float(weight * val)

    ranking = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ScoreResult(
        ranking=ranking,
        scores=scores,
        criteria_weights=crit_norm_map,
        alternative_scores=alt_norm_scores,
    )


if __name__ == "__main__":
    weights_demo = {
        "performance": 0.40,
        "cost": 0.30,
        "risk": 0.20,
        "explainability": 0.10,
    }
    matrix_demo = build_pairwise_matrix_from_weights(weights_demo)
    priorities = ahp_priority_vector(matrix_demo)
    cr_result = consistency_ratio(matrix_demo, priorities)

    alternatives_demo = ["A", "B", "C"]
    alternative_scores_demo = {
        "performance": {"A": 0.8, "B": 0.6, "C": 0.9},
        "cost": {"A": 0.4, "B": 0.8, "C": 0.5},
        "risk": {"A": 0.6, "B": 0.7, "C": 0.3},
        "explainability": {"A": 0.5, "B": 0.4, "C": 0.9},
    }
    final_result = ahp_score(alternatives_demo, weights_demo, alternative_scores_demo)

    print("Priorities:", np.round(priorities, 3))
    print("Consistency ratio:", round(cr_result.cr, 4))
    print("Ranking:", final_result.ranking)
