"""
Minimal AHP utilities with consistency ratio.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

RI_TABLE = {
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


@dataclass
class AHPResult:
    weights: np.ndarray
    lambda_max: float
    ci: float
    cr: float


def normalize_columns(matrix: np.ndarray) -> np.ndarray:
    col_sums = matrix.sum(axis=0)
    return matrix / col_sums


def ahp_weights(matrix: np.ndarray) -> np.ndarray:
    normalized = normalize_columns(matrix)
    return normalized.mean(axis=1)


def consistency_ratio(matrix: np.ndarray, weights: np.ndarray) -> AHPResult:
    n = matrix.shape[0]
    weighted_sum = matrix @ weights
    lambda_max = (weighted_sum / weights).mean()
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = RI_TABLE.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return AHPResult(weights=weights, lambda_max=lambda_max, ci=ci, cr=cr)


def pairwise_matrix(judgments: List[List[float]]) -> np.ndarray:
    matrix = np.array(judgments, dtype=float)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Pairwise matrix must be square")
    return matrix
