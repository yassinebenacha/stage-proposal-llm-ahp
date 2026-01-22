"""
Evaluation script: runs a tiny end-to-end example.
"""
from __future__ import annotations

import numpy as np

from .ahp import ahp_weights, consistency_ratio, pairwise_matrix
from .llm_stub import extract_criteria


def demo() -> None:
    prompt = "Selectionner une alternative A/B/C avec criteres interpretable."
    llm = extract_criteria(prompt)

    # Example pairwise judgments between criteria (Saaty scale).
    judgments = [
        [1,   3,   2,   2],
        [1/3, 1, 1/2, 1/2],
        [1/2, 2,   1,   1],
        [1/2, 2,   1,   1],
    ]
    matrix = pairwise_matrix(judgments)
    weights = ahp_weights(matrix)
    result = consistency_ratio(matrix, weights)

    print("Criteria:", llm.criteria)
    print("AHP weights:", np.round(result.weights, 3))
    print("Consistency ratio:", round(result.cr, 3))


if __name__ == "__main__":
    demo()
