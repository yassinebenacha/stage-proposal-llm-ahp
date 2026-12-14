"""Tests for the AHP scoring code in src/ahp.py."""
import numpy as np
import pytest

from src.ahp import (
    RI_TABLE,
    ahp_priority_vector,
    ahp_score,
    ahp_weights,
    build_pairwise_matrix_from_weights,
    consistency_ratio,
    pairwise_matrix,
)

# Classic 3x3 Saaty example: slightly inconsistent judgments.
SAATY_3X3 = [
    [1.0, 3.0, 5.0],
    [1 / 3, 1.0, 3.0],
    [1 / 5, 1 / 3, 1.0],
]


# --- pairwise matrices -------------------------------------------------------

def test_matrix_from_weights_is_reciprocal_with_unit_diagonal():
    m = build_pairwise_matrix_from_weights({"a": 0.5, "b": 0.3, "c": 0.2})
    assert m.shape == (3, 3)
    np.testing.assert_allclose(np.diag(m), 1.0)
    np.testing.assert_allclose(m * m.T, np.ones((3, 3)))
    assert m[0, 1] == pytest.approx(0.5 / 0.3)


@pytest.mark.parametrize("weights", [{}, {"a": 1.0, "b": 0.0}, {"a": -1.0, "b": 1.0}])
def test_matrix_from_weights_rejects_bad_input(weights):
    with pytest.raises(ValueError):
        build_pairwise_matrix_from_weights(weights)


def test_pairwise_matrix_rejects_non_square_and_nan():
    with pytest.raises(ValueError):
        pairwise_matrix([[1.0, 2.0]])
    with pytest.raises(ValueError):
        pairwise_matrix([[1.0, float("nan")], [1.0, 1.0]])


# --- priority vector ---------------------------------------------------------

def test_priority_vector_recovers_weights_of_consistent_matrix():
    weights = {"performance": 0.4, "cost": 0.3, "risk": 0.2, "explainability": 0.1}
    m = build_pairwise_matrix_from_weights(weights)
    p = ahp_priority_vector(m)
    np.testing.assert_allclose(p, [0.4, 0.3, 0.2, 0.1], atol=1e-9)
    assert p.sum() == pytest.approx(1.0)
    assert np.all(p > 0)


def test_priority_vector_saaty_example_order_and_sum():
    p = ahp_priority_vector(pairwise_matrix(SAATY_3X3))
    assert p.sum() == pytest.approx(1.0)
    assert p[0] > p[1] > p[2]
    # Reference values for this matrix (principal eigenvector, normalised).
    np.testing.assert_allclose(p, [0.6370, 0.2583, 0.1047], atol=1e-3)


def test_ahp_weights_is_an_alias():
    m = pairwise_matrix(SAATY_3X3)
    np.testing.assert_allclose(ahp_weights(m), ahp_priority_vector(m))


# --- consistency ratio -------------------------------------------------------

def test_consistent_matrix_has_zero_cr():
    m = build_pairwise_matrix_from_weights({"a": 4, "b": 2, "c": 1})
    res = consistency_ratio(m)
    assert res.lambda_max == pytest.approx(3.0)
    assert res.ci == pytest.approx(0.0, abs=1e-12)
    assert res.cr == pytest.approx(0.0, abs=1e-12)
    assert res.ri == RI_TABLE[3]


def test_saaty_example_cr_matches_formula_and_is_acceptable():
    m = pairwise_matrix(SAATY_3X3)
    res = consistency_ratio(m)
    lam = float(np.max(np.real(np.linalg.eigvals(m))))
    assert res.lambda_max == pytest.approx(lam, rel=1e-6)
    assert res.ci == pytest.approx((lam - 3) / 2, rel=1e-6)
    assert res.cr == pytest.approx(res.ci / 0.58, rel=1e-6)
    assert 0 < res.cr < 0.1  # usual AHP acceptance threshold


def test_strongly_inconsistent_matrix_is_flagged():
    # a > b, b > c, but c strongly > a: circular judgments.
    m = pairwise_matrix([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert consistency_ratio(m).cr > 0.1


def test_two_by_two_matrix_has_zero_cr():
    m = pairwise_matrix([[1, 3], [1 / 3, 1]])
    assert consistency_ratio(m).cr == 0.0


def test_consistency_ratio_input_checks():
    with pytest.raises(ValueError):
        consistency_ratio(np.ones((11, 11)))
    m = pairwise_matrix(SAATY_3X3)
    with pytest.raises(ValueError):
        consistency_ratio(m, np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        consistency_ratio(m, np.array([0.5, 0.5, 0.0]))


# --- final scoring -----------------------------------------------------------

def test_ahp_score_hand_computed_example():
    # Criterion weights 3:1 -> 0.75 / 0.25 after normalisation.
    # x: A=1, B=3 -> 0.25 / 0.75 ; y: A=3, B=1 -> 0.75 / 0.25
    # A = 0.75*0.25 + 0.25*0.75 = 0.375 ; B = 0.75*0.75 + 0.25*0.25 = 0.625
    res = ahp_score(
        ["A", "B"],
        {"x": 3.0, "y": 1.0},
        {"x": {"A": 1.0, "B": 3.0}, "y": {"A": 3.0, "B": 1.0}},
    )
    assert res.criteria_weights == pytest.approx({"x": 0.75, "y": 0.25})
    assert res.alternative_scores["x"] == pytest.approx({"A": 0.25, "B": 0.75})
    assert res.scores == pytest.approx({"A": 0.375, "B": 0.625})
    assert [name for name, _ in res.ranking] == ["B", "A"]


def test_ahp_score_scores_sum_to_one_and_ties_break_by_name():
    res = ahp_score(
        ["C", "A", "B"],
        {"only": 1.0},
        {"only": {"A": 1.0, "B": 1.0, "C": 1.0}},
    )
    assert sum(res.scores.values()) == pytest.approx(1.0)
    assert [name for name, _ in res.ranking] == ["A", "B", "C"]


def test_ahp_score_matches_module_demo():
    weights = {"performance": 0.40, "cost": 0.30, "risk": 0.20, "explainability": 0.10}
    scores = {
        "performance": {"A": 0.8, "B": 0.6, "C": 0.9},
        "cost": {"A": 0.4, "B": 0.8, "C": 0.5},
        "risk": {"A": 0.6, "B": 0.7, "C": 0.3},
        "explainability": {"A": 0.5, "B": 0.4, "C": 0.9},
    }
    res = ahp_score(["A", "B", "C"], weights, scores)
    assert [name for name, _ in res.ranking] == ["B", "C", "A"]
    assert sum(res.scores.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "alternatives, weights, scores",
    [
        ([], {"x": 1.0}, {"x": {}}),  # no alternatives
        (["A", "A"], {"x": 1.0}, {"x": {"A": 1.0}}),  # duplicates
        (["A"], {}, {}),  # no criteria
        (["A"], {"x": 0.0}, {"x": {"A": 1.0}}),  # non-positive weight
        (["A"], {"x": 1.0}, {}),  # criterion missing from scores
        (["A", "B"], {"x": 1.0}, {"x": {"A": 1.0}}),  # alternative missing
        (["A", "B"], {"x": 1.0}, {"x": {"A": -1.0, "B": 1.0}}),  # negative score
        (["A", "B"], {"x": 1.0}, {"x": {"A": 0.0, "B": 0.0}}),  # all-zero scores
    ],
)
def test_ahp_score_rejects_bad_input(alternatives, weights, scores):
    with pytest.raises(ValueError):
        ahp_score(alternatives, weights, scores)
