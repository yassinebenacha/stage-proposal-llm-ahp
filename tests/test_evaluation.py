"""End-to-end checks of the stub-based LLM + AHP pipeline."""
import pytest

from src.ahp import ahp_score, build_pairwise_matrix_from_weights, consistency_ratio
from src.evaluation import (
    compare_llm_vs_llm_ahp,
    demo,
    justification_quality_heuristic,
    stability_test,
)
from src.llm_stub import LLMStub, parse_llm_json


def _stub_pipeline(prompt, seed):
    stub = LLMStub(noise=0.0, seed=seed)
    data = parse_llm_json(stub.generate(prompt))
    alternatives = list(next(iter(data["alternative_scores"].values())).keys())
    return {"ranking": ahp_score(alternatives, data["criteria_weights"], data["alternative_scores"]).ranking}


def test_stub_output_feeds_ahp_scoring():
    data = parse_llm_json(LLMStub(seed=7).generate("weights and ratings for A/B/C"))
    weights = data["criteria_weights"]
    assert set(weights) == {"performance", "cout", "risque", "explicabilite"}
    res = ahp_score(["A", "B", "C"], weights, data["alternative_scores"])
    assert [name for name, _ in res.ranking] == ["C", "B", "A"]
    assert consistency_ratio(build_pairwise_matrix_from_weights(weights)).cr == pytest.approx(0.0, abs=1e-9)


def test_stub_is_deterministic():
    prompt = "criteria: a, b\nalternatives: X, Y"
    assert LLMStub(noise=0.2, seed=1).generate(prompt) == LLMStub(noise=0.2, seed=1).generate(prompt)


def test_stability_of_noise_free_pipeline_is_perfect():
    result = stability_test(_stub_pipeline, n_runs=5)
    assert result["top1_stability"] == 1.0
    assert result["top2_stability"] == 1.0


def test_parse_llm_json_handles_code_fences():
    assert parse_llm_json('Voici:\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_llm_json("no json here")


def test_justification_heuristic_rewards_structure():
    rich = "Criteres:\n- performance 0.6\n- cout 0.4\nDonc A > B car A est plus performant."
    assert justification_quality_heuristic(rich) > justification_quality_heuristic("A.")
    assert justification_quality_heuristic("") == 0.0


def test_compare_table_lists_every_metric():
    table = compare_llm_vs_llm_ahp({"top1": 0.6}, {"top1": 0.9, "cr": 0.02})
    assert "top1" in table and "cr" in table and "0.900" in table


def test_demo_runs(capsys):
    demo()
    out = capsys.readouterr().out
    assert "Ranking:" in out and "Consistency ratio:" in out
