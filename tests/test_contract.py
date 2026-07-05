"""Tests for the deterministic parts of ScientificHeretic.

These exercise the REAL contract source via contracts/logic.py's stubbed
loader -- no GenVM runtime involved. We do NOT assert on exact LLM reward
scores anywhere: the LLM judge is non-deterministic by design, so instead
we test (a) the deterministic validation logic that runs identically on
every validator, and (b) the reward-parsing/normalizing logic.
"""

from __future__ import annotations

import json

import pytest

from contracts.logic import (
    TEST_REWARD_NO_TARGET,
    TEST_REWARD_WEAK,
    TEST_REWARD_WORTHWHILE,
    VALIDATION_BONUS,
    VALIDATION_SCORE_THRESHOLD_X100,
    ScientificHeretic,
    build_propose_prompt,
    clamp_score,
    is_validated,
    normalize_propose,
    parse_propose_output,
    score_to_x100,
)

# --- validation logic (the deterministic heart of the domain) ----------------


def test_is_validated_requires_both_falsifiable_and_high_merit():
    threshold = VALIDATION_SCORE_THRESHOLD_X100
    assert is_validated(True, threshold) is True
    assert is_validated(True, threshold + 250) is True
    assert is_validated(True, threshold - 1) is False  # merit too low
    assert is_validated(False, threshold + 250) is False  # not falsifiable


def test_validation_threshold_is_a_sensible_midpoint():
    # 600/x100 == 6.0 out of 10: a hypothesis has to be clearly above
    # average merit to validate, not merely non-zero.
    assert VALIDATION_SCORE_THRESHOLD_X100 == 600
    assert VALIDATION_BONUS > 0


# --- reward parsing / bounds -------------------------------------------------


def test_parse_propose_output_extracts_score_falsifiable_reason():
    score, falsifiable, reason = parse_propose_output(
        {"score": 8, "falsifiable": True, "reason": "solid"}
    )
    assert score == 8.0
    assert falsifiable is True
    assert reason == "solid"


def test_parse_propose_output_defaults_missing_falsifiable_to_false():
    # Conservative: an un-flagged hypothesis must not silently validate.
    _score, falsifiable, _reason = parse_propose_output({"score": 9})
    assert falsifiable is False


def test_parse_propose_output_accepts_json_string_and_clamps():
    score, _f, _r = parse_propose_output(json.dumps({"score": 42, "falsifiable": True}))
    assert score == 10.0


def test_parse_propose_output_rejects_missing_score():
    with pytest.raises(KeyError):
        parse_propose_output({"falsifiable": True})


def test_clamp_and_scale():
    assert clamp_score(-1) == 0.0
    assert clamp_score(11) == 10.0
    assert score_to_x100(7.5) == 750
    assert score_to_x100(6.666) == 667  # rounds, never truncates


def test_normalize_propose_round_trips_through_parse():
    normalized = normalize_propose(7.0, True, "ok")
    assert normalized == normalize_propose(7.0, True, "ok")  # stable
    score, falsifiable, reason = parse_propose_output(normalized)
    assert (score, falsifiable, reason) == (7.0, True, "ok")


def test_propose_prompt_includes_its_key_fields():
    p = build_propose_prompt("my hypothesis", '["existing one"]', 2)
    assert "my hypothesis" in p and "existing one" in p and "Round: 2" in p


# --- contract wiring (real source, stubbed genlayer runtime) -----------------


def test_contract_source_is_self_contained():
    import pathlib

    source = (
        pathlib.Path(__file__).resolve().parent.parent / "contracts" / "scientific_heretic.py"
    ).read_text(encoding="utf-8")
    assert "from contracts" not in source
    assert "import contracts" not in source
    assert "import agent" not in source


def test_contract_initializes_empty():
    contract = ScientificHeretic()
    state = contract.get_state()
    assert state["hypothesis_texts"] == []
    assert state["num_hypotheses"] == 0
    assert state["round"] == 0
    assert state["total_score_x100"] == 0
    assert contract.get_score() == 0


def test_contract_last_untested_index_on_empty_log():
    contract = ScientificHeretic()
    assert contract._last_untested_index() == -1


def test_contract_last_untested_index_finds_most_recent_untested():
    contract = ScientificHeretic()
    # Simulate three proposed hypotheses, the middle one already tested.
    for text, tested in [("h0", 1), ("h1", 0), ("h2", 0)]:
        contract.hypothesis_texts.append(text)
        contract.hypothesis_score_x100.append(700)
        contract.hypothesis_falsifiable.append(1)
        contract.hypothesis_tested.append(tested)
        contract.hypothesis_validated.append(0)
    # Most recent untested is index 2.
    assert contract._last_untested_index() == 2


def test_contract_propose_cannot_run_off_chain():
    # The propose path hits the equivalence principle, which the stub makes
    # raise -- nothing off-chain can call the LLM judge.
    contract = ScientificHeretic()
    with pytest.raises(NotImplementedError):
        contract.take_action({"type": "propose", "text": "x"})


def _seed_hypothesis(contract, score_x100, falsifiable):
    contract.hypothesis_texts.append("h")
    contract.hypothesis_score_x100.append(score_x100)
    contract.hypothesis_falsifiable.append(1 if falsifiable else 0)
    contract.hypothesis_tested.append(0)
    contract.hypothesis_validated.append(0)


def test_contract_test_action_is_deterministic_and_runs_off_chain():
    # The test path does NO LLM call, so it runs fully off-chain (this is
    # what makes it consensus-robust on-chain). A falsifiable, high-merit
    # hypothesis validates and earns the worthwhile + bonus reward.
    contract = ScientificHeretic()
    _seed_hypothesis(contract, score_x100=VALIDATION_SCORE_THRESHOLD_X100, falsifiable=True)
    result = contract.take_action({"type": "test"})
    assert contract.get_state()["hypothesis_tested"] == [1]
    assert contract.get_state()["hypothesis_validated"] == [1]
    assert result["reward_x100"] == int(round((TEST_REWARD_WORTHWHILE + VALIDATION_BONUS) * 100))
    assert contract.last_reason.startswith("[validated]")


def test_contract_test_low_merit_hypothesis_does_not_validate():
    contract = ScientificHeretic()
    _seed_hypothesis(contract, score_x100=VALIDATION_SCORE_THRESHOLD_X100 - 1, falsifiable=True)
    result = contract.take_action({"type": "test"})
    assert contract.get_state()["hypothesis_tested"] == [1]
    assert contract.get_state()["hypothesis_validated"] == [0]
    assert result["reward_x100"] == int(round(TEST_REWARD_WEAK * 100))


def test_contract_test_with_no_target_scores_low():
    contract = ScientificHeretic()
    result = contract.take_action({"type": "test"})
    assert result["reward_x100"] == int(round(TEST_REWARD_NO_TARGET * 100))
    assert "no untested hypothesis" in contract.last_reason
