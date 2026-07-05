"""Tests for the tabular Q-learning agent and its serialization, plus a
MockEnv-coverage guard. Everything here runs with no network and no GenVM.
"""

from __future__ import annotations

import json

from agent.agent import (
    ACTIONS,
    TEMPLATES,
    QLearningAgent,
    serialize_state,
    strip_action,
)
from agent.env import MockEnv
from agent.train import run_episode


def state_from(texts, tested, scores=None):
    # Default every hypothesis to high merit (700 >= 600 threshold) unless
    # the test overrides, so serialize_state's pending_good flag has data.
    if scores is None:
        scores = [700] * len(texts)
    return {
        "hypothesis_texts": list(texts),
        "hypothesis_tested": list(tested),
        "hypothesis_score_x100": list(scores),
    }


EMPTY_STATE = state_from([], [])


# --- action space ------------------------------------------------------------


def test_action_space_is_propose_each_template_plus_test():
    proposes = [a for a in ACTIONS if a["type"] == "propose"]
    tests = [a for a in ACTIONS if a["type"] == "test"]
    assert len(proposes) == len(TEMPLATES)
    assert len(tests) == 1


def test_strip_action_removes_internal_template_id():
    propose = next(a for a in ACTIONS if a["type"] == "propose")
    stripped = strip_action(propose)
    assert "_template_id" not in stripped
    assert stripped["type"] == "propose"
    assert stripped["text"] == propose["text"]


# --- state serialization -----------------------------------------------------


def test_serialize_empty_state():
    assert serialize_state(EMPTY_STATE) == ((), False)


def test_serialize_tracks_proposed_template_ids_and_pending_good():
    # #4 tested, #2 untested with high merit -> a good hypothesis is pending.
    state = state_from([TEMPLATES[1], TEMPLATES[4]], [1, 0], scores=[700, 700])
    ids, pending_good = serialize_state(state)
    assert ids == (1, 4)
    assert pending_good is True


def test_serialize_pending_good_false_when_all_tested():
    state = state_from([TEMPLATES[2]], [1], scores=[800])
    _ids, pending_good = serialize_state(state)
    assert pending_good is False


def test_serialize_pending_good_false_when_only_low_merit_untested():
    # An untested but LOW-merit hypothesis is not worth testing -> not "good".
    state = state_from([TEMPLATES[0]], [0], scores=[250])
    _ids, pending_good = serialize_state(state)
    assert pending_good is False


def test_serialize_ignores_non_template_free_text_for_ids():
    state = state_from(["some off-menu hypothesis"], [0], scores=[700])
    ids, pending_good = serialize_state(state)
    assert ids == ()
    assert pending_good is True  # high-merit untested, even if off-menu


# --- Q-learning mechanics ----------------------------------------------------


def test_epsilon_decays_to_floor():
    agent = QLearningAgent(epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.9)
    for _ in range(200):
        agent.decay_epsilon()
    assert agent.epsilon == 0.05


def test_bellman_update_matches_hand_computed_value():
    agent = QLearningAgent(alpha=0.5, gamma=0.9)
    s = state_from([TEMPLATES[1]], [0])
    s2 = state_from([TEMPLATES[1]], [1])
    agent.update(s, 0, reward=10.0, next_state=s2)
    key = serialize_state(s)
    # td_target = 10 + 0.9*0; new_q = 0 + 0.5*(10-0) = 5.0
    assert agent.q_table[key][0] == 5.0


def test_greedy_selection_picks_max_q_action():
    agent = QLearningAgent(epsilon_start=0.0, epsilon_min=0.0)
    key = serialize_state(EMPTY_STATE)
    agent._ensure_state(key)
    test_idx = len(ACTIONS) - 1  # the "test" action
    agent.q_table[key][test_idx] = 50.0
    idx, action = agent.select_action(EMPTY_STATE)
    assert idx == test_idx
    assert action["type"] == "test"


def test_save_and_load_round_trip(tmp_path):
    agent = QLearningAgent(alpha=0.2, gamma=0.8)
    key = serialize_state(state_from([TEMPLATES[2]], [0]))
    agent._ensure_state(key)
    agent.q_table[key][3] = 2.5
    agent.epsilon = 0.33
    path = tmp_path / "q.json"
    agent.save(path)

    loaded = QLearningAgent()
    loaded.load(path)
    assert loaded.q_table == agent.q_table
    assert loaded.epsilon == 0.33
    assert loaded.alpha == 0.2


def test_saved_q_table_has_string_keys(tmp_path):
    agent = QLearningAgent()
    agent._ensure_state(serialize_state(EMPTY_STATE))
    path = tmp_path / "q.json"
    agent.save(path)
    raw = json.loads(path.read_text())
    assert all(isinstance(k, str) for k in raw["q_table"])


# --- MockEnv coverage + behavior ---------------------------------------------


def test_mock_env_scores_every_agent_action_without_falling_through():
    # Regression guard: strip_action removes _template_id, so MockEnv must
    # still recognize every action from its text/type alone.
    env = MockEnv(seed=0)
    for action in ACTIONS:
        env.reset()
        _r, reason, _s = env.step(strip_action(action))
        assert reason != "unrecognized action", f"MockEnv can't score {action}"


def test_mock_env_test_with_no_hypothesis_scores_low():
    env = MockEnv(seed=1)
    reward, reason, _state = env.step({"type": "test"})
    assert reward < 3.0
    assert "no untested hypothesis" in reason


def test_mock_env_validates_a_good_hypothesis_when_tested():
    env = MockEnv(seed=2)
    # Propose a known-good template (index 1), then test it.
    env.step(strip_action(next(a for a in ACTIONS if a.get("_template_id") == 1)))
    reward, reason, state = env.step({"type": "test"})
    assert state["hypothesis_validated"][0] == 1
    assert reason.startswith("[validated]")
    assert reward > 8.0  # worthwhile test + validation bonus


def test_mock_env_does_not_validate_an_untestable_hypothesis():
    env = MockEnv(seed=3)
    # Template 0 is untestable (falsifiable False) -> never validates.
    env.step(strip_action(next(a for a in ACTIONS if a.get("_template_id") == 0)))
    _reward, reason, state = env.step({"type": "test"})
    assert state["hypothesis_validated"][0] == 0
    assert not reason.startswith("[validated]")


def test_run_episode_accumulates_reward_and_learns():
    env = MockEnv(max_steps=4, seed=7)
    agent = QLearningAgent(alpha=0.5, gamma=0.9, epsilon_start=1.0, seed=7)
    episode_reward, last_reason = run_episode(env, agent)
    assert episode_reward > 0.0
    assert isinstance(last_reason, str)
    assert len(agent.q_table) >= 1
