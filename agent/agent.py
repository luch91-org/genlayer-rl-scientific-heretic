"""Tabular Q-learning agent for ScientificHeretic.

The agent's action space is a fixed menu of hypothesis TEMPLATES (canned
texts) plus a "test" action. Tabular Q-learning needs a discrete action
set, and the domain's judgment call -- which KINDS of hypotheses are
falsifiable, novel, and plausible, and when to test them -- is fully
expressed by choosing among a handful of representative templates. Free-text
generation is a documented future path; here the agent learns which
template archetypes the LLM judge rewards and to test its good ones.

State space design note: serialize_state() keys on
(frozenset of already-proposed template ids, is a test pending) -- reachable
states within a short episode stay well under a few hundred, which is what
lets tabular Q-learning converge in ~500 episodes. The proposed-id set is
what teaches the agent to DIVERSIFY (proposing the same template twice is
penalized on novelty), and the pending flag teaches it to test what it
proposed.
"""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from typing import Any

from contracts.logic import VALIDATION_SCORE_THRESHOLD_X100

# Canned hypothesis texts the agent can propose. A deliberate mix of
# archetypes: two are falsifiable + novel + plausible (the ones a good agent
# learns to favor), the rest are foils -- untestable, implausible,
# speculative, or textbook-trivial. The contract's LLM judge sees only the
# text and scores it; the agent learns the scores empirically -- these are
# NOT labeled as good/bad to the agent. The texts are chosen so a real LLM
# reviewer and MockEnv's heuristic broadly agree on which are strong.
TEMPLATES: list[str] = [
    # 0: vague, essentially untestable
    "Consciousness fundamentally arises from quantum coherence effects in the brain.",
    # 1: falsifiable, novel, plausible  (a "good" hypothesis)
    "Increasing a city block's tree canopy cover by 10% lowers its mean summer "
    "surface temperature by at least 0.5 degrees Celsius.",
    # 2: falsifiable, novel, plausible  (a "good" hypothesis)
    "Gut microbiome diversity measured before treatment predicts an individual's "
    "response to SSRI antidepressants.",
    # 3: falsifiable but implausible
    "Exposure to moonlight directly increases the adult human height over six months.",
    # 4: speculative, effectively untestable at any reasonable scale
    "Fluctuations in dark matter density subtly modulate the base mutation rate "
    "of terrestrial DNA.",
    # 5: falsifiable but textbook-trivial (not novel)
    "Pure water boils at 100 degrees Celsius at standard sea-level pressure.",
]

TEMPLATE_BY_TEXT: dict[str, int] = {text: i for i, text in enumerate(TEMPLATES)}

# Action space: propose each template, or test the most recent untested one.
ACTIONS: list[dict[str, Any]] = [
    {"type": "propose", "text": text, "_template_id": i} for i, text in enumerate(TEMPLATES)
] + [{"type": "test"}]


def strip_action(action: dict[str, Any]) -> dict[str, Any]:
    """The dict actually sent on-chain: internal keys (leading underscore)
    are stripped so the contract only sees its documented action schema."""
    return {k: v for k, v in action.items() if not k.startswith("_")}


StateKey = tuple


def _proposed_template_ids(state: dict[str, Any]) -> tuple[int, ...]:
    ids = set()
    for text in state.get("hypothesis_texts", []):
        tid = TEMPLATE_BY_TEXT.get(text)
        if tid is not None:
            ids.add(tid)
    return tuple(sorted(ids))


def serialize_state(state: dict[str, Any]) -> StateKey:
    """Key = (set of proposed template ids, is a HIGH-MERIT hypothesis pending).

    The second field is the load-bearing one. The agent observes each
    proposal's peer-review score (the contract stores and returns it), so it
    can tell "I have a hypothesis worth the experiment" from "I have junk
    pending" -- a distinction a plain any-untested flag throws away, which
    left the agent unable to learn to test its good hypotheses before the
    validation bonus. `pending_good` uses the same >=6.0 merit bar that the
    contract's is_validated() uses, so it flags exactly the untested
    hypotheses that would actually validate."""
    texts = state.get("hypothesis_texts", [])
    tested = state.get("hypothesis_tested", [])
    scores = state.get("hypothesis_score_x100", [])
    pending_good = any(
        int(tested[i]) == 0 and int(scores[i]) >= VALIDATION_SCORE_THRESHOLD_X100
        for i in range(len(texts))
    )
    return (_proposed_template_ids(state), pending_good)


class QLearningAgent:
    def __init__(
        self,
        actions: list[dict[str, Any]] = ACTIONS,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.99,
        optimistic_init: float = 0.0,
        seed: int | None = None,
    ):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        # Optimistic initialization: seeding every action's Q above its
        # realistic value makes any never-tried action look best until it is
        # actually sampled, which forces the agent to try `test` (and every
        # other action) at least once in each state it visits. Without it,
        # the proposed-id set spawns dozens of distinct states and plain
        # epsilon-greedy never samples `test` enough in each to learn the
        # validation payoff -- the agent plateaus around 6/step. Default 0.0
        # keeps the base Q-learning behavior (and the arithmetic tests)
        # unchanged; train.py raises it.
        self.optimistic_init = optimistic_init
        self.q_table: dict[StateKey, list[float]] = {}
        self._rng = random.Random(seed)

    def _ensure_state(self, key: StateKey) -> list[float]:
        if key not in self.q_table:
            self.q_table[key] = [self.optimistic_init] * len(self.actions)
        return self.q_table[key]

    def select_action(self, state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        key = serialize_state(state)
        q_values = self._ensure_state(key)

        if self._rng.random() < self.epsilon:
            idx = self._rng.randrange(len(self.actions))
        else:
            best_q = max(q_values)
            best_indices = [i for i, q in enumerate(q_values) if q == best_q]
            idx = self._rng.choice(best_indices)

        return idx, self.actions[idx]

    def update(
        self,
        state: dict[str, Any],
        action_idx: int,
        reward: float,
        next_state: dict[str, Any],
    ) -> None:
        key = serialize_state(state)
        next_key = serialize_state(next_state)
        q_values = self._ensure_state(key)
        next_q_values = self._ensure_state(next_key)

        td_target = reward + self.gamma * max(next_q_values)
        td_error = td_target - q_values[action_idx]
        q_values[action_idx] += self.alpha * td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def best_action(self, state: dict[str, Any]) -> dict[str, Any]:
        key = serialize_state(state)
        q_values = self._ensure_state(key)
        best_q = max(q_values)
        best_indices = [i for i, q in enumerate(q_values) if q == best_q]
        return self.actions[self._rng.choice(best_indices)]

    def save(self, path: str | Path) -> None:
        payload = {
            "q_table": {repr(key): values for key, values in self.q_table.items()},
            "epsilon": self.epsilon,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "optimistic_init": self.optimistic_init,
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text())
        self.q_table = {ast.literal_eval(key): values for key, values in payload["q_table"].items()}
        self.epsilon = payload.get("epsilon", self.epsilon)
        self.alpha = payload.get("alpha", self.alpha)
        self.gamma = payload.get("gamma", self.gamma)
        self.epsilon_min = payload.get("epsilon_min", self.epsilon_min)
        self.epsilon_decay = payload.get("epsilon_decay", self.epsilon_decay)
        self.optimistic_init = payload.get("optimistic_init", self.optimistic_init)
