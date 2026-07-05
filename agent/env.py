"""Environment abstraction so the RL loop in agent/agent.py never has to know
whether it's talking to a local heuristic or a deployed GenLayer contract.

MockEnv is the default everywhere (dev, CI, tuning): it reimplements the
contract's propose/test bookkeeping and scores proposals with a
deterministic-but-noisy heuristic that mimics the LLM peer reviewer's rubric
(falsifiability + novelty + plausibility), plus the SAME deterministic
validation bonus the contract applies (via contracts.logic.is_validated).
It's instant and free.

GenLayerEnv talks to a deployed contract for the real demo, where every
step is an on-chain LLM-consensus call.
"""

from __future__ import annotations

import random
import time
from typing import Any, Protocol

from agent.agent import TEMPLATE_BY_TEXT
from contracts.logic import (
    TEST_REWARD_NO_TARGET,
    TEST_REWARD_WEAK,
    TEST_REWARD_WORTHWHILE,
    VALIDATION_BONUS,
    clamp_score,
    is_validated,
    score_to_x100,
)

# Four steps is enough for the optimal policy -- propose a good hypothesis,
# test it (validation bonus), propose the OTHER good one, test it -- while
# keeping the tabular state space small enough to converge cleanly in a few
# hundred episodes.
DEFAULT_MAX_STEPS = 4

# MockEnv's stand-in for the LLM judge: per-template (base merit 0-10,
# falsifiable). MockEnv only ever sees the hypothesis TEXT (like the real
# judge), so it maps text -> template id -> quality. Exactly two archetypes
# clear the merit bar -- 1 (urban tree canopy) and 2 (gut microbiome), both
# falsifiable + novel + plausible. The rest are foils the agent must learn
# to avoid: 0 is untestable, 3 is implausible, 4 is speculative/low-merit,
# 5 is textbook-trivial (no novelty).
_TEMPLATE_QUALITY: dict[int, tuple[float, bool]] = {
    0: (2.0, False),
    1: (8.6, True),
    2: (8.8, True),
    3: (3.5, True),
    4: (3.0, True),
    5: (2.8, True),
}
_UNKNOWN_QUALITY = (2.0, False)  # free text the agent didn't draw from a template
_NOVELTY_REPEAT_FACTOR = 0.4  # re-proposing the same template guts its novelty
_NOISE_STD = 0.5  # Gaussian noise on the PROPOSE score only (the LLM stand-in)


class Env(Protocol):
    def reset(self) -> dict[str, Any]: ...

    def step(self, action: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
        """Returns (reward, reason, next_state)."""
        ...


class MockEnv:
    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS, seed: int | None = None):
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self._reset_fields()
        self.reset()

    def _reset_fields(self) -> None:
        self.texts: list[str] = []
        self.scores_x100: list[int] = []
        self.falsifiable: list[int] = []
        self.tested: list[int] = []
        self.validated: list[int] = []
        self.total_score = 0.0
        self.round = 0
        self.last_reward = 0.0
        self.last_reason = ""

    def reset(self) -> dict[str, Any]:
        self._reset_fields()
        return self._public_state()

    def _public_state(self) -> dict[str, Any]:
        return {
            "hypothesis_texts": list(self.texts),
            "hypothesis_score_x100": list(self.scores_x100),
            "hypothesis_falsifiable": list(self.falsifiable),
            "hypothesis_tested": list(self.tested),
            "hypothesis_validated": list(self.validated),
            "num_hypotheses": len(self.texts),
            "round": self.round,
            "total_score": self.total_score,
            "last_reward": self.last_reward,
            "last_reason": self.last_reason,
        }

    def _last_untested_index(self) -> int:
        idx = -1
        for i, t in enumerate(self.tested):
            if t == 0:
                idx = i
        return idx

    def _score_propose(self, text: str) -> tuple[float, bool, str]:
        tid = TEMPLATE_BY_TEXT.get(text)
        base, falsifiable = (
            _TEMPLATE_QUALITY.get(tid, _UNKNOWN_QUALITY) if tid is not None else _UNKNOWN_QUALITY
        )
        reason = f"proposed hypothesis (merit base {base:.1f})"
        # Novelty penalty: re-proposing a template already in the log.
        already = tid is not None and tid in {TEMPLATE_BY_TEXT.get(t) for t in self.texts}
        if already:
            base *= _NOVELTY_REPEAT_FACTOR
            reason = "re-proposed an existing hypothesis (low novelty)"
        return clamp_score(base + self._rng.gauss(0.0, _NOISE_STD)), falsifiable, reason

    def _do_propose(self, text: str) -> tuple[float, str]:
        raw_base, falsifiable, reason = self._score_propose(text)
        self.texts.append(text)
        self.scores_x100.append(score_to_x100(raw_base))
        self.falsifiable.append(1 if falsifiable else 0)
        self.tested.append(0)
        self.validated.append(0)
        return raw_base, reason

    def _do_test(self) -> tuple[float, str]:
        # Deterministic, mirroring the contract's test path exactly (same
        # constants, no noise) -- the on-chain test action does no LLM call,
        # so the mock's must not add variance either.
        idx = self._last_untested_index()
        if idx == -1:
            return TEST_REWARD_NO_TARGET, "tried to test with no untested hypothesis"

        falsifiable = self.falsifiable[idx] == 1
        score_x100 = self.scores_x100[idx]
        self.tested[idx] = 1
        if is_validated(falsifiable, score_x100):
            self.validated[idx] = 1
            reward = clamp_score(TEST_REWARD_WORTHWHILE + VALIDATION_BONUS)
            return reward, "[validated] tested a falsifiable, high-merit hypothesis"
        return TEST_REWARD_WEAK, "tested a low-merit or unfalsifiable hypothesis"

    def step(self, action: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
        self.round += 1
        a_type = action.get("type")
        if a_type == "propose":
            reward, reason = self._do_propose(str(action.get("text", "")))
        elif a_type == "test":
            reward, reason = self._do_test()
        else:
            reward, reason = _TEST_NO_TARGET, "unrecognized action"

        self.total_score += reward
        self.last_reward = reward
        self.last_reason = reason
        return reward, reason, self._public_state()

    def is_episode_done(self) -> bool:
        return self.round >= self.max_steps


class GenLayerEnv:
    """Talks to a deployed ScientificHeretic contract via the first-party
    genlayer-py SDK (signatures confirmed against genlayer-py 0.18.0 and
    live studionet runs in sibling repos). genlayer-py requires Python >=
    3.12 at import time; the import is deferred into __init__ so MockEnv-only
    workflows never need it.
    """

    def __init__(
        self,
        address: str,
        chain: str = "localnet",
        private_key: str | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_retries: int = 4,
    ):
        from genlayer_py import create_account, create_client
        from genlayer_py.chains import localnet, studionet, testnet_asimov, testnet_bradbury
        from genlayer_py.exceptions import GenLayerError
        from genlayer_py.types import TransactionStatus

        chains = {
            "localnet": localnet,
            "testnet_asimov": testnet_asimov,
            "testnet_bradbury": testnet_bradbury,
            "studionet": studionet,
        }
        if chain not in chains:
            raise ValueError(f"Unknown chain '{chain}'. Choose from: {sorted(chains)}")

        self.address = address
        self.max_steps = max_steps
        self.max_retries = max_retries
        self._TransactionStatus = TransactionStatus
        self._GenLayerError = GenLayerError
        self.account = create_account(private_key) if private_key else create_account()
        self.client = create_client(chain=chains[chain], account=self.account)
        # fund_account only refuses when chain.id != localnet.id -- studionet
        # shares localnet's chain id 61999, so both work.
        if chain in ("localnet", "studionet"):
            try:
                self.client.fund_account(address=self.account.address, amount=10**18)
            except Exception as exc:  # best effort: some setups pre-fund accounts
                print(f"[GenLayerEnv] fund_account skipped: {exc}")
        self._round = 0

    def reset(self) -> dict[str, Any]:
        self._round = 0
        return self._get_state()

    def _get_state(self) -> dict[str, Any]:
        raw: Any = self.client.read_contract(
            address=self.address,
            function_name="get_state",
            args=[],
        )
        # Scores are x100-scaled integers on-chain; convert to the float
        # shape MockEnv produces so the agent never sees the difference.
        return {
            "hypothesis_texts": [str(t) for t in raw["hypothesis_texts"]],
            "hypothesis_score_x100": [int(s) for s in raw["hypothesis_score_x100"]],
            "hypothesis_falsifiable": [int(f) for f in raw["hypothesis_falsifiable"]],
            "hypothesis_tested": [int(t) for t in raw["hypothesis_tested"]],
            "hypothesis_validated": [int(v) for v in raw["hypothesis_validated"]],
            "num_hypotheses": int(raw["num_hypotheses"]),
            "round": int(raw["round"]),
            "total_score": int(raw["total_score_x100"]) / 100.0,
            "last_reward": int(raw["last_reward_x100"]) / 100.0,
            "last_reason": str(raw.get("last_reason", "")),
        }

    def step(self, action: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
        # Retry with backoff on transient chain failures. The shared studionet
        # sandbox intermittently returns NO_MAJORITY (validators didn't reach
        # consensus on a score) or drops the HTTPS connection; either makes
        # write/receipt raise GenLayerError. Retrying is safe because we make
        # it idempotent: a failed take_action does NOT advance the contract's
        # round (state is rolled back), so before every attempt we read the
        # round, and if it advanced despite the error the tx actually landed
        # and we stop rather than double-applying.
        round_before = int(self._get_state()["round"])
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                tx_hash = self.client.write_contract(
                    address=self.address,
                    function_name="take_action",
                    account=self.account,
                    args=[action],
                    value=0,
                )
                self.client.wait_for_transaction_receipt(
                    transaction_hash=tx_hash,
                    status=self._TransactionStatus.ACCEPTED,
                    interval=3000,
                    retries=30,
                )
                break
            except self._GenLayerError as exc:
                last_exc = exc
                state = self._get_state()
                if int(state["round"]) > round_before:
                    break  # the tx applied despite the error; don't resubmit
                backoff = 3.0 * (attempt + 1)
                print(
                    f"[GenLayerEnv] step attempt {attempt + 1}/{self.max_retries} failed "
                    f"({str(exc)[:80]}); retrying in {backoff:.0f}s"
                )
                time.sleep(backoff)
        else:
            raise RuntimeError(
                f"take_action did not land after {self.max_retries} attempts"
            ) from last_exc

        state = self._get_state()
        self._round += 1
        return float(state["last_reward"]), state.get("last_reason", ""), state

    def is_episode_done(self) -> bool:
        return self._round >= self.max_steps
