# Tutorial: how ScientificHeretic actually works

## The contract

`contracts/scientific_heretic.py` keeps a log of proposed hypotheses in
parallel storage arrays (text, merit score ×100, falsifiable flag, tested
flag, validated flag). The two actions split cleanly into "the LLM-judged
one" and "the deterministic one":

- **`{"type": "propose", "text": ...}`** - the ONLY LLM-judged action. An
  LLM peer reviewer scores the hypothesis 0-10 on three merits weighted
  equally: **falsifiability** (can it be empirically refuted?), **novelty**
  (new relative to the already-proposed list - a restatement of an existing
  or textbook fact scores low), and **plausibility** (scientifically
  reasonable, not absurd). The reviewer also returns a boolean `falsifiable`
  verdict stored with the hypothesis. The score is the reward, agreed by
  validators via a comparative equivalence principle.
- **`{"type": "test"}`** - **deterministic, no LLM call.** It tests the most
  recent untested hypothesis; the reward is fixed entirely by that
  hypothesis's already-consensus-agreed merit. If the stored merit was
  ≥ 6.0 and the stored falsifiable flag is set, the hypothesis is marked
  *validated* and earns a worthwhile-experiment reward (7.0) plus a +2.0
  validation bonus; otherwise it's a low-merit test (3.0). This is the
  spec's "correct later validation grants a bonus".
- Anything else (including `test` with nothing left to test) is a
  deterministic wasted round (1.0).

## Why test is deterministic (and why that matters on a real chain)

Two reasons, one principled and one hard-won:

1. **Faithfulness to the domain.** The spec judges *proposals* on
   falsifiability/novelty/plausibility and grants a *bonus* for later
   validation. Testing isn't a subjective act - running the experiment on a
   hypothesis whose merit is already known has a payoff determined by that
   merit. Making it deterministic is the honest model.
2. **Consensus robustness.** Nature's "answer" to an experiment cannot be a
   fresh coin flip on-chain: every validator re-executes `take_action` and
   must reach the identical post-state. An earlier version *did* ask an LLM
   "was this experiment worthwhile?" - a vague prompt whose scores spread
   wider than the equivalence tolerance, so a live shared testnet
   intermittently returned **NO_MAJORITY** and the transaction never
   landed. The concrete three-part *propose* rubric keeps validators
   tightly clustered and reaches consensus reliably; the deterministic
   *test* transition can't disagree at all. Subjectivity lives exactly
   where consensus can handle it - the propose score - and nowhere else.

## Discrete actions in a free-text domain

Tabular Q-learning needs a discrete action set, but "propose a hypothesis"
is a free-text act. The agent's menu (`agent/agent.py`'s `TEMPLATES`) is
six canned hypothesis archetypes: two genuinely falsifiable + novel +
plausible ones, plus four foils - one vague/untestable, one
falsifiable-but-implausible, one speculative/untestable-at-scale, and one
textbook-trivial. Crucially the agent is **not told which are which** - it
discovers the judge's preferences from rewards alone, and also learns
second-order structure: don't re-propose a template that's already in the
log (novelty collapses), and test the good ones you've proposed (the
validation bonus). Free-text generation (e.g. an LLM proposing genuinely
new hypotheses, judged the same way) is the documented future path once the
reward plumbing is proven.

`serialize_state()` keys the Q-table on
`(set of already-proposed template ids, is a HIGH-MERIT hypothesis
pending)`. The second field is load-bearing: the agent observes each
proposal's peer-review score (the contract stores and returns it), so it
can tell "I have a hypothesis worth the experiment" from "I have junk
pending" - the distinction that lets it learn to test its good hypotheses
before the validation bonus. Episodes are 4 steps, so the optimal policy
is a clean propose→test→propose→test alternation across the two good
templates; the agent uses **optimistic Q-initialization** (see
`--optimistic-init`) so it tries every action, including `test`, in each
state it visits rather than plateauing on a premature propose-only habit.

## GenVM storage and calldata constraints

Same as the sibling repos, confirmed on live studionet deploys:

1. **Storage must use GenVM types.** The hypothesis log is parallel
   `DynArray[str]` / `DynArray[u256]` arrays rather than a list of dicts - 
   bare `dict`/`list` fail at deploy time with "class is not marked for
   usage within storage". Boolean flags are stored as `u256` 0/1.
2. **No floats on-chain.** Scores are ×100-scaled integers everywhere the
   chain can see them (`calldata.encode(1.5)` raises); `GenLayerEnv`
   converts back to floats for the agent.

`contracts/logic.py` execs the actual contract source with a stubbed
`genlayer` module, so pytest exercises the deployed code itself; a
regression-guard test asserts the contract has no sibling imports.

## Mock vs. live: the tradeoff

- **`MockEnv`** (default) mirrors the contract's bookkeeping and scores
  proposals from a per-template quality table plus noise, applying the
  SAME `is_validated` logic imported from the contract source. Instant
  and free - used for dev, CI, and the 500-episode training curve.
- **`GenLayerEnv`** is the real thing: each step is an on-chain
  LLM-consensus transaction (~25-60 s and gas on studionet). Use a modest
  episode budget.

## Tuning the hyperparameters

Standard knobs (`--alpha`, `--gamma`, `--epsilon-decay`, `--epsilon-min`,
`--optimistic-init`, `--max-steps`) in `agent/train.py`. Domain notes:

- Episodes default to 4 steps: exactly enough to propose both good
  hypotheses and test each. The optimal loop is propose-good → test →
  propose-the-other-good → test, averaging ~9 per step in the mock.
- `--optimistic-init` (default 50.0) is the one that matters most here.
  Seeding Q-values above the realistic per-episode return makes every
  never-tried action look best until sampled, so the agent actually tries
  `test` in each state; with plain zero-init it plateaus around 7/step,
  proposing more instead of testing what it has.
- `--gamma`: the payoff for proposing a *falsifiable* hypothesis partly
  arrives one step later as the validation bonus on the test action.
- If the curve plateaus low, check the epsilon floor next - with 7
  actions and delayed rewards, exploration that ends too early locks in
  premature test-spamming.

## Running against a real GenVM (optional gltest note)

The default test suite never needs a GenVM. If you want Direct Mode tests
via `genlayer-test`, install it in a **separate virtualenv**: it pins
`genlayer-py==0.3.0`, which conflicts with the `>=0.18.0` this repo's
agent requires.
