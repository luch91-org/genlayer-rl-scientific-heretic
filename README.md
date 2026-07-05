# genlayer-rl-scientific-heretic

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python >= 3.12](https://img.shields.io/badge/python-%3E%3D3.12-blue.svg)](https://www.python.org/)
[![GenLayer](https://img.shields.io/badge/chain-GenLayer-6c5ce7.svg)](https://genlayer.com)

Part of [GenLayer RL Agent Autonomy](https://github.com/luch91-org)
 - a family of independent repos that train reinforcement learning agents
against LLM-consensus reward functions on GenLayer. See the [org
profile](https://github.com/luch91-org/.github) for the
full picture; this repo is domain 3 of 4.

## What this is

A hypothesis-generation environment. An off-chain RL agent plays a
researcher: it proposes hypotheses and runs experiments. Every proposal is
peer-reviewed 0-10 by an LLM inside a GenLayer Intelligent Contract - on
**falsifiability** (can it be refuted?), **novelty** (not a repeat, not a
textbook fact), and **plausibility** (not absurd) - with a committee of
validators reaching consensus on the score. Testing a stored high-merit,
falsifiable hypothesis *validates* it and earns a bonus. The agent is never
told which of its candidate hypotheses are good; it learns the shape of a
review-worthy idea from grades alone.

## The loop

```
   off-chain (your machine)                  on-chain (GenLayer)
 ┌───────────────────────────┐        ┌──────────────────────────────┐
 │  RL agent                 │  read  │  ScientificHeretic            │
 │  - reads the hypothesis log│<─────  │  - stores hypotheses + merits │
 │  - proposes or tests (ε-greedy)     │  - LEADER LLM peer-reviews    │
 │  - updates Q-table         │  write │    the proposal 0-10          │
 │    from the review score   │─────>  │  - VALIDATORS agree via       │
 │                            │        │    eq_principle               │
 │                            │ reward │  - tested high-merit ideas    │
 │                            │<─────  │    validate deterministically │
 └───────────────────────────┘        └──────────────────────────────┘
```

**The reward function is immutable once deployed.** The agent optimizes
it; it cannot edit it, and it never sees the rubric. That constraint is
the safety property that makes this loop meaningful.

## Prerequisites

- Python >= 3.12 (`genlayer-py` needs it at import time).
- The [GenLayer CLI](https://docs.genlayer.com/developers/intelligent-contracts/tools/genlayer-cli)
  (`npm install -g genlayer`) only if you prefer `genlayer deploy` over
  the bundled pure-Python `agent/deploy.py`.
- A GenLayer network for `--env genlayer` (local Studio, hosted
  studionet, or a testnet). Not required for `--env mock`.

## Setup

```bash
git clone https://github.com/luch91-org/genlayer-rl-scientific-heretic.git
cd genlayer-rl-scientific-heretic
python -m venv .venv
source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r agent/requirements.txt
```

Lint and test:

```bash
black --check .
isort --check-only .
pytest tests/ -v
```

Train against the free, instant mock environment (default, no network):

```bash
python -m agent.train --env mock --episodes 500
python -m agent.plot
```

This writes `logs/training.txt`, `agent/q_table.json`, and
`docs/learning_curve.png`.

Deploy the contract and train against the real chain:

```bash
# Option A: GenLayer CLI (needs Node)
genlayer deploy --contract contracts/scientific_heretic.py

# Option B: pure-Python deploy helper
python -m agent.deploy --chain studionet

# then, with the printed address:
python -m agent.train --env genlayer --chain studionet --address 0x... --episodes 3 --max-steps 4
```

## Sample training log

```
episode=1 reward=14.657 rolling_avg=14.657 epsilon=0.9900 reason='re-proposed an existing hypothesis (low novelty)'
episode=10 reward=18.924 rolling_avg=18.391 epsilon=0.9044 reason='proposed hypothesis (merit base 2.8)'
episode=100 reward=21.558 rolling_avg=24.571 epsilon=0.3660 reason='proposed hypothesis (merit base 8.8)'
episode=300 reward=34.606 rolling_avg=34.143 epsilon=0.0490 reason='[validated] tested a falsifiable, high-merit hypothesis'
episode=500 reward=34.906 rolling_avg=35.210 epsilon=0.0100 reason='[validated] tested a falsifiable, high-merit hypothesis'
Training complete: 500 episodes in 0.4s, env=mock, states_seen=63, final_rolling_avg=35.210, final_epsilon=0.0100
```

(Real output from `python -m agent.train --env mock --episodes 500 --seed
42`. Episode reward sums over 4 steps; divide by 4 for a per-step score - 
the rolling per-step average climbs from ~3.7 in early, mostly-random
episodes to ~8.8 once the policy converges on the propose-good → test →
propose-other-good → test loop. The `[validated]` reasons at convergence
show the agent testing the falsifiable hypotheses it proposed. Without
`--seed` your exact numbers will differ.)

![learning curve](docs/learning_curve.png)

## Verified live deployment

This exact contract has been deployed and exercised end-to-end against the
hosted GenLayer Studio network (`https://studio.genlayer.com/api`, chain
`studionet`), 2026-07-04, at:

```
0xDd169FA2FA5D258f1CCBc8CAe61eA652733435F6
```

A full trained-agent episode ran live - 4 on-chain steps, the greedy policy
proposing both good hypotheses and validating each - committed at
[`logs/training_live_studionet.txt`](logs/training_live_studionet.txt):

```
step=1 action=propose#1 reward=7.0 elapsed=43s reason='Quantitative and empirically testable via canopy and surface-temperature me'
step=2 action=test     reward=9.0 elapsed=38s reason='[validated] tested a falsifiable, high-merit hypothesis'
step=3 action=propose#2 reward=7.0 elapsed=49s reason='The hypothesis is clearly falsifiable via prospective clinical studies meas'
step=4 action=test     reward=9.0 elapsed=28s reason='[validated] tested a falsifiable, high-merit hypothesis'
Live episode complete: 4 steps on studionet, episode_reward=32.0, per_step_avg=8.00
```

The `propose` steps are LLM-judged: the on-chain peer reviewer
independently confirmed each hypothesis falsifiable and scored it, and
validators reached consensus on that score. The `test` steps are
deterministic (no LLM call - see the tutorial for why), so they validate
the high-merit hypotheses reliably. Per-step average **8.00**, matching the
mock-trained policy.

> A note on getting here: the `test` action was *originally* LLM-scored
> ("was this experiment worthwhile?"). That prompt was too subjective - on
> the shared testnet, validator scores spread past the equivalence
> tolerance and the transaction intermittently returned `NO_MAJORITY` and
> never landed. Making `test` deterministic (its payoff is fixed by the
> already-agreed merit score) both matches the domain spec and is what
> makes the on-chain loop consensus-robust. Live testing caught what
> offline testing structurally could not.

The hosted Studio network is a shared sandbox that may be reset at any
time - if the address above stops resolving, redeploy with `python -m
agent.deploy --chain studionet` and substitute your fresh address.

## Repository layout

```
.
├── contracts/
│   ├── scientific_heretic.py     # the Intelligent Contract (GenVM-only)
│   └── logic.py                   # loader: execs the real contract source, stubbed genlayer
├── agent/
│   ├── env.py                     # Env protocol + MockEnv + GenLayerEnv
│   ├── agent.py                    # tabular Q-learning + hypothesis templates
│   ├── train.py                    # python -m agent.train
│   ├── plot.py                     # python -m agent.plot
│   ├── deploy.py                    # python -m agent.deploy
│   └── requirements.txt
├── tests/
│   ├── test_contract.py
│   └── test_agent.py
├── docs/
│   ├── tutorial.md
│   └── learning_curve.png
├── logs/training.txt
├── CLAUDE.md
└── .github/workflows/ci.yml
```

See [docs/tutorial.md](docs/tutorial.md) for why experiment validation is
deterministic (a consensus requirement), how a free-text domain is
discretized for tabular Q-learning, and the GenVM storage/float rules.

## Versioning

Semantic versioning; first tag `v0.1.0-alpha`. Trained `agent/q_table.json`
is attached to each GitHub Release so a reviewer can load a working agent
without retraining.

## Contributing

Issues and Discussions are open. See the [org profile](https://github.com/luch91-org/.github)
for how this repo fits into the broader GenLayer RL Agent Autonomy project.
