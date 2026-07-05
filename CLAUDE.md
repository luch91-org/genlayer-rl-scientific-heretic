# genlayer-rl-scientific-heretic

Domain-scoped build guide. Inherits the shared engineering spec from the
[GenLayer RL Agent Autonomy](https://github.com/luch91-org)
umbrella CLAUDE.md - read that first. This file only covers what's specific
to this domain.

## Domain

Hypothesis generation. State = a log of hypotheses (text, merit score,
falsifiable flag, tested flag, validated flag). Actions =
`propose_hypothesis(text)` and `test_hypothesis` (tests the most recent
untested one). The LLM peer reviewer scores proposals on falsifiability,
novelty, and plausibility; testing a stored high-merit falsifiable
hypothesis validates it **deterministically** and grants a +2.0 bonus.

## The two design decisions that matter here

1. **Validation is deterministic, not LLM-judged.** Nature's answer to an
   experiment branches only on already-consensus-agreed stored state (the
   merit score and falsifiable flag recorded at propose time, threshold
   6.0 in `is_validated`). A fresh LLM call or randomness for the outcome
   would make validators disagree on the post-state. If you extend the
   domain, keep every state mutation deterministic; only scores go
   through `gl.eq_principle.prompt_comparative`.
2. **The action space is a fixed template menu** (`TEMPLATES` in
   `agent/agent.py`): six hypothesis archetypes of deliberately mixed
   quality, unlabeled to the agent. Tabular Q-learning needs discrete
   actions; the judgment being learned (which archetypes review well,
   don't repeat yourself, test your good ones) survives the
   discretization. Free-text generation is the documented future path - 
   don't bolt it onto the tabular agent.

## Where things live

- `contracts/scientific_heretic.py` - the `gl.Contract`, single source of
  truth, fully self-contained (single-file deployment; regression guard
  in tests). The hypothesis log is parallel `DynArray` arrays (str/u256)
  because GenVM storage rejects bare dict/list and DynArray-of-structs
  adds complexity v1 doesn't need. Booleans in arrays are u256 0/1.
- `contracts/logic.py` - no logic of its own; execs the contract source
  with a stubbed `genlayer` module and re-exports the helpers.
- `agent/env.py` - MockEnv mirrors the contract's bookkeeping, maps
  hypothesis TEXT back to a template id for its quality table (it only
  sees what the real judge sees), and applies the contract's own
  `is_validated`. The `_template_id` key on actions is internal:
  `strip_action()` removes underscore-keys before anything reaches an env
  or the chain.
- ONLY the `propose` path makes an LLM/consensus call (the peer-review
  score). The `test` path is fully deterministic - its reward is fixed by
  the hypothesis's already-agreed merit. This is deliberate: an earlier
  LLM-scored `test` ("was this experiment worthwhile?") was too subjective
  and intermittently returned NO_MAJORITY on live studionet. Do NOT add an
  LLM call back to `test`; if you need richer test judgment, ground it hard
  with explicit score anchors first and verify consensus holds live.

## Non-negotiable GenLayer rules for this contract

(Full rationale in the umbrella CLAUDE.md.)

- Nondet calls only inside the inner `score_block()` passed to
  `gl.eq_principle.prompt_comparative(fn, principle=...)`; never `self`
  inside it - snapshot to locals first. The equivalence principle here
  also requires boolean verdicts (falsifiability) to MATCH, not just
  scores within 1.5 - a hypothesis judged falsifiable by the leader but
  not by a validator is a real disagreement.
- Never `strict_eq` for any score.
- Storage: GenVM types only (`DynArray[str]`, `DynArray[u256]`, `u256`,
  `str`). No floats anywhere the chain can see: ×100-scaled integers
  (`*_x100`), converted back in `GenLayerEnv`.

## Success bar for this repo

500 mock episodes climb from roughly 4 to 9 per-step rolling average
(episode rewards sum over `--max-steps`, default 4; optimistic Q-init is
on by default and is what gets it above 8);
`agent/q_table.json`, `docs/learning_curve.png`, `logs/training.txt`
exist afterward; and a short live run against a deployed contract shows
climbing episode rewards with at least one `[validated]` reason in the
log. The verified live address and log are recorded in the README.
