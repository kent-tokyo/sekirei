# Sekirei agent instructions

Read this file first. It is the only current rulebook for agents; when another
document disagrees, this file wins. Older rules are kept for reference in
[docs/agent-instructions/](docs/agent-instructions/README.md) and are not in force.

## Goal and current direction (2026-11-27)

Make Sekirei, a Pure Safe Rust shogi engine, play stronger on this Mac. The
long-term target is to beat engines such as Suisho and Hisui.

The user approved this order of work:

1. **Yardstick.** Make the [standard strength test](docs/strength_testing.md)
   cheap and routine (parallel games in the match runner, a fixed YaneuraOu gauge).
2. **Simple process.** Every strength change is judged by that one test. No
   per-experiment pre-contracts, hash-pinned plans or separate confirmation sets.
3. **Evaluation.** Generate self-play teacher data and train a larger NNUE.

Status (2027-01-01): steps 1 and 2 are done. Step 3's first network, `nn_r7`,
beat r6 and shipped in v0.5.6. `nn_r8` (the same data with mirrored positions)
beat r7 and ships in v0.5.8. `nn_r9` (new r7
self-play) beat r8, shipped in v0.5.9 and stays recommended in v0.5.10. The user's tournament goal is a top finish in the Denryu-sen; keep
[WCSC readiness](docs/wcsc_readiness.md) and [NNUE lineage](docs/nnue_lineage.md)
current with every change.

Alongside step 3, `sekirei-next-eval` researches evaluation methods that could
replace the NNUE (user, 2026-12-31). Its stages and next hypothesis are in its
[research notes](crates/sekirei-next-eval/RESEARCH.md).

Plans in `docs/plans/`, experiment records, the local `ROADMAP.md` and `tasks/`
are history. Do not resume a "next step" from them unless the user asks.

## How to work

- Read the relevant code before assuming a feature is missing. The
  [document index](DOCUMENTATION.md) lists where things are.
- Within a task the user gave, keep going without asking for each step. Ask
  before anything irreversible: releases, publishing weights, deleting data.
- Prefer small changes that can be tested on their own. One idea per branch and PR.
- Reuse existing scripts. Add new infrastructure only when a concrete need
  blocks the work.
- Report to the user in Japanese, briefly: what changed, the result, what is uncertain.

## Judging strength

- A change that may affect playing strength is accepted or rejected only by the
  [standard SPRT](docs/strength_testing.md): Sekirei vs Sekirei, both using the
  r6 NNUE, paired SPRT with elo0=0, elo1=10, α=β=0.05, at most 20,000 games.
- H1 accepted: the change may be merged. H0 accepted or cap reached: reject it.
  Do not re-run the same change hoping for a pass; a revised change is a new test.
- Changes meant to be strength-neutral (refactors, simplifications, speed-ups)
  use the non-regression SPRT (elo0=-10, elo1=0) in the same document.
- Exception: a speed-up whose fixed-node searches are identical is accepted
  without an SPRT once `scripts/compare_engine_speed.py` shows identical searches
  and a faster engine, as described in the same document.
- Tune and test search with the r6 NNUE, not material evaluation.
- Track version-to-version progress with the fixed YaneuraOu gauge in the same
  document. Do not compare numbers measured under different settings.
- Node counts, NPS, validation loss and single-position results are diagnostics.
  They can motivate a change but cannot accept one, except as stated above.
- Train evaluation networks and build opening books only from Sekirei's own
  self-play. No external teacher models, labels, positions, game records or books
  (user, 2027-01-01). Algorithms from papers are fine; other engines are only for
  measuring. This is a public concept: see the
  [development principles](docs/principles.md).
- Suisho5 binaries, weights, evaluations and anything derived from them must not
  be used for training, tuning, candidate selection, defaults or published
  files. They may only be used to measure Sekirei.

## Engine invariants

- Core engine logic is Pure Rust: no `unsafe`, no C/C++ wrappers.
- Keep move legality, repetition rules, board/history restore and integer NNUE
  do/undo equality exact. Run the relevant tests in
  [docs/development.md](docs/development.md) after touching them.
- The search TT stays a fixed-size, lock-free atomic array (no `Mutex`/`RwLock`),
  with coherent publication, generations and valid scores.
- Speculative or parallel tasks must stop when their parent is cancelled and
  release resources via RAII.

## Machine resources

- Run one heavy job at a time (match, training, long build). Before starting,
  check that no other match or training is running and that disk space is enough.
- Matches use 1 search thread per engine and at most (physical cores − 1)
  concurrent games.
- If a run is cut off, continue it with `run_parallel_sprt.py --resume`, which
  refuses unless binaries, weights, settings and host are unchanged. If the
  machine was overloaded or a resume is refused, fix the cause and start a fresh
  run; keep the partial output and do not merge it into the new run.

## Data, weights and Git

- Check `git status` before editing and leave unrelated changes alone.
- Never commit training data, private or unqualified weights, logs or credentials
  (such as `FLOODGATE_TRIP`). Large data lives outside Git; cold archives go to
  `/Volumes/ESD-EPA/Projects/sekirei_data`, with hashes checked before deleting
  local copies.
- After each data generation or training run, copy the raw data, weights and logs
  to that SSD and to the private repository `kent-tokyo/sekirei-data-archive`,
  check the hashes, and record both in [NNUE lineage](docs/nnue_lineage.md).
- Publishing a weight or a release needs the user's explicit approval each time.
- Phase out `lineprior`, `shogiesa` (including `shogiesa-core`) and `veridict`.
  Avoid new dependencies on them. Move needed features into Sekirei crates
  incrementally, checking compatibility at each step. The end state is zero
  direct, transitive, optional, test or CLI dependencies on all three.
- Do not edit past experiment records to fit new rules. Add new records instead.
- Keep this file short. When a rule changes, update it here and note the change
  in [docs/agent-instructions/README.md](docs/agent-instructions/README.md).
