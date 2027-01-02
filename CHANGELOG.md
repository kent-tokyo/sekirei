# Changelog

This file summarizes recent releases. The
[archived detailed history](CHANGELOG_ARCHIVE.md)
preserves older per-change notes.

## [Unreleased]

### Added

- `train-halfkp` in `sekirei-train`: a Rust port of the PyTorch HalfKP trainer.
  Its gradients match an exact-arithmetic reference to 3e-6 and it ran about
  four times as fast on a 4-vCPU x86 cloud machine. Released weights still come
  from the Python trainer. See the
  [record](docs/experiments/halfkp_rust_trainer.md).
- `sekirei-match pairs`: a Rust port of `scripts/run_parallel_sprt.py`, the
  parallel runner of the standard strength test. It takes the same options and
  writes the same `summary.json` and `pairs.jsonl`, and can resume a run started
  by the script. The documented procedure still uses the script.

### Changed

- Loading the NNUE weight is faster: the engine hashes the weights file only
  when it writes a failure dump. With `nn_r9` on a 4-vCPU x86 cloud machine,
  `isready` took about 0.09 s instead of about 0.2 s. Search is unchanged.
- Every crate now forbids `unsafe` at compile time, and no build, test or
  benchmark dependency compiles C or C++. The engine's code is unchanged.

## [0.5.10] – 2027-01-01

Version 0.5.10 improves the search with two changes that passed the standard
SPRT, makes better use of the opponent's time when pondering, and speeds up the
mate and MCTS solvers. The recommended weight is still `nn_r9` from v0.5.9.

### Changed

- Reverse futility pruning no longer cuts a node when only the correction
  history lifts its evaluation to beta. The standard SPRT accepted the change
  after 1,339 pairs (+19.5±13.2 Elo with r6), and the same test with the
  recommended r9 weight passed after 532 pairs (+43.0±21.0). See the records
  for [r6](docs/experiments/next_eval_phase2.md) and
  [r9](docs/experiments/next_eval_phase2_r9.md).
- Late move reduction cuts a checking drop next to the enemy king by at most
  one ply when that king has at most one legal move (`V2_CONTACT_DROP_LMR`).
  The standard SPRT accepted it after 8,853 pairs (+5.5±5.1 Elo with r6, #421).
- Pondering (USI and `sekirei-csa --ponder`): when the predicted move is
  played, the running search continues and its clock starts at that moment; after
  a wrong prediction the next move may think somewhat longer. The prediction
  comes from the completed principal variation. Tested by the regression tests
  and full-clock rehearsal games; the effect on strength was not measured (#525).
- Lazy SMP compares workers at equal depth only by scores of completed lines.
  The effect on strength was not measured (#525).
- A node limit is now exact and shared by all threads; a search used to run
  slightly past it (#501, #511).
- DFPN counts replies without listing them and generates checking drops only on
  checking squares: about 11% faster on 600 positions with identical results
  (#472, #473).
- The opening book skips a move that would lose by perpetual check (#504).
- The DFPN and MCTS solvers make and undo moves on one working board instead of
  copying it for every child or simulation. On a small cloud sample with
  identical results, DFPN ran about 2.4 times as fast, shared-tree MCTS 2.2
  times, solver MCTS 1.4 times and tree MCTS about the same. The default
  alpha-beta search is unchanged.

### Fixed

- `sekirei-csa` stops a timed search at its wall-clock deadline (#497), and
  observes the move limit a server announces with `Max_Moves` instead of sending
  one move too many (#498).
- `LICENSE-APACHE` now holds the official Apache License 2.0 text; the earlier
  file differed in wording. The short `LICENSE` notice was removed (the dual
  license is stated in the README and `NOTICE`), so license detectors can read
  the two license files.

### Added

- `sekirei-match --nodes N` plays with a fixed node limit per move.
- The book generator can filter games by rating gap (`--book-max-rating-gap`)
  and compare moves within the same pair of players (`--book-min-outcomes`).
- `sekirei-stats rank` ranks openings or settings with a 95% interval over all
  of them and the probability of being the best, and names the one to play next.
- New unpublished crate `sekirei-lab`: a ledger that imports match runs without
  writing to them, re-checks their verdicts with `sekirei-stats`, and reports
  unfinished, invalid and finished runs apart. It can also start the standard
  match and show the command that resumes a cut-off one. See
  [its README](crates/sekirei-lab/README.md).
- New unpublished crate `sekirei-next-opponent` for research on opponent
  modelling and traps. Phase 0 records which moves an engine chooses as its
  node budget grows. The engine is unchanged. See
  [the record](docs/experiments/next_opponent_phase0.md).
- A suite of 34 bishop-drop positions modelled on AWAKE's B*2h (2015) and
  `scripts/measure_trap_suite.py`, which counts how often an engine plays the
  drop at each node count. Diagnostic only; the engine is unchanged. See
  [the suite](scripts/fixtures/bishop_drop_traps_v1.md).
- New unpublished crate `sekirei-next-opening` for research on opening play.
  Phase 0 measures which moves a short search misses right after the book ends
  ([record](docs/next-opening/phase-0.md)). `SearchDiagnostics` can record the
  root move order of every pass in `tune` builds. The engine is unchanged.
  Phase 1 adds a benchmark of 1,000 self-play opening positions with leak-free
  splits ([ledger](bench/next-opening/README.md),
  [record](docs/next-opening/phase-1.md)). Phase 2 adds a small model that
  ranks legal moves offline ([record](docs/next-opening/phase-2.md)). Phase 3
  tries that order and longer searches in research builds only
  ([record](docs/next-opening/phase-3.md)). Phase 4 reviews the moves of a
  development book with searches ([record](docs/next-opening/phase-4.md)).
  Phase 5 predicts later scores and the result from the pieces, and Phase 6
  groups moves into plans; neither adds to what is known without them
  ([Phase 5](docs/next-opening/phase-5.md), [Phase 6](docs/next-opening/phase-6.md)).
  Phase 7 lets a study build read moves that hand-made plans propose, which
  loses games ([record](docs/next-opening/phase-7.md)). Phase 8 keeps a ledger
  of moves no known game played and tries to refute them; none is adopted
  ([record](docs/next-opening/phase-8.md)).
  Phase 6b guesses plans better with short looks ahead, which hardly helps to
  predict the moves ([record](docs/next-opening/phase-6b.md)).
- New unpublished crate `sekirei-next-eval` for research on evaluation methods
  beyond the current NNUE, and the `rfp_study` example of `sekirei-core`
  (feature `tune`). Phase 0 searches positions that reverse futility pruning
  cut again, two plies deeper. The engine is unchanged. See
  [the record](docs/experiments/next_eval_phase0.md).
- `sekirei-next-eval` Phase 1: deeper and warm-history repeats in `rfp_study`,
  `scripts/select_next_eval_roots.py` and the `predict_rfp` example, which
  compares predictors of overturned cutoffs. The engine is unchanged. See
  [the record](docs/experiments/next_eval_phase1.md).
- `sekirei-next-eval` T0: `tokenizer` turns a position into 95 tokens
  (`s95-v1`) and back, as input for a Transformer teacher. The engine is
  unchanged. See [the record](docs/experiments/next_eval_t0.md).
- `sekirei-next-eval` T1: `tokenize_gensfen` turns a split of self-play lines
  into teacher records, and `scripts/check_next_eval_records.py` checks them.
  See [the record](docs/experiments/next_eval_t1.md).
- `sekirei-next-eval` T2: `scripts/train_next_eval_teacher.py` compares a small
  Transformer, an NNUE-form network and an MLP on the teacher records. The
  engine is unchanged. See [the record](docs/experiments/next_eval_t2.md).
- `sekirei-next-eval` T4: `policy` numbers the moves, `list_legal_moves` lists
  them for the teacher records and `scripts/train_next_eval_policy.py` learns to
  rank them. The engine is unchanged. See
  [the record](docs/experiments/next_eval_t4.md).
- `quiet_study` (feature `tune`) samples the live order of quiet moves, and
  `scripts/compare_next_eval_ordering.py` compares it with learned rankings.
  Normal builds are unchanged. See
  [the record](docs/experiments/next_eval_t4_order.md).
- The `MCP bundle` workflow lists a released bundle in the official MCP
  Registry.
- MCP Bundle (`sekirei-<version>.mcpb`) for installing `sekirei-mcp` in
  Claude Desktop without Rust: macOS universal, Windows and Linux binaries
  with the recommended weight, built by the `MCP bundle` workflow
  (`scripts/build_mcpb.py`). See `docs/mcp.md`.
- `sekirei-mcp`'s `engine_info` reports which evaluator the engine loaded
  (`nnue` and its file, or `material`) and its start-up messages. On Windows
  the engine no longer opens a console window.
- Project website (https://kent-tokyo.github.io/sekirei/) with the browser GUI,
  `llms.txt` and `CITATION.cff`; crate keywords, categories and READMEs so that
  searches and AI assistants can find Sekirei.
- New crate `sekirei-ocr` (not yet on crates.io): reads printed or on-screen
  kifu images into KIF with a small self-trained model bundled in the crate. Only
  legal moves are considered. See [its README](crates/sekirei-ocr/README.md).
- The browser GUI imports a kifu from an image (choose or paste), read locally
  and shown for correction before loading.

## [0.5.9] – 2026-12-27

Version 0.5.9 publishes `nn_r9` as the recommended weight: it beat `nn_r8` by
+47.4±22.0 Elo in the standard SPRT. It also improves the search and the time
control, and makes the `sekirei` package an umbrella library.

### Added

- Release asset `sekirei-halfkp-r9-v0.5.9.bin.xz` (CC BY 4.0) with its
  [card](weights/sekirei-halfkp-r9-v0.5.9.json). It was trained on 60.8 million
  positions of new self-play with r7 as the teacher; see
  [docs/nnue_lineage.md](docs/nnue_lineage.md) (#413).
- The `sekirei` package is now also an umbrella library. It re-exports the
  modules of `sekirei-core`, and `sekirei-stats`, `sekirei-data` and
  `sekirei-book` as `sekirei::stats`, `sekirei::data` and `sekirei::book`
  behind the features `stats`, `data`, `book` and `full` (all off by default).
  The USI engine is unchanged.
- A browser GUI (`gui/`, React and shadcn/ui) to play and analyse with Sekirei
  through `sekirei-wasm`.
- GUI: one-screen layout, pentagon pieces and drag moves, candidate-line replay,
  best-move arrow, win-rate bar, bad-move marks, mate search, KIF import,
  handicap games, and restore of the game and NNUE file.
- GUI: load released `.xz` weights directly, game history and undo of a
  replaced line, time controls, entering-king declaration, and layouts for
  phones held upright or sideways.
- `sekirei-csa --protocol csa` sends only CSA 1.2.1 commands, for tournament
  servers such as the WCSC's, which forfeits a program that sends anything
  else. The default still asks Floodgate for games with `%%GAME`.
- `sekirei-csa --probe-link` (off by default) sends an LF after 40 s of silence
  while the opponent thinks, and exits if a server that answered before stops,
  so that the restart script can resume the game. Use it only with a server
  that lets a new login resume.
- `scripts/run_tournament_client.sh` runs `sekirei-csa` with the WCSC settings
  and restarts it after a lost connection.
- `sekirei-csa` shows each side's total consumed time after every move.

### Fixed

- Quiescence no longer reads a stale previous move. The main search did not
  record its moves where quiescence looks for the square of a recapture, so
  `QS_FUT_MARGIN` could prune recaptures, and the same search could differ
  depending on what ran before it.
- A new game (`usinewgame`) now also clears the search's per-ply records. Part
  of the previous search used to survive, so the same position could get a
  different move than in a freshly started engine.
- `sekirei-csa` ignores a keep-alive LF between games. Before, one after an
  aborted game made the client take that game's late result as a protocol
  error, and it stopped the idle status updates.
- `sekirei-csa` sends each move in one packet without delay (`TCP_NODELAY`);
  the line end could wait for the server's acknowledgement on our clock. A
  connection attempt now gives up after 10 seconds.
- A keep-alive line that reached `sekirei-csa` before the echo of its own move
  was taken for the echo, which broke the clock and the game.

### Changed

- Without `EvalFile`, the USI engine looks for `sekirei-halfkp-r9-v0.5.9.bin`
  first and uses an installed `sekirei-halfkp-r8-v0.5.8.bin` when r9 is not
  found. It no longer looks for the r7 file by name.
  `scripts/install_default_weights.sh` now installs r9.
- Search: enable four options that did best in a self-play screen. Quiescence
  uses the transposition table at every ply (`QS_TT` 3) and skips captures that
  cannot reach alpha (`QS_FUT_MARGIN` 200); late moves are reduced more after
  child cutoffs (`V2_SHAPE` 4); fail-high scores are pulled toward beta
  (`V2_FH_BLEND`).
- With main time, the soft time limit now follows how long the best move has
  been stable and how far the score has fallen (`TM_MODE` 1).
- Search: quiet moves onto a square that a cheaper enemy piece attacks are tried
  later, and moves that take a piece off such a square earlier
  (`V2_QTO_PENALTY`, `V2_QTO_ESCAPE`).
- SEARCH_V2's exchange thresholds stop the static exchange evaluation as soon
  as the answer is known. Search results are unchanged.
- A HalfKP refresh after a king move finds the changed squares from the board's
  occupancy sets instead of comparing all 81 squares
  (`HalfKpAcc::refresh_perspective_planes`). Search results are unchanged.
- The evaluation cache holds four times as many positions and remembers that a
  position has no mate in one, so a repeated position is neither re-evaluated
  nor re-probed for mate. Search results are unchanged.
- `scripts/run_tournament_client.sh` checks the SHA-256 of the `--weights` file
  before it starts `sekirei-csa` (`WEIGHTS_SHA256` selects another weight).
- The search sorts only the quiet moves that score at least `-3000 * depth`,
  which makes it about 4% faster on an Apple M4 (non-regression SPRT passed,
  +13.7±13.4 Elo).
- The default-off CPU experiments `see_lva_groups`, `lmr_stat_lazy` and
  `probcut_see_bound` were removed; none showed a speed gain. The feature names
  remain and do nothing.

### Fixed

- A HalfKP file whose dense-layer bias could overflow the `i32` layer sum is
  now rejected on load (`halfkp::MAX_BIAS`); no distributed network is near
  the limit.
- The speculative search (`SpecTopN` above 0, or MultiPV analysis) now
  re-bases a mate score read from the table to the current ply.

## [0.5.8] – 2026-12-26

Version 0.5.8 publishes `nn_r8` as the recommended weight: it beat `nn_r7` by
+33.9±17.9 Elo in the standard SPRT. It also retunes the search
(+22.7±10.6 Elo, measured with r6), makes the engine use its main time in
byoyomi games, and searches faster with a HalfKP network. `sekirei-types` and
`sekirei-nnue` are published on crates.io for the first time.

### Added

- Release asset `sekirei-halfkp-r8-v0.5.8.bin.xz` (CC BY 4.0) with its
  [card](weights/sekirei-halfkp-r8-v0.5.8.json). It was trained on the same
  Sekirei self-play data as r7, with a random half of the positions mirrored
  left to right (`train_halfkp.py --mirror`); see
  [docs/nnue_lineage.md](docs/nnue_lineage.md) (#377).
- `sekirei-match` and `run_parallel_sprt.py` play main time plus byoyomi when
  given both `--time` and `--byoyomi`.
- `formal/lean` proves properties of the transposition-table data word, the
  hand counts and the time budgets, and tests compare the models with the code.
- `formal/tla` models the search stop flag and the USI `go`/`stop`/`ponderhit`
  handling; `scripts/check_tla_models.sh` model-checks them.
- `sekirei-csa --ponder` searches on the opponent's time to fill the
  transposition table. It is off by default; its effect is not yet measured.
- `gensfen --threads` plays several games in one process, and `--resume`
  continues a stopped run. Each game's random moves now depend only on the seed
  and the game number, so a seed no longer gives the same games as before.
- `scripts/build_pgo.py` builds `sekirei` and `sekirei-csa` with profile-guided
  optimization and fat LTO for match play. Search results are unchanged; an
  Apple M4 running macOS searches about 4.7% more nodes per second.
- `sekirei-stats verify` also checks each pair's outcome against its two games,
  and prints the game Elo with an error taken from pair scores.

### Changed

- Without `EvalFile`, the USI engine looks for `sekirei-halfkp-r8-v0.5.8.bin`
  first and uses an installed `sekirei-halfkp-r7-v0.5.6.bin` when r8 is not
  found. `scripts/install_default_weights.sh` now installs r8.
- The search computes a node's HalfKP accumulator only when the node is
  evaluated and takes it back on undo without copying. Searches are identical.
  `Board::hkp` is now a `Box<HalfKpAcc>`, and after `do_move_for_search` call
  `Board::materialize_hkp` before reading it.
- The repetition filter sets two bits per position, so the search scans its
  history less often (about 0.5% faster, same results). The
  `repetition_filter2` feature now has no effect.
- `sekirei-wasm` is built with WebAssembly SIMD. With a network loaded the
  search is about 1.4 times faster and returns the same results; browsers
  without SIMD (Safari before 16.4) can no longer load the package.
- Searching with a HalfKP network is slightly faster: undoing a move copies the
  saved accumulator back instead of recomputing it (about +1.4% nodes per
  second on an Apple M4, identical search results).
- The evaluation-correction keys are computed faster (about +0.9% nodes per
  second on an Apple M4, identical search results). The Cargo features
  `correction_key_unroll` and `pawn_key_reuse` now have no effect.
- Sixteen more `SEARCH_V2` parameters (reductions, ProbCut margin, capture
  futility, history bonus and malus) were tuned by SPSA: +22.7±10.6 Elo in the
  standard SPRT.
- Colors, pieces, squares and `Move` now live in the new `sekirei-types`
  crate. `sekirei-core` re-exports them, so its paths are unchanged.
- The `nnue` and `halfkp` modules now live in the new `sekirei-nnue` crate,
  re-exported by `sekirei-core` under the same paths.
- `sekirei-csa` uses the USI engine's time policy by default
  (`--time-policy standard`): a hard limit plus a soft limit after which the
  search stops once the best move is stable. Before, every move spent one
  fixed budget (about 19 s per move at 15 min + 5 s). `--time-policy legacy`
  restores it; `--move-overhead <ms>` (default 200) sets the transport
  allowance. The USI option `TimePolicy CsaLegacy` plays the old budget so a
  match can compare the two.
- `sekirei-csa` reads `Max_Moves` from the Game_Summary. Under the standard
  time policy, once fewer than 30 of our moves remain before that limit, the
  clock is spread over the moves actually left instead of 30.
  Standard SPRT (Standard vs CsaLegacy, 180:1 Fischer): H1 after 2,356 pairs,
  +19.7±9.9 Elo (#323).

### Fixed

- With main time left and byoyomi, the engine and `sekirei-csa` now use the
  main time. A move was capped at one byoyomi period, so the main time went
  almost unused.
- `sekirei-mcp` starts a new game before analyzing a position that does not
  follow from the last one, so earlier analyses no longer influence it.
- USI `gameover` now stops a running search; a ponder search kept running
  until the next `position` or `usinewgame`.
- `sekirei-match` counts draws in its Elo error and LOS, which it computed as
  if every game were a win or a loss. An unbounded error is written as `null`.
- `sekirei-train` skips CSA games it would replay wrongly: handicap or custom
  setups without an SFEN comment, and move lines that are garbled or name the
  wrong side (some of which crashed it).
- The opening book now treats positions reached by a different move order as
  one position (book schema 2; books written earlier still load and behave as
  before, and older engines refuse schema 2).
- `sekirei-train --build-book` no longer swaps wins and losses for games that
  start with White to move.
- `sekirei-csa` now searches the game move with Lazy SMP when it has more than
  one Rayon worker (the default). It previously read the tree below the root on
  one thread. In a 4-thread match of the two USI search modes, Lazy SMP scored
  +246±41 Elo (SPRT H1 after 205 pairs).
  As first merged it never cleared the stop flag between turns, so every move
  after the first one was searched for a few nodes only; that is fixed too
  (no release contained it).

### Security

- A CSA position line with non-ASCII text no longer crashes `sekirei-csa`.
- SFEN and CSA positions with impossible piece counts no longer crash the
  engine: hands over a set's size and totals that would overflow are rejected,
  and smaller excesses are evaluated safely.
- `sekirei-csa` bounds the position block and strips control characters from
  logged server lines.
- `serde_json` and `rustix` updated for published advisories.
- The local gate dashboard refuses requests made by other web pages.
- Workflows pin actions to commits and limit where publish tokens are visible.

## [0.5.7] – 2026-12-23

Version 0.5.7 retunes the search (+12.7±7.6 Elo in the standard SPRT), loads
the recommended r7 weight without `EvalFile` once it is installed, and replaces
the `lineprior`, `shogiesa-core` and `veridict` dependencies with Sekirei's own
crates. `sekirei-stats`, `sekirei-data` and `sekirei-book` are published on
crates.io for the first time. The recommended weight is still the v0.5.6 asset.

### Changed

- Fourteen pruning and reduction parameters of the main search were retuned
  with SPSA using r6. Standard SPRT: H1 after 4,025 pairs, +12.7±7.6 Elo (#333).
- Without `EvalFile`, the USI engine loads the recommended
  `sekirei-halfkp-r7-v0.5.6.bin` from `SEKIREI_EVAL_FILE`, the executable's
  directory or `~/.local/share/sekirei/` at the first `isready`, and reports
  material evaluation when none is found. `EvalFile none` or
  `SEKIREI_EVAL_FILE=none` keeps material evaluation; `sekirei-match` sets the
  latter for the engines it starts.
- `FV_SCALE` defaults to 24 (USI and `sekirei-csa`), the scale of every
  HalfKP weight Sekirei distributes. Networks trained for 16 must set it.
- `sekirei-match gate` and `summarize` now use `sekirei-stats` instead of
  `veridict`, which is no longer a dependency. Verdicts, reasons, stop positions
  and intervals match `veridict` 0.19.7; output lines start with `stats:`
  instead of `veridict:`. `sekirei-stats` is now a published crate, and the
  `verify_pairing` example was removed.

### Removed

- The unused `shogiesa`-based training pipeline:
  `train_with_shogiesa_quietset.sh`, `train_with_loss_mining.sh`,
  `redo_quietset_bc.sh`, their helpers and `verify-shogiesa-label-run`.
  `train --positions` still reads existing datasets.

### Added

- `sekirei-mcp`, a stdio Model Context Protocol server. It drives the
  `sekirei` USI engine and offers `analyze_position` (MultiPV), `solve_mate`,
  `legal_moves` and `engine_info` to MCP clients. See `docs/mcp.md`.
- `sekirei-selfplay`: `gensfen` and `halfkp_pack` moved here from
  `sekirei-core` examples (`cargo run --release -p sekirei-selfplay --bin
  gensfen`). Their output is unchanged.
- `sekirei-book`, the opening book builder and reader that replaces
  `lineprior`, which is no longer a dependency. Books written by `lineprior`
  still load. The gate observation export for `lineprior`
  (`export_gate_observations.py`, `validate_gate_observations`) was removed.
- `sekirei-data`, the position record JSONL reader `sekirei-train` now uses in
  place of `shogiesa-core`, which is no longer a dependency.
- `sekirei-stats`, the first step in replacing `veridict`: a Pure Rust paired
  SPRT and Elo, and a command that re-judges a match run from its pair records.
- `run_parallel_sprt.py --resume` continues a cut-off SPRT when binaries,
  weights, settings and host are unchanged, and `spsa.py --baseline nnue` tunes
  search parameters with an NNUE weight.
- `scripts/install_default_weights.sh` downloads r7, checks both SHA-256
  values and installs it where the engine finds it.

### Fixed

- `sekirei-csa --loop --max-games` now reconnects after a server `REJECT`.
  Floodgate closes the connection after rejecting a game, and the client used
  to exit with a run error before playing any game.
- `sekirei-csa` and `sekirei` no longer panic when standard error cannot be
  written (for example a full disk); dropped lines are counted and reported
  once writing works again.
- New `sekirei-csa --record-failure continue` keeps playing when the game
  record or analysis log cannot be written, reporting the failure once. The
  default `abort` keeps the previous behavior for data collection.

## [0.5.6] – 2026-12-08

Version 0.5.6 publishes `nn_r7`, a HalfKP 256x2-32-32 weight trained on 60.4M
positions of Sekirei self-play, as the recommended weight. It beat r6 in the
standard SPRT (+35.4±13.3 Elo) and scored +200.2±56.9 against the fixed
YaneuraOu gauge (r6: +79.5±49.7). The weight is a separate release asset; the
engine still falls back to material evaluation without `EvalFile`.

### Added

- Release asset `sekirei-halfkp-r7-v0.5.6.bin.xz` (CC BY 4.0) with its
  [card](weights/sekirei-halfkp-r7-v0.5.6.json) and lineage in
  [docs/nnue_lineage.md](docs/nnue_lineage.md).
- CSA client: debit consumed times when resuming from a Game_Summary, show the
  board and both clocks every move, and record `,T<sec>` per move (#307).
- `go mate` and a three-way mate / no-mate / unknown result for mate search;
  faster check-only mate search that solves the 1,308-problem hold-out (#308, #310).
- Experimental `halfkp_l1_512` build and `train_halfkp.py --half 512` (#305).
- Parallel paired SPRT runner, frozen yardstick openings and the YaneuraOu
  gauge for the [standard strength test](docs/strength_testing.md) (#298, #301, #304).

### Fixed

- Keep MultiPV scores non-increasing under parallel search (#313).
- WASM: choose material evaluation per `computerMove` call (#311).

### Changed

- Remove unreferenced experiment scripts and the old strength-gate system (#300, #303).
- Record WCSC readiness checks, the soak test and NNUE provenance (#307, #309, #315).

## [0.5.5] – 2026-11-17

Version 0.5.5 improves the internal proof-table layout used by bounded mate
analysis and reorganizes the public documentation. The default material
evaluator and ordinary search policy are unchanged. The local mate diagnostics
do not establish a playing-strength gain.

### Changed

- Use a local integer hasher for mate proof tables and keep terminal facts and
  solved bounds in separate tables. This changes their storage and lookup cost,
  without changing the public mate-analysis API or the definition of a proof.
- Organize usage, development, benchmark, experiment, and historical-plan
  documentation around the current 2026-11-16 plan reset. Preserve the original
  experiment results and unused confirmation inputs.

## [0.5.4] – 2026-11-15

Version 0.5.4 adds opt-in 27-point entering-king declaration handling at the
root across USI, CSA, and local matches. The default material evaluator and
ordinary search policy remain unchanged. Bounded diagnostic results do not
establish a playing-strength gain or tournament readiness.

### Added

- Check 27-point declaration eligibility without changing the board, history,
  or integer NNUE state; handle `bestmove win`, `%KACHI`, match adjudication,
  and CSA replay with explicit declaration semantics.
- Record stopping and speculative task-drain diagnostics under fixed local
  limits through a separate API that preserves `SpecSearchInfo` struct-literal
  compatibility. The rules-aware search in `sekirei-core` is a sequential
  reference path and is not connected to ordinary USI, V1/V2, or parallel search.
- Inspect optional private HalfKP networks with the bounded `nnue_probe`
  diagnostics. No weights are bundled or selected as the default.

### Fixed

- Wait for speculative child tasks to finish after cancellation before
  returning a search result.
- Keep the material-search NNUE accumulator untouched on king moves in the
  optional `king_relative_b_small` build, including undo.
- Preserve winner interpretation for CSA declaration records with explicit
  initial-position information.

## [0.5.3] – 2026-11-14

Version 0.5.3 adds bounded mate and defense diagnostics and an opt-in CSA
Fischer clock policy. The default material evaluator and ordinary search
settings are unchanged. This release makes no playing-strength claim.

### Added

- Add `sekirei-core` defense-threat analysis with shared node and time limits,
  explicit incomplete results, and board-restoration checks.
- Add a `sekirei-csa` `--fischer-time-policy bank-reserve` option. The existing
  `legacy` policy remains the default.
- Add bounded mate-existence and search diagnostics with recorded limits.

### Fixed

- Respect remaining depth when reusing mate proof results, with regression
  coverage for depth-bound cases.
- Apply requested pruning ablations to the V2 search diagnostic path.
- Keep bounded evaluation sampling compatible with current Rust toolchains.

## [0.5.2] – 2026-10-25

Version 0.5.2 updates release-facing data and statistical-gate dependencies,
and preserves terminal evidence when a standalone match runner cannot recover
its own source metadata. The default search and material evaluator are
unchanged; this release makes no playing-strength claim.

### Changed

- Update `shogiesa-core` to 0.11.8 and `veridict` to 0.19.7.
- Record the current-source own-HalfKP 8T PGO gate as inconclusive rather than
  treating it as a speed or strength result.
- Move v0.4.0–v0.4.3 release notes to the archive and preserve historical
  benchmark reports and release smoke transcripts under documentation.
- Share DFPN/SharedMcts abort timer setup and USI diagnostic-context creation.
- Share searcher field initialization across constructors and centralize CSA run
  manifest edits without changing the search policy or manifest format.
- Archive a run-specific historical gate script and retain cleanup protection
  for shell and Python references under `scripts/`.
- Share empty USI search-result diagnostics across backends. Search behavior and
  public APIs are unchanged.

### Fixed

- Keep a runner's terminal receipt when executable and evaluator identities are
  valid but its copied source tree has no recoverable Cargo metadata. The
  missing source fields are explicitly recorded as unavailable.
- Allow the CSA client to select and record a validated HalfKP `FV_SCALE`
  divisor before loading weights or connecting. The default remains 16; the
  optional `nn_r6` artifact requires an explicit value of 24.

## [0.5.1] – 2026-10-20

Version 0.5.1 adds a WASM package identity available before search and a
validated path for publishing the same package through npm. The GitHub Release
archive remains the source for the npm publication check. The default search
and material evaluator are unchanged; this release makes no strength claim.

### Added

- Expose `packageInfo()` with the API version, engine version, source and build
  commits when known, release/candidate/local provenance, and the initial
  material evaluator identity.
- Verify tagged WASM build identity and archive checksums with a two-stage
  release manifest, then check per-file parity, lockfile integrity, and a fresh
  install before recording an npm publication as verified.

## [0.5.0] – 2026-10-20

Version 0.5.0 releases the optional in-house `nn_r6` HalfKP artifact with a
strictly validated provenance and material-gate bundle. The default material
evaluator and ordinary search policy are unchanged; this is not a general
playing-strength claim.

### Added

- Publish `nn_r6` as a CC BY 4.0 GitHub Release asset, with a model card,
  redacted training and whole-game hold-out manifests, and independent 1T/4T
  colour-reversed material-gate evidence tied to the pinned source commit.
- Retain fail-closed gate supervision, frozen opening-manifest binding, and
  bounded CSA receive diagnostics in the release line.

## [0.4.5] – 2026-10-19

Version 0.4.5 records fail-closed release evidence for the in-house `nn_r6`
HalfKP candidate. The public artifact bundle is not released because its card
does not yet satisfy the repository's strict release-artifact validator. The
default material evaluator and ordinary search policy are unchanged. This
release makes no general playing-strength claim.

### Added

- Preserve the recorded fixed-source 1T/4T `nn_r6` material-gate results and
  current-source compatibility receipt. Distribution remains blocked until a
  validator-accepted model card binds the owner attestation, evidence, license
  and artifact; `nn_r6` is neither default nor publicly released.

## [0.4.4] – 2026-10-17

Version 0.4.4 fixes an aspiration-window boundary and strengthens the
reproducibility of PGO and CPU-pilot evidence. The default evaluator and
ordinary search policy remain unchanged, so this release makes no general
playing-strength claim.

### Fixed

- Re-search the full aspiration window before returning an exact score after a
  widened window, including mate-band retries.
- Preserve bounded compiler/profile command diagnostics and absolute profile
  paths in incomplete PGO-lane receipts.

### Changed

- Require a hashed, candidate-bound CPU measurement record before an EC2 NNUE
  pilot can be considered ready.

## Older releases

See [CHANGELOG_ARCHIVE.md](CHANGELOG_ARCHIVE.md) for v0.4.3 and earlier.
