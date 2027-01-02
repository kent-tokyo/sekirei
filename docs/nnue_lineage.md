# NNUE lineage and provenance

This page records where each Sekirei HalfKP network came from: its teacher,
its data recipe and its parent. Every new network or teacher dataset must add
an entry here before it is used in a tournament or published. Raw data and
weights stay outside Git; this page records identities and sources.

`gensfen` and `halfkp_pack` were `sekirei-core` examples when the networks below
were made. They now live in the `sekirei-selfplay` crate, which wrote identical
output when moved. Later, each game got its own random stream (so that games can
be played in parallel and resumed): the same seed no longer reproduces the games
below, which need the commit given with each dataset.

## Policy

Sekirei's evaluation networks are trained only on Sekirei's own self-play
(user decision, 2027-01-01). External teacher models, evaluations, position
sets and game records are not used for training, even where tournament rules
allow them. This includes distillation from deep-learning engines, relabelling
Sekirei's positions with another engine, and published training sets. Only the
user can change this policy. Other engines are used only to measure strength.
The [development principles](principles.md) apply the same rule to opening books
and say what is encouraged.
An older weight that could not be shown to meet this policy was
[removed](#removed-flat-weight-v0338).

## Summary

Every Sekirei HalfKP network descends from self-play that started with the
**material evaluator**. Each later generation was taught by Sekirei's own
previous network. No Suisho5 or other external evaluator, label, position set
or weight was used at any stage.

```text
gen0 data: Sekirei gensfen v0.3.54 (c6d1437), material evaluator, depth 8, random plies 8
Mac (2026-09-29..10-01): nn_gen0 -> ... -> nn_gen8e -> nn_gen9      (24 nets, teachers nn_gen0b..nn_gen9)
cloud: nn_g10_base (init nn_gen9.pt) -> nn_g11 -> nn_g12e1 -> nn_g14 -> nn_pool
       -> nn_r1 -> nn_r2 -> nn_r3 -> nn_r4 -> nn_r6                  (teachers nn_g10_base..nn_r4, data gen11..gen65)
Mac (2026-11-28..): r6 self-play, 60.4M positions -> candidate A (256x2) = nn_r7 (published v0.5.6), candidate B (512x2, rejected)
Mac (2026-12-08..12-11): r7 self-play, 60.3M positions -> candidate C (256x2, lost before a verdict)
cloud (2026-12-25): the r6 self-play data again, half of each batch mirrored -> candidate F (256x2) = nn_r8 (published v0.5.8)
cloud (2026-12-24..27): r7 self-play again, 60.8M positions -> candidate G (256x2) = nn_r9 (published v0.5.9)
```

## Sources

| Step | Source | What it states |
|---|---|---|
| gen0 to r6 chain | Owner metadata in the private state ledger on the Mac: `~/.local/state/sekirei/nnue-public-qualification/20261018T202833Z-shared-host/release-bundle/metadata/` (`owner-holdout-scope.json`, `owner-freeze.json`, `owner-training-manifest.json`) | Full lineage; `teacher_chain` with gen0 on the material evaluator; SHA-256 of `nn_g10_base`..`nn_r6` and `nn_gen9`; "no Suisho5 or other external evaluator, label, position set or weight at any stage" |
| r6 | Public [v0.5.0 release](https://github.com/kent-tokyo/sekirei/releases/tag/v0.5.0) asset `sekirei-halfkp-r6-v0.5.0-bundle.tar.xz` (SHA-256 `b9e8c05a5a277e52c742a0461d26714a276c5d23b03ca264072aa3f6855a026c`), files `model-card.json` and `training/dataset-manifest.json` | `external_teacher_used: false`; teacher `nn_r4.bin` through Sekirei gensfen self-play; data gen50..gen65 (gensfen depth 6, random plies 8), 19,804,530 training positions from 289,998 games; trained from `nn_r4.pt` |
| r3 | [weights/candidates/sekirei-halfkp-r3.json](../weights/candidates/sekirei-halfkp-r3.json) | Teacher "Sekirei self-play with the current in-house checkpoint", `external_teacher_used: false`, parent `nn_r2` |
| r6 identity | [weights/sekirei-halfkp-r6-v0.5.0.json](../weights/sekirei-halfkp-r6-v0.5.0.json) | SHA-256 `634bdf527e7306045c8278df1d5311777561dfb09c1ebe6829ff3f4d883cc469`, CC BY 4.0, Sekirei project |

## Networks trained on the 2026-11-28 self-play data

| Item | Value |
|---|---|
| Teacher | r6 (SHA-256 `634bdf52…`), `FV_SCALE=24` |
| Generator | `gensfen` example at commit `6f191f4`, `--depth 8 --nodes 12000 --random-plies 8 --max-ply 256`, 3 workers, seed `10000*w + c` per 2000-game chunk |
| Data | 60,383,618 positions (pilot 1,365,395 + 438 zstd chunks), 2026-11-28..11-30, stored under `~/sekirei_data/selfplay-r6-d8-20261128/` |
| Split and pack | 2% validation by whole game, `halfkp_pack pack` |
| Training | `scripts/train_halfkp.py --fact`, from scratch, 4 epochs, lr 5e-4, lam 1.0, scale 400 |
| Packing | 59,176,084 training and 1,207,534 validation positions (`train/prep.sh`: `split_gensfen_by_game.py --validation-ratio 0.02 --seed 1`, then `halfkp_pack pack`; each chunk's count checked against the generator log) |
| Candidate A = `nn_r7` | HalfKP 256x2-32-32, SHA-256 `fcecc63b64f2ca64bc0af1a99e2bb9cefd1dccfe49d2b8edaca0afbe42c4e84f`, final validation loss 0.010275 (epoch 4); standard SPRT vs r6 H1 on 2026-12-01 (1,315 pairs, 1439-19-1172, +35.4±13.3 Elo); YaneuraOu gauge +200.2±56.9 on 2026-12-06. Published as `sekirei-halfkp-r7-v0.5.6.bin` in v0.5.6 ([card](../weights/sekirei-halfkp-r7-v0.5.6.json)) |
| Candidate B | HalfKP 512x2-32-32 (`--half 512`, engine feature `halfkp_l1_512`); SPRT vs candidate A reached the 5,000-pair cap on 2026-12-03 (LLR +2.42, +8.6±6.8 Elo), so it was rejected. Not published |

v0.5.7 loads `nn_r7` by default, v0.5.8 loads `nn_r8` (then `nn_r7`), and v0.5.9 loads `nn_r9` (then `nn_r8`), when the
file is installed in one of its search paths ([weights/README.md](../weights/README.md)).
That changes only how the file is found; its identity is still checked by the
SHA-256 values above (`scripts/install_default_weights.sh` verifies both).

The raw self-play chunks, training log and checkpoint were kept in
`~/sekirei_data/selfplay-r6-d8-20261128/` on the owner's Mac. On 2026-12-22 the
whole `~/sekirei_data` directory was found missing, cause unknown, with no
backup. What remains is the published `nn_r7` file and the packed training bins
with the candidate B files, moved earlier to the external SSD
(`/Volumes/ESD-EPA/Projects/sekirei_data/selfplay-r6-d8-20261128/train-bins-candB.tar.zst`)
after their hashes were checked. On 2026-12-23 all 1,771 files in that archive
matched their recorded hashes, and a second copy was uploaded to the private
repository `kent-tokyo/sekirei-data-archive` (release `selfplay-r6-d8-20261128`)
and verified by downloading it again. Archive SHA-256:
`e16ff209eae57580f8470886e547edbddafc70b0627c8f75d3146147d61462db`. The bins are what a tournament archive of r7
can retain ([WCSC readiness](wcsc_readiness.md)).

## Self-play data with r7 as teacher (lost)

| Item | Value |
|---|---|
| Teacher | `nn_r7` (SHA-256 `fcecc63b…`), `FV_SCALE=24` |
| Generator | Same `gensfen` options as the r6 data above, built from commit `d434180` (v0.5.6); seed `1000000 + 10000*w + c` per chunk, so no seed repeats the r6 data |
| Data | 59,132,969 training and 1,206,926 validation positions, generated from 2026-12-08 |
| Candidate C | HalfKP 256x2 with candidate A's recipe, SHA-256 `7051bc3b9c99e85a130fdd52c292fa0ee44265f6d9ca8575e5bfc990b7019315`. Its SPRT against r7 has no recorded verdict (last seen at 8 pairs on 2026-12-11) |
| Status | Data, weight and match records were in the missing `~/sekirei_data`. Not published, not used in any release. A new attempt starts from new data and is a new test |

## Candidate D: game results blended into the teacher (rejected)

| Item | Value |
|---|---|
| Data | The 2026-11-28 r6 self-play bins above (59,176,084 training, 1,207,534 validation positions), from the private archive |
| Training | `scripts/train_halfkp.py --fact --lam 0.8 --scale 400 --epochs 4 --lr 5e-4 --seed 1`, CPU (4 vCPU), commit `9c1b9e2` (PR #361) |
| Network | HalfKP 256x2-32-32, SHA-256 `36e75200e5456ba708678a1f7710579493d01120f45927d146c77bc1d792bef0` |
| Verdict | Standard SPRT vs `nn_r7` on 2026-12-24: H0 accepted, 694 pairs, −63.0±18.6 Elo (engine `055e36b`). Not published |
| Archive | `candD-20261225/` on the SSD (`.bin`, training state, log; hashes verified). Not yet in `sekirei-data-archive` |

The cause was the blending. A control run with the same data, seed and code and
`--lam 1.0` (SHA-256 `d564356522fc2e5d75c499ad4178e51235f4ebcc2c6da1e48722690778bd8231`,
not published) scored −11.1±15.2 Elo against `nn_r7` over a fixed 1,000 pairs
on 2026-12-25 (same engine, 200 ms; not an SPRT), so the cloud CPU pipeline
reproduces `nn_r7` within the measurement error. Two earlier 200-pair matches
between 10M-position nets had not shown the effect of `--lam` (+16±35 Elo):
short screening runs did not predict the full-length result.

## Candidate F = `nn_r8`: left-right mirrored training positions (published in v0.5.8)

| Item | Value |
|---|---|
| Data | The 2026-11-28 r6 self-play bins above (59,176,084 training, 1,207,534 validation positions), the same as `nn_r7` |
| Training | `scripts/train_halfkp.py --fact --mirror --lam 1.0 --scale 400 --epochs 4 --lr 5e-4 --seed 1`, from scratch, CPU (4 vCPU), commit `66ead68` ([#377](https://github.com/kent-tokyo/sekirei/pull/377)) |
| Network | HalfKP 256x2-32-32, SHA-256 `7fec7bc92b3d11c05f57468f544c959ed0feda0d6ecb7fb8c2dc615aa173f98b`, final validation loss 0.009715 (`nn_r7` 0.010275) |
| Verdict | Standard SPRT vs `nn_r7` (2026-12-26 JST): H1 accepted, 731 pairs, +33.9±17.9 Elo (both `023208f`, 200 ms) |
| Published | `sekirei-halfkp-r8-v0.5.8.bin` in v0.5.8 ([card](../weights/sekirei-halfkp-r8-v0.5.8.json)), the same bytes as candidate F |
| Archive | The weight is the public v0.5.8 release asset. The compressed weight, training log, command and match records are in `candF-20261226/` on the SSD (hashes verified, 2026-12-26). Not yet in `sekirei-data-archive` |

`--mirror` mirrors a random half of each training batch left to right (both
kings and all board features; hands, score and result are unchanged). Its
output was checked against the engine's `halfkp_pack` on 20,000 mirrored
positions. Apart from it, the recipe and seed match the `--lam 1.0` control
under candidate D, which scored −11.1±15.2 Elo against `nn_r7`.

## Self-play data with r7 as teacher, second attempt (candidate G = `nn_r9`)

| Item | Value |
|---|---|
| Teacher | `nn_r7` (SHA-256 `fcecc63b64f2ca64bc0af1a99e2bb9cefd1dccfe49d2b8edaca0afbe42c4e84f`), `FV_SCALE=24` |
| Options | `gensfen --depth 8 --nodes 12000 --random-plies 8 --max-ply 256`, hash 16 MiB, cloud containers, 2026-12-24..27 |
| First set | 80 chunks of 10,000 games, seeds `3000000 + chunk` (3000000..3000079), 54,267,471 positions. Chunks 0000-0067 (46,100,797 positions): `gensfen` built from `main` after PR #356 (merge `32d105f`), binary SHA-256 `a9fdf1b19f07da3c8fc28923e8c0992901cf8b047629e8f273dc21d3984c78bf`. Chunks 0068-0079: built from `e04e1da`, binary SHA-256 `443184cd5eebadec0c9ad0f3cd04e87b33db9afc7adef7660b414cb630de09a9` |
| Second set | 48 chunks of 2,000 games, seeds `4000000 + chunk` (4000000..4000047), 6,534,002 positions, built from `e04e1da`, binary SHA-256 `6926d415bf0e48e214d0204c96bfe5e38fad2b6ee7a9874c797e52bedb22b212` |
| Total | 60,801,473 positions. Game outcomes differ between the two builds because the search changed; teacher, depth and node limit are the same |
| Interruptions | Runs were stopped by a 2-hour limit and environment restarts, and continued with `gensfen --resume`, which writes the same output |
| Archive | `kent-tokyo/sekirei-data-archive`, branch `claude/project-thread-994nz6`, directories `selfplay-r7-d8-202612/` and `selfplay-r7-d8-202612-b/` (commit `09ab4777`), all 128 `.zst` hashes verified by cloning it again on 2026-12-27. SHA-256 of the two `sha256sums.txt` files: `859ffe4ba2776ea2a8b4e55de7fc979f797263bbff2525065349c13dc2bb7fde`, `93c663a491ebe22b733e33b8878a8becdff94ae01b5fd129f9b67eadc80c30c9`. Also on the SSD in `selfplay-r7-candG-20261227/` (see candidate G below) |

### Candidate G = `nn_r9` (published in v0.5.9)

| Item | Value |
|---|---|
| Data | The 60,801,473 positions above, split by game (`split_gensfen_by_game.py --validation-ratio 0.02 --seed 1`): 59,585,331 train, 1,216,142 validation |
| Training | `scripts/train_halfkp.py` at `e04e1da`, `--epochs 4 --lr 5e-4 --scale 400 --fact --mirror --lam 1.0 --seed 1 --threads 4`, random initialisation, PyTorch on a 4-vCPU cloud container, 2026-12-27 (6,724 s) |
| Validation loss | 0.038802, 0.007351, 0.006884, 0.006718, 0.006676 (epochs 0..4 as logged) |
| Weight | `candG.bin`, SHA-256 `ce48381b0c09b8cc22ac0099c6882a71a337c1b6e4c81be37a0cdd7e1f39f83f` |
| Verdict | Standard SPRT vs `nn_r8` (same `e04e1da` binary, `FV_SCALE=24`, byoyomi 200 ms): H1 accepted, LLR +2.95, 487 pairs, +47.4±22.0 Elo, 0 errors |
| Published | `sekirei-halfkp-r9-v0.5.9.bin` in v0.5.9 ([card](../weights/sekirei-halfkp-r9-v0.5.9.json)), the same bytes as candidate G |
| Fixed YaneuraOu gauge | v0.5.9 (`748d764`) with r9 scored 86.0% (172 wins, 0 draws, 28 losses) over 100 colour-reversed opening pairs on 2026-12-28 JST. The gain over v0.5.8 + r8 was 3.0 percentage points with a paired 95% interval of −2.25 to +8.25 points. [Benchmark conditions](benchmarks.md#yaneuraouゲージの推移) |
| Archive | `kent-tokyo/sekirei-data-archive`, branch `claude/project-thread-994nz6`, directory `candG-20261227/` (weight, checkpoint in parts, logs, match records; commit `be4d2ed1`). Weight and checkpoint hashes verified by cloning it again. Also on the SSD (2026-12-28) in `selfplay-r7-candG-20261227/`: one tar of both data directories and `candG/` (weight, checkpoint, logs, match records) split into 66 parts, SHA-256 of the joined tar `42e8bdd43ed380091012561d11131f60d94f5c7b2eacba51e40b5ce546607cdf`, parts and whole verified on the Mac |

## Candidate S: teacher scores smoothed over later plies

| Item | Value |
|---|---|
| Data | The 60,801,473 positions of candidate G, no new generation. Each score is replaced by the weighted mean of the scores of the same game's retained positions up to 16 plies ahead (weight 0.65 per ply, sign flipped for the other side to move). Only the scores differ |
| Split and pack | Candidate G's split (`--validation-ratio 0.02 --seed 1`, per chunk), 59,585,331 train and 1,216,142 validation positions, built from `e04e1da` |
| Training | Candidate G's trainer and options (`e04e1da`), 4-vCPU cloud container, 2027-01-02, resumed once from its checkpoint after a time limit |
| Network | HalfKP 256x2-32-32, SHA-256 `7a8f878bf67da6bf26d06a4ba2f7d7b1dfb30a1e6fae952c284352a6d5d1c668` |
| Verdict | Standard SPRT vs `nn_r9` (same `f33fb19f` binary, `FV_SCALE=24`, byoyomi 200 ms, 3 concurrent, cloud): H0 accepted, LLR −2.95, 952 pairs, −18.8±15.5 Elo, 0 errors. Rejected |
| Games with new data | 1,200 games, `gensfen` with `nn_r7`, depth 8, 12,000 nodes, seed 6000000 (84,004 positions). Used only for the diagnostics, not for training |
| Archive | `kent-tokyo/sekirei-data-archive`, branch `claude/project-thread-gkwts5`, directory `candS-20270102/` (commit `7d789b1`; SHA-256 of `SHA256SUMS` `f348e3cf278ed048cb3324ccb0d501786cd6db3add5a1005678952c142759e90`, verified by cloning it again). SSD copy pending |
| Published | No |
| Why | [Label diagnostics](experiments/label_quality.md) |

## Development smoke runs for r9 data and r6 move ordering (2026-12-27 JST)

| Check | Source and scope |
|---|---|
| r9 data pipeline | Generator `c6df923`, seed 29, two games at depth 2 with variable node budgets, eight training rows. Both deeper-search diagnostics ran one matched pair each using `b5998aa` and the `748d764` engine source. |
| r6 move ordering | `4e9c575`, four training positions and four held-out positions, fitted integer table and USI load/clear check. |
| SSD archive | `strength-smokes-20261227/` on `ESD-EPA`. All 12 files verified. SHA-256 of `SHA256SUMS` is `7a50fad970c693a5da279e129521e08e9b1a4265030f2ed0180f10e1dac11deb`. Private remote copy pending. |

These runs verify the development workflow. Full-size datasets, NNUE training
and strength measurements are recorded separately.

## Kifu OCR model (not an evaluation weight)

`crates/sekirei-ocr/model/kifu-line-v1.bin` reads text in images; the engine
never loads it. Its training data is random move text rendered with
redistributable fonts, so it contains no game records, engine output or
third-party images. Recipe, fonts and hashes:
[model card](../crates/sekirei-ocr/model/README.md).

## Opening move policy (not an evaluation weight)

Research weights of `sekirei-next-opening` Phase 2 that order moves; the engine
does not load them. [Record](next-opening/phase-2.md).

| Item | Value |
|---|---|
| Data | 4,000 self-play games of the public r6, r7, r8 and r9 (2026-12-31, cloud), 21,000 positions searched with the public r6 |
| Third-party data | None |
| Weights | `policy-C` SHA-256 `bdf9fb705106fa8f54a829b41320740e786643bcd415e2be9984229995a56450`, `policy-CA` `cf186fda86b82690cd7704445b0b96af626cd1e199260419d58ce9e142419220` |
| Archive | `kent-tokyo/sekirei-data-archive`, branch `claude/project-thread-uyuapu`, `next-opening-policy-20261231/raw.tar.xz` (commit `b939e993`, hash verified by cloning it again). SSD copy pending |

## Removed: flat weight v0.3.38

The optional flat-format weight `sekirei-nnue-v0.3.38.bin` (SHA-256
`154ad1e4c8335b5e51a87af946d50a6789fbaf2d2568af58e85c6431e9d3797a`) was removed
from the repository on 2027-01-01 at the user's request. Its model card named a
teacher stored under `fg5e_csa2023_1024_seed42_20260915`; the name suggests
training on 2023 Floodgate game records, which was not confirmed. No HalfKP
network descends from it, it was never the recommended current weight, and it
lost 61 of 64 diagnostic games to material evaluation. Git history and old
release records still name it.

## Known gaps

- The initial parameters of `nn_gen0` are not recorded. The Mac trainer of that
  time (`data/selfplay/nnue/train_halfkp.py`, `mac_nnue_ctl.sh`) was never
  committed. Its committed successor (22b12de) initialises uniformly in
  ±0.05 when `--init` is absent, so a random start is likely but unconfirmed.
- Per-step records for `nn_gen0`..`nn_gen9` (which generation's data, which
  init) survive only as fragments. The originals (`nnue_ctl.log`,
  `nnue_gen0.log`, Mac `data/selfplay/nnue/gen0..gen10`) were probably moved to
  the external SSD `ESD-EPA` on 2026-11-30 and have not been checked yet.
- r6's 32 raw training shards are unavailable
  ([#284](https://github.com/kent-tokyo/sekirei/issues/284)). The "no external
  teacher" statement rests on the owner records above, not on a re-check of raw
  data.

## Removed pipeline scripts

The `shogiesa`-based training scripts (`train_with_shogiesa_quietset.sh`,
`train_with_loss_mining.sh`, `redo_quietset_bc.sh` and their helpers) were
removed on 2026-12-22. The gen0 to r7 chain above does not depend on them. Their
last version is in Git at
[`fc59448`](https://github.com/kent-tokyo/sekirei/tree/fc59448/scripts).
