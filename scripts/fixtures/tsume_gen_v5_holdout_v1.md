# Tsume hold-out v1 (Generated Tsume-Shogi v5)

`tsume_gen_v5_holdout_v1.jsonl` is a stratified sample of 1,308 mate problems
for **measuring** Sekirei's mate search. It must never be used as training
data, for tuning, or for candidate selection.

- Source: [tokoroten-jp/generated-tsume-shogi](https://huggingface.co/datasets/tokoroten-jp/generated-tsume-shogi),
  release v5, commit `95fe00509ba64880d6a2e5c21b77c3e75e42c222`, the `test`
  split of the `default`, `floodgate` and `unsound` configs.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The rows
  keep the source `id`; only a column subset is kept and a `config`/`stratum`
  field is added.
- Built by `scripts/build_tsume_holdout.py --per-stratum 6 --seed
  sekirei-tsume-holdout-v1`. Strata: config and label (sound / yozume /
  defect) x mate length (1, 3, 5-9, 11-15, 17-23 plies) x futile
  interposition x drop first move x pawn drop by the attacker x promotion.
- Every row is a mate within `mate_ply` by the source's tsume convention.
  Sekirei proves mate against every legal reply, including futile
  interpositions, so its proof can be longer than `mate_ply`. The `yozume` and
  `defect` rows are flawed *as problems* but are still mates.
- Known source issue (v5 card, 2026-11-26): some `sound` rows have an
  alternative mate longer than the main line. That does not affect use as a
  mate/no-mate oracle.

Run the diff against cshogi 1.3.3:

```sh
cargo build --release -p sekirei-core --example mate_oracle_probe
pip install cshogi==1.3.3
python3 scripts/compare_cshogi_mate_oracle.py scripts/fixtures/tsume_gen_v5_holdout_v1.jsonl
```
