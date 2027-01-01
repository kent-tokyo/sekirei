# sekirei-next-eval

SekireiのNNUEに代わる評価方式を研究するクレートです。非公開（`publish = false`）で、
エンジンにはリンクされません。USIエンジンの指し手・推奨重み・既定値は変わりません。
研究の段階、結果、次に検証する仮説は[研究ノート](RESEARCH.md)にあります。

いまあるのは、局面を95トークンに変換する`s95-v1`（[T0の記録](../../docs/experiments/next_eval_t0.md)）と、
Phase 0・1の解析器です。解析器の対象は次のとおりです。Reverse Futility Pruning（RFP）は、評価値がβを十分に
上回る局面で、その先の探索を省略します。省略した局面を別の探索で2手深く読み直し、
βを下回った件数を数え、どの局面が覆るかを予測できるか比べます。

| ファイル | 内容 |
|---|---|
| `src/outcome.rs` | 読み直した結果とβの比較（覆った・維持・不明・特殊終局） |
| `src/input.rs` | 記録の読み込みと検査。破損は行番号付きのエラー |
| `src/summary.rs` | 深さ、余裕幅、improving、補正前の評価値ごとの集計 |
| `src/predict.rs` | 覆りの予測（表とロジスティック回帰）を、元の局面単位の交差検証で比較 |
| `src/tokenizer.rs` | 局面と95トークンの相互変換、外部入力の検査、左右反転 |
| `src/dataset.rs` | 教師データの固定長の記録（トークン、対局結果、評価値、最善手、局面のキー） |
| `examples/tokenize_gensfen.rs` | 対局単位で分けた`gensfen`の出力を記録に変換し、件数と除外理由を出すコマンド（[T1の記録](../../docs/experiments/next_eval_t1.md)） |
| `scripts/train_next_eval_teacher.py`、`scripts/compare_next_eval_teachers.py`（リポジトリ直下） | 小型の価値モデルの学習と比較表（[T2の記録](../../docs/experiments/next_eval_t2.md)） |
| `src/policy.rs`、`examples/list_legal_moves.rs` | 指し手の番号（1,496種）と、記録ごとの合法手の一覧 |
| `scripts/train_next_eval_policy.py`（リポジトリ直下） | 合法手の順位付けの学習（[T4の記録](../../docs/experiments/next_eval_t4.md)） |
| `examples/quiet_records.rs`、`scripts/compare_next_eval_ordering.py`（リポジトリ直下） | `sekirei-core`の`quiet_study`（`tune` feature専用）が採った並び順と、学習した順位の比較（[記録](../../docs/experiments/next_eval_t4_order.md)） |
| `examples/mate_headroom.rs` | 詰み探索が使ったノード数と、見つけた証明の大きさを出すコマンド（[T5の記録](../../docs/experiments/next_eval_t5_headroom.md)） |
| `examples/inspect_tokens.rs` | SFENのファイルを変換し、逆変換の一致と時間を出すコマンド。`--print`でトークンも表示 |
| `examples/analyze_rfp.rs` | 記録を読んで表を出すコマンド |
| `examples/predict_rfp.rs` | 予測の比較表を出すコマンド。引数は追加の深さと記録 |

標本の採取と読み直しは、探索を持つ`sekirei-core`の`rfp_study`（`tune` feature専用）が行い、
ファイルで受け渡します。
`sekirei-core`はテストとexampleだけが使い、エンジンからこのクレートへの依存はありません。

## 使い方

```bash
# 局面をトークンに変換して確かめる
cargo run --release -p sekirei-next-eval --example inspect_tokens -- \
  docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen

# 合成データ
cargo run -p sekirei-next-eval --example analyze_rfp -- crates/sekirei-next-eval/tests/fixtures/rfp.jsonl

# 実測（公開r6、32局面、最大256標本）
cargo run --release --locked -p sekirei-core --features tune --example rfp_study -- \
  "$R6" docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen target/rfp-study
cargo run -p sekirei-next-eval --example analyze_rfp -- target/rfp-study/records.jsonl

# 1標本だけを再現（読み筋は samples.jsonl の iterations）
cargo run --release --locked -p sekirei-core --features tune --example rfp_study -- \
  "$R6" docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen target/rfp-one \
  --only 'own-speed32.sfen#28/d3/1'

# 6手深くまで、学習履歴を残して読み直し、予測を比べる
cargo run --release --locked -p sekirei-core --features tune --example rfp_study -- \
  "$R6" roots.sfen target/rfp-p1 --positions 400 --max-samples 4000 --max-extra 6 \
  --nodes 3000000 --warm-history true
cargo run --release -p sekirei-next-eval --example predict_rfp -- 6 target/rfp-p1/records.jsonl
```

`rfp_study`は1スレッドで動き、同じ引数なら同じ標本と結果を出します。元の探索を観測あり・なしで
2回行い、最善手・評価値・深さ・ノード数・読み筋が違えば停止します。標本は局面ファイルの各局面と
残り深さごとに`--per-depth`件（既定1）を、`--seed`で決まる順位の低い順に選びます。
`roots.sfen`は`scripts/select_next_eval_roots.py`で自己対局から作ります（Gitには入れません）。
公式の`sprt.sfen`と`gauge.sfen`は、この調査や調整に使いません。

出力先には次の3つができます。生ログなのでGitには入れません。

- `run.json`：コミット、ビルド、CPU、重みと局面のSHA-256、条件、深さ別のRFP件数、除外件数
- `samples.jsonl`：標本ごとの手順、SFEN、評価値（補正前・補正後・TT反映後）、マージン、読み直しの各深さ
- `records.jsonl`：`analyze_rfp`の入力

## `records.jsonl`の形式（`schema_version` 1）

1行が1つの読み直しです。スコアは対象局面の手番側から見たcpです。

| 項目 | 必須 | 内容 |
|---|---|---|
| `schema_version` | ○ | 1 |
| `run_id`、`sample_id`、`root_id` | ○ | 実行、標本、元の局面。`run_id`・`sample_id`・`target_depth`の組は一意 |
| `depth`、`beta` | ○ | RFPが打ち切った時点の残り深さとβ |
| `raw_eval` | | 履歴補正・TT反映の前の評価値 |
| `eval` | | RFPが比較に使った評価値 |
| `margin` | | `eval`から引いたマージン。浅いimprovingの局面では負になる |
| `improving` | | 2手前の自分の局面より評価が上がったか |
| `stratum_events` | | 同じ元の局面・同じ深さでRFPが打ち切った回数（再訪を含む） |
| `target_depth` | ○ | 読み直した深さ。`depth`+2が主集計、`depth`と同じなら対照 |
| `completed` | ○ | 読み直しが終わったか |
| `bound` | 完了時 | `exact`、`lower`、`upper`、`unknown` |
| `score` | 完了時 | 読み直しのスコア |
| `end_reason` | ○ | `completed`、`node_limit`、`aborted`、`history_mismatch`、`mate`、`repetition`、`declaration` |

取得できない任意項目は省くか`null`にします（0で埋めない）。未知の版・項目、重複、壊れた行、
完了した記録の値の欠落、同じ標本の食い違いはエラーになります。

## 数字の読み方

- 覆り率は「覆った ÷（覆った＋維持）」です。読み直した探索との不一致の割合で、真の誤りの割合や
  対局の敗率ではありません。
- 余裕幅は「`eval` − max(`margin`, 0) − β」です。探索は`eval`がβ以上であることも要求するためです。
- 標本は深さごとに同数を採るので、全体の覆り率は浅い深さを軽く数えます。
  RFPの回数で重み付けした値を別に出します。
- 詰み・千日手・宣言勝ちは通常の集計に入れません。
- 読み直しは対象局面をルートにします。ルートはPV局面として読み、RFPの対象になりません。
  TTは空から始めます。学習履歴も既定では空で、`--warm-history true`なら元の探索の履歴を残します。元の探索木の内部ノードとは条件が違います。
- 深さ`d`の結果は、`d`+`--max-extra`（既定2）まで反復深化した途中の深さ`d`の結果です。
