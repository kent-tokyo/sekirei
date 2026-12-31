# sekirei-next-opening

定跡を外れた後の序盤を研究するクレートです。非公開（`publish = false`）で、エンジンには
リンクされません。USIエンジンの指し手・定跡・推奨重み・既定値は変わりません。
長期の目標は、数手単位の構想をAI自身が見つけ、その構想を単位に探索できるようにすることです。
段階と次の仮説は[現在の状態](../../docs/next-opening/status.md)にあります。

現在あるのは測定、オフラインの順位予測、研究用ビルドの対局実験だけです。

- Phase 0：定跡手がなくなった直後の局面を短い探索と8倍の探索で読み、短い探索が見落とした手と理由を数える
- Phase 1：戦型と手数を散らし、訓練・調整・封印に分けた1,000局面のベンチマーク
  （[台帳と手順](../../bench/next-opening/README.md)）
- Phase 2：合法手を並べ替える小さなモデル（[記録と手順](../../docs/next-opening/phase-2.md)）
- Phase 3：その順番と追加探索を、研究用ビルドの探索に入れた対局（[記録と手順](../../docs/next-opening/phase-3.md)）
- Phase 4：定跡の手の見直しと、反証された手を外した候補版（[記録と手順](../../docs/next-opening/phase-4.md)）
- Phase 5：10・20・40手先の評価と勝敗の予測（[記録と手順](../../docs/next-opening/phase-5.md)）
- Phase 6：数手分の陣形の変化から取り出した構想と、その推定（[記録と手順](../../docs/next-opening/phase-6.md)）
- Phase 6b：始まる時点の構想を、軽い先読みで当てる（[記録と手順](../../docs/next-opening/phase-6b.md)）
- Phase 7：手作りの構想が勧める手を読む探索と、その対局（[記録と手順](../../docs/next-opening/phase-7.md)）
- Phase 8：既知の棋譜にない手の発見、反証、候補台帳（[記録と手順](../../docs/next-opening/phase-8.md)）

| ファイル | 内容 |
|---|---|
| `src/book.rs` | USIエンジンの定跡ログ（`BookDecisionLog`）から、局面ごとの定跡の状態と離脱・再合流を求める |
| `src/trace.rs` | 記録（版付きJSONL）の型と検査。壊れた行は行番号付きのエラー |
| `src/metrics.rs` | 一致、初期順位、見落としの原因、損失の集計 |
| `src/strategy.rs` | 局面だけから戦型を分ける。根拠がなければ不明 |
| `src/split.rs` | 局面の選択と、棋譜群ごとの漏れのない分割 |
| `src/bench.rs` | ベンチマークの局面・測定の型、重複の検査、集計 |
| `src/features.rs` | 手番側から見た指し手の特徴 |
| `src/model.rs` | 線形モデルと小型MLP、検査付きの重みファイル |
| `src/rank.rs` | 指し手の並べ替え。失敗したら元の順のまま |
| `src/review.rs` | 定跡手の反証の判定、候補版の作成、対局結果との結合 |
| `src/horizon.rs` | 先の評価と勝敗の予測、予測区間、next-evalへ渡す記録 |
| `src/plan.rs` | 構想のまとまり、開始時の推定、達成と中止の判定、手作りの構想 |
| `src/ledger.rs` | 新しい手の候補台帳。棄却した候補も理由と値を残す |
| `src/train.rs` | 教師局面からの学習 |
| `src/bin/opening-policy.rs` | 学習（`train`）、順番の比較（`report`）、時間の測定（`time`） |
| `src/bin/opening-horizon.rs` | 先の予測の比較（`tune`）と1回だけの測定（`test`） |
| `src/bin/opening-bench.rs` | ベンチマークの検査（`check`）と表（`report`） |
| `src/bin/opening-report.rs` | 記録を読んで表を出すコマンド |
| `examples/opening_games.rs` | 自己対局、開発用定跡の作成、エンジンによる定跡判定 |
| `examples/opening_trace.rs` | 離脱局面の探索と記録（Phase 0） |
| `examples/opening_bench.rs` | ベンチマークの局面の選択（`select`）と探索（`search`）、教師局面の作成（`teach`） |
| `examples/opening_book.rs` | 開発用定跡の作成（`build`）、見直し（`review`）、候補版（`prune`）、エンジンとの照合（`check`）、定跡どうしの対局（`match`） |
| `examples/opening_horizon.rs` | 自己対局と、先の評価・勝敗の記録 |
| `examples/opening_plan.rs` | 構想の抽出と、後続の手の予測の比較 |
| `examples/opening_search.rs` | 構想の候補を読む探索の診断（`observe`）と対局（`match`） |
| `examples/opening_discover.rs` | 新しい手の発見（`find`）、反証（`check`）、対局（`play`） |
| `examples/opening_match.rs` | 順番の効き方の診断（`observe`）と、入れた側と入れない側の対局（`match`） |

クレート本体は`serde`だけに依存します。`examples/`は`sekirei-core`と`sekirei-book`を使い、
`study` feature（`sekirei-core/tune`）が必要です。

## 使い方（Phase 0）

```bash
cargo build --release --locked -p sekirei --features opening-book
cp target/release/sekirei target/sekirei-book-engine
cargo build --release --locked -p sekirei-next-opening --features study --examples --bin opening-report

# 棋譜・定跡・定跡判定（3並列のクラウドで約4分）
target/release/examples/opening_games "$R9" target/sekirei-book-engine \
  runs/next-opening/games --games 1100 --held-out 100 --jobs 3
# 離脱局面の探索（同、約1分半）
target/release/examples/opening_trace "$R6" runs/next-opening/games \
  runs/next-opening/r6-n10k --games 40 --jobs 3
target/release/opening-report runs/next-opening/r6-n10k/trace.jsonl
```

`--jobs`は同時に読む局面の数です。1つの探索は常に1スレッドで、局面ごとに置換表と履歴を
作り直すので、結果は`--jobs`によりません（変わるのは所要時間の欄だけです）。
出力先の`runs/`はGitに入りません。条件は各ディレクトリの`manifest.json`に残ります。

## 記録

`trace.jsonl`の各行は`record`が`replay`（1局の定跡の状態）、`position`（局面）、
`search`（1回の探索）のどれかです。評価値はすべて、その局面の手番側から見た値です。

`search`の`role`：

- `short`、`reference`、`confirm`：N、8N、64Nノード。`confirm`は不一致の局面だけ
- `loss`：1手だけを8Nノードで読む。両方の手が読み終えた深さにそろえる
- `same_depth`：1手だけを、`short`が読み終えた深さで読む

見落としの原因は、`reference`が`short`と同じ探索の続きであることを確かめたうえで決めます。

- **打ち切られた反復で未到達**：ノードが尽きた反復で参照手が首位になるが、`short`はその手まで
  進んでいなかった。先に読めば見つけられた可能性がある
- **打ち切られた反復で再探索待ち**：同じ反復で参照手を読み終えていたが、窓を広げた読み直しの前に尽きた
- **打ち切られた反復で乗り換え**：参照手が首位だったのに、最後の反復で別の手へ移った
- **完了した反復で読んだ後に逆転**：`short`が読み終えたすべての反復で参照手も調べ、別の手を選んでいた。
  参照手が首位になるのはさらに深い反復から
- **不明**：記録からは決められない
