# sekirei-next-opponent

対戦相手を読む将棋AIを研究するクレートです。非公開（`publish = false`）で、エンジンには
リンクされません。エンジンはUSIで動かします。指し手・推奨重み・既定値は変わりません。
長期の目標は、相手が間違えやすい局面を見つけて誘導し、同じ道具で自分が罠にかかりそうな
局面を見つけることです。計画は[研究計画](https://claude.ai/artifact/GszvTS4Wic6Vat2sZDfx5f)、
結果は[Phase 0](../../docs/experiments/next_opponent_phase0.md)と
[Phase 1](../../docs/experiments/next_opponent_phase1.md)、
[Phase 3](../../docs/experiments/next_opponent_phase3.md)の記録にあります。
Phase 2は[Phase 1の記録](../../docs/experiments/next_opponent_phase1.md)の追試2です。

| ファイル | 内容 |
|---|---|
| `src/record.rs` | 局面集と、1回の探索の記録（版付きJSONL） |
| `src/usi.rs` | 固定ノード探索に必要なUSIだけを扱う |
| `src/summary.rs` | 指し手ごとの勝率の損と、損の手を選ばなくなるノード数 |
| `src/estimate.rs` | 指し手から相手の読みの量を推定し、当たる割合を測る |
| `src/bin/opponent-probe.rs` | 計測と集計のコマンド |
| `suites/phase0.jsonl` | 「2八角」の再現局面3つと、比較用の自前局面9つ |
| `suites/phase1.jsonl` | 読みの量の推定に使う自己対局の200局面 |

## 使い方

```bash
cargo build --release --locked -p sekirei -p sekirei-next-opponent
target/release/opponent-probe run crates/sekirei-next-opponent/suites/phase0.jsonl out.jsonl \
  --engine target/release/sekirei --option EvalFile="$R9" --option FV_SCALE=24 \
  --option Threads=1 --option Hash=256 --jobs 3
target/release/opponent-probe report crates/sekirei-next-opponent/suites/phase0.jsonl out.jsonl
```

出力先が既にあると停止します（前の計測を上書きしません）。

## 数字の読み方

- 各局面を1万〜2,000万ノードの8段で読み、各段は約3%ずつノード数を変えて3回読みます。
- 「損」は、最も深い段の手を指した場合との差です。指した後の局面を1,000万ノードで読み、
  評価値を勝率（`1/(1+exp(-cp/600))`）に直して比べます。600は学習の教師と同じ換算で、
  実際の勝率に合わせたものではありません。
- 正解は同じエンジンの深い読みです。深く読んでも誤る手は罠として見つかりません。
  損が負の値なら、確認の読みが梯子の読みと食い違っています。
