# 実験記録

ここには事前登録、条件、ハッシュ、測定値、判定を残す。
2026-11-16の[計画リセット](../plans/README.md)で対象になった
未完了作業・継続予定は終了した。旧「次の作業」を自動実行しない。
新しい変更の採否は[標準の棋力テスト](../strength_testing.md)で決め、
ここにある過去の事前登録形式に合わせる必要はない。

## 主な記録への入口

| 調べたい内容 | 記録 |
|---|---|
| 最近の強化経路と不進行判定 | [r6以後の候補](nnue_r6_progress_2026-11-13/README.md)、[探索・PGO・時間配分](strength_first_progress_2026-11-14/README.md) |
| r6固定の探索改善の基準値 | [v0.5.8のM4計測、枝刈り統計、#280の再現](search_baseline_v0.5.8.md) |
| RFPで省いた局面の読み直し（next-eval Phase 0） | [2026-12-31の診断](next_eval_phase0.md) |
| RFPの判断の覆りの予測（next-eval Phase 1） | [2026-12-31の診断](next_eval_phase1.md) |
| 履歴補正だけではRFPで打ち切らない（next-eval Phase 2） | [2026-12-31の標準SPRT](next_eval_phase2.md) |
| 同じ変更を推奨重みのr9で確認（next-eval Phase 2） | [2027-01-01の測定](next_eval_phase2_r9.md) |
| 局面の95トークン表現（next-eval T0） | [2026-12-31の診断](next_eval_t0.md) |
| 強化ループの工程別の待ち時間（sekirei-lab Phase 0） | [2027-01-01の計測](lab_baseline.md) |
| 読みの量で変わる指し手と罠（next-opponent Phase 0） | [2026-12-31の診断](next_opponent_phase0.md) |
| 指し手から相手の読みの量を推定（next-opponent Phase 1） | [2026-12-31の診断](next_opponent_phase1.md) |
| 指した後の局面の確認で罠を見つける（next-opponent Phase 3） | [2026-12-31の診断](next_opponent_phase3.md) |
| 相手の応手を深く読む（next-opponent） | [2027-01-01の不採用](next_opponent_reply_depth.md) |
| 95トークンの教師データと分割（next-eval T1） | [2026-12-31の診断](next_eval_t1.md) |
| 小型の価値モデルの比較（next-eval T2） | [2027-01-01の診断](next_eval_t2.md) |
| 合法手の順位付け（next-eval T4） | [2027-01-01の診断](next_eval_t4.md) |
| 学習した順位と探索中の並び順（next-eval T4） | [2027-01-01の診断](next_eval_t4_order.md) |
| 小型MLPを手の並び順に足す（next-eval T4） | [2027-01-01、SPRTで不採用](next_eval_t4_sprt.md) |
| 詰みの予測の余地（next-eval T5） | [2027-01-01の診断](next_eval_t5_headroom.md) |
| 一部のノードだけで良い評価値を使う余地（next-eval T6） | [2027-01-01の診断](next_eval_t6_headroom.md) |
| 玉の周囲の利きと、局面の種類で出力を分ける余地（next-eval Phase 3・4） | [2027-01-01の診断](next_eval_phase3_4_headroom.md) |
| Floodgateの5敗と手選択 | [初回](floodgate_v054_r6_rescue_2026-11-16/RESULTS.md)、[再分析](floodgate_v054_r6_rescue_2026-11-16/REANALYSIS.md)、[CSA](floodgate_v054_r6_rescue_2026-11-16/CSA_CHOICE.md) |
| 公開詰み問題の証明・通常探索 | [11月14日](public_tsume_2026-11-14/PLAN.md)、[11月15日](public_tsume_2026-11-15/PLAN.md) |
| 公開「次の一手」 | [索引と最終状態](issue289-published-next-move-2026-11-15.md) |
| 古いコンポーネント・他ライブラリ比較 | [ベンチマーク報告一覧](benchmark_reports/README.md) |
| 固定深さゲートの履歴 | [実行索引](fixed_depth_gate_run_index.md) |
| 公開NNUEの初期検討 | [事前登録](official_nnue_v1_preregistration.md)、[検証損失と対局の監査](validation_metrics_vs_gate_elo_audit.md) |

その他のディレクトリは候補名・当時のバージョンで探す。
現行の測定手順は[ベンチマーク](../benchmarks.md)、重みの利用条件は
[NNUE重み](../nnue_weights.md)を参照する。

原本は当時の条件と判定を検証できるよう保持する。
未使用の確認局面、入力の除外範囲、独立採用の条件も維持し、
終了した試験を増量・合算して合格へ変更しない。
