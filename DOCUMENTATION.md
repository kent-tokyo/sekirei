# 文書索引

初めて使う場合は[日本語README](README_ja.md)または[English README](README.md)から始めます。
作業ルールは[AGENTS.md](AGENTS.md)、変更の採否は[標準の棋力テスト](docs/strength_testing.md)に従います。
過去の記録に残る「次の作業」は実行予定ではありません。

## 使う・開発する

| 目的 | 文書 |
|---|---|
| 重みを選び、読み込む | [NNUE重み](docs/nnue_weights.md)、[ファイル配置](weights/README.md)、[重みの系譜と出所](docs/nnue_lineage.md) |
| 自己対局だけで育てる方針と、許可・禁止の範囲を確認する | [開発原則](docs/principles.md)、[NNUEの系譜の方針](docs/nnue_lineage.md#policy) |
| ビルド・テストを行う | [開発手順](docs/development.md) |
| 停止処理などの形式検証を行う | [形式検証](formal/README.md) |
| 盤面の基本部品の証明を確認する | [AnTTの証明](verification/rattle/README.md) |
| 変更の棋力を判定する | [標準の棋力テスト](docs/strength_testing.md) |
| 速度や棋力の測定方法・結果を調べる | [ベンチマーク](docs/benchmarks.md) |
| 対局・学習・運用ツールを探す | [スクリプト索引](scripts/README.md) |
| AIアシスタント（MCP）から使う | [MCPサーバー](docs/mcp.md) |
| ブラウザへ組み込む | [WASM API](crates/sekirei-wasm/README.md)、[配布記録](docs/releases/npm_wasm.md) |
| モバイルへ組み込む | [対応範囲と制限](docs/mobile_integration.md) |
| ブラウザで対局・検討する | [GUI](gui/README.md) |
| 公式サイトを直す | `site/`（`.github/workflows/pages.yml`が公開） |
| 次世代の評価方式を研究する（NNUEと並行） | [sekirei-next-eval](crates/sekirei-next-eval/README.md)、[研究ノート](crates/sekirei-next-eval/RESEARCH.md) |
| 棋譜の画像を KIF にする | [sekirei-ocr](crates/sekirei-ocr/README.md) |
| 序盤の指し方を研究する | [sekirei-next-opening](crates/sekirei-next-opening/README.md)、[現在の状態](docs/next-opening/status.md) |
| 相手の読みと罠を研究する | [sekirei-next-opponent](crates/sekirei-next-opponent/README.md)、[Phase 0の記録](docs/experiments/next_opponent_phase0.md) |
| 弱点局面の偏りと原因を調べる | [弱点局面の記録](docs/experiments/weakness_mining.md) |
| 棋力実験の記録をまとめて確かめる | [sekirei-lab](crates/sekirei-lab/README.md) |
| 保存済みの解析を閲覧する | [Explorer](explorer/README.md)、[解析レコード仕様](docs/amateur_analysis_benchmark.md) |
| CSA接続・復旧を確かめる | [ローカルリハーサル](scripts/DENRYU_REHEARSAL.md) |
| WCSCの規定対応・連続稼働試験・届出を確認する | [WCSC参加準備](docs/wcsc_readiness.md) |

## 現状と履歴を調べる

| 目的 | 文書 |
|---|---|
| 2026-11-16までの計画と未確認事項を確認する | [計画の棚卸し](docs/plans/README.md) |
| 作業上のルールを確認する | [AGENTS.md](AGENTS.md)、[指示の履歴](docs/agent-instructions/README.md) |
| バージョンごとの変更を調べる | [変更履歴](CHANGELOG.md)、[古い変更履歴](CHANGELOG_ARCHIVE.md) |
| 実験の条件・判定を調べる | [実験記録](docs/experiments/README.md) |
| 設計時の判断を調べる | [設計記録](docs/design/README.md) |
| 公開済み成果物を照合する | [リリース記録](docs/releases/README.md) |

現在の状態は上記の入口にまとめ、細かな条件・ハッシュ・結果は元の記録を参照します。
過去資料の「次の作業」は現行の実行指示ではありません。原判定を変更したり、
古い測定値を現行版の速度・棋力として扱ったりしません。

ローカルの`ROADMAP.md`と`tasks/`はGit管理外です。未公開の重み・学習データ・
生ログも公開文書へ移しません。
