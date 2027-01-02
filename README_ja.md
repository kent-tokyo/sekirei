# Sekirei — Rust製将棋エンジン

**自分の対局だけで強くなる将棋エンジン。**

[![CI](https://github.com/kent-tokyo/sekirei/actions/workflows/ci.yml/badge.svg)](https://github.com/kent-tokyo/sekirei/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/kent-tokyo/sekirei/branch/main/graph/badge.svg?flag=rust-engine)](https://codecov.io/gh/kent-tokyo/sekirei)
[![Ask DeepWiki](docs/assets/ask-deepwiki.svg)](https://deepwiki.com/kent-tokyo/sekirei)
[![Release](https://img.shields.io/badge/release-v0.5.10-blue)](https://github.com/kent-tokyo/sekirei/releases/tag/v0.5.10)
[![crates.io](https://img.shields.io/crates/v/sekirei.svg)](https://crates.io/crates/sekirei)
[![License](https://img.shields.io/crates/l/sekirei.svg)](#ライセンス)

[English](README.md)

SekireiはPure Safe Rustで書かれたオープンソースの将棋エンジン(将棋AI)です。
評価関数(NNUE)は、自分自身との対局だけで育てています。
将棋GUI(USI)、Floodgate(CSA)、Rustクレート、WebAssembly、AIアシスタント(MCP)から使えます。
[公式サイト・ブラウザ対局](https://sekirei.org/ja)。
実験的な段階で、`0.5.10`はUSIエンジン、
CSAクライアント、対局ランナー、ブラウザAPIを提供します。
対局には別配布の推奨NNUE重み`nn_r9`を使います。重みがない場合は駒得評価で動きます。

## 自分の対局だけで強くなる

推奨重みを含むHalfKPネットは、駒得だけで指す自己対局から始まりました。以後の世代は、前の世代の
Sekireiを教師に、Sekirei自身の対局から学んでいます。他のエンジンの評価値、人間の棋譜、
公開されている教師データは学習に使いません。大会規定が外部の教師を認めていても、この方針は変えません。

各ネットの教師・データ・判定と、初期の記録の欠けは[NNUEの系譜](docs/nnue_lineage.md)にあります。
定跡にも同じ方針を当てはめます。許可・禁止の範囲は[開発原則](docs/principles.md)にあります。探索には広く知られた手法を使い、他のエンジンは
棋力を測る対戦相手としてだけ使います。

## Pure Safe Rust

エンジン本体と公開クレートはすべてRustで書いています。C/C++のコードも、C/C++ライブラリの
呼び出しも含みません。リポジトリの全クレートで`unsafe_code = "forbid"`を指定しているので、
Sekirei自身のコードに`unsafe`があるとコンパイルできません。C/C++をコンパイルする依存は、
テストとベンチマーク用も含めてCIで拒否します。`rayon`など外部のRustクレートは、内部で`unsafe`を使っています。

この範囲はエンジンと公開クレートで、周辺の道具すべてではありません。HalfKPの学習スクリプトは
PythonとPyTorch、対局やリリースの道具はPythonです。学習器と棋力判定の実行役はRustへ移している途中です。
ブラウザGUIはTypeScriptで書いています。どれもエンジンのビルドと実行には要りません。

## エンジンを動かす

```bash
cargo install sekirei
sekirei
```

実行ファイルをUSI対応GUIへ登録します。このcheckoutを動かす場合：

```bash
cargo run --release -p sekirei
```

USIの`usi`で全オプションを確認できます。1ワーカーの診断では
`Threads=1`、`SpecTopN=0`を指定します。`MultiPV=1`のとき、
`SearchMode=Auto`は1ワーカーで逐次探索、複数ワーカーでLazy SMPを使います。

対局には推奨重み`nn_r9`（v0.5.9のリリースに添付）を使います。
`scripts/install_default_weights.sh`で一度入れておくと、`EvalFile`なしでも`isready`で
読み込みます（`FV_SCALE`の既定値は24）。見つからない場合は駒得評価で動き、その旨を`info string`で
出します。v0.5.7が自動で探すのは旧版の`nn_r7`だけです。v0.5.6以前では`EvalFile`に絶対パス、`FV_SCALE=24`を指定します。
取得先、ハッシュ、対応形式、確認済みの範囲は[NNUE重み](docs/nnue_weights.md)を参照してください。

## 利用できる機能

| インターフェース | 用途 |
|---|---|
| `sekirei` | USIエンジン。alpha-beta/PVS、静止探索、lock-free TT |
| `sekirei`ライブラリ | 公開ライブラリをまとめたアンブレラクレート。`sekirei-core`の各モジュールを`sekirei::board`などで直接使え、`sekirei::stats`・`sekirei::data`・`sekirei::book`は同名のfeatureで有効にする（`full`で3つとも有効）。v0.5.8の次のリリースから |
| `sekirei-csa` | CSA/Floodgateクライアント |
| `sekirei-match` | USIエンジン同士のローカル対局 |
| `sekirei-train`パッケージ | NNUE学習。`cargo run --release -p sekirei-train -- --help`で引数を確認 |
| `sekirei-selfplay` | 自己対局の教師データ。`gensfen`が局面を生成し、`halfkp_pack`がHalfKPレコードへ変換する |
| `sekirei-verify` | 盤面の基本部品を単純な参照モデルと全入力で照合する（非公開） |
| [sekirei-next-opening](crates/sekirei-next-opening/README.md) | 定跡を外れた後の序盤の研究（非公開、エンジンでは使わない） |
| [sekirei-next-eval](crates/sekirei-next-eval/README.md) | 現在のNNUEに代わる評価方式の研究（非公開、エンジンでは使わない） |
| [sekirei-next-opponent](crates/sekirei-next-opponent/README.md) | 対戦相手の読みと罠の研究（非公開、エンジンでは使わない） |
| `sekirei-stats` | paired SPRTとEloの計算。対局記録から判定を照合する |
| [sekirei-mcp](docs/mcp.md) | MCPサーバー。AIアシスタントからUSIエンジン経由で局面解析・詰み探索・合法手の列挙を行う |
| [sekirei-wasm](crates/sekirei-wasm/README.md) | SFEN、合法手、上限付き1ワーカー解析、MultiPV、詰み解析 |

ブラウザ用パッケージは`npm install sekirei-wasm@0.5.10`で導入します。
評価器のバイト列を呼出側から渡せますが、重みは同梱しません。
配布物の照合は[配布ガイド](docs/releases/npm_wasm.md)にまとめています。

ブラウザで対局・検討するには[GUI](gui/README.md)を使います。

定跡はCargoの`opening-book`機能と、`BookFile`・`UseBook=true`の指定が必要です。
既定の定跡は同梱しません。任意設定の27点法入玉宣言はrootで扱います。
規則付き参照探索は通常のUSI・並列探索へ未接続です。
実験的な探索機能や局所診断による棋力向上は確認されていません。

## よくある質問

**将棋GUIで使うには？** `cargo install sekirei`を実行し、USIエンジンとして登録します。
[NNUE重み](docs/nnue_weights.md)も参照してください。

**自分のプログラムから使えますか？** 使えます。Rustクレート`sekirei`、JavaScript向けの
`sekirei-wasm`、または言語を問わないUSIプロトコルです。

**AIアシスタントから使えますか？** [MCPサーバー](docs/mcp.md)経由で使えます。

**Pure Rustですか？** エンジン本体と公開クレートはPure Rustで、自前の`unsafe`もありません。
開発用の道具の一部にはPythonが残っています（[範囲](#pure-safe-rust)）。

**他のエンジンや人間の棋譜で学習していますか？** いいえ。推奨重みはSekirei自身の
自己対局だけで学習しています（[系譜](docs/nnue_lineage.md)）。

**どのくらい強いですか？** 版どうしのpaired SPRTと固定設定のやねうら王で比較しています
（[方法](docs/strength_testing.md)）。人や他のエンジンに対するレーティングは公表していません。



```bash
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

対象を絞ったテスト、カバレッジ、公開メタデータの確認は[開発手順](docs/development.md)、
対局・学習・運用ツールは[スクリプト索引](scripts/README.md)を参照してください。

## 現在の状態と文書

目標は電竜戦での上位入賞です。安く回せる標準の棋力テスト（並列のpaired SPRTと固定YaneuraOuゲージ）は
整い、それを使った最初の自己対局ネット`nn_r7`をv0.5.6で公開しました。v0.5.7とv0.5.8ではSPSAで
探索パラメータを再調整し（+12.7±7.6、+22.7±10.6 Elo）、v0.5.8では`nn_r7`に+33.9±17.9 Eloで勝った
`nn_r8`を公開し、v0.5.9では`nn_r8`に+47.4±22.0 Eloで勝った`nn_r9`を公開しました。v0.5.10は重みを`nn_r9`のまま、
枝刈りの改善で+43.0±21.0 Elo（`nn_r9`で測定）です。現在（2027-01）は探索の改善、共通機能の
クレート化、大会運用の準備を進めています（[WCSC参加準備](docs/wcsc_readiness.md)）。
棋力に影響しうる変更は
[標準の棋力テスト](docs/strength_testing.md)で採否を決めます。作業ルールは[AGENTS.md](AGENTS.md)、
それ以前の計画の到達点は[計画の棚卸し](docs/plans/README.md)にあります。

- [文書索引](DOCUMENTATION.md)
- [ベンチマークと検証範囲](docs/benchmarks.md)
- [変更履歴](CHANGELOG.md)

## ライセンス

ソースは[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)です。[NOTICE](NOTICE)を保持してください。
本プロジェクトが配布するNNUE成果物には[別の条件](NNUE-LICENSE.md)が適用されます。
外部重みは各ファイルのライセンスに従います。
