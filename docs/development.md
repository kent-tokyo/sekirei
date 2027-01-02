# 開発と検証

変更に関係するテストから始めます。文書の修正だけならビルドや対局は不要です。

## 文書・公開情報を確認する

```bash
python3 scripts/check_documentation_references.py
python3 scripts/check_release_metadata.py --allow-planned-release-manifest
python3 scripts/check_release_manifest_layout.py
git diff --check
```

参照チェックは英語・日本語READMEのローカルファイルを対象とします。
他文書のリンクや見出しへのリンクは別途確認してください。
メタデータ確認はローカルの整合性検査で、レジストリでの公開確認ではありません。

## Rustを変更する

```bash
cargo test -p sekirei-core --test halfkp_incremental
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

最初のコマンドはNNUE増分更新の例です。変更箇所に合わせて対象を選びます。
USIエンジンは`EvalFile`がないとr7を既定の場所から読み込むので、エンジンを起動するテストや対局ツールは
`SEKIREI_EVAL_FILE=none`を設定して駒得評価に固定します（`sekirei-match`は自動で設定します）。
並行して重いビルドを起動せず、このMacの空き容量・メモリ・他の実行中処理を確認します。

全クレートの`Cargo.toml`で`unsafe_code = "forbid"`を指定しています。C/C++をビルドする依存は、テストとベンチマークを含めて
追加しません。`Cargo.toml`か`Cargo.lock`を変えるPRでは`security-audit.yml`の`pure-rust`ジョブが両方を確かめます。

CIのRust行カバレッジは98%以上です。ローカルで同じ確認を行う場合：

```bash
bash scripts/check_rust_coverage.sh
```

`cargo-llvm-cov 0.8.7`、`llvm-tools-preview`、`jq`が必要です。
PRの変更が文書（`*.md`、`docs/`の`.md`）と研究クレート（`sekirei-next-*`、`bench/next-opening/`）だけのときは、
`ci.yml`の代わりに`ci-light.yml`が、文書の検査と研究クレートのclippy・テストだけを動かします。
それ以外のPRと、mainへのマージ後は、すべてのCIが動きます。対象の一覧は両方のファイルで揃えます
（`scripts/test_ci_scope.py`が確かめます）。
CIの`test`ジョブは、コンパイル時間を減らすためLTOなし・codegen-units 16でテストします。
出荷用の設定でのビルドは`features`ジョブが確かめます。カバレッジはopt-level 1で計測します。
CIでは`sekirei-core`の公開APIをv0.3.73と比較します。
WASM固有の検証は[WASM README](../crates/sekirei-wasm/README.md)を参照してください。

## TT推薦手・特異延長・ProbCutを測る

```bash
cargo run --release --locked -p sekirei-core --features tune --example cut_profile -- \
  "$R6" docs/yardstick/gauge.sfen 20 12 24 --json
```

`R6`には公開済みのr6のパスを指定します。JSONの`v2_research`は入力局面順です。
各行にTT推薦手と探索で選んだ手の一致・不一致、特異探索の完了数と延長手数別の件数、
捕獲手に対するProbCutの試行とカットの件数が入ります。TT推薦手の一致率は
探索でαを更新したノードから求めます。非PVノードではβカットを起こした手との比較です。
ProbCutの誤判定率には別途、深い探索との突き合わせが必要です。

子局面TTの集計対象は深さ6以上の非PVノードで実際に探索した序列上位4手です。
照会数、ヒット数、深さを満たしたヒット数、親でβカットできる向きの境界を持つヒット数を出します。
`root_move_nodes`は深さと指し手ごとのノード数で、探索窓を広げた再試行や打ち切りまでの作業も合算します。
追加の集計は`tune`ビルドで診断を指定したときに実行されます。
[r6で読み取った20局面の集計](experiments/search_v2_diagnostics.md)を参照できます。

## ProbCutのマージンを調べる

```bash
cargo run --release --locked -p sekirei-core --features tune --example probcut_study -- \
  "$R6" docs/experiments/probcut_see_bound_v0.4.4/own-speed32.sfen 32 12 16 > /tmp/probcut.tsv
python3 scripts/analyze_probcut_study.py /tmp/probcut.tsv
```

入力は公開済みのr6と、SFENまたはUSIの局面リストです。局面ごとに深さ別の枠を用意し、
通常探索で捕獲ProbCutが検討した手を抽出します。各手はProbCutを無効にした別々の探索で
浅い深さ（元の深さ−3）と元の深さまで読み直します。βカットを起こした手が深い探索で
βに届かなければ、全候補手を対象にした深い探索で局面のカット可否を確認します。
読み直しがノード上限に達した場合は未確認として集計します。

集計は浅い値から深い値を引いた誤差の分位点を出します。深さ・improvingに加えて、
80手目以降かどうかと両者の持ち駒に飛車または角があるかどうかで分類します。
各入力局面を一つずつ学習から外し、固定マージンと分位点による候補を比較します。
この比較は読み直した浅い値に基づく推定です。実戦のSEEと静止探索を含む成績は
採否を判断する[標準SPRT](strength_testing.md)で確認します。
[r6で採取した48局面の結果](experiments/probcut_r6_calibration.md)を参照できます。

## 探索で候補手が除外される理由を数える

`cut_profile`の`tune`ビルドでは、V2の通常探索が手を除外した最初の理由を
LMP、戦術手のフゥティリティ・SEE、静かな手の履歴・フゥティリティ・SEEに分けて数えます。
局面ファイルは1行につき1件のUSI `position`コマンドを使います。

```sh
cargo run --release --locked -p sekirei-core --features tune --example cut_profile -- \
  "$R6" positions.usi 20 12 24 --json
```

この例では最大20局面を深さ12、尺度24で読みます。LMPで静かな手を生成する前に段階を省略した
ノードは`move_stages`に集計され、手単位の`v2_move_pruning`には含まれません。
枝刈りの調査にはカウンターを使い、棋力は標準の対局試験で判定します。

## 対局用の高速ビルド

対局・大会用の実行ファイルは、PGO（実行記録を使った最適化）とFat LTOで作れます。
探索結果（ノード数・指し手・評価値）は通常のreleaseビルドと同じで、速度だけが変わります。
macOS（Apple M4、rustc 1.100、r6）で、通常のreleaseビルドより約4.7%速いことを確認しました
（2026-12-25、`a400d99`、`compare_engine_speed.py`で+4.56%±0.25と+4.76%±0.12。探索は一致）。
PGO・Fat LTO・`target-cpu=native`を合わせた差です。
2026-12-26の再測定（`3349335`、r6、20局面×3、1局面100万ノード）では+6.17%±0.22でした。
同じ測定でFat LTOだけの効果は-0.16%±0.33（差なし）で、速くなる要因はPGOです。
x86ではFat LTOで遅くなったため、通常の`cargo build --release`の設定は変えません。

```bash
rustup component add llvm-tools
python3 scripts/build_pgo.py --evalfile /absolute/path/sekirei-halfkp-r9-v0.5.9.bin
```

出力は`target/pgo/<ホストのtriple>/release/`の`sekirei`と`sekirei-csa`です。
ソースを変えたら作り直してください。棋力テスト（SPRT）の比較には使いません。

## 対局結果を照合する

`sekirei-stats`は、`run_parallel_sprt.py`の出力ディレクトリを読み直して、
組数・Elo・LLR・判定が`pairs.jsonl`と一致するかを確認します（不一致は終了コード1）。
`positions`は成績の悪い開始局面を並べます。対局の停止判定は引き続きPythonが行います。

```bash
cargo run --release -p sekirei-stats -- verify target/sprt/<変更名>
cargo run --release -p sekirei-stats -- positions target/sprt/<変更名> 20
```

## 実験・公開の記録

速度・指し手品質・棋力の確認は[ベンチマーク](benchmarks.md)で区別します。
変更の採否は[標準の棋力テスト](strength_testing.md)、資源・データのルールは
[AGENTS.md](../AGENTS.md)にまとめています。

リリースごとの変更は[CHANGELOG](../CHANGELOG.md)、配布物と公開確認は
[リリース記録](releases/README.md)へ記録します。文書チェックだけで
リリースの公開完了や棋力改善を判定しません。
