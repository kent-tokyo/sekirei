# 盤面の基本部品の証明（AnTT）

[Rattle](https://github.com/anthropics/rattle)の証明系AnTTで、盤面の基本部品の
参照モデルと性質を書いたものです。棋力の判定には使いません。

```bash
bash scripts/check_antt_proofs.sh          # 証明と照合用データの確認
bash scripts/check_antt_proofs.sh --write  # 照合用データを作り直す
```

x86-64 Linux、git、rustup、Cコンパイラが必要です。AnTTは固定コミット
`3237c14`から作ります。初回のビルドは4コアで約18分、メモリは最大約8 GiBです。
証明の検査は数秒で終わります。

## 保証する範囲

証明の対象はRustを写したAnTTのモデルで、Rustのコードそのものではありません。
実装との一致は`sekirei-verify`のテストで確かめます。

| 対象 | AnTTで証明した性質 | Rust側のテスト（`crates/sekirei-verify/tests`） |
|---|---|---|
| `Hand` | 下の表 | 106,875状態と全操作（`hand.rs`）、モデルの状態列との一致（`antt_vectors.rs`） |
| `Color`、`PieceKind` | 反転の往復、成り・不成の対応 | 全値（`types.rs`） |
| `Square` | 添字と（筋、段）の往復、盤内に収まる | 81マスと全方向（`types.rs`） |
| `Move::raw` | 4つの欄が復号できる | 全組み合わせ（`types.rs`） |
| `Bitboard` | 追加・削除が他のマスに影響しない、集合演算、盤外ビットなし | 全マスの組と固定シードの乱数（`bitboard.rs`） |

持ち駒の性質（枚数が上限以内の手が前提。追加は上限未満、削除は1枚以上）:

| ID | 性質 | 定理 |
|---|---|---|
| H01 | 初期状態は全駒種が0 | `h01_empty` |
| H02〜H05 | 追加・削除は対象の駒だけを1変え、隣の欄に繰り上がらない | `h02_add`、`h03_remove`、`read` |
| H06 | `present`と枚数が一致する | `h06_empty`、`h06_add`、`h06_remove` |
| H07 | 削除して戻すと元の値になる | `h07_restore` |
| H08 | 取った駒は不成の種類になる | `Types.h08_promoted`、`Types.h08_base` |
| H09 | 列挙は持っている駒種を順に1回ずつ返す | `h09_iter`（128通りを計算で確認） |
| H10 | 詰めた値は32ビットに収まる | `h10_fits` |

## 確認できないこと

- Rustのコンパイル結果や実行ファイル。
- Rattle言語の契約検査。Rattleコンパイラはまだ使っていません（構築に12コア・32 GiBで
  4〜6時間かかり、Bazelも必要なためです）。
- 駒の列挙数とビット数の一致（`popcount`、`pop_lsb`）はテストだけで確認しています。

AnTTは研究プレビューで、既知の穴があります。`nat`ネイティブ拡張の計算結果は
検査されずに信頼されます。証明の失敗はマージやリリースの条件にしていません。
`formal/`のTLA+とLeanとは別に管理します。
