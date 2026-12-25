# 形式検証

対局の事故（停止漏れ、`bestmove`の欠落や二重送信）を防ぐためのモデルです。
棋力の判定には使いません。

## TLA+（`tla/`）

```bash
bash scripts/check_tla_models.sh   # Javaが必要。TLCは固定版を自動取得
```

| モデル | 対応するコード | 確かめること |
|---|---|---|
| `LazySmpAbort` | `lazy_smp.rs`の停止フラグと排他、CSAの先読み（`protocol.rs`、`ponder.rs`） | 前の停止要求が次の探索に残らない。探索は同時に2つ走らない。先読みは必ず止まる |
| `UsiSession` | `sekirei-usi`の`go`／`stop`／`ponderhit`／`position`（`main.rs`、`session.rs`） | `bestmove`は1問に高々1回。先読み中と`position`後は送らない。待たれている問いには答える |

`モデル名.cfg`は成功が期待値です。`モデル名.<名前>.cfg`は反例が出ることを期待する
実行で、モデルがその欠陥を検出できることを示します。

| 反例の実行 | 外した処理 |
|---|---|
| `LazySmpAbort.bug` | 自分の手を探索する前の停止フラグの解除（PR #346で抜け、#360で修正） |
| `UsiSession.nogen` | 探索スレッドの世代確認 |
| `UsiSession.gameover` | なし。**現在のコードの挙動**で、`gameover`は実行中の先読みを止めません |

モデルは設計を抽象化したもので、Rustのコードそのものは検査しません。
対応するコードの停止処理や送信条件を変えたら、モデルも見直してください。
