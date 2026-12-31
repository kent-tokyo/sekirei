# sekirei-lab

棋力実験の台帳です。対局ランナーが残した`summary.json`と`pairs.jsonl`を読み、
判定を[sekirei-stats](../sekirei-stats/README.md)で照合して記録します。
非公開のクレートで、エンジンからは参照しません。

lab自身は棋力を判定せず、対局もまだ起動しません。送信・投稿・公開・削除もしません。
採否は[標準の棋力テスト](../../docs/strength_testing.md)で決めます。

```bash
cargo run -p sekirei-lab -- --root "$LAB_ROOT" init
cargo run -p sekirei-lab -- --root "$LAB_ROOT" import-match "$RUN_DIR" --topic search
cargo run -p sekirei-lab -- --root "$LAB_ROOT" list
cargo run -p sekirei-lab -- --root "$LAB_ROOT" show "$RUN_ID"
cargo run -p sekirei-lab -- --root "$LAB_ROOT" report "$RUN_ID"
```

`LAB_ROOT`はGitの作業ツリーの外に置きます。二回目からは`--root`を省けます
（`SEKIREI_LAB_ROOT`、または最後の`init`の値）。

## 書き込む場所

- `LAB_ROOT/runs/<ID>/`: `run.json`、`result.json`（同じ内容）、`report.md`、`events.jsonl`（追記のみ）
- `LAB_ROOT/lock`
- 設定ファイル（`~/.config/sekirei-lab/root`）。`init`だけが書きます

元の記録には書き込みません。

## 状態と判定

- 状態: `running`（実行中か、切れたまま）、`interrupted`、`failed`、`completed`
- 判定: `pending`、`H1`、`H0`、`cap`（上限で未決着）、`invalid`（照合できない）、`diagnostic`（SPRTなし）
- 終わっていない実行の値は暫定値と表示し、判定を付けません。
- IDは開始時刻と条件から作るので、同じ記録を二度読み込んでも増えません。
  終わった実行は、違う内容で上書きしません。

使ったバイナリ・重み・開始局面は、記録されたSHA-256と今のファイルを比べて
「一致」「変更あり」「見つからない」と表示します。相対パスは実行した場所から解決します。

## 終了コード

0は成功、1は記録が照合できないか受け付けなかった、2は使い方や入出力の誤りです。
