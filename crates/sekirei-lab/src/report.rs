//! The human-readable form of a run.

use std::fmt::Write;

use crate::run::{Run, State};

/// A report a person can read without the other files.
pub fn markdown(run: &Run) -> String {
    let mut out = String::new();
    // Writing to a String cannot fail.
    let _ = write_markdown(run, &mut out);
    out
}

fn write_markdown(run: &Run, out: &mut String) -> std::fmt::Result {
    writeln!(out, "# 実験 {}\n", run.id)?;
    if run.state != State::Completed {
        writeln!(out, "**暫定値です。この試験は終わっていません。**\n")?;
    }
    let time = |t: &Option<String>| t.clone().unwrap_or_else(|| "記録なし".into());
    writeln!(out, "- テーマ: {}", run.topic)?;
    writeln!(
        out,
        "- 状態: {}（ランナーの記録: {}）",
        run.state, run.runner_verdict
    )?;
    writeln!(out, "- 判定: {}", run.judgement)?;
    writeln!(out, "- 開始: {}", time(&run.started_at))?;
    writeln!(out, "- 最終更新: {}", time(&run.updated_at))?;
    writeln!(out, "- 再開した回数: {}", run.resumes)?;
    let limit = run
        .pairs_limit
        .map_or_else(|| "上限の記録なし".into(), |l| format!("上限{l}"));
    let [wins, draws, losses] = run.pair_wdl;
    writeln!(
        out,
        "- 組数: {}（{limit}）、勝/分/敗 {wins}/{draws}/{losses}、失敗{}組",
        run.pairs, run.failed_pairs
    )?;
    if let Some(llr) = run.llr {
        writeln!(out, "- LLR: {llr:+.4}")?;
    }
    match (run.elo, &run.elo_note) {
        (Some([elo, margin]), _) => writeln!(out, "- Elo: {elo:+.1} ±{margin:.1}")?,
        (None, note) => writeln!(out, "- Elo: {}", note.as_deref().unwrap_or("記録なし"))?,
    }
    writeln!(out, "- 元の記録: {}", run.source.display())?;
    if !run.notes.is_empty() {
        writeln!(out, "\n## 注意\n")?;
        for note in &run.notes {
            writeln!(out, "- {note}")?;
        }
    }
    writeln!(out, "\n## 使ったファイル\n")?;
    writeln!(out, "| 役割 | 現状 | SHA-256 | 場所 |")?;
    writeln!(out, "|---|---|---|---|")?;
    for a in &run.artifacts {
        let status = match a.status.as_str() {
            "matches" => "一致",
            "changed" => "変更あり",
            _ => "見つからない",
        };
        let short = a.sha256.get(..12).unwrap_or(&a.sha256);
        writeln!(out, "| {} | {status} | {short} | {} |", a.role, a.path)?;
    }
    Ok(())
}
