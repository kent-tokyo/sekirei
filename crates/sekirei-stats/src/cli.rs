//! Command line of the `sekirei-stats` binary.

use std::io::Write;
use std::path::Path;

use crate::Error;
use crate::elo::{estimate, estimate_paired};
use crate::rank::{next_to_play, parse_arms, rank};
use crate::records::PairRecords;
use crate::verify::verify;

const USAGE: &str = "usage: sekirei-stats verify <run-dir>
       sekirei-stats positions <run-dir> [count]
       sekirei-stats rank <file>

verify     recompute pairs, Elo and SPRT from pairs.jsonl and compare them
           with summary.json (exit 1 on any disagreement)
positions  list the openings with the lowest score for engine1 (default 10)
rank       rank candidates from lines of `name wins draws losses`: score,
           95% interval and the probability of being the best";

/// Runs one command and writes its report to `out`. `Ok(false)` means the
/// command ran but `verify` found a disagreement.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<bool, Error> {
    let mut args = args.iter().map(String::as_str);
    match (args.next(), args.next(), args.next(), args.next()) {
        (Some("verify"), Some(dir), None, None) => verify_dir(Path::new(dir), out),
        (Some("positions"), Some(dir), count, None) => {
            let count = count.map_or(Ok(10), |text| {
                text.parse()
                    .map_err(|_| Error::new(format!("count must be a number, got {text:?}")))
            })?;
            positions(Path::new(dir), count, out)
        }
        (Some("rank"), Some(file), None, None) => rank_file(Path::new(file), out),
        _ => Err(Error::new(USAGE)),
    }
}

fn read(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

fn written(result: std::io::Result<()>) -> Result<(), Error> {
    result.map_err(|e| Error::new(format!("cannot write output: {e}")))
}

fn verify_dir(dir: &Path, out: &mut dyn Write) -> Result<bool, Error> {
    let records = PairRecords::parse(&read(&dir.join("pairs.jsonl"))?)?;
    let report = verify(&read(&dir.join("summary.json"))?, &records)?;
    let pairs = report.pairs;
    let elo = estimate(pairs);
    written(writeln!(
        out,
        "pairs {} W/D/L {}/{}/{} failed {}",
        pairs.total(),
        pairs.wins,
        pairs.draws,
        pairs.losses,
        records.failed
    ))?;
    written(writeln!(out, "pair Elo {:+.2} ±{:.2}", elo.elo, elo.margin))?;
    let paired = estimate_paired(&records);
    written(writeln!(
        out,
        "game Elo {:+.2} ±{:.2} (error from pair scores)",
        paired.elo, paired.margin
    ))?;
    if let Some(sprt) = report.sprt {
        written(writeln!(
            out,
            "LLR {:+.4} [{:.4}, {:.4}] {:?}",
            sprt.llr, sprt.lower, sprt.upper, sprt.verdict
        ))?;
    }
    for mismatch in &report.mismatches {
        written(writeln!(out, "MISMATCH {mismatch}"))?;
    }
    if report.mismatches.is_empty() {
        written(writeln!(out, "summary.json is reproduced by pairs.jsonl"))?;
    }
    Ok(report.mismatches.is_empty())
}

fn rank_file(file: &Path, out: &mut dyn Write) -> Result<bool, Error> {
    let standings = rank(&parse_arms(&read(file)?)?);
    written(writeln!(out, "name games score 95%-interval P(best)"))?;
    for s in &standings {
        written(writeln!(
            out,
            "{} {} {:.3} {:.3}-{:.3} {:.3}",
            s.name, s.games, s.score, s.low, s.high, s.best
        ))?;
    }
    written(match next_to_play(&standings) {
        Some(name) => writeln!(out, "play more games with: {name}"),
        None => writeln!(out, "the leader is at least 95% likely to be the best"),
    })?;
    Ok(true)
}

fn positions(dir: &Path, count: usize, out: &mut dyn Write) -> Result<bool, Error> {
    let records = PairRecords::parse(&read(&dir.join("pairs.jsonl"))?)?;
    let mut rows: Vec<_> = records
        .by_position()
        .into_iter()
        .map(|(index, games)| {
            let score = (games.wins as f64 + 0.5 * games.draws as f64) / games.total() as f64;
            (score, index, games)
        })
        .collect();
    rows.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| b.2.total().cmp(&a.2.total()))
            .then_with(|| a.1.cmp(&b.1))
    });
    written(writeln!(out, "position score W/D/L"))?;
    for (score, index, games) in rows.into_iter().take(count) {
        written(writeln!(
            out,
            "{index} {score:.3} {}/{}/{}",
            games.wins, games.draws, games.losses
        ))?;
    }
    Ok(true)
}
