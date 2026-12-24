use crate::*;

/// Extract a f64 value from a JSON string by key name (no serde dependency).
pub(crate) fn json_f64(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start();
    let end = rest
        .find(|c: char| {
            c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E' && !c.is_ascii_digit()
        })
        .unwrap_or(rest.len());
    rest[..end].trim().parse().ok()
}

/// `None` (no `diversity_ratio` field, e.g. a result file predating this
/// check) means no opinion -- never retroactively fail a gate that never
/// measured it. `Some(ratio)` below the threshold forces INCONCLUSIVE: a
/// confident-looking Elo/CI computed from a handful of games replayed
/// hundreds of times isn't trustworthy (see diversity_stats).
pub(crate) fn low_diversity_message(ratio: Option<f64>, min_ratio: f64) -> Option<String> {
    let ratio = ratio?;
    if ratio >= min_ratio {
        return None;
    }
    Some(format!(
        "INCONCLUSIVE: low game diversity (ratio={ratio:.2}, need >= {min_ratio:.2})"
    ))
}

/// Current result summaries are strength evidence only after the runner has
/// completed and every requested artifact write succeeded. Keep this check in
/// the standalone `gate` command as well as the Python wrapper so neither
/// entry point can accept a partial run.
pub(crate) fn gate_evidence_message(json: &str) -> Option<String> {
    let summary: serde_json::Value = match serde_json::from_str(json) {
        Ok(value) => value,
        Err(error) => return Some(format!("INCONCLUSIVE: malformed result JSON ({error})")),
    };
    if summary.get("status").and_then(serde_json::Value::as_str) != Some("complete") {
        return Some("INCONCLUSIVE: result summary status is not complete".to_string());
    }
    match summary.get("artifact_write_failures") {
        Some(serde_json::Value::Array(values)) if values.is_empty() => {}
        Some(serde_json::Value::Array(values)) => {
            return Some(format!(
                "INCONCLUSIVE: run contains artifact write failures ({values:?})"
            ));
        }
        _ => {
            return Some(
                "INCONCLUSIVE: result summary is missing artifact_write_failures".to_string(),
            );
        }
    }
    match summary.get("invalid_games") {
        Some(serde_json::Value::Array(values)) if values.is_empty() => None,
        Some(serde_json::Value::Array(values)) => Some(format!(
            "INCONCLUSIVE: run contains engine/protocol faults ({values:?})"
        )),
        _ => Some("INCONCLUSIVE: result summary is missing invalid_games".to_string()),
    }
}

/// Reject a completed aggregate whose per-game source of truth no longer
/// reproduces its sample size or outcomes. This catches stale/truncated JSONL
/// files even when both files are individually valid JSON.
pub(crate) fn gate_record_counts_message(json: &str, records: &[Game]) -> Option<String> {
    let summary: serde_json::Value = match serde_json::from_str(json) {
        Ok(value) => value,
        Err(error) => return Some(format!("INCONCLUSIVE: malformed result JSON ({error})")),
    };
    let count = |field: &str| -> Result<u64, String> {
        summary
            .get(field)
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| format!("INCONCLUSIVE: result summary is missing integer {field}"))
    };
    let expected = match (
        count("games"),
        count("engine1_wins"),
        count("draws"),
        count("engine2_wins"),
    ) {
        (Ok(games), Ok(engine1_wins), Ok(draws), Ok(engine2_wins)) => {
            (games, engine1_wins, draws, engine2_wins)
        }
        (Err(error), _, _, _)
        | (_, Err(error), _, _)
        | (_, _, Err(error), _)
        | (_, _, _, Err(error)) => return Some(error),
    };
    let (engine1_wins, draws, engine2_wins) = tally_records(records);
    let actual = (
        records.len() as u64,
        u64::from(engine1_wins),
        u64::from(draws),
        u64::from(engine2_wins),
    );
    (actual != expected).then(|| {
        format!(
            "INCONCLUSIVE: result summary counts {expected:?} do not match per-game JSONL {actual:?}"
        )
    })
}

/// Elo interval gate over persisted per-game records. Pass only if the
/// *pessimistic* (lower) bound already clears `pass_elo`; fail only if the
/// *optimistic* (upper) bound is already at or below `fail_elo`. Anything else
/// is inconclusive.
///
/// Games are deliberately not paired here: collapsing a colour-reversed pair to
/// one win/draw/loss widens this interval (measured 2026-07-09, see
/// `tasks/lessons.md`).
/// Sequential test (H0: elo <= elo0 vs H1: elo >= elo1) over persisted
/// per-game records. It stops at the first bound crossed; `decision_llr` goes
/// with the verdict, while `llr` covers the whole input.
///
/// `paired_by_id` with [`Model::Trinomial`] holds its false-accept rate when the
/// two games of a pair are correlated (measured 2026-07-12, see
/// `tasks/lessons.md`). `Wald` is used unpaired.
/// Refuse a paired strength decision unless every record belongs to one
/// completed two-game pair. A singleton would make an early-stop verdict depend
/// on an unfinished condition.
pub(crate) fn incomplete_pair_message(records: &[Game]) -> Option<String> {
    let mut lines_by_id: HashMap<String, Vec<usize>> = HashMap::new();
    for record in records {
        let line = &record.line;
        let Some(id) = record.id.as_deref().filter(|id| !id.is_empty()) else {
            return Some(format!(
                "gate: --require-complete-pairs rejected record without an id at line {line}"
            ));
        };
        lines_by_id.entry(id.to_owned()).or_default().push(*line);
    }

    let mut incomplete: Vec<_> = lines_by_id
        .into_iter()
        .filter(|(_, lines)| lines.len() != 2)
        .map(|(id, lines)| format!("{id} ({} record(s), lines {:?})", lines.len(), lines))
        .collect();
    incomplete.sort();
    (!incomplete.is_empty()).then(|| {
        format!(
            "gate: --require-complete-pairs rejected incomplete paired records: {}",
            incomplete.join(", ")
        )
    })
}

pub(crate) struct GateOptions {
    pub(crate) path: String,
    pub(crate) pass_elo: f64,
    pub(crate) pass_los: f64,
    pub(crate) fail_elo: f64,
    pub(crate) anchor: Option<f64>,
    pub(crate) min_diversity_ratio: f64,
    pub(crate) sprt: bool,
    pub(crate) elo0: f64,
    pub(crate) elo1: f64,
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
    pub(crate) sprt_model: Model,
    pub(crate) paired_by_id: bool,
    pub(crate) require_complete_pairs: bool,
}

pub(crate) fn gate_value<'a>(
    argv: &'a [String],
    index: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    *index += 1;
    argv.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("gate: {flag} requires a value"))
}

pub(crate) fn gate_number(argv: &[String], index: &mut usize, flag: &str) -> Result<f64, String> {
    let raw = gate_value(argv, index, flag)?;
    let value = raw
        .parse::<f64>()
        .map_err(|_| format!("gate: invalid {flag} value {raw:?}"))?;
    if !value.is_finite() {
        return Err(format!("gate: {flag} must be finite"));
    }
    Ok(value)
}

pub(crate) fn unit_interval(value: f64, flag: &str) -> Result<f64, String> {
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(format!("gate: {flag} must be in 0..=1"))
    }
}

pub(crate) fn parse_gate_options(argv: &[String]) -> Result<GateOptions, String> {
    let mut options = GateOptions {
        path: String::new(),
        pass_elo: 20.0,
        pass_los: 0.95,
        fail_elo: -10.0,
        anchor: None,
        min_diversity_ratio: 0.3,
        sprt: false,
        elo0: 0.0,
        elo1: 20.0,
        alpha: 0.05,
        beta: 0.05,
        sprt_model: Model::Wald,
        paired_by_id: false,
        require_complete_pairs: false,
    };
    // Not empirically tuned yet -- a starting estimate. Below this, too much
    // of the run is the same handful of games repeated rather than
    // independent trials (see diversity_stats / tasks/lessons.md), so a
    // confident-looking Elo number stops being trustworthy.
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--pass-elo" => options.pass_elo = gate_number(argv, &mut i, "--pass-elo")?,
            "--pass-los" => {
                options.pass_los =
                    unit_interval(gate_number(argv, &mut i, "--pass-los")?, "--pass-los")?;
            }
            "--fail-elo" => options.fail_elo = gate_number(argv, &mut i, "--fail-elo")?,
            "--anchor" => options.anchor = Some(gate_number(argv, &mut i, "--anchor")?),
            "--sprt" => options.sprt = true,
            "--elo0" => options.elo0 = gate_number(argv, &mut i, "--elo0")?,
            "--elo1" => options.elo1 = gate_number(argv, &mut i, "--elo1")?,
            "--alpha" => {
                options.alpha = unit_interval(gate_number(argv, &mut i, "--alpha")?, "--alpha")?;
            }
            "--beta" => {
                options.beta = unit_interval(gate_number(argv, &mut i, "--beta")?, "--beta")?;
            }
            "--sprt-variant" => {
                options.sprt_model = match gate_value(argv, &mut i, "--sprt-variant")? {
                    "wald" => Model::Wald,
                    "trinomial" => Model::Trinomial,
                    value => {
                        return Err(format!(
                            "gate: invalid --sprt-variant {value:?}; expected wald or trinomial"
                        ));
                    }
                };
            }
            "--paired-by-id" => options.paired_by_id = true,
            "--require-complete-pairs" => options.require_complete_pairs = true,
            "--min-diversity-ratio" => {
                options.min_diversity_ratio = unit_interval(
                    gate_number(argv, &mut i, "--min-diversity-ratio")?,
                    "--min-diversity-ratio",
                )?;
            }
            other if other.starts_with("--") => {
                return Err(format!("gate: unknown option {other}"));
            }
            path if options.path.is_empty() => options.path = path.to_string(),
            path => {
                return Err(format!(
                    "gate: unexpected second result path {path:?}; first was {:?}",
                    options.path
                ));
            }
        }
        i += 1;
    }
    if options.path.is_empty() {
        return Err("gate: missing result.json path".to_string());
    }
    if options.require_complete_pairs && !options.paired_by_id {
        return Err("gate: --require-complete-pairs requires --paired-by-id".to_string());
    }
    Ok(options)
}

pub(crate) fn run_gate(argv: &[String]) {
    let options = parse_gate_options(argv).unwrap_or_else(|error| {
        eprintln!("{error}");
        eprintln!(
            "gate: usage: sekirei-match gate <result.json> [--pass-elo 20] [--pass-los 0.95] [--fail-elo -10] [--anchor <rating>] [--min-diversity-ratio 0.3] [--sprt [--elo0 0] [--elo1 20] [--alpha 0.05] [--beta 0.05] [--sprt-variant wald|trinomial] [--paired-by-id --require-complete-pairs]]"
        );
        std::process::exit(2);
    });
    let path = options.path;
    let content = match fs::read_to_string(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("gate: cannot read {path}: {e}");
            std::process::exit(2);
        }
    };
    let elo = match json_f64(&content, "elo_diff") {
        Some(v) => v,
        None => {
            eprintln!("gate: cannot parse elo_diff from {path}");
            std::process::exit(2);
        }
    };
    let los = match json_f64(&content, "los") {
        Some(v) => v,
        None => {
            eprintln!("gate: cannot parse los from {path}");
            std::process::exit(2);
        }
    };
    let games = json_f64(&content, "games").map(|v| v as u64).unwrap_or(0);
    // Human-readable report: the point-estimate Elo/LOS always printed
    // regardless of which path below decides pass/fail (per the design
    // decision that Elo/LOS stays as the human report, not the gate logic).
    println!(
        "report: elo_diff={elo:+.1}  los={:.1}%  games={games}",
        los * 100.0
    );

    if let Some(msg) = gate_evidence_message(&content) {
        println!("{msg}");
        std::process::exit(2);
    }

    if let Some(msg) = low_diversity_message(
        json_f64(&content, "diversity_ratio"),
        options.min_diversity_ratio,
    ) {
        println!("{msg}");
        std::process::exit(2);
    }

    let records_path = PathBuf::from(&path).with_extension("jsonl");
    let records_content = fs::read_to_string(&records_path).unwrap_or_else(|error| {
        eprintln!(
            "gate: cannot read required per-game evidence {}: {error}",
            records_path.display()
        );
        std::process::exit(2);
    });
    let records = parse_games(&records_content).unwrap_or_else(|error| {
        eprintln!("gate: cannot parse {}: {error}", records_path.display());
        std::process::exit(2);
    });
    if let Some(message) = gate_record_counts_message(&content, &records) {
        println!("{message}");
        std::process::exit(2);
    }

    if options.sprt {
        if options.require_complete_pairs
            && let Some(msg) = incomplete_pair_message(&records)
        {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        let test = Sprt {
            elo0: options.elo0,
            elo1: options.elo1,
            alpha: options.alpha,
            beta: options.beta,
        };
        let report = match sprt_gate(&records, &test, options.sprt_model, options.paired_by_id) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("gate: sprt error: {e}");
                std::process::exit(2);
            }
        };
        println!(
            "stats: sprt  H0(elo<={:+.1}) vs H1(elo>={:+.1})  alpha={}  beta={}  llr={:.3} (bounds [{:.3}, {:.3}])  {}  full_input_llr={:.3}  observations={}/{}",
            options.elo0,
            options.elo1,
            options.alpha,
            options.beta,
            report.decision_llr,
            report.lower,
            report.upper,
            report.reason,
            report.llr,
            report.analyzed,
            report.available,
        );
        let label = match report.verdict {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Inconclusive => "INCONCLUSIVE",
        };
        println!(
            "{label}  (sprt: alpha={} is the guaranteed false-accept rate under H0, beta={} the false-reject rate under H1 -- this is not a claim that the true effect is >= elo1, only that H1 was accepted at that error rate)",
            options.alpha, options.beta
        );
        if let Err(error) = write_verdict_sidecar(
            &path,
            &format!(
                r#"{{
  "method": "sprt",
  "verdict": {label:?},
  "llr": {:.6},
  "full_input_llr": {:.6},
  "bound_lo": {:.6},
  "bound_hi": {:.6},
  "analyzed_observations": {},
  "available_observations": {},
  "elo0": {},
  "elo1": {},
  "alpha": {},
  "beta": {}
}}
"#,
                report.decision_llr,
                report.llr,
                report.lower,
                report.upper,
                report.analyzed,
                report.available,
                options.elo0,
                options.elo1,
                options.alpha,
                options.beta,
            ),
        ) {
            eprintln!("gate: verdict sidecar write failed: {error}");
            std::process::exit(2);
        }
        std::process::exit(match report.verdict {
            Verdict::Pass => 0,
            Verdict::Fail => 1,
            Verdict::Inconclusive => 2,
        });
    }

    let report = match elo_gate(&records, options.pass_elo, options.fail_elo) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gate: stats error: {e}");
            std::process::exit(2);
        }
    };
    println!(
        "stats: metric=elo  effect={:+.1} elo  95% CI=[{:+.1}, {:+.1}]  {}",
        report.effect, report.ci_low, report.ci_high, report.reason
    );
    for warning in &report.warnings {
        println!("stats: warning: {warning}");
    }
    let (verdict, effect, extra) = (report.verdict, report.effect, String::new());

    // Self-play Elo vs. a population rating pool (floodgate) aren't the same scale —
    // this is a directional estimate, not a measurement. Real answer is still
    // "connect to floodgate" (see tasks/todo.md).
    let rating_suffix = match options.anchor {
        Some(a) => format!("  est_rating≈{:.0} (anchor={a:.0})", a + effect),
        None => String::new(),
    };
    let label = match verdict {
        Verdict::Pass => "PASS",
        Verdict::Fail => "FAIL",
        Verdict::Inconclusive => "INCONCLUSIVE",
    };
    println!("{label}{rating_suffix}{extra}");
    if let Err(error) = write_verdict_sidecar(
        &path,
        &format!(
            r#"{{
  "method": "ci",
  "verdict": {label:?},
  "pass_elo": {},
  "fail_elo": {},
  "pass_los": {}
}}
"#,
            options.pass_elo, options.fail_elo, options.pass_los,
        ),
    ) {
        eprintln!("gate: verdict sidecar write failed: {error}");
        std::process::exit(2);
    }
    std::process::exit(match verdict {
        Verdict::Pass => 0,
        Verdict::Fail => 1,
        Verdict::Inconclusive => 2,
    });
}

/// Writes `<path-without-.json>.verdict.json`, recording which decision
/// method actually produced the printed verdict and its parameters.
/// `gate`'s stdout has always carried this, but never a file, so
/// downstream tooling (e.g. `scripts/gate_dashboard.py`) had no way to
/// tell a result was decided by SPRT rather than a CI threshold -- it
/// silently re-derived a (possibly wrong) verdict from raw elo/los
/// instead. See `tasks/lessons.md`, 2026-07-12 dashboard entry.
pub(crate) fn write_verdict_sidecar(path: &str, json: &str) -> std::io::Result<()> {
    let sidecar = PathBuf::from(path).with_extension("verdict.json");
    write_atomic(&sidecar, json.as_bytes())
}

/// Counts (engine1_wins, draws, engine2_wins) from parsed records.
pub(crate) fn tally_records(records: &[Game]) -> (u32, u32, u32) {
    let counts = tally(records);
    (
        counts.wins as u32,
        counts.draws as u32,
        counts.losses as u32,
    )
}

/// Turns any `.jsonl` of per-game records (the same shape a normal run
/// writes next to its `--json` output) back into a `.json` summary `gate`
/// can read -- the piece that makes chunked/resumable gating possible:
/// run several short match sessions, concatenate their `.jsonl` files
/// (see `scripts/sprint_gate.sh`), and this recomputes a valid summary
/// from the combined total without `gate` needing to change.
pub(crate) fn run_summarize(argv: &[String]) {
    let mut jsonl_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut engine1_name = "Engine1".to_string();
    let mut engine2_name = "Engine2".to_string();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--out" => {
                i += 1;
                out_path = argv.get(i).cloned();
            }
            "--engine1" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    engine1_name = v.clone();
                }
            }
            "--engine2" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    engine2_name = v.clone();
                }
            }
            other if !other.starts_with("--") => jsonl_path = Some(other.to_string()),
            _ => {}
        }
        i += 1;
    }
    let jsonl_path = match jsonl_path {
        Some(p) => p,
        None => {
            eprintln!(
                "summarize: usage: sekirei-match summarize <records.jsonl> --out <result.json> [--engine1 <name>] [--engine2 <name>]"
            );
            std::process::exit(2);
        }
    };
    let out_path = match out_path {
        Some(p) => p,
        None => {
            eprintln!("summarize: --out <result.json> is required");
            std::process::exit(2);
        }
    };
    let content = match fs::read_to_string(&jsonl_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("summarize: cannot read {jsonl_path}: {e}");
            std::process::exit(2);
        }
    };
    let records = match parse_games(&content) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("summarize: cannot parse {jsonl_path}: {e}");
            std::process::exit(2);
        }
    };
    if records.is_empty() {
        eprintln!("summarize: no records found in {jsonl_path}");
        std::process::exit(2);
    }

    let (e1_wins, draws, e2_wins) = tally_records(&records);

    let total = e1_wins + e2_wins + draws;
    let e1_pct = if total > 0 {
        (e1_wins as f64 * 100.0 + draws as f64 * 50.0) / total as f64
    } else {
        0.0
    };
    let elo = elo::elo_diff(e1_wins, draws, e2_wins);
    let ci = elo::elo_ci(e1_wins, draws, e2_wins);
    let los = elo::los(e1_wins, draws, e2_wins);

    println!("=== Summary over {total} combined games ===");
    println!(
        "  {engine1_name}: {e1_wins}W {draws}D {e2_wins}L  ({:.1}%)",
        e1_pct
    );
    println!(
        "  {engine2_name}: {e2_wins}W {draws}D {e1_wins}L  ({:.1}%)",
        100.0 - e1_pct
    );
    println!("Elo difference: {:+.0} ± {:.0} (95% CI)", elo, ci);
    println!("LOS: {:.1}%", los * 100.0);

    let json = format!(
        r#"{{
  "engine1": {engine1_name:?},
  "engine2": {engine2_name:?},
  "games": {total},
  "engine1_wins": {e1_wins},
  "draws": {draws},
  "engine2_wins": {e2_wins},
  "engine1_score": {:.4},
  "elo_diff": {},
  "elo_ci_95": {},
  "elo_ci_low": {},
  "elo_ci_high": {},
  "los": {:.4}
}}
"#,
        e1_pct / 100.0,
        json_number_or_null(elo, 2),
        json_number_or_null(ci, 2),
        json_number_or_null(elo - ci, 2),
        json_number_or_null(elo + ci, 2),
        los
    );
    if let Err(e) = fs::write(&out_path, &json) {
        eprintln!("summarize: JSON write failed: {e}");
        std::process::exit(1);
    }
    let records_out = PathBuf::from(&out_path).with_extension("jsonl");
    if records_out.as_path() != Path::new(&jsonl_path)
        && let Err(e) = fs::copy(&jsonl_path, &records_out)
    {
        eprintln!("summarize: jsonl copy failed: {e}");
        std::process::exit(1);
    }
    eprintln!("Summary saved to {out_path}");
    eprintln!("Records saved to {}", records_out.display());
}
