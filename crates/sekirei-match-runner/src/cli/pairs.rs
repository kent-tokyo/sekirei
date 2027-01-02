//! `sekirei-match pairs`: colour-reversed pairs in parallel, with an SPRT.
//!
//! A Rust port of `scripts/run_parallel_sprt.py` that writes the same
//! `summary.json` and `pairs.jsonl`, so the tools that read them do not change.

use sekirei_stats::{Sprt, Verdict, Wdl, estimate};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
Play colour-reversed game pairs in parallel and stop on an SPRT verdict.

usage: sekirei-match pairs --engine1 CANDIDATE --engine2 BASELINE
           --positions FILE --pairs N --out-dir DIR [options]

Without --sprt it plays exactly N pairs and reports Elo with a 95% interval.
Pair i uses line i of the positions file, modulo their count.

  --sprt ELO0,ELO1       BayesElo hypotheses; stop when one is accepted
  --alpha P, --beta P    error rates [0.05]
  --option1, --option2, --option-both NAME=VALUE
                         USI options (repeatable; Threads=1 and Hash=64 unless given)
  --byoyomi MS [1000]    --time MS    --inc MS    --max-moves N [320]
  --concurrency N        pairs at once [performance cores - 1]
  --max-errors N [3]     abort after more failed pairs than this
  --only START:STOP:STEP play just these pairs, for judge_sprt_shards.py
  --resume               continue a cut-off run; refused if a condition changed
  --archive-pairs        keep each pair's files as a ZIP stream in pairs.zipdata
  --match-binary FILE    runner of the single pairs [this program]

Stop a run with Ctrl-C and continue it with --resume.";

#[derive(Clone, Debug)]
struct Options {
    engine1: PathBuf,
    engine2: PathBuf,
    match_binary: PathBuf,
    positions: PathBuf,
    out_dir: PathBuf,
    options1: Vec<String>,
    options2: Vec<String>,
    pairs: u64,
    byoyomi: Option<u64>,
    time: Option<u64>,
    inc: u64,
    max_moves: u64,
    only: Option<[u64; 3]>,
    sprt: Option<Sprt>,
    alpha: f64,
    beta: f64,
    concurrency: usize,
    max_errors: usize,
    resume: bool,
    archive: bool,
}

/// The output of `sysctl -n name`, on systems that have it.
fn sysctl(name: &str) -> Option<String> {
    let output = Command::new("sysctl").args(["-n", name]).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (output.status.success() && !text.is_empty()).then_some(text)
}

fn logical_cpus() -> usize {
    std::thread::available_parallelism().map_or(2, usize::from)
}

fn default_concurrency() -> usize {
    let cores = sysctl("hw.perflevel0.physicalcpu")
        .and_then(|text| text.parse().ok())
        .filter(|&cores| cores > 0)
        .unwrap_or_else(logical_cpus);
    (cores - 1).max(1)
}

/// Defaults, then the options for both engines, then this engine's own; the
/// last value of a name wins.
fn merge_options(specific: &[String], both: &[String]) -> Result<Vec<String>, String> {
    let defaults = ["Threads=1".to_owned(), "Hash=64".to_owned()];
    let mut merged: Vec<(&str, &str)> = Vec::new();
    for option in defaults.iter().chain(both).chain(specific) {
        let (name, value) = option
            .split_once('=')
            .filter(|(name, _)| !name.is_empty())
            .ok_or_else(|| format!("USI option must be Name=Value: {option:?}"))?;
        merged.retain(|(other, _)| *other != name);
        merged.push((name, value));
    }
    let given = |name: &str| {
        both.iter()
            .chain(specific)
            .any(|option| option.split('=').next() == Some(name))
    };
    if given("USI_Hash") && !given("Hash") {
        // YaneuraOu names the option USI_Hash and rejects Hash.
        merged.retain(|(name, _)| *name != "Hash");
    }
    Ok(merged
        .into_iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect())
}

fn parse(arguments: &[String]) -> Result<Options, String> {
    fn number<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, String> {
        value
            .parse()
            .map_err(|_| format!("{name}: invalid number {value:?}"))
    }
    let mut paths = std::collections::BTreeMap::new();
    let (mut own1, mut own2, mut both) = (Vec::new(), Vec::new(), Vec::new());
    let mut bounds = None;
    let mut options = Options {
        engine1: PathBuf::new(),
        engine2: PathBuf::new(),
        match_binary: PathBuf::new(),
        positions: PathBuf::new(),
        out_dir: PathBuf::new(),
        options1: Vec::new(),
        options2: Vec::new(),
        pairs: 0,
        byoyomi: None,
        time: None,
        inc: 0,
        max_moves: 320,
        only: None,
        sprt: None,
        alpha: 0.05,
        beta: 0.05,
        concurrency: 0,
        max_errors: 3,
        resume: false,
        archive: false,
    };
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--resume" => {
                options.resume = true;
                continue;
            }
            "--archive-pairs" => {
                options.archive = true;
                continue;
            }
            _ => {}
        }
        // `--sprt=-10,0` and `--sprt -10,0` are the same.
        let (name, value) = match argument.split_once('=') {
            Some((name, value)) => (name, value.to_owned()),
            None => (
                argument.as_str(),
                arguments
                    .next()
                    .ok_or_else(|| format!("{argument} needs a value"))?
                    .clone(),
            ),
        };
        match name {
            "--engine1" | "--engine2" | "--positions" | "--out-dir" | "--match-binary" => {
                paths.insert(name.to_owned(), PathBuf::from(value));
            }
            "--option1" => own1.push(value),
            "--option2" => own2.push(value),
            "--option-both" => both.push(value),
            "--pairs" => options.pairs = number(name, &value)?,
            "--byoyomi" => options.byoyomi = Some(number(name, &value)?),
            "--time" => options.time = Some(number(name, &value)?),
            "--inc" => options.inc = number(name, &value)?,
            "--max-moves" => options.max_moves = number(name, &value)?,
            "--alpha" => options.alpha = number(name, &value)?,
            "--beta" => options.beta = number(name, &value)?,
            "--concurrency" => {
                options.concurrency = number(name, &value)?;
                if options.concurrency == 0 {
                    return Err("--concurrency must be positive".to_owned());
                }
            }
            "--max-errors" => options.max_errors = number(name, &value)?,
            "--sprt" => {
                let (elo0, elo1) = value.split_once(',').ok_or("--sprt takes ELO0,ELO1")?;
                bounds = Some((number::<f64>(name, elo0)?, number::<f64>(name, elo1)?));
            }
            "--only" => {
                let parts = value
                    .split(':')
                    .map(|part| number(name, part))
                    .collect::<Result<Vec<u64>, _>>()?;
                let range: [u64; 3] = parts
                    .try_into()
                    .map_err(|_| "--only takes START:STOP:STEP")?;
                if range[2] == 0 || range[0] >= range[1] {
                    return Err("--only selects no pairs".to_owned());
                }
                options.only = Some(range);
            }
            _ => return Err(format!("unknown option: {name}")),
        }
    }
    if options.time.is_none() && options.byoyomi.is_none() {
        options.byoyomi = Some(1000);
    }
    if options.byoyomi.is_some() && options.time.is_some() && options.inc > 0 {
        return Err("--byoyomi cannot be combined with --inc".to_owned());
    }
    if let Some((elo0, elo1)) = bounds {
        if options.only.is_some() {
            return Err(
                "--only plays a part of a test; judge_sprt_shards.py applies the SPRT".to_owned(),
            );
        }
        let sprt = Sprt {
            elo0,
            elo1,
            alpha: options.alpha,
            beta: options.beta,
        };
        sprt.bounds().map_err(|e| e.to_string())?;
        options.sprt = Some(sprt);
    }
    if options.pairs == 0 {
        return Err("--pairs must be positive".to_owned());
    }
    if let Some([start, stop, step]) = options.only {
        options.pairs = (stop - start).div_ceil(step);
    }
    if options.concurrency == 0 {
        options.concurrency = default_concurrency();
    }
    options.options1 = merge_options(&own1, &both)?;
    options.options2 = merge_options(&own2, &both)?;
    if !paths.contains_key("--match-binary") {
        let own = std::env::current_exe().map_err(|e| format!("--match-binary: {e}"))?;
        paths.insert("--match-binary".to_owned(), own);
    }
    options.out_dir = paths.remove("--out-dir").ok_or("--out-dir is required")?;
    for (name, field) in [
        ("--engine1", &mut options.engine1),
        ("--engine2", &mut options.engine2),
        ("--positions", &mut options.positions),
        ("--match-binary", &mut options.match_binary),
    ] {
        *field = paths
            .remove(name)
            .ok_or_else(|| format!("{name} is required"))?;
        if !field.is_file() {
            return Err(format!("{name} not found: {}", field.display()));
        }
    }
    if options.resume {
        if !options.out_dir.join("summary.json").is_file() {
            return Err(format!(
                "--resume: no summary.json in {}",
                options.out_dir.display()
            ));
        }
    } else if fs::read_dir(&options.out_dir).is_ok_and(|mut entries| entries.next().is_some()) {
        return Err(format!(
            "--out-dir is not empty: {}",
            options.out_dir.display()
        ));
    }
    Ok(options)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn file_sha256(path: &Path) -> io::Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(hex(&hash.finalize()))
}

/// Every regular file below `directory`, as sorted relative paths.
fn files_below(directory: &Path) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_owned()];
    while let Some(current) = pending.pop() {
        for entry in fs::read_dir(current)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.is_file()
                && let Ok(relative) = path.strip_prefix(directory)
            {
                files.push(relative.to_owned());
            }
        }
    }
    files.sort();
    Ok(files)
}

/// An option with a value naming a file or directory replaced by its hash.
fn option_identity(option: &str) -> io::Result<String> {
    let (name, value) = option.split_once('=').unwrap_or((option, ""));
    let path = Path::new(value);
    if value.is_empty() {
        Ok(option.to_owned())
    } else if path.is_file() {
        Ok(format!("{name}=sha256:{}", file_sha256(path)?))
    } else if path.is_dir() {
        let mut hash = Sha256::new();
        for file in files_below(path)? {
            let digest = file_sha256(&path.join(&file))?;
            hash.update(format!("{}\0{digest}\n", file.display()));
        }
        Ok(format!("{name}=tree-sha256:{}", hex(&hash.finalize())))
    } else {
        Ok(option.to_owned())
    }
}

/// The machine, with the names Python's `platform` uses.
fn host_identity() -> Value {
    let cpu = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            let line = text.lines().find(|line| line.starts_with("model name"))?;
            Some(line.split_once(':')?.1.trim().to_owned())
        })
        .or_else(|| sysctl("machdep.cpu.brand_string"))
        .unwrap_or_default();
    let system = match std::env::consts::OS {
        "macos" => "Darwin",
        "linux" => "Linux",
        "windows" => "Windows",
        other => other,
    };
    let machine = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "arm64",
        (_, other) => other,
    };
    json!({"system": system, "machine": machine, "cpu": cpu, "logical_cpus": logical_cpus()})
}

/// UTC now as `2027-01-02T03:04:05.000006+00:00`.
fn timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (days, seconds) = (now.as_secs() / 86_400, now.as_secs() % 86_400);
    let (year, month, day) = civil_date(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        now.subsec_micros()
    )
}

/// The Gregorian date `days` after 1970-01-01.
const fn civil_date(days: u64) -> (u64, u64, u64) {
    // Years start in March, so a leap day is the last day of its year.
    let shifted = days + 719_468;
    let (era, day) = (shifted / 146_097, shifted % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let date = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    (era * 400 + year + (month <= 2) as u64, month, date)
}

/// Replaces `path` after the new contents are on disk.
fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp-{}", std::process::id()));
    let temporary = PathBuf::from(name);
    let result = (|| {
        let mut file = File::create(&temporary)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// An uncompressed ZIP of every file below `directory`.
fn zip(directory: &Path) -> io::Result<Vec<u8>> {
    let size = |length: usize| {
        u32::try_from(length).map_err(|_| io::Error::other("file too large for a ZIP stream"))
    };
    let (mut out, mut index, mut count) = (Vec::new(), Vec::new(), 0u16);
    for file in files_below(directory)? {
        let data = fs::read(directory.join(&file))?;
        let name = file.to_string_lossy().replace('\\', "/");
        let offset = size(out.len())?;
        // Version 2.0, UTF-8 names, stored, 1980-01-01 00:00.
        let mut common = Vec::new();
        for field in [20u16, 0x800, 0, 0, 0x21] {
            common.extend(field.to_le_bytes());
        }
        common.extend(crc32(&data).to_le_bytes());
        common.extend(size(data.len())?.to_le_bytes());
        common.extend(size(data.len())?.to_le_bytes());
        common.extend((name.len() as u16).to_le_bytes());
        common.extend(0u16.to_le_bytes());

        out.extend(b"PK\x03\x04");
        out.extend(&common);
        out.extend(name.as_bytes());
        out.extend(&data);

        index.extend(b"PK\x01\x02");
        index.extend(20u16.to_le_bytes());
        index.extend(&common);
        // No comment, first disk, no attributes.
        index.extend([0u8; 10]);
        index.extend(offset.to_le_bytes());
        index.extend(name.as_bytes());
        count += 1;
    }
    let start = size(out.len())?;
    out.extend(&index);
    out.extend(b"PK\x05\x06\0\0\0\0");
    out.extend(count.to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend(size(index.len())?.to_le_bytes());
    out.extend(start.to_le_bytes());
    out.extend([0u8; 2]);
    Ok(out)
}

/// Counts of the finished pairs and games, and the failed pairs.
#[derive(Default)]
struct Tally {
    pairs: Wdl,
    games: Wdl,
    completed: u64,
    errors: usize,
}

fn is_cancelled(record: &Value) -> bool {
    record["error"]
        .as_str()
        .is_some_and(|error| error.starts_with("cancelled"))
}

impl Tally {
    fn add(&mut self, record: &Value) -> Result<(), String> {
        if record.get("error").is_some() {
            self.errors += usize::from(!is_cancelled(record));
            return Ok(());
        }
        let count = |key: &str| {
            record[key]
                .as_u64()
                .ok_or_else(|| format!("pair record without {key}: {record}"))
        };
        self.games.wins += count("engine1_wins")?;
        self.games.draws += count("draws")?;
        self.games.losses += count("engine2_wins")?;
        match record["outcome"].as_str() {
            Some("win") => self.pairs.wins += 1,
            Some("draw") => self.pairs.draws += 1,
            Some("loss") => self.pairs.losses += 1,
            _ => return Err(format!("pair record without an outcome: {record}")),
        }
        self.completed += 1;
        Ok(())
    }
}

struct Run<'a> {
    options: &'a Options,
    positions: Vec<String>,
    conditions: Value,
    tally: Tally,
    done: BTreeSet<u64>,
    started: String,
    resumed: Vec<Value>,
    verdict: &'static str,
}

impl<'a> Run<'a> {
    fn new(options: &'a Options) -> Result<Self, String> {
        let text = fs::read_to_string(&options.positions)
            .map_err(|e| format!("{}: {e}", options.positions.display()))?;
        let positions: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect();
        if positions.is_empty() {
            return Err(format!(
                "no start positions in {}",
                options.positions.display()
            ));
        }
        Ok(Self {
            options,
            positions,
            conditions: conditions(options).map_err(|e| e.to_string())?,
            tally: Tally::default(),
            done: BTreeSet::new(),
            started: timestamp(),
            resumed: Vec::new(),
            verdict: "running",
        })
    }

    fn file(&self, name: &str) -> PathBuf {
        self.options.out_dir.join(name)
    }

    /// Takes over the finished pairs of a run that was cut off.
    fn restore(&mut self) -> Result<(), String> {
        let text = fs::read_to_string(self.file("summary.json")).map_err(|e| e.to_string())?;
        let saved: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let before = saved["conditions"]
            .as_object()
            .ok_or("this run predates --resume; start a fresh run")?;
        let now = self.conditions.as_object().ok_or("no conditions")?;
        let changed: Vec<&str> = now
            .keys()
            .chain(before.keys().filter(|key| *key == "pair_artifacts"))
            .filter(|key| before.get(*key).unwrap_or(&Value::Null) != &self.conditions[*key])
            .map(String::as_str)
            .collect();
        if !changed.is_empty() {
            return Err(format!("cannot resume, changed: {}", changed.join(", ")));
        }
        let verdict = saved["verdict"].as_str().unwrap_or_default();
        if !["running", "interrupted"].contains(&verdict) {
            return Err(format!("cannot resume a finished run: {verdict}"));
        }
        let ledger = match fs::read_to_string(self.file("pairs.jsonl")) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            other => other.map_err(|e| e.to_string())?,
        };
        // Text after the last newline was never finished.
        let complete = ledger.rfind('\n').map_or("", |end| &ledger[..end]);
        let mut kept = Vec::new();
        for line in complete.lines().filter(|line| !line.trim().is_empty()) {
            let record: Value =
                serde_json::from_str(line).map_err(|e| format!("pairs.jsonl: {e}"))?;
            if !is_cancelled(&record) {
                kept.push((line, record));
            }
        }
        if self.options.archive {
            self.check_archive(kept.iter().map(|(_, record)| record))?;
        }
        let mut text = String::new();
        for (line, record) in &kept {
            let pair = record["pair"].as_u64().ok_or("pair record without pair")?;
            if !self.done.insert(pair) {
                return Err(format!("pair {pair} recorded twice"));
            }
            self.tally.add(record)?;
            text.push_str(line);
            text.push('\n');
        }
        write_atomic(&self.file("pairs.jsonl"), &text).map_err(|e| e.to_string())?;
        saved["started_at"]
            .as_str()
            .unwrap_or_default()
            .clone_into(&mut self.started);
        self.resumed = saved["resumed_at"].as_array().cloned().unwrap_or_default();
        self.resumed.push(timestamp().into());
        Ok(())
    }

    fn check_archive<'r>(&self, records: impl Iterator<Item = &'r Value>) -> Result<(), String> {
        for record in records {
            let bad = || format!("the archive does not match pair {}", record["pair"]);
            let item = &record["archive"];
            let (offset, length) = item["offset"]
                .as_u64()
                .zip(item["length"].as_u64())
                .ok_or_else(bad)?;
            let mut bytes = Vec::new();
            File::open(self.file("pairs.zipdata"))
                .and_then(|mut file| {
                    file.seek(SeekFrom::Start(offset))?;
                    file.take(length).read_to_end(&mut bytes)
                })
                .map_err(|e| format!("{}: {e}", bad()))?;
            if item["sha256"] != json!(hex(&Sha256::digest(&bytes))) {
                return Err(bad());
            }
        }
        Ok(())
    }

    fn llr(&self) -> Option<sekirei_stats::SprtResult> {
        self.options.sprt?.judge(self.tally.pairs).ok()
    }

    fn summary(&self) -> Value {
        let options = self.options;
        let round = |value: f64, unit: f64| (value * unit).round_ties_even() / unit;
        let (games, pairs) = (self.tally.games, self.tally.pairs);
        let (game_elo, pair_elo) = (estimate(games), estimate(pairs));
        let engine = |path: &Path, key: &str, list: &[String]| {
            json!({
                "path": path.display().to_string(),
                "sha256": self.conditions[key],
                "options": list,
            })
        };
        let mut clock = serde_json::Map::new();
        for (name, value) in [
            ("time_ms", options.time),
            ("inc_ms", options.time.map(|_| options.inc)),
            ("byoyomi_ms", options.byoyomi),
        ] {
            if let Some(value) = value {
                clock.insert(name.to_owned(), value.into());
            }
        }
        let sprt = self.options.sprt.zip(self.llr()).map(|(sprt, result)| {
            json!({
                "elo0": sprt.elo0, "elo1": sprt.elo1, "alpha": sprt.alpha, "beta": sprt.beta,
                "scale": "BayesElo, trinomial over colour-reversed pairs",
                "llr": round(result.llr, 1e4),
                "lower": round(result.lower, 1e4),
                "upper": round(result.upper, 1e4),
            })
        });
        json!({
            "schema": "sekirei.parallel-sprt.v1",
            "started_at": self.started,
            "resumed_at": self.resumed,
            "conditions": self.conditions,
            "updated_at": timestamp(),
            "verdict": self.verdict,
            "engine1": engine(&options.engine1, "engine1_sha256", &options.options1),
            "engine2": engine(&options.engine2, "engine2_sha256", &options.options2),
            "match_binary_sha256": self.conditions["match_binary_sha256"],
            "positions": {
                "path": options.positions.display().to_string(),
                "count": self.positions.len(),
                "sha256": self.conditions["positions_sha256"],
            },
            "time_control": clock,
            "concurrency": options.concurrency,
            "pairs_limit": options.pairs,
            "pairs_completed": self.tally.completed,
            "pair_counts": {"win": pairs.wins, "draw": pairs.draws, "loss": pairs.losses},
            "game_counts": {
                "engine1_wins": games.wins, "draws": games.draws, "engine2_wins": games.losses,
            },
            "game_elo": round(game_elo.elo, 1e2),
            "game_elo_ci95": round(game_elo.margin, 1e2),
            "pair_elo": round(pair_elo.elo, 1e2),
            "pair_elo_ci95": round(pair_elo.margin, 1e2),
            "sprt": sprt,
            "errors": self.tally.errors,
        })
    }

    fn save(&self, label: &str) -> Result<(), String> {
        let summary = self.summary();
        let text = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())? + "\n";
        write_atomic(&self.file("summary.json"), &text)
            .map_err(|e| format!("summary.json: {e}"))?;
        let (pairs, elo) = (self.tally.pairs, estimate(self.tally.games));
        let llr = self.llr().map_or_else(String::new, |r| {
            format!(" LLR {:+.2} [{:.2}, {:.2}]", r.llr, r.lower, r.upper)
        });
        println!(
            "{label} {}/{} W/D/L {}/{}/{} Elo {:+.1}±{:.1}{llr} errors {} {}",
            self.tally.completed,
            self.options.pairs,
            pairs.wins,
            pairs.draws,
            pairs.losses,
            elo.elo,
            elo.margin,
            self.tally.errors,
            self.verdict
        );
        Ok(())
    }

    fn decide(&self) -> Option<&'static str> {
        if self.tally.errors > self.options.max_errors {
            return Some("aborted_errors");
        }
        match self.llr()?.verdict {
            Verdict::AcceptH1 => Some("H1_accepted"),
            Verdict::AcceptH0 => Some("H0_accepted"),
            Verdict::Undecided => None,
        }
    }

    /// Plays the remaining pairs and returns the verdict.
    fn play(&mut self) -> Result<&'static str, String> {
        fs::create_dir_all(&self.options.out_dir).map_err(|e| e.to_string())?;
        self.save("pairs")?;
        let [start, stop, step] = self.options.only.unwrap_or([0, self.options.pairs, 1]);
        let wanted: Vec<u64> = (start..stop)
            .step_by(step as usize)
            .filter(|pair| !self.done.contains(pair))
            .collect();
        if let Some(verdict) = self.decide().filter(|_| !self.done.is_empty()) {
            self.verdict = verdict;
        } else {
            self.play_all(wanted)?;
        }
        if self.verdict == "running" {
            self.verdict = if self.options.sprt.is_some() {
                "pairs_limit_reached"
            } else {
                "complete"
            };
        }
        if self.options.archive {
            // Empty unless a pair could not be archived.
            let _ = fs::remove_dir(self.file("pairs"));
        }
        self.save("final")?;
        Ok(self.verdict)
    }

    fn play_all(&mut self, wanted: Vec<u64>) -> Result<(), String> {
        let workers = self.options.concurrency.min(wanted.len().max(1));
        let player = Player {
            options: self.options,
            positions: self.positions.clone(),
            stop: AtomicBool::new(false),
            archive: Mutex::new(()),
        };
        let queue = Mutex::new(wanted.into_iter());
        let (sender, results) = mpsc::channel();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let (sender, queue, player) = (sender.clone(), &queue, &player);
                scope.spawn(move || {
                    while !player.stopped() {
                        let next = queue.lock().ok().and_then(|mut queue| queue.next());
                        let Some(pair) = next else { break };
                        let result = player
                            .play(pair)
                            .map_err(|e| format!("could not save pair {pair}: {e}"));
                        if sender.send(result).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(sender);
            let mut outcome = Ok(());
            for result in results {
                let step = result.and_then(|record| self.record(&record));
                if let Err(error) = step {
                    player.stop.store(true, Ordering::SeqCst);
                    outcome = outcome.and(Err(error));
                } else if !player.stopped()
                    && let Some(verdict) = self.decide()
                {
                    self.verdict = verdict;
                    player.stop.store(true, Ordering::SeqCst);
                }
                if outcome.is_ok() {
                    outcome = self.save("pairs");
                    if outcome.is_err() {
                        player.stop.store(true, Ordering::SeqCst);
                    }
                }
            }
            outcome
        })
    }

    fn record(&mut self, record: &Value) -> Result<(), String> {
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.file("pairs.jsonl"))
            .and_then(|mut file| file.write_all(format!("{record}\n").as_bytes()))
            .map_err(|e| format!("pairs.jsonl: {e}"))?;
        self.tally.add(record)
    }
}

/// Everything that must be unchanged for a resumed run.
fn conditions(options: &Options) -> io::Result<Value> {
    let identities = |list: &[String]| -> io::Result<Vec<String>> {
        list.iter().map(|option| option_identity(option)).collect()
    };
    let mut value = json!({
        "engine1_sha256": file_sha256(&options.engine1)?,
        "engine2_sha256": file_sha256(&options.engine2)?,
        "match_binary_sha256": file_sha256(&options.match_binary)?,
        "positions_sha256": file_sha256(&options.positions)?,
        "options1": identities(&options.options1)?,
        "options2": identities(&options.options2)?,
        "byoyomi": options.byoyomi,
        "time": options.time,
        "inc": options.time.map(|_| options.inc),
        "sprt": options.sprt.map(|sprt| [sprt.elo0, sprt.elo1]),
        "alpha": options.alpha,
        "beta": options.beta,
        "pairs_limit": options.pairs,
        "only": options.only,
        "max_moves": options.max_moves,
        "max_errors": options.max_errors,
        "concurrency": options.concurrency,
        "host": host_identity(),
    });
    if options.archive {
        value["pair_artifacts"] = "zip-records-v1".into();
    }
    Ok(value)
}

/// Plays single pairs from several threads.
struct Player<'a> {
    options: &'a Options,
    positions: Vec<String>,
    stop: AtomicBool,
    archive: Mutex<()>,
}

impl Player<'_> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    fn play(&self, pair: u64) -> io::Result<Value> {
        let directory = self
            .options
            .out_dir
            .join("pairs")
            .join(format!("{pair:06}"));
        fs::create_dir_all(&directory)?;
        let mut record = self.play_in(pair, &directory)?;
        if self.options.archive {
            let bytes = zip(&directory)?;
            {
                let _guard = self.archive.lock();
                let mut file = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(self.options.out_dir.join("pairs.zipdata"))?;
                let offset = file.seek(SeekFrom::End(0))?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                record["archive"] = json!({
                    "offset": offset,
                    "length": bytes.len(),
                    "sha256": hex(&Sha256::digest(&bytes)),
                });
            }
            fs::remove_dir_all(&directory)?;
        }
        Ok(record)
    }

    fn command(&self, directory: &Path) -> Command {
        let options = self.options;
        let mut command = Command::new(&options.match_binary);
        command
            .arg("--engine1")
            .arg(&options.engine1)
            .arg("--engine2")
            .arg(&options.engine2)
            .arg("--positions")
            .arg(directory.join("position.sfen"))
            .args(["--games-per-position", "2", "--max-moves"])
            .arg(options.max_moves.to_string())
            .arg("--json")
            .arg(directory.join("result.json"))
            .arg("--output")
            .arg(directory.join("kifu"));
        if let Some(time) = options.time {
            command.args([
                "--time",
                &time.to_string(),
                "--inc",
                &options.inc.to_string(),
            ]);
        }
        if let Some(byoyomi) = options.byoyomi {
            command.args(["--byoyomi", &byoyomi.to_string()]);
        }
        for option in &options.options1 {
            command.args(["--engine-option1", option]);
        }
        for option in &options.options2 {
            command.args(["--engine-option2", option]);
        }
        command
    }

    fn play_in(&self, pair: u64, directory: &Path) -> io::Result<Value> {
        let position = (pair % self.positions.len() as u64) as usize;
        let mut record = json!({"pair": pair, "position_index": position});
        let result = directory.join("result.json");
        if result.exists() {
            fs::remove_file(&result)?;
        }
        fs::write(
            directory.join("position.sfen"),
            format!("{}\n", self.positions[position]),
        )?;
        let log = File::create(directory.join("runner.log"))?;
        let mut child = self
            .command(directory)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()?;
        // The runner's engines quit when their input closes with it.
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if self.stopped() {
                child.kill()?;
                break child.wait()?;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        if self.stopped() && !status.success() {
            record["error"] = "cancelled".into();
            return Ok(record);
        }
        let code = status
            .code()
            .map_or_else(|| "signal".to_owned(), |code| code.to_string());
        let summary: Value = match fs::read(&result)
            .map_err(|e| e.to_string())
            .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
        {
            Ok(summary) => summary,
            Err(e) => {
                record["error"] = format!("exit {code}; unreadable result: {e}").into();
                return Ok(record);
            }
        };
        if let Some(problem) = pair_problem(&summary) {
            record["error"] = problem.into();
        } else if !status.success() {
            record["error"] = format!("exit {code}").into();
        } else {
            let count = |key: &str| summary[key].as_u64().unwrap_or(0);
            let points = 2 * count("engine1_wins") + count("draws");
            for key in ["engine1_wins", "draws", "engine2_wins"] {
                record[key] = summary[key].clone();
            }
            record["pair_score"] = (points as f64 / 2.0).into();
            record["outcome"] = match points {
                0 | 1 => "loss",
                2 => "draw",
                _ => "win",
            }
            .into();
        }
        Ok(record)
    }
}

/// Why a pair's result cannot be counted.
fn pair_problem(summary: &Value) -> Option<String> {
    let empty = |value: &Value| match value {
        Value::Null => true,
        Value::Array(list) => list.is_empty(),
        other => other == &json!(0),
    };
    if summary["status"] != "complete" {
        return Some(format!("runner status {}", summary["status"]));
    }
    let counts: Option<u64> = ["engine1_wins", "draws", "engine2_wins"]
        .iter()
        .map(|key| summary[*key].as_u64())
        .sum();
    if summary["games"] != 2 || counts != Some(2) {
        return Some(format!("expected 2 games, got {}", summary["games"]));
    }
    (!empty(&summary["invalid_games"]))
        .then(|| format!("invalid games: {}", summary["invalid_games"]))
}

/// Runs the subcommand and returns the exit status: 0 for a verdict or a
/// finished match, 1 after too many failed pairs, 2 for an error.
pub(crate) fn run_pairs(arguments: &[String]) -> i32 {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return 0;
    }
    let verdict = parse(arguments).and_then(|options| {
        let mut run = Run::new(&options)?;
        if options.resume {
            run.restore()?;
        }
        run.play()
    });
    match verdict {
        Ok(verdict) => i32::from(verdict == "aborted_errors"),
        Err(error) => {
            eprintln!("error: {error}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(list: &[&str]) -> Vec<String> {
        list.iter().map(|&text| text.to_owned()).collect()
    }

    #[test]
    fn options_merge_in_order_and_usi_hash_replaces_the_default_hash() {
        let merge =
            |own: &[&str], both: &[&str]| merge_options(&strings(own), &strings(both)).unwrap();
        assert_eq!(
            merge(&["Hash=256", "EvalFile=/a"], &["FV_SCALE=24", "Hash=128"]),
            ["Threads=1", "FV_SCALE=24", "Hash=256", "EvalFile=/a"]
        );
        assert_eq!(merge(&["USI_Hash=64"], &[]), ["Threads=1", "USI_Hash=64"]);
        assert!(merge(&["USI_Hash=64", "Hash=32"], &[]).contains(&"Hash=32".to_owned()));
        assert!(merge_options(&strings(&["Threads"]), &[]).is_err());
    }

    #[test]
    fn broken_pairs_are_not_counted() {
        let good = json!({
            "status": "complete", "games": 2, "invalid_games": [],
            "engine1_wins": 1, "draws": 1, "engine2_wins": 0,
        });
        assert_eq!(pair_problem(&good), None);
        for (key, value, message) in [
            ("status", json!("running"), "status"),
            ("games", json!(1), "2 games"),
            ("draws", json!(0), "2 games"),
            ("invalid_games", json!(["g1"]), "invalid"),
        ] {
            let mut bad = good.clone();
            bad[key] = value;
            assert!(pair_problem(&bad).unwrap().contains(message));
        }
    }

    #[test]
    fn dates_and_checksums_match_known_values() {
        assert_eq!(civil_date(0), (1970, 1, 1));
        assert_eq!(civil_date(11_016), (2000, 2, 29));
        assert_eq!(civil_date(20_820), (2027, 1, 2));
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
