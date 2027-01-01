//! Command line of `sekirei-lab`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::plan::{Kind, Plan, shell_line};
use crate::run::{Judgement, Run, State, read};
use crate::store::{Saved, Store, write_atomic};
use crate::{Error, at, guard, plan};

const USAGE: &str = "usage: sekirei-lab [--root DIR] <command>

  init                              make the ledger (writes under --root and the settings file)
  import-match RUN_DIR [--topic T]  record a runner's directory (never writes to RUN_DIR)
  list [--topic T] [--state S] [--json]
  show ID [--json]
  report ID                         write report.md and result.json again
  verify ID                         re-read the run's records and check them again
  plan-match --kind K --candidate BIN --baseline BIN --eval NNUE
             [--eval-baseline NNUE] --out DIR
                                    print the standard match command; runs nothing
  run-match  (same options)         run it, then import the result
  resume ID [--run] [--match-binary BIN]
                                    print the command that continues a cut-off run
                                    (--run: run it)

K is strength, non-regression or weights. run-match and resume --run take
--repo DIR (default: the current directory) and refuse to start while another
match, training or data generation runs, or with little disk space.

The root comes from --root, SEKIREI_LAB_ROOT, or the last `init`.
Exit codes: 0 done; 1 the records are invalid or were refused; 2 usage or I/O error.";

/// What the command line takes from its surroundings.
#[derive(Debug, Clone, Default)]
pub struct Env {
    /// `SEKIREI_LAB_ROOT`.
    pub root: Option<PathBuf>,
    /// The file `init` remembers the root in.
    pub settings: Option<PathBuf>,
    /// Directory relative paths in records are taken from.
    pub cwd: PathBuf,
    /// The machine-wide lock for heavy jobs.
    pub heavy_lock: PathBuf,
    /// The process list, when not read from the system (for tests).
    pub processes: Option<String>,
    /// Free disk space in KiB, when not read from the system (for tests).
    pub free_kib: Option<u64>,
}

impl Env {
    /// Reads the process's environment.
    pub fn from_process() -> Self {
        let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
        let config = var("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".config")));
        Self {
            root: var("SEKIREI_LAB_ROOT").map(PathBuf::from),
            settings: config.map(|c| c.join("sekirei-lab/root")),
            cwd: std::env::current_dir().unwrap_or_default(),
            heavy_lock: std::env::temp_dir().join("sekirei-lab-heavy.lock"),
            processes: None,
            free_kib: None,
        }
    }
}

/// Runs one command and returns its exit code.
pub fn run(args: &[String], env: &Env, out: &mut dyn Write) -> u8 {
    match command(args, env, out) {
        Ok(code) => code,
        Err(e) => {
            // Nothing useful can be done if the output is gone.
            let _ = writeln!(out, "error: {e}");
            2
        }
    }
}

struct Args {
    positional: Vec<String>,
    root: Option<String>,
    topic: Option<String>,
    state: Option<String>,
    json: bool,
    run: bool,
    options: std::collections::BTreeMap<&'static str, String>,
}

const MATCH_OPTIONS: [&str; 8] = [
    "--kind",
    "--candidate",
    "--baseline",
    "--eval",
    "--eval-baseline",
    "--out",
    "--repo",
    "--match-binary",
];

fn parse(args: &[String]) -> Result<Args, Error> {
    let mut parsed = Args {
        positional: Vec::new(),
        root: None,
        topic: None,
        state: None,
        json: false,
        run: false,
        options: Default::default(),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--root" => &mut parsed.root,
            "--topic" => &mut parsed.topic,
            "--state" => &mut parsed.state,
            "--run" => {
                parsed.run = true;
                continue;
            }
            "--json" => {
                parsed.json = true;
                continue;
            }
            flag if flag.starts_with("--") => {
                if let Some(name) = MATCH_OPTIONS.iter().find(|name| **name == flag) {
                    let value = args
                        .next()
                        .ok_or_else(|| Error::new(format!("{arg} needs a value")))?;
                    parsed.options.insert(name, value.clone());
                    continue;
                }
                return Err(Error::new(format!("unknown option {flag}\n{USAGE}")));
            }
            _ => {
                parsed.positional.push(arg.clone());
                continue;
            }
        };
        let value = args
            .next()
            .ok_or_else(|| Error::new(format!("{arg} needs a value")))?;
        *slot = Some(value.clone());
    }
    Ok(parsed)
}

fn root(args: &Args, env: &Env) -> Result<PathBuf, Error> {
    if let Some(root) = &args.root {
        return Ok(env.cwd.join(root));
    }
    if let Some(root) = &env.root {
        return Ok(root.clone());
    }
    env.settings
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|text| PathBuf::from(text.trim_end_matches('\n')))
        .ok_or_else(|| Error::new("no ledger yet: run `sekirei-lab --root DIR init`"))
}

fn written(result: std::io::Result<()>) -> Result<(), Error> {
    result.map_err(|e| Error::new(format!("cannot write output: {e}")))
}

fn command(args: &[String], env: &Env, out: &mut dyn Write) -> Result<u8, Error> {
    let args = parse(args)?;
    let words: Vec<&str> = args.positional.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["init"] => init(&args, env, out),
        ["import-match", dir] => import(&args, env, dir, out),
        ["list"] => list(&args, env, out),
        ["show", id] => {
            let run = Store::open(&root(&args, env)?)?.load(id)?;
            let text = if args.json {
                format!("{}\n", serde_json::json!(run))
            } else {
                crate::report::markdown(&run)
            };
            written(out.write_all(text.as_bytes()))?;
            Ok(0)
        }
        ["report", id] => {
            let path = Store::open(&root(&args, env)?)?.rewrite(id)?;
            written(writeln!(out, "{}", path.display()))?;
            Ok(0)
        }
        ["verify", id] => verify(&args, env, id, out),
        ["plan-match"] => {
            let command = plan::new_match(&plan_of(&args, env)?, &repo(&args, env))?;
            written(writeln!(out, "{}", shell_line(&command)))?;
            Ok(0)
        }
        ["run-match"] => run_match(&args, env, out),
        ["resume", id] => resume(&args, env, id, out),
        _ => Err(Error::new(USAGE)),
    }
}

fn repo(args: &Args, env: &Env) -> PathBuf {
    match args.options.get("--repo") {
        Some(dir) => env.cwd.join(dir),
        None => env.cwd.clone(),
    }
}

fn plan_of(args: &Args, env: &Env) -> Result<Plan, Error> {
    let get = |name: &str| {
        args.options
            .get(name)
            .ok_or_else(|| Error::new(format!("{name} is required\n{USAGE}")))
    };
    let path = |name| get(name).map(|value| env.cwd.join(value));
    Ok(Plan {
        kind: Kind::parse(get("--kind")?)?,
        candidate: path("--candidate")?,
        baseline: path("--baseline")?,
        eval: path("--eval")?,
        eval_baseline: args
            .options
            .get("--eval-baseline")
            .map(|value| env.cwd.join(value)),
        out_dir: path("--out")?,
    })
}

fn verify(args: &Args, env: &Env, id: &str, out: &mut dyn Write) -> Result<u8, Error> {
    let old = Store::open(&root(args, env)?)?.load(id)?;
    let now = read(&old.source, &old.topic, &env.cwd)?;
    let same = now.summary_sha256 == old.summary_sha256 && now.pairs_sha256 == old.pairs_sha256;
    written(writeln!(
        out,
        "{} pairs {} judgement {} records {}",
        now.id,
        now.pairs,
        now.judgement,
        if same {
            "unchanged"
        } else {
            "changed since import"
        }
    ))?;
    for note in &now.notes {
        written(writeln!(out, "{note}"))?;
    }
    let bad = now.judgement == Judgement::Invalid || (old.is_final() && !same);
    Ok(u8::from(bad))
}

/// Checks that a heavy job may start here, and holds the lock while it runs.
fn admit(env: &Env, out_dir: &Path) -> Result<std::fs::File, Error> {
    let lock = guard::lock(&env.heavy_lock, "another heavy sekirei-lab job is running")?;
    let processes = match &env.processes {
        Some(list) => list.clone(),
        None => guard::processes()?,
    };
    if let Some(line) = guard::busy(&processes) {
        return Err(Error::new(format!(
            "the machine is busy, not starting: {line}"
        )));
    }
    let free = match env.free_kib {
        Some(free) => free,
        None => guard::disk_free(out_dir)?,
    };
    if free < guard::MIN_FREE_KIB {
        return Err(Error::new(format!(
            "only {} MiB free, need {} MiB; not starting",
            free / 1024,
            guard::MIN_FREE_KIB / 1024
        )));
    }
    Ok(lock)
}

/// Runs the runner and records what it left. Its exit code alone never decides.
fn execute(
    store: &Store,
    command: &[String],
    cwd: &Path,
    out_dir: &Path,
    topic: &str,
    out: &mut dyn Write,
) -> Result<u8, Error> {
    let status = Command::new("python3")
        .args(command)
        .current_dir(cwd)
        .status()
        .map_err(|e| Error::new(format!("cannot run python3: {e}")))?;
    if !out_dir.join("summary.json").is_file() {
        return Err(Error::new(format!(
            "the runner left no summary.json ({status}); nothing was recorded"
        )));
    }
    let source = out_dir.canonicalize().map_err(at(out_dir))?;
    let run = read(&source, topic, cwd)?;
    store.save(&run)?;
    written(writeln!(
        out,
        "{} state {} judgement {} pairs {}",
        run.id, run.state, run.judgement, run.pairs
    ))?;
    let failure_expected = matches!(run.state, State::Interrupted | State::Failed);
    if status.success() == failure_expected || run.state == State::Running {
        written(writeln!(
            out,
            "the runner's exit ({status}) does not fit its records; treat the run as unchecked"
        ))?;
        return Ok(1);
    }
    Ok(u8::from(
        failure_expected || run.judgement == Judgement::Invalid,
    ))
}

fn run_match(args: &Args, env: &Env, out: &mut dyn Write) -> Result<u8, Error> {
    let store = Store::open(&root(args, env)?)?;
    let plan = plan_of(args, env)?;
    let repo = repo(args, env);
    let command = plan::new_match(&plan, &repo)?;
    let _lock = admit(env, &plan.out_dir)?;
    written(writeln!(out, "{}", shell_line(&command)))?;
    let topic = args.topic.as_deref().unwrap_or("unspecified");
    execute(&store, &command, &repo, &plan.out_dir, topic, out)
}

fn resume(args: &Args, env: &Env, id: &str, out: &mut dyn Write) -> Result<u8, Error> {
    let store = Store::open(&root(args, env)?)?;
    let old = store.load(id)?;
    // The records may have moved on since the import.
    let now = read(&old.source, &old.topic, &env.cwd)?;
    if now.id != old.id {
        return Err(Error::new(format!(
            "{} now holds a different test",
            old.source.display()
        )));
    }
    let path = old.source.join("summary.json");
    let summary = std::fs::read(&path).map_err(at(&path))?;
    let summary = serde_json::from_str(&crate::run::summary_text(&summary))
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    let repo = repo(args, env);
    let binary = match args.options.get("--match-binary") {
        Some(binary) => env.cwd.join(binary),
        None => repo.join("target/release/sekirei-match"),
    };
    let command = match plan::resume(&now, &summary, &repo, &binary) {
        Ok(command) => command,
        Err(e) => {
            written(writeln!(out, "refused: {e}"))?;
            return Ok(1);
        }
    };
    if !args.run {
        written(writeln!(out, "{}", shell_line(&command)))?;
        written(writeln!(
            out,
            "Run it from {} once no other match, training or generation is running.",
            env.cwd.display()
        ))?;
        return Ok(0);
    }
    let _lock = admit(env, &old.source)?;
    // Relative paths in the summary are relative to where the run was started.
    execute(&store, &command, &env.cwd, &old.source, &old.topic, out)
}

fn init(args: &Args, env: &Env, out: &mut dyn Write) -> Result<u8, Error> {
    let store = root(args, env)?;
    Store::init(&store)?;
    let store = store.canonicalize().map_err(at(&store))?;
    if let Some(settings) = &env.settings {
        if let Some(parent) = settings.parent() {
            std::fs::create_dir_all(parent).map_err(at(parent))?;
        }
        write_atomic(settings, format!("{}\n", store.display()).as_bytes())?;
    }
    written(writeln!(out, "ledger ready at {}", store.display()))?;
    Ok(0)
}

fn import(args: &Args, env: &Env, dir: &str, out: &mut dyn Write) -> Result<u8, Error> {
    let store = Store::open(&root(args, env)?)?;
    let source = env.cwd.join(dir);
    let source = source.canonicalize().map_err(at(&source))?;
    let topic = args.topic.as_deref().unwrap_or("unspecified");
    let run = read(&source, topic, &env.cwd)?;
    let saved = match store.save(&run) {
        Ok(saved) => saved,
        // A refusal to replace a finished run is not a usage or I/O error.
        Err(e) if e.0.contains("is finished") => {
            written(writeln!(out, "refused: {e}"))?;
            return Ok(1);
        }
        Err(e) => return Err(e),
    };
    let what = match saved {
        Saved::Added => "added",
        Saved::Updated => "updated",
        Saved::Unchanged => "unchanged",
    };
    written(writeln!(
        out,
        "{what} {} state {} judgement {} pairs {}",
        run.id, run.state, run.judgement, run.pairs
    ))?;
    Ok(u8::from(run.judgement == Judgement::Invalid))
}

fn list(args: &Args, env: &Env, out: &mut dyn Write) -> Result<u8, Error> {
    let store = Store::open(&root(args, env)?)?;
    let runs: Vec<Run> = store
        .list()?
        .into_iter()
        .filter(|r| args.topic.as_ref().is_none_or(|t| &r.topic == t))
        .filter(|r| {
            args.state
                .as_ref()
                .is_none_or(|s| &r.state.to_string() == s)
        })
        .collect();
    if args.json {
        written(writeln!(out, "{}", serde_json::json!(runs)))?;
        return Ok(0);
    }
    written(writeln!(out, "id state judgement pairs topic"))?;
    for r in runs {
        written(writeln!(
            out,
            "{} {} {} {} {}",
            r.id, r.state, r.judgement, r.pairs, r.topic
        ))?;
    }
    Ok(0)
}
