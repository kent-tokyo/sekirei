//! Command line of `sekirei-lab`.

use std::io::Write;
use std::path::PathBuf;

use crate::run::{Judgement, Run, read};
use crate::store::{Saved, Store, write_atomic};
use crate::{Error, at};

const USAGE: &str = "usage: sekirei-lab [--root DIR] <command>

  init                              make the ledger (writes under --root and the settings file)
  import-match RUN_DIR [--topic T]  record a runner's directory (never writes to RUN_DIR)
  list [--topic T] [--state S] [--json]
  show ID [--json]
  report ID                         write report.md and result.json again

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
}

fn parse(args: &[String]) -> Result<Args, Error> {
    let mut parsed = Args {
        positional: Vec::new(),
        root: None,
        topic: None,
        state: None,
        json: false,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--root" => &mut parsed.root,
            "--topic" => &mut parsed.topic,
            "--state" => &mut parsed.state,
            "--json" => {
                parsed.json = true;
                continue;
            }
            flag if flag.starts_with("--") => {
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
        _ => Err(Error::new(USAGE)),
    }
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
