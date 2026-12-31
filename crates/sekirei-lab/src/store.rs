//! The ledger on disk: `runs/<id>/` under a root outside the repository.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::run::{Run, SCHEMA_VERSION};
use crate::{Error, at, report};

/// What saving a run did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Saved {
    /// A new run.
    Added,
    /// An unfinished run with newer records.
    Updated,
    /// The same records as before.
    Unchanged,
}

/// One line of `events.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    /// Counts up from 1.
    pub seq: u64,
    /// Seconds since the Unix epoch, UTC.
    pub time: u64,
    /// `imported` or `updated`.
    pub event: String,
    /// The runner's verdict and pair count at that moment.
    pub detail: String,
}

/// An opened ledger.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

/// Writes through a temporary file in the same directory, so a reader never
/// sees half a file.
pub fn write_atomic(path: &Path, contents: &[u8]) -> Result<(), Error> {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(format!(".tmp{}", std::process::id()));
    let temporary = path.with_file_name(name);
    let result = File::create(&temporary)
        .and_then(|mut file| {
            file.write_all(contents)?;
            file.sync_all()
        })
        .and_then(|()| std::fs::rename(&temporary, path));
    if result.is_err() {
        // Best effort: the error below is what matters.
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(at(path))
}

fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Store {
    /// Creates the ledger's directories. The root must be outside a Git work
    /// tree, so that cleaning a build cannot take it and it cannot be committed.
    pub fn init(root: &Path) -> Result<Self, Error> {
        std::fs::create_dir_all(root).map_err(at(root))?;
        let root = root.canonicalize().map_err(at(root))?;
        if let Some(repository) = root.ancestors().find(|p| p.join(".git").exists()) {
            return Err(Error::new(format!(
                "{} is inside the Git work tree {}; choose a directory outside it",
                root.display(),
                repository.display()
            )));
        }
        let runs = root.join("runs");
        std::fs::create_dir_all(&runs).map_err(at(&runs))?;
        Ok(Self { root })
    }

    /// Opens a ledger that `init` made.
    pub fn open(root: &Path) -> Result<Self, Error> {
        if !root.join("runs").is_dir() {
            return Err(Error::new(format!(
                "{} is not a ledger; run `sekirei-lab --root {} init`",
                root.display(),
                root.display()
            )));
        }
        Ok(Self { root: root.into() })
    }

    /// The directory of one run. Only 16 hex digits are accepted as an ID.
    pub fn run_dir(&self, id: &str) -> Result<PathBuf, Error> {
        if !valid_id(id) {
            return Err(Error::new(format!("{id:?} is not a run ID")));
        }
        Ok(self.root.join("runs").join(id))
    }

    /// Takes the ledger's lock. The system releases it if the process dies.
    fn lock(&self) -> Result<File, Error> {
        let path = self.root.join("lock");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(at(&path))?;
        file.try_lock()
            .map_err(|e| Error::new(format!("another sekirei-lab is writing: {e}")))?;
        Ok(file)
    }

    /// Reads one run.
    pub fn load(&self, id: &str) -> Result<Run, Error> {
        let path = self.run_dir(id)?.join("run.json");
        let bytes = std::fs::read(&path).map_err(at(&path))?;
        let invalid = |e: serde_json::Error| Error::new(format!("{}: {e}", path.display()));
        let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(invalid)?;
        if value["schema_version"] != SCHEMA_VERSION {
            return Err(Error::new(format!(
                "{}: format {} is not the format {SCHEMA_VERSION} this build knows; \
                 it was left as it is",
                path.display(),
                value["schema_version"]
            )));
        }
        serde_json::from_value(value).map_err(invalid)
    }

    /// Every run, ordered by ID.
    pub fn list(&self) -> Result<Vec<Run>, Error> {
        let runs = self.root.join("runs");
        let mut ids = Vec::new();
        for entry in std::fs::read_dir(&runs).map_err(at(&runs))? {
            let name = entry.map_err(at(&runs))?.file_name();
            if let Some(name) = name.to_str()
                && valid_id(name)
                && runs.join(name).join("run.json").is_file()
            {
                ids.push(name.to_owned());
            }
        }
        ids.sort();
        ids.iter().map(|id| self.load(id)).collect()
    }

    /// The history of one run. A damaged file is reported and left alone.
    pub fn events(&self, id: &str) -> Result<Vec<Event>, Error> {
        let path = self.run_dir(id)?.join("events.jsonl");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(at(&path)(e)),
        };
        let damaged = || {
            Error::new(format!(
                "{path} is damaged at its end and was not changed. To recover, copy it to \
                 {path}.damaged, then delete the broken last line of the original",
                path = path.display()
            ))
        };
        if !text.is_empty() && !text.ends_with('\n') {
            return Err(damaged());
        }
        text.lines()
            .map(|line| serde_json::from_str(line).map_err(|_| damaged()))
            .collect()
    }

    /// Records a run. A finished run is never replaced by different records.
    pub fn save(&self, run: &Run) -> Result<Saved, Error> {
        let _lock = self.lock()?;
        let dir = self.run_dir(&run.id)?;
        let saved = if dir.join("run.json").is_file() {
            let old = self.load(&run.id)?;
            if old.summary_sha256 == run.summary_sha256 && old.pairs_sha256 == run.pairs_sha256 {
                return Ok(Saved::Unchanged);
            }
            if old.is_final() {
                return Err(Error::new(format!(
                    "run {} is finished, but the records at {} are now different; \
                     the ledger was left as it is",
                    run.id,
                    run.source.display()
                )));
            }
            Saved::Updated
        } else {
            Saved::Added
        };
        std::fs::create_dir_all(&dir).map_err(at(&dir))?;
        let seq = self.events(&run.id)?.len() as u64 + 1;
        self.write_files(&dir, run)?;
        let event = Event {
            seq,
            time: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            event: if saved == Saved::Added {
                "imported".into()
            } else {
                "updated".into()
            },
            detail: format!("{} after {} pairs", run.runner_verdict, run.pairs),
        };
        let path = dir.join("events.jsonl");
        let line = format!("{}\n", serde_json::json!(event));
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| file.write_all(line.as_bytes()))
            .map_err(at(&path))?;
        Ok(saved)
    }

    fn write_files(&self, dir: &Path, run: &Run) -> Result<(), Error> {
        let json = format!("{}\n", serde_json::json!(run));
        write_atomic(&dir.join("run.json"), json.as_bytes())?;
        write_atomic(&dir.join("result.json"), json.as_bytes())?;
        write_atomic(&dir.join("report.md"), report::markdown(run).as_bytes())
    }

    /// Writes `report.md` and `result.json` again from `run.json`.
    pub fn rewrite(&self, id: &str) -> Result<PathBuf, Error> {
        let _lock = self.lock()?;
        let dir = self.run_dir(id)?;
        self.write_files(&dir, &self.load(id)?)?;
        Ok(dir.join("report.md"))
    }
}
