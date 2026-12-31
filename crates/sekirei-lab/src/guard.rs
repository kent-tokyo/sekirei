//! One heavy job at a time: a machine-wide lock, a look at the process list
//! for work started outside the lab, and free disk space. It only reads; it
//! never signals another process.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use crate::{Error, at};

/// Programs whose presence means the machine is busy.
const HEAVY: [&str; 4] = [
    "run_parallel_sprt.py",
    "sekirei-match",
    "train_halfkp.py",
    "gensfen",
];

/// Smallest free space a match is started with.
pub const MIN_FREE_KIB: u64 = 2 * 1024 * 1024;

/// The process list, one command line per line.
pub fn processes() -> Result<String, Error> {
    let output = Command::new("ps")
        .args(["-Ao", "args="])
        .output()
        .map_err(|e| Error::new(format!("cannot list processes: {e}")))?;
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The first line that runs a heavy program. A program counts when it is the
/// command or a script the command runs, not when a shell only mentions it.
pub fn busy(processes: &str) -> Option<&str> {
    processes.lines().find(|line| {
        line.split_whitespace().take(2).any(|word| {
            let name = word.rsplit('/').next().unwrap_or(word);
            HEAVY.contains(&name)
        })
    })
}

/// Free KiB from `df -Pk` output.
pub fn free_kib(df: &str) -> Option<u64> {
    df.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()
}

/// Free KiB on the file system holding `path`.
pub fn disk_free(path: &Path) -> Result<u64, Error> {
    let existing = path
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or(Path::new("."));
    let output = Command::new("df")
        .arg("-Pk")
        .arg(existing)
        .output()
        .map_err(|e| Error::new(format!("cannot run df: {e}")))?;
    free_kib(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| Error::new(format!("cannot read free space of {}", existing.display())))
}

/// Takes a lock file. It is released when the returned file is dropped or the
/// process dies.
///
/// It waits up to a second: a child process being started holds a copy of
/// every descriptor until it has replaced itself, so a lock just released can
/// look taken for a moment.
pub fn lock(path: &Path, holder: &str) -> Result<File, Error> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(at(path))?;
    let mut tries = 50;
    while let Err(e) = file.try_lock() {
        tries -= 1;
        if tries == 0 {
            return Err(Error::new(format!("{holder}: {e}")));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(file)
}
