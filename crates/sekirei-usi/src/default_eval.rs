//! Discovery of the recommended NNUE weight when no `EvalFile` is given.
//!
//! The recommended weight is a GitHub Release asset (about 64 MB, too large to
//! embed in the executable or the crates.io package). When a GUI does not set
//! `EvalFile` and no weight path is passed on the command line, the engine
//! looks for the recommended file in a few fixed places at the first `isready`
//! and loads it. If none exists, material evaluation stays active and the
//! engine says so with an `info string`.
//!
//! Search order:
//!
//! 1. `SEKIREI_EVAL_FILE`: a path is used as the only candidate; `none` or
//!    `material` disables discovery (an empty value counts as unset).
//! 2. Next to the executable: `<exe dir>/sekirei-halfkp-r8-v0.5.8.bin`, then
//!    `<exe dir>/eval/nn.bin`.
//! 3. The user data directory: `$XDG_DATA_HOME/sekirei/<file>`, else
//!    `$HOME/.local/share/sekirei/<file>`, and on Windows
//!    `%LOCALAPPDATA%\sekirei\<file>`.
//! 4. The previous recommended weight (`sekirei-halfkp-r7-v0.5.6.bin`) in the
//!    same directories, so an upgraded engine does not fall back to material
//!    evaluation before the new file is installed.
//!
//! `scripts/install_default_weights.sh` downloads, verifies and installs the
//! file into the data directory.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// File name of the recommended weight (`nn_r8`, released with v0.5.8).
pub const DEFAULT_WEIGHT_FILE: &str = "sekirei-halfkp-r8-v0.5.8.bin";
/// Previous recommended weight (`nn_r7`), used only when the current one is
/// not installed anywhere.
pub const PREVIOUS_WEIGHT_FILE: &str = "sekirei-halfkp-r7-v0.5.6.bin";
/// Environment variable that overrides or disables discovery.
pub const ENV_EVAL_FILE: &str = "SEKIREI_EVAL_FILE";

/// Outcome of the default-weight search.
#[derive(Debug, PartialEq, Eq)]
pub enum Discovery {
    /// Discovery was turned off (`SEKIREI_EVAL_FILE=none`).
    Disabled,
    /// The first existing candidate.
    Found(PathBuf),
    /// No candidate exists; the paths that were checked.
    NotFound(Vec<PathBuf>),
}

/// Returns true for the values that select material evaluation explicitly.
pub fn is_material_keyword(value: &str) -> bool {
    value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("material")
}

/// Inputs to the search, separated from the process environment for tests.
#[derive(Debug, Default)]
pub struct SearchEnv {
    pub env_eval_file: Option<OsString>,
    pub exe_dir: Option<PathBuf>,
    pub xdg_data_home: Option<OsString>,
    pub home: Option<OsString>,
    pub local_app_data: Option<OsString>,
}

impl SearchEnv {
    /// Reads the current process environment.
    pub fn from_process() -> Self {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));
        Self {
            env_eval_file: std::env::var_os(ENV_EVAL_FILE),
            exe_dir,
            xdg_data_home: std::env::var_os("XDG_DATA_HOME"),
            home: std::env::var_os("HOME"),
            local_app_data: std::env::var_os("LOCALAPPDATA"),
        }
    }
}

fn non_empty(value: &Option<OsString>) -> Option<&OsString> {
    value.as_ref().filter(|v| !v.is_empty())
}

/// Candidate paths in search order, or `None` when discovery is disabled.
pub fn candidates(env: &SearchEnv) -> Option<Vec<PathBuf>> {
    if let Some(value) = non_empty(&env.env_eval_file) {
        if value.to_str().is_some_and(is_material_keyword) {
            return None;
        }
        return Some(vec![PathBuf::from(value)]);
    }
    let mut dirs = Vec::new();
    if let Some(xdg) = non_empty(&env.xdg_data_home) {
        dirs.push(PathBuf::from(xdg).join("sekirei"));
    } else if let Some(home) = non_empty(&env.home) {
        dirs.push(PathBuf::from(home).join(".local/share/sekirei"));
    }
    if let Some(local) = non_empty(&env.local_app_data) {
        dirs.push(PathBuf::from(local).join("sekirei"));
    }
    let mut paths = Vec::new();
    if let Some(dir) = &env.exe_dir {
        paths.push(dir.join(DEFAULT_WEIGHT_FILE));
        paths.push(dir.join("eval").join("nn.bin"));
    }
    paths.extend(dirs.iter().map(|dir| dir.join(DEFAULT_WEIGHT_FILE)));
    paths.extend(
        env.exe_dir
            .iter()
            .chain(&dirs)
            .map(|dir| dir.join(PREVIOUS_WEIGHT_FILE)),
    );
    Some(paths)
}

/// Finds the first existing candidate.
pub fn discover(env: &SearchEnv) -> Discovery {
    match candidates(env) {
        None => Discovery::Disabled,
        Some(paths) => match paths.iter().find(|p| p.is_file()) {
            Some(found) => Discovery::Found(found.clone()),
            None => Discovery::NotFound(paths),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> SearchEnv {
        SearchEnv {
            env_eval_file: None,
            exe_dir: Some(PathBuf::from("/opt/sekirei/bin")),
            xdg_data_home: None,
            home: Some("/home/u".into()),
            local_app_data: None,
        }
    }

    #[test]
    fn default_order_is_exe_dir_then_data_dir() {
        assert_eq!(
            candidates(&env()).unwrap(),
            vec![
                PathBuf::from("/opt/sekirei/bin").join(DEFAULT_WEIGHT_FILE),
                PathBuf::from("/opt/sekirei/bin/eval/nn.bin"),
                PathBuf::from("/home/u/.local/share/sekirei").join(DEFAULT_WEIGHT_FILE),
                PathBuf::from("/opt/sekirei/bin").join(PREVIOUS_WEIGHT_FILE),
                PathBuf::from("/home/u/.local/share/sekirei").join(PREVIOUS_WEIGHT_FILE),
            ]
        );
    }

    #[test]
    fn xdg_data_home_replaces_home_and_local_app_data_is_added() {
        let mut e = env();
        e.xdg_data_home = Some("/data".into());
        e.local_app_data = Some("/win".into());
        let paths = candidates(&e).unwrap();
        assert_eq!(
            paths[2],
            PathBuf::from("/data/sekirei").join(DEFAULT_WEIGHT_FILE)
        );
        assert_eq!(
            paths[3],
            PathBuf::from("/win/sekirei").join(DEFAULT_WEIGHT_FILE)
        );
        assert_eq!(paths.len(), 7);
    }

    #[test]
    fn env_variable_overrides_or_disables() {
        let mut e = env();
        e.env_eval_file = Some("/w/net.bin".into());
        assert_eq!(candidates(&e).unwrap(), vec![PathBuf::from("/w/net.bin")]);
        for keyword in ["none", "NONE", "material"] {
            e.env_eval_file = Some(keyword.into());
            assert_eq!(discover(&e), Discovery::Disabled);
        }
        e.env_eval_file = Some("".into());
        assert_eq!(candidates(&e).unwrap().len(), 5);
    }

    #[test]
    fn discover_returns_first_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut e = env();
        e.exe_dir = Some(dir.path().to_path_buf());
        assert!(matches!(discover(&e), Discovery::NotFound(paths) if paths.len() == 5));
        std::fs::write(dir.path().join(PREVIOUS_WEIGHT_FILE), b"x").unwrap();
        assert_eq!(
            discover(&e),
            Discovery::Found(dir.path().join(PREVIOUS_WEIGHT_FILE))
        );
        std::fs::create_dir(dir.path().join("eval")).unwrap();
        std::fs::write(dir.path().join("eval/nn.bin"), b"x").unwrap();
        assert_eq!(
            discover(&e),
            Discovery::Found(dir.path().join("eval/nn.bin"))
        );
        std::fs::write(dir.path().join(DEFAULT_WEIGHT_FILE), b"x").unwrap();
        assert_eq!(
            discover(&e),
            Discovery::Found(dir.path().join(DEFAULT_WEIGHT_FILE))
        );
    }
}
