use crate::*;

/// Reads `git rev-parse HEAD` once at trainer startup. `None` if git
/// isn't available or this isn't a git checkout -- metadata should
/// degrade gracefully, not fail the whole run over a missing commit hash.
pub(crate) fn git_commit_hash() -> Option<String> {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
}

/// Cheap dataset fingerprint: hashes each file's path and size, not its
/// contents -- fine for noticing "this run used a different dataset than
/// that one," not meant to detect a byte-for-byte content change (reading
/// every CSA file's contents just to fingerprint it would cost as much as
/// parsing the dataset a second time). Reuses `positions::sfen_hash`'s
/// FNV-1a as a general string hash rather than writing a second hash
/// algorithm for the same purpose.
pub(crate) fn dataset_hash(paths: &[PathBuf]) -> u64 {
    let mut sorted: Vec<&PathBuf> = paths.iter().collect();
    sorted.sort();
    let joined: String = sorted
        .iter()
        .map(|p| {
            let len = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            format!("{}:{}\0", p.display(), len)
        })
        .collect();
    positions::sfen_hash(&joined, 0)
}

pub(crate) fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| format!("cannot read {path:?}: {error}"))?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| format!("cannot hash {path:?}: {error}"))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub(crate) fn corpus_sha256(paths: &[PathBuf]) -> Result<String, String> {
    let mut members = Vec::with_capacity(paths.len());
    for path in paths {
        let size = fs::metadata(path)
            .map_err(|error| format!("cannot stat {path:?}: {error}"))?
            .len();
        members.push((file_sha256(path)?, size));
    }
    members.sort();
    let mut digest = Sha256::new();
    digest.update(b"sekirei-corpus-sha256-v1\0");
    for (member, size) in members {
        digest.update(size.to_le_bytes());
        digest.update(member.as_bytes());
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[derive(Serialize)]
pub(crate) struct OpeningBookManifest<'a> {
    pub(crate) schema: &'static str,
    pub(crate) sekirei_version: &'static str,
    pub(crate) source_commit: Option<&'a str>,
    pub(crate) book_library: &'static str,
    pub(crate) book_library_version: &'static str,
    pub(crate) input_corpus: OpeningBookCorpus<'a>,
    pub(crate) adapter: OpeningBookAdapter,
    pub(crate) effective_parameters: OpeningBookParameters<'a>,
    pub(crate) build_config: &'a sekirei_book::BuildConfig,
    pub(crate) build_config_fingerprint: u64,
    pub(crate) observation_count: usize,
    pub(crate) retained_state_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) outcome_rejected_actions: Option<usize>,
    pub(crate) output_sha256: &'a str,
}

#[derive(Serialize)]
pub(crate) struct OpeningBookCorpus<'a> {
    pub(crate) identifier: &'a str,
    pub(crate) sha256: &'a str,
    pub(crate) source_file_count: usize,
    pub(crate) parsed_game_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) eligible_game_count: Option<usize>,
}

#[derive(Serialize)]
pub(crate) struct OpeningBookAdapter {
    pub(crate) id: &'static str,
    pub(crate) version: u32,
}

#[derive(Serialize)]
pub(crate) struct OpeningBookParameters<'a> {
    pub(crate) min_rate: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_rating_gap: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) min_outcomes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) outcome_grouping: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) outcome_ranking: Option<&'a str>,
    pub(crate) max_ply: usize,
    pub(crate) min_count: u64,
    pub(crate) output_format: &'a str,
}

pub(crate) fn verify_expected_sha256(
    label: &str,
    expected: Option<&str>,
    actual: &str,
) -> Result<(), String> {
    let Some(expected) = expected else {
        return Ok(());
    };
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "expected SHA-256 for {label} must be 64 hexadecimal characters"
        ));
    }
    if !expected.eq_ignore_ascii_case(actual) {
        return Err(format!(
            "{label} SHA-256 mismatch: expected {expected}, found {actual}"
        ));
    }
    Ok(())
}

/// Order-independent fingerprint of which positions/games landed in the
/// validation split -- wrapping-add so duplicate keys can't cancel each
/// other out the way XOR would. `dataset_hash` alone can't distinguish two
/// different splits of the same dataset (different seed or ratio); this
/// closes that gap.
pub(crate) fn split_hash(keys: impl Iterator<Item = String>) -> u64 {
    keys.fold(0u64, |acc, k| acc.wrapping_add(positions::sfen_hash(&k, 0)))
}

/// Fingerprint of a saved checkpoint's raw weight bytes -- same FNV-1a as
/// `positions::sfen_hash`, applied directly to bytes instead of a `&str`
/// since weight files aren't valid UTF-8. Re-reading the just-written file
/// doubles as a write-integrity check.
pub(crate) fn checkpoint_hash(bytes: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}
