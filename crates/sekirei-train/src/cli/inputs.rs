use crate::*;

/// Number of plies retained in a CSA validation grouping key.  Initial SFEN
/// alone is too coarse for ordinary CSA archives: nearly every game starts
/// from `startpos`, which would put the entire corpus on one split side.  The
/// early move prefix keeps identical opening lines together without making a
/// useful hold-out impossible.
pub(crate) const VALIDATION_OPENING_PLIES: usize = 12;

/// Stable, opening-aware validation key for a CSA game.  A custom initial
/// position remains part of the key; the first `VALIDATION_OPENING_PLIES`
/// legal moves then distinguish standard-start games by their opening line.
/// This is deliberately a grouping key, not a position label: later
/// transpositions can still occur and must not be interpreted as independent
/// external test evidence.
pub(crate) fn game_validation_key(game: &CsaGame) -> String {
    let mut key = board_to_sfen(&game.initial_board);
    for mv in game.moves.iter().take(VALIDATION_OPENING_PLIES) {
        key.push('\0');
        key.push_str(&move_to_usi(*mv));
    }
    key
}

/// Partitions CSA games by an opening-aware validation key. All games with an
/// identical initial position and early move sequence land on the same side,
/// so the validation set cannot inherit an exact opening line from training.
pub(crate) fn split_games_by_validation_key(
    validation_keys: &[String],
    validation_ratio: f32,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let split_threshold = (validation_ratio.clamp(0.0, 1.0) * 1000.0) as u64;
    (0..validation_keys.len())
        .partition(|&i| positions::sfen_hash(&validation_keys[i], seed) % 1000 >= split_threshold)
}

pub(crate) fn collect_csa_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_csa_recursive(dir, &mut files);
    files.sort();
    files
}

pub(crate) fn collect_csa_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_csa_recursive(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("csa") {
                out.push(path);
            }
        }
    }
}

pub(crate) struct LoadedPositionInputs {
    pub(crate) train: PositionDataset,
    pub(crate) validation: Option<PositionDataset>,
    pub(crate) train_sha256: String,
    pub(crate) validation_sha256: Option<String>,
}

pub(crate) fn position_result<T>(result: Result<T, String>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("error: {error}");
        std::process::exit(1);
    })
}

pub(crate) fn resolved_artifact_path(path: &Path) -> Result<PathBuf, String> {
    if let Ok(resolved) = path.canonicalize() {
        return Ok(resolved);
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(path)
    };
    // Resolve every existing prefix before processing `..`: a symlink's
    // physical parent may differ from its lexical parent. Missing suffixes
    // still need normalization because create_dir_all can make a path such
    // as `new/../input.jsonl` writable after this read-only alias check.
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                resolved.pop();
            }
            std::path::Component::Normal(name) => {
                resolved.push(name);
                match resolved.canonicalize() {
                    Ok(existing) => resolved = existing,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        if fs::symlink_metadata(&resolved)
                            .is_ok_and(|metadata| metadata.file_type().is_symlink())
                        {
                            return Err(format!(
                                "cannot resolve dangling artifact symlink {resolved:?}"
                            ));
                        }
                    }
                    Err(error) => {
                        return Err(format!(
                            "cannot resolve artifact path {resolved:?}: {error}"
                        ));
                    }
                }
            }
            prefix_or_root => resolved.push(prefix_or_root.as_os_str()),
        }
    }
    Ok(resolved)
}

pub(crate) fn paths_alias(left: &Path, right: &Path) -> Result<bool, String> {
    if resolved_artifact_path(left)? == resolved_artifact_path(right)? {
        return Ok(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (fs::metadata(left), fs::metadata(right))
            && a.dev() == b.dev()
            && a.ino() == b.ino()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn positions_manifest_path(args: &Args) -> PathBuf {
    args.positions_manifest
        .clone()
        .unwrap_or_else(|| args.output.with_extension("positions-manifest.json"))
}

pub(crate) fn validate_positions_manifest_path(
    args: &Args,
    destination: &Path,
) -> Result<(), String> {
    let paths = [
        args.positions_path.as_deref(),
        args.validation_positions_path.as_deref(),
        args.diagnostic_manifest.as_deref(),
        args.teacher_weights.as_deref(),
        args.init_weights.as_deref(),
        args.scored_path.as_deref(),
        args.teacher_cache_path.as_deref(),
        args.resume_checkpoint.as_deref(),
        args.resume_adam.as_deref(),
        args.diagnostic_shadow_trace_probe_set.as_deref(),
        args.export.as_deref(),
        args.build_book.as_deref(),
        Some(args.output.as_path()),
    ];
    validate_positions_manifest_destination(
        destination,
        &paths,
        &args.output,
        &[
            args.teacher_weights.as_deref(),
            args.init_weights.as_deref(),
        ],
        args.checkpoint_dir.as_deref(),
        args.epochs,
    )
}

pub(crate) fn validate_positions_manifest_destination(
    destination: &Path,
    inputs_and_outputs: &[Option<&Path>],
    output: &Path,
    source_weights: &[Option<&Path>],
    checkpoint_dir: Option<&Path>,
    epochs: usize,
) -> Result<(), String> {
    let best_output = output.with_extension("best.bin");
    let mut companions = vec![
        output.with_extension("resume.json"),
        output.with_extension("meta.json"),
        best_output.with_extension("meta.json"),
        best_output,
    ];
    // Audit-only bypasses evaluator initialization, but must still preserve
    // the mode/hash sidecars required to use those input weights later.
    companions.extend(
        source_weights
            .iter()
            .flatten()
            .map(|weights| weights.with_extension("meta.json")),
    );
    for source in inputs_and_outputs
        .iter()
        .flatten()
        .copied()
        .chain(companions.iter().map(PathBuf::as_path))
    {
        if paths_alias(destination, source)? {
            return Err(format!(
                "positions manifest {destination:?} aliases an input or another output {source:?}"
            ));
        }
    }
    let checkpoint_dir =
        checkpoint_dir.unwrap_or_else(|| output.parent().unwrap_or(Path::new(".")));
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("weights");
    let resolved_destination = resolved_artifact_path(destination)?;
    if let Some(name) = resolved_destination.file_name().and_then(|n| n.to_str())
        && let Some(tail) = name.strip_prefix(&format!("{stem}.epoch"))
    {
        let epoch = tail.split('.').next().and_then(|n| n.parse::<usize>().ok());
        if epoch.is_some_and(|e| e > 0 && e <= epochs)
            && paths_alias(destination, &checkpoint_dir.join(name))?
        {
            return Err("positions manifest aliases an epoch artifact".to_string());
        }
    }
    Ok(())
}

pub(crate) fn load_position_inputs(args: &Args) -> Result<LoadedPositionInputs, String> {
    let train_path = args
        .positions_path
        .as_deref()
        .ok_or("--positions is required")?;
    let manifest_path = positions_manifest_path(args);
    validate_positions_manifest_path(args, &manifest_path)?;
    let started = Instant::now();
    let (train, train_report) =
        PositionDataset::load(train_path, args.strict_positions, args.positions_storage)?;
    verify_expected_sha256(
        "positions",
        args.positions_sha256.as_deref(),
        &train_report.sha256,
    )?;
    let (validation, validation_report) = if let Some(path) = &args.validation_positions_path {
        let (dataset, report) =
            PositionDataset::load(path, args.strict_positions, args.positions_storage)?;
        verify_expected_sha256(
            "validation positions",
            args.validation_positions_sha256.as_deref(),
            &report.sha256,
        )?;
        (Some(dataset), Some(report))
    } else {
        (None, None)
    };
    let elapsed = started.elapsed().as_secs_f64();
    let document = serde_json::json!({
        "schema": "sekirei.positions-ingest.v1",
        "complete": true,
        "storage": args.positions_storage.as_str(),
        "strict": args.strict_positions,
        "ingest_seconds": elapsed,
        "train": { "path": train_path, "report": &train_report },
        "validation": validation_report.as_ref().map(|report| serde_json::json!({
            "path": args.validation_positions_path, "report": report,
        })),
        "counts_scope": "before source cap, split, teacher-cache selection and training filters",
        "offset_unit": "zero-based byte offset in decoded JSONL stream",
        "input_hash_scope": "physical file bytes before decompression",
        "decoded_hash_scope": "exact decoded JSONL bytes including original line endings",
        "row_hash_scope": "exact decoded row bytes including original line ending",
        "memory_scope": "disk mode retains row offsets; shuffle indices and teacher caches remain proportional to dataset size",
    });
    // Only publish after both inputs reach EOF, callback writes succeed, and
    // requested content hashes match. A failed read cannot publish a complete report.
    if let Some(parent) = manifest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create audit directory {parent:?}: {e}"))?;
    }
    let bytes = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
    write_atomic(&manifest_path, &bytes)
        .map_err(|e| format!("cannot save positions manifest {manifest_path:?}: {e}"))?;
    eprintln!(
        "positions: accepted={} skipped={} bytes={} storage={} ingest={elapsed:.3}s manifest={manifest_path:?}",
        train_report.accepted,
        train_report.skipped,
        train_report.input_bytes,
        args.positions_storage.as_str()
    );
    Ok(LoadedPositionInputs {
        train,
        validation,
        train_sha256: train_report.sha256,
        validation_sha256: validation_report.map(|report| report.sha256),
    })
}

// ---- Main ----
