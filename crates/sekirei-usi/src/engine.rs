//! The state of one engine process and its handling of each USI command.

use super::*;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum PonderMiss {
    #[default]
    Idle,
    WaitingForPosition,
    Confirmed,
}

pub(crate) struct Engine {
    hash_mb: usize,
    spec_top_n: usize,
    // Mirrors the USI Threads option; zero means one Lazy SMP worker.
    threads: u32,
    search_mode: SearchMode,
    entering_king_rule: EnteringKingRule,
    searcher: Arc<SearchBackend>,
    eval_file: Option<String>,
    // Set once the default-weight search has run, or when the GUI chose
    // material evaluation with `EvalFile none`.
    default_eval_checked: bool,
    // NNUE is intentionally a process-global OnceLock.  Remember the path
    // which filled it so every `isready` barrier (including match-runner's
    // per-game barrier) is quiet and does not attempt a second load.
    loaded_eval_file: Option<String>,
    move_overhead_ms: u64,
    multi_pv: u32,
    #[cfg(feature = "opening-book")]
    use_book: bool,
    #[cfg(feature = "opening-book")]
    book_max_ply: usize,
    #[cfg(feature = "opening-book")]
    book_min_confidence: f64,
    #[cfg(feature = "opening-book")]
    book_file: String,
    #[cfg(feature = "opening-book")]
    book: Option<Book>,
    #[cfg(feature = "opening-book")]
    book_loaded_path: Option<String>,
    #[cfg(feature = "opening-book")]
    book_load_failed: bool,
    #[cfg(feature = "opening-book")]
    book_decision_logger: BookDecisionLogger,
    #[cfg(feature = "opening-book")]
    book_decision_counter: u64,
    // Current board position (updated by "position" commands)
    board: Board,
    position_history: PositionHistory,
    // Ply reached by the last "position" command's move list (0 = startpos) --
    // used only to gate book lookups to the opening phase (BookMaxPly).
    #[cfg(feature = "opening-book")]
    current_ply: usize,
    // ---- invariant-check bookkeeping (crates/sekirei-usi/src/invariant.rs) ----
    // Incremented on every "usinewgame" -- carried into a bestmove-illegal
    // diagnostic dump so a failure can be tied back to a specific game in a
    // long-lived process, the way sprint_gate.sh's per-game logs are.
    game_counter: u64,
    // Raw body of the last "position" command, for the same reason.
    last_position_cmd: String,
    // Abort flag and handle for the currently running search (None if no search in flight)
    search_abort: Option<Arc<AtomicBool>>,
    search_handle: Option<JoinHandle<()>>,
    // A completed worker may be just about to publish `bestmove` when the
    // GUI replaces the position.  The abort flag alone is cooperative, so a
    // monotonically increasing generation gives publication an exact command
    // boundary: a worker may only publish or retain ponder output for the
    // `go` command that created it.
    search_generation: Arc<AtomicU64>,
    // Parse the actual clock on hit, using the current engine options.
    ponder_go_args: Option<String>,
    ponder_session: Option<Arc<session::PonderSession>>,
    active_ponder: bool,
    ponder_miss: PonderMiss,
    // An eligible `go ponder` retains its terminal action until stop/ponderhit.
    pending_declaration: bool,
    declaration_waits_for_stop: bool,
    /// Weights the current evaluator came from, and the binary, for diagnostics.
    weight_path: String,
    weight_hash: Option<u64>,
    binary_hash: Option<u64>,
}

impl Engine {
    pub(crate) fn new(
        weight_path: String,
        weight_hash: Option<u64>,
        binary_hash: Option<u64>,
    ) -> Self {
        let hash_mb = DEFAULT_HASH_MB;
        let spec_top_n = DEFAULT_SPEC_TOP_N;
        let threads: u32 = 0;
        let search_mode = SearchMode::Auto;
        let entering_king_rule = EnteringKingRule::NoEnteringKing;
        let searcher = make_searcher(hash_mb, spec_top_n, threads_for_lazy_smp(0), search_mode);
        let eval_file: Option<String> = None;
        let default_eval_checked = false;
        let loaded_eval_file = (!weight_path.is_empty()).then(|| weight_path.clone());
        let move_overhead_ms: u64 = 50;
        let multi_pv: u32 = 1;
        #[cfg(feature = "opening-book")]
        let use_book = false;
        #[cfg(feature = "opening-book")]
        let book_max_ply: usize = 30;
        #[cfg(feature = "opening-book")]
        let book_min_confidence: f64 = 0.20;
        #[cfg(feature = "opening-book")]
        let book_file = DEFAULT_BOOK_FILE.to_string();
        #[cfg(feature = "opening-book")]
        let book: Option<Book> = None;
        #[cfg(feature = "opening-book")]
        let book_loaded_path: Option<String> = None;
        #[cfg(feature = "opening-book")]
        let book_load_failed = false;
        #[cfg(feature = "opening-book")]
        let book_decision_logger = BookDecisionLogger::default();
        #[cfg(feature = "opening-book")]
        let book_decision_counter: u64 = 0;
        let board = Board::startpos();
        let position_history = PositionHistory::initial(board.hash());
        #[cfg(feature = "opening-book")]
        let current_ply: usize = 0;
        let game_counter: u64 = 0;
        let last_position_cmd = String::from("startpos");
        let search_abort: Option<Arc<AtomicBool>> = None;
        let search_handle: Option<JoinHandle<()>> = None;
        let search_generation = Arc::new(AtomicU64::new(0));
        let ponder_go_args: Option<String> = None;
        let ponder_session = None;
        let active_ponder = false;
        let pending_declaration = false;
        let declaration_waits_for_stop = false;
        Self {
            hash_mb,
            spec_top_n,
            threads,
            search_mode,
            entering_king_rule,
            searcher,
            eval_file,
            default_eval_checked,
            loaded_eval_file,
            move_overhead_ms,
            multi_pv,
            #[cfg(feature = "opening-book")]
            use_book,
            #[cfg(feature = "opening-book")]
            book_max_ply,
            #[cfg(feature = "opening-book")]
            book_min_confidence,
            #[cfg(feature = "opening-book")]
            book_file,
            #[cfg(feature = "opening-book")]
            book,
            #[cfg(feature = "opening-book")]
            book_loaded_path,
            #[cfg(feature = "opening-book")]
            book_load_failed,
            #[cfg(feature = "opening-book")]
            book_decision_logger,
            #[cfg(feature = "opening-book")]
            book_decision_counter,
            board,
            position_history,
            #[cfg(feature = "opening-book")]
            current_ply,
            game_counter,
            last_position_cmd,
            search_abort,
            search_handle,
            search_generation,
            ponder_go_args,
            ponder_session,
            active_ponder,
            ponder_miss: PonderMiss::Idle,
            pending_declaration,
            declaration_waits_for_stop,
            weight_path,
            weight_hash,
            binary_hash,
        }
    }
    fn rebuild_searcher(&mut self) {
        self.searcher = make_searcher(
            self.hash_mb,
            self.spec_top_n,
            threads_for_lazy_smp(self.threads),
            self.search_mode,
        );
    }

    /// Forget the saved `go ponder` arguments and any retained ponder result.
    fn discard_ponder(&mut self) {
        self.ponder_go_args = None;
        self.ponder_session = None;
    }

    /// Handles one command line. `false` ends the input loop.
    pub(crate) fn handle(&mut self, cmd: &str, rest: &str) -> bool {
        match cmd {
            "usi" => print_usi_options(),
            "isready" => self.isready(),
            "setoption" => self.setoption(rest),
            "usinewgame" => self.new_game(),
            "position" => self.position(rest),
            "go" => self.go(rest),
            "stop" => self.stop(),
            "ponderhit" => self.ponderhit(),
            "gameover" => self.gameover(rest),
            "quit" => {
                self.shutdown();
                return false;
            }
            _ => {
                sekirei_core::elog!("unknown command: '{cmd}'");
            }
        }
        true
    }

    /// Abort and join any search before the process exits.
    pub(crate) fn shutdown(&mut self) {
        invalidate_and_join_inflight_search(
            &self.search_generation,
            &mut self.search_abort,
            &mut self.search_handle,
        );
    }
    fn isready(&mut self) {
        // Without EvalFile or a command-line weight, look once for
        // the recommended weight (see default_eval.rs).
        if self.eval_file.is_none() && self.loaded_eval_file.is_none() && !self.default_eval_checked
        {
            self.default_eval_checked = true;
            match default_eval::discover(&default_eval::SearchEnv::from_process()) {
                default_eval::Discovery::Disabled => {}
                default_eval::Discovery::Found(path) => {
                    let path = path.display().to_string();
                    println!("info string default EvalFile {path}");
                    self.eval_file = Some(path);
                }
                default_eval::Discovery::NotFound(paths) => {
                    let checked = paths
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    println!(
                        "info string evaluator material: no EvalFile and {} not found (checked {checked}); run scripts/install_default_weights.sh or set EvalFile",
                        default_eval::DEFAULT_WEIGHT_FILE
                    );
                }
            }
        }
        if let Some(ref path) = self.eval_file.clone()
            && self.loaded_eval_file.as_deref() != Some(path.as_str())
        {
            if let Some(loaded) = &self.loaded_eval_file {
                println!(
                    "info string weight load failed: EvalFile switch rejected; already loaded {loaded}; restart the engine to use {path}"
                );
            } else {
                let loaded = mutate_evaluator_after_join(
                    &mut self.search_abort,
                    &mut self.search_handle,
                    || match load_evaluator(Path::new(path)) {
                        Ok(format) => {
                            println!("info string NNUE weights loaded from {path}");
                            println!("info string evaluator format {}", format.as_str());
                            true
                        }
                        Err(e) => {
                            println!("info string weight load failed: {e}");
                            false
                        }
                    },
                );
                if loaded {
                    // The board and searcher were constructed before
                    // the load. Refresh the accumulator and rebuild
                    // the backend so its optional NNUE cache observes
                    // the newly active global evaluator.
                    self.board.refresh_acc();
                    self.weight_hash = invariant::hash_file(path);
                    self.weight_path = path.clone();
                    self.rebuild_searcher();
                    self.loaded_eval_file = Some(path.clone());
                }
            }
        }
        #[cfg(feature = "opening-book")]
        if self.use_book && self.book_loaded_path.as_deref() != Some(self.book_file.as_str()) {
            match Book::load(&self.book_file) {
                Ok(b) => {
                    let provenance = match b.provenance() {
                        BookProvenance::Versioned {
                            schema_version,
                            producer_version,
                            build_config,
                            build_config_fingerprint,
                        } => format!(
                            "schema={schema_version} producer={producer_version} build_config={build_config} build_config_fingerprint={build_config_fingerprint}"
                        ),
                        BookProvenance::LegacyFingerprint => "legacy-fingerprint".to_string(),
                        BookProvenance::Headerless => "headerless".to_string(),
                    };
                    println!(
                        "info string opening book loaded from {} ({} positions; {provenance})",
                        self.book_file,
                        b.len(),
                    );
                    self.book = Some(b);
                    self.book_loaded_path = Some(self.book_file.clone());
                    self.book_load_failed = false;
                }
                Err(e) => {
                    println!(
                        "info string opening book load failed ({}): {e}",
                        self.book_file
                    );
                    self.book = None;
                    self.book_loaded_path = Some(self.book_file.clone()); // don't retry every isready
                    self.book_load_failed = true;
                }
            }
        }
        println!("readyok");
        io::stdout().lock().flush().ok();
    }
    #[cfg(feature = "king-zone")]
    fn set_king_zone_file(&mut self, rest: &str) {
        let path = rest
            .split_once("value ")
            .map_or("", |(_, value)| value.trim());
        let loaded = std::fs::read_to_string(path)
            .map_err(|err| err.to_string())
            .and_then(|text| {
                sekirei_core::king_zone::KingZoneWeights::parse(&text).map_err(str::to_owned)
            });
        let weights = match loaded {
            Ok(weights) => weights,
            Err(err) => {
                println!("info string king-zone weights load failed: {err}");
                return;
            }
        };
        abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
        match weights.install() {
            Ok(()) => {
                self.rebuild_searcher();
                println!("info string king-zone weights loaded from {path}");
            }
            Err(err) => println!("info string king-zone weights load failed: {err}"),
        }
    }

    fn setoption(&mut self, rest: &str) {
        // "setoption name <Name> value <Value>"
        let parts: Vec<&str> = rest.split_whitespace().collect();
        let option_name = parts.get(1).copied();
        #[cfg(feature = "king-zone")]
        if option_name == Some("KingZoneFile") {
            self.set_king_zone_file(rest);
            return;
        }
        // GUIs send the standard `USI_Hash` (the USI protocol's
        // table size option) whether or not the engine lists it.
        if matches!(option_name, Some("Hash" | "USI_Hash"))
            && let Some(mb) =
                parse_spin_option_or_report(&parts, option_name.unwrap(), HASH_MB_RANGE)
        {
            abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
            self.hash_mb = mb as usize;
            self.rebuild_searcher();
        } else if let Some(name) = option_name.and_then(|n| n.strip_prefix("T_")) {
            // Search constants for self-play tuning (builds with the
            // `tune` feature only).
            let value = parts.get(3).and_then(|v| v.parse::<i32>().ok());
            if !value.is_some_and(|v| sekirei_core::search::params::set(name, v)) {
                println!(
                    "info string cannot set T_{name}: unknown, bad value, or a build without the tune feature"
                );
            }
        } else if matches!(
            option_name,
            Some("LazyDiagnostics" | "NmpDiagnostics" | "AspirationDiagnostics")
        ) {
            let Some(enabled) = parse_check_option_or_report(&parts, option_name.unwrap()) else {
                return;
            };
            abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
            if option_name == Some("LazyDiagnostics") {
                LAZY_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
            } else if option_name == Some("NmpDiagnostics") {
                NMP_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
            } else {
                ASPIRATION_DIAGNOSTICS.store(enabled, Ordering::Relaxed);
            }
            self.rebuild_searcher();
        } else if option_name == Some("LazyFlags")
            && let Some(flags) = parse_spin_option_or_report(&parts, "LazyFlags", LAZY_FLAGS_RANGE)
        {
            abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
            LAZY_FLAGS.store(flags as u32, Ordering::Relaxed);
            self.rebuild_searcher();
        } else if option_name == Some("SpecTopN")
            && let Some(top_n) = parse_spin_option_or_report(&parts, "SpecTopN", SPEC_TOP_N_RANGE)
        {
            // Same abort+join requirement as Hash just above, and for the
            // identical reason: this rebuilds the searcher's dedicated
            // speculative-search pool, which the in-flight search's own
            // Arc<SpeculativeSearcher> clone is unaffected by, but nothing
            // else here would otherwise block the main loop from moving on
            // to the next command before that search's bestmove is printed.
            abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
            self.spec_top_n = top_n as usize;
            self.rebuild_searcher();
        } else if option_name == Some("Threads")
            && let Some(worker_count) =
                parse_spin_option_or_report(&parts, "Threads", THREADS_RANGE)
        {
            self.threads = worker_count as u32;
            ensure_search_pool(worker_count as usize);
            if matches!(self.search_mode, SearchMode::LazySmp | SearchMode::Auto) {
                abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
                self.rebuild_searcher();
            }
        } else if option_name == Some("SearchMode")
            && let Some(mode) = parts.get(3)
        {
            let new_mode = match *mode {
                "Auto" => SearchMode::Auto,
                "LazySMP" => SearchMode::LazySmp,
                "Speculative" => SearchMode::Speculative,
                "Dfpn" => SearchMode::Dfpn,
                "SharedMcts" => SearchMode::SharedMcts,
                _ => return,
            };
            abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
            self.search_mode = new_mode;
            self.rebuild_searcher();
        } else if option_name == Some("EnteringKingRule") {
            let new_rule = match parts.get(3).copied() {
                Some("NoEnteringKing") => EnteringKingRule::NoEnteringKing,
                Some("CSARule27") => EnteringKingRule::CsaRule27,
                _ => {
                    println!("info string invalid EnteringKingRule value");
                    return;
                }
            };
            if self.entering_king_rule != new_rule {
                invalidate_and_join_inflight_search(
                    &self.search_generation,
                    &mut self.search_abort,
                    &mut self.search_handle,
                );
                self.pending_declaration = false;
                self.declaration_waits_for_stop = false;
                self.active_ponder = false;
                self.discard_ponder();
                self.searcher.clear_tt();
                self.entering_king_rule = new_rule;
            }
        } else if option_name == Some("IncrementUsePercent")
            && let Some(percent) = parse_spin_option_or_report(
                &parts,
                "IncrementUsePercent",
                INCREMENT_USE_PERCENT_RANGE,
            )
        {
            INC_USE_PCT.store(percent as u32, Ordering::Relaxed);
        } else if option_name == Some("TimePolicy") {
            match parts.get(3).copied() {
                Some("Standard") => TIME_POLICY.store(0, Ordering::Relaxed),
                Some("CsaLegacy") => TIME_POLICY.store(1, Ordering::Relaxed),
                other => println!(
                    "info string invalid TimePolicy value {}; expected Standard or CsaLegacy",
                    other.unwrap_or("")
                ),
            }
        } else if option_name == Some("MoveOverhead")
            && let Some(overhead) =
                parse_spin_option_or_report(&parts, "MoveOverhead", MOVE_OVERHEAD_RANGE)
        {
            self.move_overhead_ms = overhead;
        } else if option_name == Some("MultiPV")
            && let Some(value) = parse_spin_option_or_report(&parts, "MultiPV", MULTI_PV_RANGE)
        {
            self.multi_pv = value as u32;
            let before = AUTO_MULTI_PV.swap(self.multi_pv, Ordering::Relaxed);
            if self.search_mode == SearchMode::Auto && (before > 1) != (self.multi_pv > 1) {
                abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
                self.rebuild_searcher();
            }
        } else if parts.get(1) == Some(&"EvalFile") {
            // value may contain spaces (e.g. paths with spaces)
            if let Some(val) = rest.split_once("value ").map(|(_, v)| v.trim())
                && !val.is_empty()
            {
                if default_eval::is_material_keyword(val) {
                    // Explicit material evaluation: skip discovery.
                    self.eval_file = None;
                    self.default_eval_checked = true;
                } else {
                    self.eval_file = Some(val.to_string());
                }
            }
        } else if parts.get(1) == Some(&"NnueOutput") {
            let mode = match parts.get(3).copied() {
                Some("absolute") => NnueOutputMode::Absolute,
                Some("residual-material") => NnueOutputMode::ResidualMaterial,
                Some(value) => {
                    println!(
                        "info string invalid NnueOutput {value}; expected absolute or residual-material"
                    );
                    return;
                }
                None => return,
            };
            // TT scores depend on the evaluator, so never retain entries
            // across a semantic switch.  The default is absolute and
            // residual files require their training sidecar to be checked
            // by the caller before this option is selected.
            mutate_evaluator_after_join(&mut self.search_abort, &mut self.search_handle, || {
                set_nnue_output_mode(mode)
            });
            self.rebuild_searcher();
            println!("info string NNUE output mode {}", mode.as_str());
        } else if parts.get(1) == Some(&"NnueResidualScalePermille") {
            let Some(scale) = parts.get(3).and_then(|value| value.parse::<u16>().ok()) else {
                println!("info string invalid NnueResidualScalePermille; expected 0..=2000");
                return;
            };
            if let Err(error) = validate_nnue_residual_scale_permille(scale) {
                println!("info string invalid NnueResidualScalePermille: {error}");
                return;
            }
            // A residual-scale change alters every static evaluation,
            // so cached bounds from the prior scale cannot be reused.
            // Validation must remain side-effect-free: only update the
            // global scale after the old search has fully joined.
            mutate_evaluator_after_join(&mut self.search_abort, &mut self.search_handle, || {
                set_nnue_residual_scale_permille(scale)
                    .expect("residual scale was validated before search shutdown")
            });
            self.rebuild_searcher();
            println!("info string NNUE residual scale {scale} permille");
        } else if parts.get(1) == Some(&"FV_SCALE") {
            // Output divisor for external HalfKP networks. Some
            // published networks recommend a value other than 16.
            let Some(scale) = parts.get(3).and_then(|value| value.parse::<i32>().ok()) else {
                println!("info string invalid FV_SCALE; expected 1..=128");
                return;
            };
            if !(1..=128).contains(&scale) {
                println!("info string invalid FV_SCALE; expected 1..=128");
                return;
            }
            mutate_evaluator_after_join(&mut self.search_abort, &mut self.search_handle, || {
                halfkp::set_fv_scale(scale).expect("FV_SCALE was validated")
            });
            self.rebuild_searcher();
            println!("info string FV_SCALE {scale}");
        } else if cfg!(feature = "opening-book") && parts.get(1) == Some(&"UseBook") {
            #[cfg(feature = "opening-book")]
            if let Some(v) = parts.get(3) {
                self.use_book = *v == "true";
            }
        } else if cfg!(feature = "opening-book")
            && option_name == Some("BookMaxPly")
            && let Some(_max_ply) =
                parse_spin_option_or_report(&parts, "BookMaxPly", BOOK_MAX_PLY_RANGE)
        {
            #[cfg(feature = "opening-book")]
            {
                self.book_max_ply = _max_ply as usize;
            }
        } else if cfg!(feature = "opening-book")
            && option_name == Some("BookMinConfidence")
            && let Some(_confidence) =
                parse_unit_interval_option_or_report(&parts, "BookMinConfidence")
        {
            #[cfg(feature = "opening-book")]
            {
                self.book_min_confidence = _confidence;
            }
        } else if cfg!(feature = "opening-book")
            && parts.get(1) == Some(&"BookFile")
            && let Some(val) = rest.split_once("value ").map(|(_, v)| v.trim())
            && !val.is_empty()
        {
            #[cfg(feature = "opening-book")]
            {
                self.book_file = val.to_string();
                self.book = None;
                self.book_loaded_path = None;
                self.book_load_failed = false;
            }
        } else if cfg!(feature = "opening-book") && parts.get(1) == Some(&"BookDecisionLog") {
            #[cfg(feature = "opening-book")]
            {
                let value = rest
                    .split_once("value ")
                    .map(|(_, value)| value.trim())
                    .unwrap_or("");
                let experiment = self.book_decision_logger.experiment_id().to_string();
                self.book_decision_logger.configure(value, &experiment);
            }
        } else if cfg!(feature = "opening-book") && parts.get(1) == Some(&"BookExperimentId") {
            #[cfg(feature = "opening-book")]
            {
                let value = rest
                    .split_once("value ")
                    .map(|(_, value)| value.trim())
                    .unwrap_or("default");
                self.book_decision_logger.set_experiment_id(value);
            }
        }
    }
    fn new_game(&mut self) {
        self.ponder_miss = PonderMiss::Idle;
        invalidate_and_join_inflight_search(
            &self.search_generation,
            &mut self.search_abort,
            &mut self.search_handle,
        );
        self.active_ponder = false;
        self.pending_declaration = false;
        self.declaration_waits_for_stop = false;
        self.discard_ponder();
        self.board = Board::startpos();
        self.position_history = PositionHistory::initial(self.board.hash());
        #[cfg(feature = "opening-book")]
        {
            self.current_ply = 0;
            self.book_decision_counter = 0;
        }
        self.last_position_cmd = String::from("startpos");
        self.searcher.clear_tt();
        self.game_counter += 1;
    }
    fn position(&mut self, rest: &str) {
        let previous_miss = std::mem::take(&mut self.ponder_miss);
        let predicted_reply = previous_miss == PonderMiss::WaitingForPosition
            || (self.active_ponder && self.ponder_session.is_some());
        // `position` supersedes the old question at command arrival,
        // not only after the replacement position parses.  Parsing a
        // long move list can take long enough for the old worker to
        // publish in the meantime, and malformed input must fail
        // closed instead of leaving the old search alive.
        invalidate_and_join_inflight_search(
            &self.search_generation,
            &mut self.search_abort,
            &mut self.search_handle,
        );
        self.active_ponder = false;
        self.pending_declaration = false;
        self.declaration_waits_for_stop = false;
        self.discard_ponder();

        match parse_position_cmd_with_history(rest) {
            Ok((b, history)) => {
                let same_confirmed_position =
                    previous_miss == PonderMiss::Confirmed && self.position_history == history;
                if self.board.ply == b.ply
                    && (same_confirmed_position
                        || (predicted_reply
                            && session::different_reply_to_same_position(
                                &self.position_history,
                                &history,
                            )))
                {
                    self.ponder_miss = PonderMiss::Confirmed;
                }
                self.board = b;
                self.position_history = history;
                // Only gates book lookups (BookMaxPly) -- doesn't need to
                // handle every conceivable "position" form, just the
                // "startpos moves ..." shape this project's own tooling
                // always sends.
                #[cfg(feature = "opening-book")]
                {
                    self.current_ply = rest
                        .split_whitespace()
                        .skip_while(|&t| t != "moves")
                        .skip(1)
                        .count();
                }
                self.last_position_cmd = rest.to_string();
                // Must run before any search on this position -- an
                // already-desynced board must never be allowed to
                // search at all, since its bestmove would be answering
                // the wrong question. Panics (stderr diagnostics) on
                // mismatch instead of returning, by design. Replays the
                // move list independently against a shadow board (not
                // just the base SFEN) -- see invariant.rs's
                // verify_position_replay doc comment for why.
                invariant::verify_position_replay(
                    rest,
                    &self.board,
                    &invariant::ReplayDiagCtx {
                        game_counter: self.game_counter,
                        weight_path: self.weight_path.clone(),
                        weight_hash: self.weight_hash,
                        binary_hash: self.binary_hash,
                    },
                );
            }
            Err(e) => sekirei_core::elog!("position error: {e}"),
        }
    }
    fn go(&mut self, rest: &str) {
        let missed_prediction = std::mem::take(&mut self.ponder_miss) == PonderMiss::Confirmed;
        // Join the previous worker before resetting its reusable abort flag.
        abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
        self.discard_ponder();
        if let Some(time_limit) = mate_cmd::parse_go_mate(rest) {
            // Tsume search: answers with `checkmate ...`, never `bestmove`.
            self.active_ponder = false;
            self.pending_declaration = false;
            self.declaration_waits_for_stop = false;
            let generation = self.search_generation.fetch_add(1, Ordering::AcqRel) + 1;
            let stop = Arc::new(AtomicBool::new(false));
            self.search_abort = Some(Arc::clone(&stop));
            let limits = mate_cmd::limits(time_limit, stop);
            let board2 = self.board.clone();
            let search_generation2 = Arc::clone(&self.search_generation);
            self.search_handle = Some(spawn_search_thread(move || {
                let started = Instant::now();
                let report = sekirei_core::mate::solve_mate_report(&board2, limits);
                if search_generation2.load(Ordering::Acquire) != generation {
                    return;
                }
                let elapsed_ms = started.elapsed().as_millis() as u64;
                let mut out = io::stdout().lock();
                for line in mate_cmd::render(&report, elapsed_ms) {
                    writeln!(out, "{line}").ok();
                }
                out.flush().ok();
            }));
            return;
        }
        let pondering = rest.split_whitespace().any(|t| t == "ponder");
        let infinite = rest.split_whitespace().any(|t| t == "infinite");
        self.active_ponder = pondering;
        self.pending_declaration = false;
        self.declaration_waits_for_stop = false;
        if pondering {
            self.ponder_go_args = Some(rest.to_string());
        } else {
            self.ponder_go_args = None;
        }
        let generation = self.search_generation.fetch_add(1, Ordering::AcqRel) + 1;

        let terminal_repetition = self
            .position_history
            .outcome_at_current_position()
            .is_some();
        if !terminal_repetition
            && has_declaration_time(rest, self.board.side_to_move)
            && check_declaration(&self.board, self.entering_king_rule).eligible()
        {
            if pondering || infinite {
                self.pending_declaration = true;
                self.declaration_waits_for_stop = infinite;
            } else {
                emit_declaration_win();
            }
            return;
        }

        // Book lookup: skip search entirely for a known opening
        // position, within BookMaxPly. Not applied while pondering --
        // that has its own ponderhit/new-position protocol flow that
        // an instant book bestmove would short-circuit incorrectly.
        // Leave a completed repetition to the ordinary terminal handler.
        #[cfg(feature = "opening-book")]
        if !pondering && self.book_decision_logger.enabled() {
            self.book_decision_counter += 1;
            let sfen = board_to_sfen(&self.board);
            let mut candidates = Vec::new();
            let mut selected = None;
            let fallback_reason = if !self.use_book {
                Some("use_book_false")
            } else if self.current_ply >= self.book_max_ply {
                Some("past_book_max_ply")
            } else if terminal_repetition {
                Some("terminal_repetition")
            } else if let Some(loaded_book) = &self.book {
                let decision = loaded_book.decision(
                    &sfen,
                    &mut self.board,
                    &self.position_history,
                    self.book_min_confidence,
                );
                candidates = decision.candidates;
                selected = decision.selected;
                decision.fallback_reason
            } else if self.book_load_failed {
                Some("load_failure")
            } else {
                Some("book_unavailable")
            };
            let selected_action = selected.map(move_to_usi);
            let experiment_id = self.book_decision_logger.experiment_id();
            if let Err(error) = self.book_decision_logger.decision(DecisionContext {
                experiment_id,
                game_counter: self.game_counter,
                decision_counter: self.book_decision_counter,
                ply: self.current_ply,
                sfen: &sfen,
                use_book: self.use_book,
                book_max_ply: self.book_max_ply,
                book_min_confidence: self.book_min_confidence,
                book_sha256: self.book.as_ref().map(Book::sha256),
                book_schema_version: self.book.as_ref().and_then(Book::schema_version),
                book_producer_version: self.book.as_ref().and_then(Book::producer_version),
                build_config_fingerprint: self
                    .book
                    .as_ref()
                    .and_then(Book::build_config_fingerprint),
                candidates: &candidates,
                selected_action: selected_action.as_deref(),
                action_source: if selected.is_some() { "book" } else { "search" },
                fallback_reason,
            }) {
                println!("info string book decision log failed: {error}");
            }
            if let Some(mv) = selected {
                println!("info string book move");
                invariant::assert_legal_bestmove(
                    &self.board,
                    mv,
                    &diagnostic_context(
                        &self.board,
                        self.game_counter,
                        &self.last_position_cmd,
                        &self.weight_path,
                        self.weight_hash,
                        self.threads,
                    ),
                );
                println!("bestmove {}", move_to_usi(mv));
                io::stdout().lock().flush().ok();
                return;
            }
        } else if !pondering
            && self.use_book
            && self.current_ply < self.book_max_ply
            && !terminal_repetition
            && let Some(loaded_book) = &self.book
            && let Some(mv) = loaded_book.lookup(
                &board_to_sfen(&self.board),
                &mut self.board,
                &self.position_history,
                self.book_min_confidence,
            )
        {
            println!("info string book move");
            invariant::assert_legal_bestmove(
                &self.board,
                mv,
                &diagnostic_context(
                    &self.board,
                    self.game_counter,
                    &self.last_position_cmd,
                    &self.weight_path,
                    self.weight_hash,
                    self.threads,
                ),
            );
            println!("bestmove {}", move_to_usi(mv));
            io::stdout().lock().flush().ok();
            return;
        }

        let config = self.turn_search_config(rest, pondering, missed_prediction);
        self.ponder_session = pondering.then(|| Arc::new(session::PonderSession::default()));
        self.start_search(config, generation, self.ponder_session.clone());
    }

    fn turn_search_config(
        &self,
        rest: &str,
        pondering: bool,
        missed_prediction: bool,
    ) -> SearchConfig {
        let mut config = parse_go(
            rest,
            self.board.side_to_move,
            self.move_overhead_ms,
            pondering,
            self.multi_pv,
        );
        if missed_prediction
            && !pondering
            && self.multi_pv == 1
            && matches!(
                self.search_mode,
                SearchMode::Auto | SearchMode::Speculative | SearchMode::LazySmp
            )
            && !rest
                .split_whitespace()
                .any(|token| matches!(token, "depth" | "nodes" | "searchmoves"))
            && let (Some(soft), Some(hard)) = (config.soft_limit, config.time_limit)
            && soft < hard
        {
            // Regain some search time after discarding the predicted branch.
            // The ordinary hard clock still bounds the turn.
            config.soft_limit = Some(soft + (hard - soft) / 4);
        }
        config
    }

    fn start_search(
        &mut self,
        config: SearchConfig,
        generation: u64,
        ponder: Option<Arc<session::PonderSession>>,
    ) {
        ensure_search_pool(self.threads as usize);
        self.searcher.reset_abort_flag();
        self.search_abort = Some(self.searcher.abort_flag());

        let searcher = Arc::clone(&self.searcher);
        let mut board = self.board.clone();
        let history = self.position_history.clone();
        let search_generation = Arc::clone(&self.search_generation);
        let diag_ctx = self.search_context();

        self.search_handle = Some(spawn_search_thread(move || {
            let info = searcher.search(
                &mut board,
                config,
                &history,
                ponder.as_ref().map(|session| &session.soft_clock),
            );
            if search_generation.load(Ordering::Acquire) != generation {
                return;
            }
            let result = match ponder {
                Some(session) => session.complete(info),
                None => Some(info),
            };
            if let Some(info) = result
                && search_generation.load(Ordering::Acquire) == generation
            {
                emit_search_result(&searcher, &mut board, info, &diag_ctx);
            }
        }));
    }

    fn search_context(&self) -> DiagCtx {
        diagnostic_context(
            &self.board,
            self.game_counter,
            &self.last_position_cmd,
            &self.weight_path,
            self.weight_hash,
            self.threads,
        )
    }

    fn emit_ponder_result(&mut self, info: SearchResult) {
        let diag_ctx = self.search_context();
        emit_search_result(&self.searcher, &mut self.board, info, &diag_ctx);
    }

    fn stop(&mut self) {
        if self.active_ponder && self.ponder_session.is_some() {
            self.ponder_miss = PonderMiss::WaitingForPosition;
        }
        abort_and_join_inflight_search(&mut self.search_abort, &mut self.search_handle);
        self.active_ponder = false;
        self.ponder_go_args = None;
        let ponder = self.ponder_session.take();
        if self.pending_declaration {
            self.pending_declaration = false;
            self.declaration_waits_for_stop = false;
            emit_declaration_win();
        } else if let Some(info) = ponder.and_then(|session| session.take_completed()) {
            self.emit_ponder_result(info);
        }
    }

    fn ponderhit(&mut self) {
        if !self.active_ponder {
            return;
        }
        let hit_at = Instant::now();
        self.active_ponder = false;
        if self.pending_declaration {
            self.ponder_go_args = None;
            if !self.declaration_waits_for_stop {
                self.pending_declaration = false;
                emit_declaration_win();
            }
            return;
        }
        let Some(args) = self.ponder_go_args.take() else {
            return;
        };
        let config = parse_go(
            &args,
            self.board.side_to_move,
            self.move_overhead_ms,
            false,
            self.multi_pv,
        );
        if let (Some(ponder), Some(_)) = (self.ponder_session.take(), &self.search_handle) {
            let deadline = self.search_abort.as_ref().zip(config.time_limit);
            if let Some(info) = ponder.activate(deadline, config.soft_limit, hit_at) {
                self.emit_ponder_result(info);
            }
        } else {
            // An option or evaluator change already joined this worker. Its
            // partial result belongs to the old search configuration.
            let generation = self.search_generation.fetch_add(1, Ordering::AcqRel) + 1;
            self.start_search(config, generation, None);
        }
    }

    #[cfg_attr(not(feature = "opening-book"), allow(unused_variables))]
    fn gameover(&mut self, rest: &str) {
        self.ponder_miss = PonderMiss::Idle;
        // The game is over, so no search has an answer left to give. A ponder
        // search has no limits and would otherwise keep running until the next
        // `position` or `usinewgame`.
        invalidate_and_join_inflight_search(
            &self.search_generation,
            &mut self.search_abort,
            &mut self.search_handle,
        );
        self.discard_ponder();
        self.pending_declaration = false;
        self.declaration_waits_for_stop = false;
        self.active_ponder = false;
        #[cfg(feature = "opening-book")]
        if let Err(error) = self.book_decision_logger.terminal(self.game_counter, rest) {
            println!("info string book decision log failed: {error}");
        }
    }
}

fn print_usi_options() {
    println!("id name {ENGINE_NAME}");
    println!("id author {ENGINE_AUTHOR}");
    println!("id version {ENGINE_VERSION}");
    print_spin_option("Hash", DEFAULT_HASH_MB as u64, HASH_MB_RANGE);
    print_spin_option("Threads", 0, THREADS_RANGE);
    println!(
        "option name SearchMode type combo default Auto var Auto var Speculative var LazySMP var Dfpn var SharedMcts"
    );
    println!(
        "option name EnteringKingRule type combo default NoEnteringKing var NoEnteringKing var CSARule27"
    );
    print_spin_option("SpecTopN", DEFAULT_SPEC_TOP_N as u64, SPEC_TOP_N_RANGE);
    print_spin_option("LazyFlags", u64::from(LAZY_DEFAULT_FLAGS), LAZY_FLAGS_RANGE);
    println!("option name LazyDiagnostics type check default false");
    println!("option name NmpDiagnostics type check default false");
    println!("option name AspirationDiagnostics type check default false");
    print_spin_option("MoveOverhead", 50, MOVE_OVERHEAD_RANGE);
    print_spin_option("IncrementUsePercent", 75, INCREMENT_USE_PERCENT_RANGE);
    println!("option name TimePolicy type combo default Standard var Standard var CsaLegacy");
    println!("option name Ponder type check default false");
    print_spin_option("MultiPV", 1, MULTI_PV_RANGE);
    println!("option name EvalFile type string default ");
    #[cfg(feature = "king-zone")]
    println!("option name KingZoneFile type string default ");
    println!(
        "option name NnueOutput type combo default absolute var absolute var residual-material"
    );
    println!("option name NnueResidualScalePermille type spin default 1000 min 0 max 2000");
    println!(
        "option name FV_SCALE type spin default {} min 1 max 128",
        halfkp::DEFAULT_FV_SCALE
    );
    #[cfg(feature = "opening-book")]
    {
        println!("option name UseBook type check default false");
        print_spin_option("BookMaxPly", 30, BOOK_MAX_PLY_RANGE);
        println!("option name BookMinConfidence type string default 0.20");
        println!("option name BookFile type string default {DEFAULT_BOOK_FILE}");
        println!("option name BookDecisionLog type string default");
        println!("option name BookExperimentId type string default default");
    }
    #[cfg(feature = "tune")]
    for spec in sekirei_core::search::params::ALL {
        println!(
            "option name T_{} type spin default {} min {} max {}",
            spec.name, spec.default, spec.min, spec.max
        );
    }
    println!("usiok");
    io::stdout().lock().flush().ok();
}

#[cfg(test)]
mod ponder_tests {
    use super::*;

    #[test]
    fn ponderhit_keeps_the_worker_and_generation() {
        let mut engine = Engine::new(String::new(), None, None);
        engine.threads = 1;
        engine.search_mode = SearchMode::Speculative;
        engine.spec_top_n = 0;
        engine.rebuild_searcher();
        engine.go("ponder movetime 50");
        let worker = engine.search_handle.as_ref().unwrap().thread().id();
        let generation = engine.search_generation.load(Ordering::Acquire);

        engine.ponderhit();
        let same_worker = engine
            .search_handle
            .as_ref()
            .map(|worker| worker.thread().id());
        let same_generation = engine.search_generation.load(Ordering::Acquire);
        engine.shutdown();

        assert_eq!(same_worker, Some(worker));
        assert_eq!(same_generation, generation);
    }

    fn predict_reply(engine: &mut Engine) {
        engine.position("startpos moves 7g7f 3c3d");
        engine.ponder_session = Some(Arc::new(session::PonderSession::default()));
        engine.active_ponder = true;
    }

    #[test]
    fn alternate_reply_after_ponder_stop_gets_one_soft_extension() {
        let mut engine = Engine::new(String::new(), None, None);
        predict_reply(&mut engine);
        engine.stop();
        assert!(engine.ponder_miss == PonderMiss::WaitingForPosition);
        engine.position("startpos moves 7g7f 8c8d");
        assert!(engine.ponder_miss == PonderMiss::Confirmed);

        engine.position("startpos moves 7g7f 8c8d");
        assert!(engine.ponder_miss == PonderMiss::Confirmed);

        let clock = "btime 10000 wtime 10000 binc 600 winc 600 movestogo 20";
        let ordinary = engine.turn_search_config(clock, false, false);
        let missed = engine.turn_search_config(clock, false, true);
        let (soft, hard) = (ordinary.soft_limit.unwrap(), ordinary.time_limit.unwrap());
        assert_eq!(missed.soft_limit, Some(soft + (hard - soft) / 4));
        assert_eq!(missed.time_limit, Some(hard));

        for command in ["byoyomi 300", "movetime 300", "infinite"] {
            let config = engine.turn_search_config(command, false, true);
            assert!(config.soft_limit.is_none());
        }
        let fixed = format!("{clock} depth 5");
        assert_eq!(
            engine.turn_search_config(&fixed, false, true).soft_limit,
            engine.turn_search_config(&fixed, false, false).soft_limit,
        );

        engine.go("nodes 1");
        assert!(engine.ponder_miss == PonderMiss::Idle);
        engine.shutdown();
    }

    #[test]
    fn only_an_alternate_reply_to_the_predicted_parent_counts() {
        let mut engine = Engine::new(String::new(), None, None);
        for position in [
            "startpos moves 7g7f 3c3d",
            "startpos moves 2g2f 8c8d",
            "startpos moves 7g7f",
        ] {
            predict_reply(&mut engine);
            engine.position(position);
            assert!(engine.ponder_miss == PonderMiss::Idle);
        }

        predict_reply(&mut engine);
        engine.position("startpos moves 7g7f 8c8d");
        assert!(engine.ponder_miss == PonderMiss::Confirmed);
        engine.gameover("draw");
        engine.position("startpos moves 7g7f 8c8d");
        assert!(engine.ponder_miss == PonderMiss::Idle);
    }
}
