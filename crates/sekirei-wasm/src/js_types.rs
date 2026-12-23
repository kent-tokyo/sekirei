use super::*;

/// Result returned by [`computer_move`].
#[wasm_bindgen]
pub struct ComputerMove {
    pub(crate) result: SearchResult,
}

/// Typed evaluation of one position, separate from the move-selection API.
#[wasm_bindgen]
pub struct PositionAnalysis {
    pub(crate) result: PositionResult,
}

/// One ranked candidate from a fully completed MultiPV iteration.
#[wasm_bindgen]
pub struct MultiPvCandidateAnalysis {
    pub(crate) result: MultiPvCandidateResult,
}

#[wasm_bindgen]
impl MultiPvCandidateAnalysis {
    /// One-based rank within the completed candidate set.
    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> u32 {
        self.result.rank
    }

    /// Unique legal root move represented by this line.
    #[wasm_bindgen(getter, js_name = rootMove)]
    pub fn root_move(&self) -> String {
        self.result.root_move.clone()
    }

    /// `cp` or `mate`; unknown and terminal candidates are never fabricated.
    #[wasm_bindgen(getter, unchecked_return_type = "'cp' | 'mate'")]
    pub fn kind(&self) -> String {
        self.result.kind.to_owned()
    }

    /// Completed normal evaluation in centipawns from the moving side.
    #[wasm_bindgen(getter, js_name = scoreCp)]
    pub fn score_cp(&self) -> Option<i32> {
        self.result.score_cp
    }

    /// Absolute mate distance in plies, when this is a mate score.
    #[wasm_bindgen(getter, js_name = matePlies)]
    pub fn mate_plies(&self) -> Option<u32> {
        self.result.mate_plies
    }

    /// Winning side for a mate score, when known.
    #[wasm_bindgen(getter, unchecked_return_type = "'b' | 'w' | undefined")]
    pub fn winner(&self) -> Option<String> {
        self.result.winner.map(str::to_owned)
    }

    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of normal scores and bound inequalities.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Unit used only by `scoreCp`.
    #[wasm_bindgen(getter, js_name = scoreUnit, unchecked_return_type = "'cp'")]
    pub fn score_unit(&self) -> String {
        "cp".to_owned()
    }

    /// Shared completed root depth for this candidate set.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Cumulative request nodes through this completed candidate set.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Proof status returned by this candidate's root search.
    #[wasm_bindgen(getter, unchecked_return_type = "'exact' | 'lower' | 'upper'")]
    pub fn bound(&self) -> String {
        self.result.bound.to_owned()
    }

    /// Candidates are published only after the complete set finishes.
    #[wasm_bindgen(getter, js_name = cutoffState, unchecked_return_type = "'completed_iteration'")]
    pub fn cutoff_state(&self) -> String {
        "completed_iteration".to_owned()
    }

    /// Legal PV from the same completed iteration as score and depth.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = principalVariation, unchecked_return_type = "string[]")]
    pub fn principal_variation(&self) -> Array {
        let array = Array::new();
        for mv in &self.result.principal_variation {
            array.push(&JsValue::from_str(mv));
        }
        array
    }

    /// Distinguishes a root-only completed line from a longer PV.
    #[wasm_bindgen(getter, js_name = pvSource, unchecked_return_type = "'root_only' | 'completed_iteration'")]
    pub fn pv_source(&self) -> String {
        if self.result.principal_variation.len() == 1 {
            "root_only"
        } else {
            "completed_iteration"
        }
        .to_owned()
    }
}

/// Bounded sequential MultiPV analysis for one browser-supplied position.
#[wasm_bindgen]
pub struct MultiPvPositionAnalysis {
    pub(crate) result: MultiPvPositionResult,
}

#[wasm_bindgen]
impl MultiPvPositionAnalysis {
    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of every candidate score and bound.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Deepest iteration whose complete candidate set was published.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Total request nodes, including an interrupted deeper candidate set.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Nodes consumed through the published completed candidate set.
    #[wasm_bindgen(getter, js_name = completedNodes)]
    pub fn completed_nodes(&self) -> u32 {
        self.result.completed_nodes
    }

    /// Whether a later iteration or candidate set hit the global node budget.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable stop reason; absent if the requested search completed.
    #[wasm_bindgen(getter, js_name = abortReason, unchecked_return_type = "'node_limit' | undefined")]
    pub fn abort_reason(&self) -> Option<String> {
        self.result.abort_reason.map(str::to_owned)
    }

    /// Search found a legal fallback, but no candidate set completed.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Reason for terminal (no-legal-moves) results only.
    #[wasm_bindgen(getter, js_name = terminalReason, unchecked_return_type = "'checkmate' | 'no_moves' | undefined")]
    pub fn terminal_reason(&self) -> Option<String> {
        self.result.terminal_reason.map(str::to_owned)
    }

    /// Whether the king of the moving side is currently in check.
    #[wasm_bindgen(getter, js_name = inCheck)]
    pub fn in_check(&self) -> bool {
        self.result.in_check
    }

    /// Number of complete, unique candidates available through [`Self::candidate`].
    #[wasm_bindgen(getter, js_name = candidateCount)]
    pub fn candidate_count(&self) -> u32 {
        self.result.candidates.len() as u32
    }

    /// Return one owned candidate object. Call `free()` after reading it.
    #[wasm_bindgen(js_name = candidate)]
    pub fn candidate(&self, index: u32) -> Option<MultiPvCandidateAnalysis> {
        self.result
            .candidates
            .get(index as usize)
            .cloned()
            .map(|result| MultiPvCandidateAnalysis { result })
    }

    /// Evaluator that produced this candidate set.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }

    /// Cargo package version.
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Contract schema version, separate from engine and evaluator versions.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }
}

#[wasm_bindgen]
impl PositionAnalysis {
    /// `cp`, `mate`, `terminal`, or `unknown`; unknown has no numeric score.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "'cp' | 'mate' | 'terminal' | 'unknown'"
    )]
    pub fn kind(&self) -> String {
        self.result.kind.to_owned()
    }

    /// Completed normal evaluation, in centipawns from the moving side.
    #[wasm_bindgen(getter, js_name = scoreCp)]
    pub fn score_cp(&self) -> Option<i32> {
        self.result.score_cp
    }

    /// Absolute mate distance in plies, as found by search (not shortest-mate proof).
    #[wasm_bindgen(getter, js_name = matePlies)]
    pub fn mate_plies(&self) -> Option<u32> {
        self.result.mate_plies
    }

    /// Winning side for a mate score or terminal position, when known.
    #[wasm_bindgen(getter, unchecked_return_type = "'b' | 'w' | undefined")]
    pub fn winner(&self) -> Option<String> {
        self.result.winner.map(str::to_owned)
    }

    /// `b` means Black/Sente; `w` means White/Gote.
    #[wasm_bindgen(getter, js_name = sideToMove, unchecked_return_type = "'b' | 'w'")]
    pub fn side_to_move(&self) -> String {
        self.result.side_to_move.to_owned()
    }

    /// Perspective of normal scores and bound inequalities.
    #[wasm_bindgen(getter, js_name = scorePerspective, unchecked_return_type = "'sideToMove'")]
    pub fn score_perspective(&self) -> String {
        "sideToMove".to_owned()
    }

    /// Unit used only by `scoreCp`; mate and terminal are not centipawns.
    #[wasm_bindgen(getter, js_name = scoreUnit, unchecked_return_type = "'cp'")]
    pub fn score_unit(&self) -> String {
        "cp".to_owned()
    }

    /// Completed iteration depth corresponding to this score (zero for none).
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Total search nodes, including an interrupted deeper pass.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Bound of the returned completed score, not the interrupted pass.
    #[wasm_bindgen(
        getter,
        unchecked_return_type = "'exact' | 'lower' | 'upper' | 'unknown'"
    )]
    pub fn bound(&self) -> String {
        self.result.bound.to_owned()
    }

    /// Whether a later pass was interrupted by the node budget.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable stop reason; absent if the requested search completed.
    #[wasm_bindgen(getter, js_name = abortReason, unchecked_return_type = "'node_limit' | undefined")]
    pub fn abort_reason(&self) -> Option<String> {
        self.result.abort_reason.map(str::to_owned)
    }

    /// A legal fallback was selected without completing any iteration.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Move from the completed iteration, or a legal fallback for unknown.
    #[wasm_bindgen(getter, js_name = bestMove)]
    pub fn best_move(&self) -> Option<String> {
        self.result.best_move.clone()
    }

    /// Legal primary PV from the same completed iteration as score and depth.
    /// A fallback move is deliberately not represented as a completed line.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = principalVariation, unchecked_return_type = "string[]")]
    pub fn principal_variation(&self) -> Array {
        let array = Array::new();
        for mv in &self.result.principal_variation {
            array.push(&JsValue::from_str(mv));
        }
        array
    }

    /// Provenance of `principalVariation`.
    #[wasm_bindgen(getter, js_name = pvSource, unchecked_return_type = "'completed_iteration' | 'none'")]
    pub fn pv_source(&self) -> String {
        if self.result.principal_variation.is_empty() {
            "none"
        } else {
            "completed_iteration"
        }
        .to_owned()
    }

    /// Number of candidate lines represented by this result (zero or one).
    #[wasm_bindgen(getter, js_name = candidateLineCount)]
    pub fn candidate_line_count(&self) -> u32 {
        u32::from(!self.result.principal_variation.is_empty())
    }

    /// Reason for terminal (no-legal-moves) results only.
    #[wasm_bindgen(getter, js_name = terminalReason, unchecked_return_type = "'checkmate' | 'no_moves' | undefined")]
    pub fn terminal_reason(&self) -> Option<String> {
        self.result.terminal_reason.map(str::to_owned)
    }

    /// Whether the king of the moving side is currently in check.
    #[wasm_bindgen(getter, js_name = inCheck)]
    pub fn in_check(&self) -> bool {
        self.result.in_check
    }

    /// Evaluator that produced this result.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }

    /// Cargo package version (candidate builds also need source provenance).
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Contract schema version, separate from engine and evaluator versions.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }
}

#[wasm_bindgen]
impl ComputerMove {
    /// Legal USI move selected by the bounded search.
    #[wasm_bindgen(getter, js_name = bestMove)]
    pub fn best_move(&self) -> String {
        self.result.best_move.clone()
    }

    /// Search score from the current side's perspective.
    #[wasm_bindgen(getter)]
    pub fn score(&self) -> i32 {
        self.result.score
    }

    /// Deepest completed iterative-deepening depth.
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.result.depth
    }

    /// Nodes observed by the bounded search.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Whether the node budget expired before search produced a move.
    #[wasm_bindgen(getter, js_name = usedFallback)]
    pub fn used_fallback(&self) -> bool {
        self.result.used_fallback
    }

    /// Workers that actually participated in this search.
    ///
    /// Browser search is currently deterministic and sequential, so this is
    /// always one even when the host has more logical processors.
    #[wasm_bindgen(getter, js_name = effectiveWorkers)]
    pub fn effective_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Evaluator that produced this move and score.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.result.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.result.evaluator.version.to_owned()
    }

    /// SHA-256 of the exact loaded weight bytes, absent for material.
    #[wasm_bindgen(getter, js_name = evaluatorWeightSha256)]
    pub fn evaluator_weight_sha256(&self) -> Option<String> {
        self.result.evaluator.weight_sha256.clone()
    }
}

/// Metadata returned after one evaluator image has been validated and loaded.
#[wasm_bindgen]
pub struct EvaluatorLoadResult {
    pub(crate) metadata: EvaluatorLoadMetadata,
}

#[wasm_bindgen]
impl EvaluatorLoadResult {
    /// Parsed evaluator format.
    #[wasm_bindgen(getter)]
    pub fn format(&self) -> String {
        self.metadata.format.to_owned()
    }

    /// Number of bytes hashed, validated, and activated.
    #[wasm_bindgen(getter, js_name = byteCount)]
    pub fn byte_count(&self) -> u32 {
        self.metadata.byte_count
    }

    /// SHA-256 of the exact input bytes.
    #[wasm_bindgen(getter, js_name = weightSha256)]
    pub fn weight_sha256(&self) -> String {
        self.metadata
            .evaluator
            .weight_sha256
            .clone()
            .expect("loaded evaluators always have a hash")
    }

    /// Stable evaluator identifier used by search results.
    #[wasm_bindgen(getter, js_name = evaluatorId)]
    pub fn evaluator_id(&self) -> String {
        self.metadata.evaluator.id.to_owned()
    }

    /// Stable evaluator format/version label used by search results.
    #[wasm_bindgen(getter, js_name = evaluatorVersion)]
    pub fn evaluator_version(&self) -> String {
        self.metadata.evaluator.version.to_owned()
    }
}

/// Browser-search worker capabilities for this package build.
///
/// The current implementation intentionally has no worker-thread or
/// `SharedArrayBuffer` dependency. Clients must use these values instead of
/// inferring usable cores from `navigator.hardwareConcurrency`.
#[wasm_bindgen]
pub struct SearchCapabilities;

#[wasm_bindgen]
impl SearchCapabilities {
    /// Maximum worker count accepted by browser search.
    #[wasm_bindgen(getter, js_name = maxWorkers)]
    pub fn max_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Worker count that browser search will actually use.
    #[wasm_bindgen(getter, js_name = effectiveWorkers)]
    pub fn effective_workers(&self) -> u32 {
        BROWSER_SEARCH_WORKERS
    }

    /// Whether this package can start additional browser worker threads.
    #[wasm_bindgen(getter, js_name = workerThreadsSupported)]
    pub fn worker_threads_supported(&self) -> bool {
        false
    }

    /// Whether browser search requires `SharedArrayBuffer`.
    #[wasm_bindgen(getter, js_name = sharedArrayBufferRequired)]
    pub fn shared_array_buffer_required(&self) -> bool {
        false
    }

    /// Maximum number of independently ranked PV lines exposed by analysis.
    #[wasm_bindgen(getter, js_name = maxCandidateLines)]
    pub fn max_candidate_lines(&self) -> u32 {
        BROWSER_MAX_CANDIDATE_LINES
    }

    /// Whether bounded browser MultiPV analysis is available.
    #[wasm_bindgen(getter, js_name = multiPvSupported)]
    pub fn multi_pv_supported(&self) -> bool {
        true
    }

    /// Largest evaluator byte image accepted before format validation.
    #[wasm_bindgen(getter, js_name = maxEvaluatorBytes)]
    pub fn max_evaluator_bytes(&self) -> u32 {
        MAX_EVALUATOR_BYTES as u32
    }

    /// Evaluator formats accepted by [`load_evaluator`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = supportedEvaluatorFormats, unchecked_return_type = "string[]")]
    pub fn supported_evaluator_formats(&self) -> Array {
        let formats = Array::new();
        formats.push(&JsValue::from_str("SEKIRW01"));
        formats.push(&JsValue::from_str("HalfKP 256x2-32-32"));
        formats
    }

    /// Evaluators are immutable for the life of one WebAssembly instance.
    #[wasm_bindgen(getter, js_name = evaluatorReloadSupported)]
    pub fn evaluator_reload_supported(&self) -> bool {
        false
    }

    /// Values accepted by [`computer_move_with_evaluator`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, js_name = searchEvaluatorChoices, unchecked_return_type = "string[]")]
    pub fn search_evaluator_choices(&self) -> Array {
        let choices = Array::new();
        choices.push(&JsValue::from_str("active"));
        choices.push(&JsValue::from_str("material"));
        choices
    }
}

/// Complete mate-in-one analysis for a browser-supplied SFEN position.
#[wasm_bindgen]
pub struct MateInOneAnalysis {
    pub(crate) result: MateInOneResult,
}

/// Complete shortest-mate analysis for a browser-supplied SFEN position.
#[wasm_bindgen]
pub struct MateAnalysis {
    pub(crate) result: MateResult,
}

#[wasm_bindgen]
impl MateAnalysis {
    /// Whether the initial position satisfies the mate-problem contract.
    #[wasm_bindgen(getter, js_name = validPosition)]
    pub fn valid_position(&self) -> bool {
        self.result.valid_position
    }

    /// King-presence policy used to validate the initial position.
    #[wasm_bindgen(getter, js_name = positionPolicy)]
    pub fn position_policy(&self) -> String {
        self.result.position_policy.to_owned()
    }

    /// Rule used to count the returned proof distance.
    #[wasm_bindgen(getter, js_name = distanceRule)]
    pub fn distance_rule(&self) -> String {
        self.result.distance_rule.to_owned()
    }

    /// `mate`, `no_mate`, or `unknown`.
    #[wasm_bindgen(getter)]
    pub fn outcome(&self) -> String {
        self.result.outcome.to_owned()
    }

    /// Shortest proven mate length in plies, when `outcome` is `mate`.
    #[wasm_bindgen(getter, js_name = shortestMatePly)]
    pub fn shortest_mate_ply(&self) -> Option<u32> {
        self.result.shortest_mate_ply
    }

    /// Explicit alias for the all-legal-reply proof distance.
    #[wasm_bindgen(getter, js_name = shortestProofPly)]
    pub fn shortest_proof_ply(&self) -> Option<u32> {
        self.result.shortest_mate_ply
    }

    /// Every first move that forces mate at the shortest proven length.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, unchecked_return_type = "string[]")]
    pub fn solutions(&self) -> Array {
        let array = Array::new();
        for solution in &self.result.solutions {
            array.push(&JsValue::from_str(solution));
        }
        array
    }

    /// Whether the completed shortest-depth search found exactly one first move.
    #[wasm_bindgen(getter, js_name = uniqueSolution)]
    pub fn unique_solution(&self) -> bool {
        self.result.unique_solution
    }

    /// Positions visited across all completed and partial depth passes.
    #[wasm_bindgen(getter)]
    pub fn nodes(&self) -> u32 {
        self.result.nodes
    }

    /// Whether the node budget stopped the complete search.
    #[wasm_bindgen(getter)]
    pub fn aborted(&self) -> bool {
        self.result.aborted
    }

    /// Stable invalid-position or abort reason code.
    #[wasm_bindgen(getter)]
    pub fn reason(&self) -> Option<String> {
        self.result.reason.map(str::to_owned)
    }
}

#[wasm_bindgen]
impl MateInOneAnalysis {
    /// Whether the initial position satisfies the mate-problem contract.
    #[wasm_bindgen(getter, js_name = validPosition)]
    pub fn valid_position(&self) -> bool {
        self.result.valid_position
    }

    /// King-presence policy used to validate the initial position.
    #[wasm_bindgen(getter, js_name = positionPolicy)]
    pub fn position_policy(&self) -> String {
        self.result.position_policy.to_owned()
    }

    /// Whether the defending king was already in check in the initial position.
    #[wasm_bindgen(getter, js_name = defenderAlreadyInCheck)]
    pub fn defender_already_in_check(&self) -> bool {
        self.result.defender_already_in_check
    }

    /// Stable reason code when `validPosition` is false.
    #[wasm_bindgen(getter, js_name = invalidReason)]
    pub fn invalid_reason(&self) -> Option<String> {
        self.result.invalid_reason.map(str::to_owned)
    }

    /// Every legal mate-in-one move, sorted in USI notation.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen(getter, unchecked_return_type = "string[]")]
    pub fn solutions(&self) -> Array {
        let array = Array::new();
        for solution in &self.result.solutions {
            array.push(&JsValue::from_str(solution));
        }
        array
    }

    /// Whether exactly one solution exists.
    #[wasm_bindgen(getter, js_name = uniqueSolution)]
    pub fn unique_solution(&self) -> bool {
        self.result.solutions.len() == 1
    }
}

/// Immutable package identity, available immediately after WebAssembly initialization.
#[wasm_bindgen]
pub struct PackageInfo;

#[wasm_bindgen]
impl PackageInfo {
    /// Position-analysis contract schema version.
    #[wasm_bindgen(getter, js_name = apiVersion)]
    pub fn api_version(&self) -> u32 {
        API_VERSION
    }

    /// Cargo package version; this does not identify distributed bytes.
    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_owned()
    }

    /// Manifest's frozen source baseline for releases; the build commit for candidates.
    #[wasm_bindgen(getter, js_name = sourceCommit)]
    pub fn source_commit(&self) -> Option<String> {
        source_commit().map(str::to_owned)
    }

    /// Git commit actually checked out when the package was built, if verified.
    #[wasm_bindgen(getter, js_name = buildCommit)]
    pub fn build_commit(&self) -> Option<String> {
        build_commit().map(str::to_owned)
    }

    /// Explicit unknown state for a build without a verified source commit.
    #[wasm_bindgen(getter, js_name = sourceCommitStatus, unchecked_return_type = "'known' | 'unknown'")]
    pub fn source_commit_status(&self) -> String {
        if source_commit().is_some() {
            "known"
        } else {
            "unknown"
        }
        .to_owned()
    }

    /// Release tag, committed candidate, or unverified local build.
    #[wasm_bindgen(getter, unchecked_return_type = "'release' | 'candidate' | 'local'")]
    pub fn provenance(&self) -> String {
        build_provenance().to_owned()
    }

    /// Evaluator active immediately after initialization.
    #[wasm_bindgen(getter, js_name = initialEvaluatorId, unchecked_return_type = "'material'")]
    pub fn initial_evaluator_id(&self) -> String {
        "material".to_owned()
    }

    /// Version of the built-in material evaluator.
    #[wasm_bindgen(getter, js_name = initialEvaluatorVersion, unchecked_return_type = "'material-v1'")]
    pub fn initial_evaluator_version(&self) -> String {
        "material-v1".to_owned()
    }

    /// Built-in material evaluation has no weight image or hash.
    #[wasm_bindgen(getter, js_name = initialEvaluatorWeightSha256)]
    pub fn initial_evaluator_weight_sha256(&self) -> Option<String> {
        None
    }
}
