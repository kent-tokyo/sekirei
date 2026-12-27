use super::*;

pub(crate) fn normalize_sequential_result(info: SearchInfo) -> SearchResult {
    SearchResult::new(
        info.best_move,
        info.score,
        info.depth,
        info.nodes,
        info.elapsed,
        info.hashfull,
        info.pv,
    )
}

pub(crate) fn normalize_spec_result(
    (info, drain): (SpecSearchInfo, SpecTaskDrainStats),
) -> SearchResult {
    let spec_task_stats = Some((drain.spawned, drain.remaining, drain.join_wait_us));
    let base = SearchResult::new(
        info.best_move,
        info.score,
        info.depth,
        info.nodes,
        info.elapsed,
        info.hashfull,
        info.pv,
    );
    SearchResult {
        pv_list: info.pv_list,
        spec_task_stats,
        ..base
    }
}

pub(crate) fn normalize_dfpn_result(
    board: &Board,
    limit_depth: u32,
    result: DfpnResult,
    elapsed: Duration,
) -> SearchResult {
    let proof_move = result.best_move;
    let base = SearchResult::new(
        proof_move.or_else(|| fallback_legal_move(board)),
        // Only the dedicated DFPN renderer consumes this value. It emits
        // `mate +` for a proof with unknown distance and omits `score` for
        // bounded disproofs and incomplete searches.
        if result.outcome == DfpnOutcome::Proven {
            MATE_SCORE - 1
        } else {
            0
        },
        // DFPN is not iterative deepening. The requested boundary is kept in
        // `DfpnReport` instead of being advertised as a completed depth.
        0,
        result.nodes,
        elapsed,
        0,
        proof_move.into_iter().collect(),
    );
    SearchResult {
        dfpn: Some(DfpnReport {
            outcome: result.outcome,
            aborted: result.aborted,
            limit_depth,
            best_move_from_proof: proof_move.is_some(),
        }),
        ..base
    }
}

pub(crate) fn diagnostics_delta(
    after: SearchDiagnosticsSnapshot,
    before: SearchDiagnosticsSnapshot,
) -> SearchDiagnosticsSnapshot {
    SearchDiagnosticsSnapshot {
        static_evaluations: after
            .static_evaluations
            .saturating_sub(before.static_evaluations),
        eval_cache_probes: after
            .eval_cache_probes
            .saturating_sub(before.eval_cache_probes),
        eval_cache_hits: after.eval_cache_hits.saturating_sub(before.eval_cache_hits),
        tt_probes: after.tt_probes.saturating_sub(before.tt_probes),
        tt_hits: after.tt_hits.saturating_sub(before.tt_hits),
        tt_stores: after.tt_stores.saturating_sub(before.tt_stores),
        order_tt: after.order_tt.saturating_sub(before.order_tt),
        order_killer: after.order_killer.saturating_sub(before.order_killer),
        order_countermove: after
            .order_countermove
            .saturating_sub(before.order_countermove),
        order_history: after.order_history.saturating_sub(before.order_history),
        root_mate_in_one_nodes: after
            .root_mate_in_one_nodes
            .saturating_sub(before.root_mate_in_one_nodes),
        root_mate_blunder_nodes: after
            .root_mate_blunder_nodes
            .saturating_sub(before.root_mate_blunder_nodes),
        root_mate_in_one_cache_hits: after
            .root_mate_in_one_cache_hits
            .saturating_sub(before.root_mate_in_one_cache_hits),
        root_mate_blunder_cache_hits: after
            .root_mate_blunder_cache_hits
            .saturating_sub(before.root_mate_blunder_cache_hits),
        alpha_beta_calls: after
            .alpha_beta_calls
            .saturating_sub(before.alpha_beta_calls),
        quiescence_calls: after
            .quiescence_calls
            .saturating_sub(before.quiescence_calls),
        qsearch: std::array::from_fn(|index| {
            after.qsearch[index].saturating_sub(before.qsearch[index])
        }),
        static_evaluation_ns: after
            .static_evaluation_ns
            .saturating_sub(before.static_evaluation_ns),
        tt_probe_ns: after.tt_probe_ns.saturating_sub(before.tt_probe_ns),
        tt_store_ns: after.tt_store_ns.saturating_sub(before.tt_store_ns),
        movegen_order_ns: after
            .movegen_order_ns
            .saturating_sub(before.movegen_order_ns),
        movegen_generate_ns: after
            .movegen_generate_ns
            .saturating_sub(before.movegen_generate_ns),
        move_order_ns: after.move_order_ns.saturating_sub(before.move_order_ns),
        move_order_score_ns: after
            .move_order_score_ns
            .saturating_sub(before.move_order_score_ns),
        move_order_sort_ns: after
            .move_order_sort_ns
            .saturating_sub(before.move_order_sort_ns),
        quiescence_inclusive_ns: after
            .quiescence_inclusive_ns
            .saturating_sub(before.quiescence_inclusive_ns),
        root_mate_safety_ns: after
            .root_mate_safety_ns
            .saturating_sub(before.root_mate_safety_ns),
    }
}

/// A bounded/aborted auxiliary search must still return a legal move whenever
/// the position has one. Returning `resign` for an `Unknown` DFPN/MCTS result
/// turns a time limit into a false game loss.
pub(crate) fn fallback_legal_move(board: &Board) -> Option<sekirei_core::mv::Move> {
    let mut probe = board.clone();
    generate_legal_moves(&mut probe).into_iter().next()
}

/// Render a USI PV without fabricating a continuation for a secondary
/// MultiPV root.  The primary line is reconstructed from exact TT entries;
/// the root move remains available as a valid one-ply PV if reconstruction is
/// shorter than the completed depth.
pub(crate) fn render_pv(
    primary: &[sekirei_core::mv::Move],
    root: sekirei_core::mv::Move,
    is_primary: bool,
) -> String {
    if is_primary && primary.first() == Some(&root) {
        primary
            .iter()
            .copied()
            .map(move_to_usi)
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        move_to_usi(root)
    }
}

/// Predict the opponent's reply from the completed principal variation.
/// A TT hint can supply the reply when the principal variation is unavailable.
/// The caller validates the root move. Both reply sources are checked on its child.
pub(crate) fn legal_ponder_move(
    searcher: &SearchBackend,
    board: &mut Board,
    best_move: sekirei_core::mv::Move,
    pv: &[sekirei_core::mv::Move],
) -> Option<sekirei_core::mv::Move> {
    let pv_reply = pv
        .strip_prefix(&[best_move])
        .and_then(|tail| tail.first())
        .copied();
    let token = board.do_move(best_move);
    let tt_reply = searcher.probe_tt(board.hash());
    let ponder = if pv_reply.is_some() || tt_reply.is_some() {
        let legal = generate_legal_moves(board);
        pv_reply
            .into_iter()
            .chain(tt_reply)
            .find(|reply| legal.contains(reply))
    } else {
        None
    };
    board.undo_move(token);
    ponder
}

/// Render an engine score using the USI score grammar.
///
/// Search mate scores are encoded near `MATE_SCORE`; exposing those raw
/// centipawn sentinels makes a forced mate look like an absurd evaluation to
/// GUIs and analysis tools.  Ordinary scores remain unchanged.
pub(crate) fn score_to_usi(score: i32) -> String {
    if score >= MATE_SCORE - 1000 {
        format!("mate {}", MATE_SCORE - score)
    } else if score <= -MATE_SCORE + 1000 {
        format!("mate -{}", MATE_SCORE + score)
    } else {
        format!("cp {score}")
    }
}

pub(crate) fn render_dfpn_info(
    info: &SearchResult,
    nps: u64,
    elapsed_ms: u64,
) -> Option<(String, String)> {
    let report = info.dfpn?;
    let outcome = match report.outcome {
        DfpnOutcome::Proven => "proven",
        DfpnOutcome::Disproven => "disproven",
        DfpnOutcome::Unknown => "unknown",
    };
    let completed = report.outcome != DfpnOutcome::Unknown && !report.aborted;
    let distance = if report.outcome == DfpnOutcome::Proven {
        "unknown"
    } else {
        "none"
    };
    let bestmove_source = if report.best_move_from_proof {
        "proof"
    } else if info.best_move.is_some() {
        "fallback"
    } else {
        "none"
    };
    let status = format!(
        "info string dfpn outcome {outcome} scope bounded distance {distance} limit_depth {} completed {completed} aborted {} bestmove_source {bestmove_source}",
        report.limit_depth, report.aborted
    );
    let search_info = if report.outcome == DfpnOutcome::Proven {
        let pv = info
            .pv
            .iter()
            .copied()
            .map(move_to_usi)
            .collect::<Vec<_>>()
            .join(" ");
        let pv_suffix = if pv.is_empty() {
            String::new()
        } else {
            format!(" pv {pv}")
        };
        format!(
            "info depth 0 score mate + nodes {} nps {nps} time {elapsed_ms} hashfull {}{pv_suffix}",
            info.nodes, info.hashfull
        )
    } else {
        // USI has no standard score token for a bounded no-mate proof or an
        // incomplete proof search. Omitting it is less misleading than cp 0.
        format!(
            "info depth 0 nodes {} nps {nps} time {elapsed_ms} hashfull {}",
            info.nodes, info.hashfull
        )
    };
    Some((status, search_info))
}

pub(crate) fn emit_lazy_smp_diagnostics(info: &SearchResult) {
    if info.worker_stats.is_empty() {
        return;
    }
    let total_worker_nodes = info
        .worker_stats
        .iter()
        .map(|worker| worker.nodes)
        .sum::<u64>();
    let selected_index = info
        .worker_stats
        .iter()
        .position(|worker| worker.selected)
        .expect("Lazy SMP diagnostics must identify the selected worker");
    let selected = info.worker_stats[selected_index];
    let selected_reuse = info
        .lazy_worker_tt_reuse
        .get(selected_index)
        .copied()
        .unwrap_or_default();
    let selected_share_permille = selected
        .nodes
        .saturating_mul(1000)
        .checked_div(total_worker_nodes)
        .unwrap_or(0);
    let agreement = info
        .worker_stats
        .iter()
        .filter(|worker| worker.best_move == selected.best_move)
        .count();
    // Every non-selected root result is discarded by the final selector even
    // though its TT entries may still have helped another worker. Report both
    // the complete discarded-root cost and the stricter divergent subset.
    let discarded_root_nodes = total_worker_nodes.saturating_sub(selected.nodes);
    let divergent_discarded_nodes = info
        .worker_stats
        .iter()
        .filter(|worker| !worker.selected && worker.best_move != selected.best_move)
        .map(|worker| worker.nodes)
        .sum::<u64>();
    // This is an end-to-end worker-duration spread, not a timestamped
    // measurement from the instant the shared abort flag was raised.
    let main_elapsed_ms = info.worker_stats[0].elapsed.as_millis();
    let max_elapsed_ms = info
        .worker_stats
        .iter()
        .map(|worker| worker.elapsed.as_millis())
        .max()
        .unwrap_or(main_elapsed_ms);
    let stop_lag_ms = max_elapsed_ms.saturating_sub(main_elapsed_ms);
    let summary = info
        .worker_stats
        .iter()
        .enumerate()
        .map(|(i, worker)| {
            let marker = if worker.selected { "*" } else { "" };
            let reuse = info
                .lazy_worker_tt_reuse
                .get(i)
                .copied()
                .unwrap_or_default();
            format!(
                "w{i}{marker}:d{}:n{}:s{}:t{}:x{}:a{}:p{}:h{}:r{}:l{}:f{}:u{}",
                worker.depth,
                worker.nodes,
                worker.score,
                worker.elapsed.as_millis(),
                u8::from(worker.aborted),
                worker.abort_reason,
                worker.tt_probes,
                worker.tt_hits,
                worker.tt_stores,
                reuse.local_hits,
                reuse.foreign_hits,
                reuse.unknown_hits,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "info string lazy_smp selected w{selected_index} node_share_permille {selected_share_permille} move_agreement {agreement}/{} discarded_root_nodes {discarded_root_nodes} divergent_discarded_nodes {divergent_discarded_nodes} stop_lag_ms {stop_lag_ms} selected_tt_local_hits {} selected_tt_foreign_hits {} selected_tt_unknown_hits {} {summary}",
        info.worker_stats.len(),
        selected_reuse.local_hits,
        selected_reuse.foreign_hits,
        selected_reuse.unknown_hits,
    );
}

pub(crate) fn emit_lazy_smp_tt_diagnostics(info: &SearchResult) {
    let Some(writes) = info.lazy_tt_writes else {
        return;
    };
    let probes = info
        .worker_stats
        .iter()
        .map(|worker| worker.tt_probes)
        .sum::<u64>();
    let hits = info
        .worker_stats
        .iter()
        .map(|worker| worker.tt_hits)
        .sum::<u64>();
    println!(
        "info string lazy_smp_tt probes {probes} hits {hits} attempted {} committed {} same_hash {} equal_depth {} shallower_rejected {} collision_overwrites {}",
        writes.attempted,
        writes.committed,
        writes.same_hash,
        writes.equal_depth_overwrites,
        writes.shallower_rejections,
        writes.collision_overwrites,
    );
}

pub(crate) fn emit_lazy_smp_overlap_diagnostics(info: &SearchResult) {
    let Some(overlap) = info.lazy_work_overlap else {
        return;
    };
    println!(
        "info string lazy_smp_overlap sample_rate 256 visits {} unique {} within_worker_revisits {} cross_worker_visits {} shared_fingerprints {} dropped {} tt_sampled_stores {} tt_sampled_hits {} tt_local_hits {} tt_foreign_hits {} tt_unknown_hits {} tt_dropped_stores {}",
        overlap.sampled_visits,
        overlap.unique_fingerprints,
        overlap.within_worker_revisits,
        overlap.cross_worker_visits,
        overlap.shared_fingerprints,
        overlap.dropped,
        overlap.tt_sampled_stores,
        overlap.tt_sampled_hits,
        overlap.tt_local_hits,
        overlap.tt_foreign_hits,
        overlap.tt_unknown_hits,
        overlap.tt_dropped_stores,
    );
}

pub(crate) fn aspiration_delta(
    after: AspirationSnapshot,
    before: AspirationSnapshot,
) -> AspirationSnapshot {
    AspirationSnapshot {
        by_depth: std::array::from_fn(|d| {
            std::array::from_fn(|e| after.by_depth[d][e].saturating_sub(before.by_depth[d][e]))
        }),
    }
}

pub(crate) fn nmp_delta(after: NmpSnapshot, before: NmpSnapshot) -> NmpSnapshot {
    NmpSnapshot {
        attempts: after.attempts.saturating_sub(before.attempts),
        fail_high: after.fail_high.saturating_sub(before.fail_high),
        verification_attempts: after
            .verification_attempts
            .saturating_sub(before.verification_attempts),
        verification_successes: after
            .verification_successes
            .saturating_sub(before.verification_successes),
        verification_overturns: after
            .verification_overturns
            .saturating_sub(before.verification_overturns),
        pv_returns: after.pv_returns.saturating_sub(before.pv_returns),
        tracking_overflow: after
            .tracking_overflow
            .saturating_sub(before.tracking_overflow),
        prior_reductions: after
            .prior_reductions
            .saturating_sub(before.prior_reductions),
        by_depth: std::array::from_fn(|d| {
            std::array::from_fn(|e| after.by_depth[d][e].saturating_sub(before.by_depth[d][e]))
        }),
    }
}

pub(crate) fn lazy_smp_root_hint_diagnostic_line(stats: LazySmpRootHintEffectiveness) -> String {
    format!(
        "info string lazy_smp_root_hint publications {} eligible_reads {} applied {} first_move_beta_cuts {} researches {} research_nodes {} stale_research_nodes {} stale_reads {} depth_gap_sum {} depth_gap_max {} generation_gap_sum {} generation_gap_max {}",
        stats.publications,
        stats.eligible_reads,
        stats.applied,
        stats.first_move_beta_cuts,
        stats.researches,
        stats.research_nodes,
        stats.stale_research_nodes,
        stats.stale_reads,
        stats.depth_gap_sum,
        stats.depth_gap_max,
        stats.generation_gap_sum,
        stats.generation_gap_max,
    )
}

pub(crate) fn emit_lazy_smp_root_hint_diagnostics(info: &SearchResult) {
    let Some(stats) = info.lazy_root_hints else {
        return;
    };
    println!("{}", lazy_smp_root_hint_diagnostic_line(stats));
}

pub(crate) fn cooperative_root_prestart_lines(stats: CooperativeRootPrestartStats) -> Vec<String> {
    let mut lines = vec![format!(
        "info string cooperative_root_prestart passes {} first_beta_cuts {} first_aborts {} helper_nodes {}",
        stats.passes, stats.first_beta_cuts, stats.first_aborts, stats.helper_nodes,
    )];
    if let Some(cap) = stats.cap {
        lines.push(format!(
            "info string cooperative_root_prestart_cap limit {} passes {} initial_claims {} park_calls {} resumed_helpers {} cancelled_helpers {}",
            cap.limit, cap.passes, cap.initial_claims, cap.park_calls, cap.resumed_helpers, cap.cancelled_helpers,
        ));
    }
    if let Some(diag) = stats.diagnostics {
        lines.push(format!(
            "info string cooperative_root_prestart_diag helper_jobs_before_first_return {} helper_completed_probes_before_first_return {} helper_fail_highs_before_first_return {} first_main_nodes {} first_main_us {} first_beta_helper_nodes {}",
            diag.helper_jobs_before_first_return,
            diag.helper_completed_probes_before_first_return,
            diag.helper_fail_highs_before_first_return,
            diag.first_main_nodes,
            diag.first_main_us,
            diag.first_beta_helper_nodes,
        ));
    }
    lines
}

/// Emit the complete response for one search generation.  Keeping this in one
/// place prevents `go`, `stop`, and `ponderhit` from rendering a completed
/// result with subtly different score/PV/ponder semantics.
pub(crate) fn emit_search_result(
    searcher: &SearchBackend,
    board: &mut Board,
    info: SearchResult,
    diag_ctx: &DiagCtx,
) {
    let elapsed_ms = info.elapsed.as_millis().max(1) as u64;
    let nps = info.nodes.saturating_mul(1000) / elapsed_ms;
    emit_lazy_smp_diagnostics(&info);
    emit_lazy_smp_tt_diagnostics(&info);
    emit_lazy_smp_overlap_diagnostics(&info);
    emit_lazy_smp_root_hint_diagnostics(&info);
    if let Some((spawned, remaining, join_wait_us)) = info.spec_task_stats {
        println!(
            "info string speculative_tasks spawned {spawned} remaining {remaining} join_wait_us {join_wait_us}"
        );
    }
    if let Some(workers) = &info.lazy_retirement {
        for (worker, (iterations, retired, contributions)) in workers.iter().enumerate() {
            println!(
                "info string lazy_smp_retirement worker {worker} completed_iterations {iterations} retired {} foreign_contributions {contributions}",
                u8::from(*retired)
            );
        }
    }
    if let Some(stats) = info.cooperative_root {
        if let Some(group) = info.cooperative_root_wait.filter(|group| group.workers > 2) {
            println!(
                "info string cooperative_root_group workers {} helpers {}",
                group.workers,
                group.workers - 1,
            );
        }
        println!(
            "info string cooperative_root generations {} helper_nodes {} helper_probes {} helper_fail_highs {} main_confirmations {} confirmed_alpha_raises {} main_nodes {} main_tasks {} confirmation_nodes {} helper_completed_nodes {} helper_aborted_nodes {} helper_aborted_probes {} spawn_failures {} helpers_started {} helper_start_delay_us {} join_wait_us {} alpha_gap_sum {} alpha_gap_max {} physical_helper_threads_started {} physical_helper_threads_joined {} executor_start_delay_us {} helper_dispatch_delay_us {}",
            stats.generations,
            stats.helper_nodes,
            stats.helper_probes,
            stats.helper_fail_highs,
            stats.main_confirmations,
            stats.confirmed_alpha_raises,
            stats.main_nodes,
            stats.main_tasks,
            stats.confirmation_nodes,
            stats.helper_completed_nodes,
            stats.helper_aborted_nodes,
            stats.helper_aborted_probes,
            stats.spawn_failures,
            stats.helpers_started,
            stats.helper_start_delay_us,
            stats.join_wait_us,
            stats.alpha_gap_sum,
            stats.alpha_gap_max,
            stats.physical_helper_threads_started,
            stats.physical_helper_threads_joined,
            stats.executor_start_delay_us,
            stats.helper_dispatch_delay_us,
        );
    }
    if let Some(stats) = info.cooperative_root_wait.and_then(|stats| stats.prestart) {
        for line in cooperative_root_prestart_lines(stats) {
            println!("{line}");
        }
    }
    if let Some(stats) = info.cooperative_root_wait.filter(|stats| stats.enabled) {
        println!(
            "info string cooperative_root_wait enabled 1 waiting_confirmations {} waiting_confirmation_nodes {} waiting_alpha_raises {} notification_wait_us {}",
            stats.waiting_confirmations,
            stats.waiting_confirmation_nodes,
            stats.waiting_alpha_raises,
            stats.notification_wait_us,
        );
    }
    if info
        .cooperative_root_wait
        .is_some_and(|stats| stats.priority_enabled)
    {
        println!("info string cooperative_root_policy priority 1");
    }
    if info
        .cooperative_root_wait
        .is_some_and(|stats| stats.helper_lmr_enabled)
    {
        println!("info string cooperative_root_helper_lmr_policy enabled 1");
    }
    if let Some(stats) = info
        .cooperative_root_wait
        .and_then(|stats| stats.helper_lmr)
    {
        println!(
            "info string cooperative_root_helper_lmr reduced_probes {} reduced_fail_highs {} full_depth_rechecks {} full_depth_fail_highs {} completed_reduced_fail_lows {}",
            stats.reduced_probes,
            stats.reduced_fail_highs,
            stats.full_depth_rechecks,
            stats.full_depth_fail_highs,
            stats.completed_reduced_fail_lows,
        );
    }
    if let Some(stats) = info.cooperative_root_wait.and_then(|stats| stats.latency) {
        println!(
            "info string cooperative_root_latency enabled 1 publications {} scout_publications {} research_publications {} confirmation_publications {} idle_publications {} phase_transition_publications {} beta_scout_publications {} confirmations {} confirmation_latency_us_sum {} confirmation_latency_us_max {} confirmation_main_nodes_sum {} confirmation_main_nodes_max {} scout_confirmations {} scout_delay_nodes_sum {} beta_scout_confirmations {} beta_scout_delay_nodes_sum {} beta_scout_confirmed_cuts {} unconfirmed_publications {} rejected_publications {}",
            stats.publications,
            stats.scout_publications,
            stats.research_publications,
            stats.confirmation_publications,
            stats.idle_publications,
            stats.phase_transition_publications,
            stats.beta_scout_publications,
            stats.confirmations,
            stats.confirmation_latency_us_sum,
            stats.confirmation_latency_us_max,
            stats.confirmation_main_nodes_sum,
            stats.confirmation_main_nodes_max,
            stats.scout_confirmations,
            stats.scout_delay_nodes_sum,
            stats.beta_scout_confirmations,
            stats.beta_scout_delay_nodes_sum,
            stats.beta_scout_confirmed_cuts,
            stats.unconfirmed_publications,
            stats.rejected_publications,
        );
    }
    if let Some(stats) = info.cooperative_root_wait.and_then(|stats| stats.outcomes) {
        println!(
            "info string cooperative_root_outcomes enabled 1 scout_confirmations {} research_confirmations {} confirmation_confirmations {} idle_confirmations {} phase_transition_confirmations {} scout_beta_cuts {} research_beta_cuts {} confirmation_beta_cuts {} idle_beta_cuts {} phase_transition_beta_cuts {} priority_choices {} priority_reorders {} reordered_alpha_raises {} reordered_beta_cuts {} reordered_confirmation_nodes {}",
            stats.scout_confirmations,
            stats.research_confirmations,
            stats.confirmation_confirmations,
            stats.idle_confirmations,
            stats.phase_transition_confirmations,
            stats.scout_beta_cuts,
            stats.research_beta_cuts,
            stats.confirmation_beta_cuts,
            stats.idle_beta_cuts,
            stats.phase_transition_beta_cuts,
            stats.priority_choices,
            stats.priority_reorders,
            stats.reordered_alpha_raises,
            stats.reordered_beta_cuts,
            stats.reordered_confirmation_nodes,
        );
    }
    for (worker, stats) in info.aspiration_stats.iter().enumerate() {
        let totals: [u64; 10] =
            std::array::from_fn(|column| stats.by_depth.iter().map(|r| r[column]).sum());
        println!(
            "info string root_aspiration worker {worker} counts {}",
            totals
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        for (depth, counts) in stats
            .by_depth
            .iter()
            .enumerate()
            .filter(|(_, row)| row.iter().any(|&n| n != 0))
        {
            println!(
                "info string root_aspiration_depth worker {worker} depth {depth} counts {}",
                counts
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
    for (worker, stats) in info.nmp_stats.iter().enumerate() {
        println!(
            "info string v2_nmp worker {worker} attempts {} fail_high {} verification_attempts {} verification_successes {} verification_overturns {} pv_returns {} tracking_overflow {} prior_reductions {}",
            stats.attempts,
            stats.fail_high,
            stats.verification_attempts,
            stats.verification_successes,
            stats.verification_overturns,
            stats.pv_returns,
            stats.tracking_overflow,
            stats.prior_reductions
        );
        for (depth, counts) in stats
            .by_depth
            .iter()
            .enumerate()
            .filter(|(_, counts)| counts.iter().any(|&c| c != 0))
        {
            println!(
                "info string v2_nmp_depth worker {worker} depth {depth} counts {}",
                counts
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
    if let Some(root_safety) = info.root_safety {
        println!(
            "info string root_mate_safety mate1_cache_hits {} blunder_cache_hits {} mate1_nodes {} blunder_nodes {}",
            root_safety.root_mate_in_one_cache_hits,
            root_safety.root_mate_blunder_cache_hits,
            root_safety.root_mate_in_one_nodes,
            root_safety.root_mate_blunder_nodes,
        );
    }
    if let Some((simulations, arena_nodes, transposition_hits)) = info.shared_mcts_stats {
        println!(
            "info string shared_mcts simulations {simulations} arena_nodes {arena_nodes} transposition_hits {transposition_hits}"
        );
    }
    if let Some((status, search_info)) = render_dfpn_info(&info, nps, elapsed_ms) {
        println!("{status}");
        println!("{search_info}");
    } else if info.pv_list.len() > 1 {
        for (i, &(mv, score)) in info.pv_list.iter().enumerate() {
            println!(
                "info multipv {} depth {} score {} nodes {} nps {} time {} hashfull {} pv {}",
                i + 1,
                info.depth,
                score_to_usi(score),
                info.nodes,
                nps,
                elapsed_ms,
                info.hashfull,
                render_pv(&info.pv, mv, i == 0)
            );
        }
    } else if let Some(m) = info.best_move {
        println!(
            "info depth {} score {} nodes {} nps {} time {} hashfull {} pv {}",
            info.depth,
            score_to_usi(info.score),
            info.nodes,
            nps,
            elapsed_ms,
            info.hashfull,
            render_pv(&info.pv, m, true)
        );
    }

    let best = info
        .best_move
        .map(move_to_usi)
        .unwrap_or_else(|| "resign".to_string());
    if let Some(mv) = info.best_move {
        invariant::assert_legal_bestmove(board, mv, diag_ctx);
    }
    let ponder_token = info
        .best_move
        .and_then(|m| legal_ponder_move(searcher, board, m, &info.pv));
    if let Some(pm) = ponder_token {
        println!("bestmove {best} ponder {}", move_to_usi(pm));
    } else {
        println!("bestmove {best}");
    }
    io::stdout().lock().flush().ok();
}

// ---- Main loop ----
