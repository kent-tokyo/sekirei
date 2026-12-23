use super::*;

#[derive(Clone)]
pub(crate) struct RootCandidateRecord {
    pub(crate) move_csa: String,
    pub(crate) score: i32,
    pub(crate) score_kind: &'static str,
    pub(crate) bound: &'static str,
    pub(crate) depth: u32,
    pub(crate) nodes: u64,
    pub(crate) elapsed_ms: u128,
    pub(crate) aborted: bool,
    pub(crate) abort_reason: &'static str,
}

pub(crate) fn pv_to_csa(pv: &[sekirei_core::mv::Move], side_to_move: Color) -> Option<Vec<String>> {
    if pv.is_empty() {
        return None;
    }
    Some(
        pv.iter()
            .enumerate()
            .map(|(index, mv)| {
                let side = if index % 2 == 0 {
                    side_to_move
                } else {
                    side_to_move.flip()
                };
                move_to_csa(*mv, side)
            })
            .collect(),
    )
}

pub(crate) fn root_candidates_json(candidates: &Option<Vec<RootCandidateRecord>>) -> String {
    let Some(candidates) = candidates else {
        return "null".into();
    };
    format!(
        "[{}]",
        candidates
            .iter()
            .map(|candidate| format!(
                "{{\"move_csa\":{},\"score_cp\":{},\"score_kind\":{},\"bound\":{},\"depth\":{},\"nodes\":{},\"elapsed_ms\":{},\"aborted\":{},\"abort_reason\":{}}}",
                json_string(&candidate.move_csa),
                candidate.score,
                json_string(candidate.score_kind),
                json_string(candidate.bound),
                candidate.depth,
                candidate.nodes,
                candidate.elapsed_ms,
                candidate.aborted,
                json_string(candidate.abort_reason),
            ))
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub(crate) struct RecordMetadata<'a> {
    pub(crate) game_id: &'a str,
    pub(crate) user: &'a str,
    pub(crate) color: Color,
    pub(crate) evaluation: EvaluationMode,
    pub(crate) hash_mb: usize,
    pub(crate) max_depth: u32,
    pub(crate) resign_score: i32,
    pub(crate) run_manifest: Option<&'a Path>,
}

pub(crate) static RECORD_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) struct GameRecord {
    pub(crate) writer: BufWriter<File>,
    pub(crate) analysis: Option<AnalysisLog>,
    pub(crate) ply: u32,
    pub(crate) result_written: bool,
    pub(crate) write_failed: bool,
    /// Report a write failure once and keep playing instead of aborting.
    pub(crate) best_effort: bool,
}

impl GameRecord {
    pub(crate) fn open(
        directory: &Path,
        metadata: RecordMetadata<'_>,
        analysis_dir: Option<&Path>,
        best_effort: bool,
    ) -> Option<Self> {
        if let Err(error) = fs::create_dir_all(directory) {
            sekirei_core::elog!("[csa] record directory unavailable: {error}");
            return None;
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis())
            .unwrap_or(0);
        // The server controls `metadata.game_id`; retain it in the CSA record
        // body, but never make it part of a filesystem path.  A local sequence
        // also prevents an existing file from being overwritten.
        let sequence = RECORD_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!("game_{stamp}_{sequence}.csa");
        let path = directory.join(&name);
        let file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) => {
                sekirei_core::elog!("[csa] record file unavailable: {error}");
                return None;
            }
        };
        let analysis = AnalysisLog::open(analysis_dir, &name, &metadata);
        if analysis_dir.is_some() && analysis.is_none() && best_effort {
            sekirei_core::elog!("[csa] continuing without an analysis log");
        } else if analysis_dir.is_some() && analysis.is_none() {
            sekirei_core::elog!("[csa] refusing game: analysis log initialization failed");
            drop(file);
            let _ = fs::remove_file(&path);
            return None;
        }
        let mut record = Self {
            writer: BufWriter::new(file),
            analysis,
            ply: 0,
            result_written: false,
            write_failed: false,
            best_effort,
        };
        record.append("V2.2");
        let name_tag = if metadata.color == Color::Black {
            "N+"
        } else {
            "N-"
        };
        record.append(&format!("{name_tag}{}", metadata.user));
        if !metadata.game_id.is_empty() {
            record.append(&format!("$EVENT:{}", metadata.game_id));
        }
        if !record.healthy() {
            sekirei_core::elog!("[csa] record initialization write failed");
            drop(record);
            let _ = fs::remove_file(&path);
            return None;
        }
        sekirei_core::elog!("[csa] recording game to {}", path.display());
        Some(record)
    }

    pub(crate) fn append(&mut self, line: &str) {
        // After the first failure the record is incomplete: stop writing so
        // that the failure is reported once and no later line lands after a gap.
        if !self.write_failed {
            let result = writeln!(self.writer, "{line}").and_then(|()| self.writer.flush());
            if let Err(error) = result {
                self.write_failed = true;
                if self.best_effort {
                    sekirei_core::elog!(
                        "[csa] record write failed: {error}; the game continues and the rest of this record is not saved"
                    );
                } else {
                    sekirei_core::elog!("[csa] record write failed: {error}");
                }
            }
        }
        if is_csa_move_token(line.split(',').next().unwrap_or(line)) {
            self.ply = self.ply.saturating_add(1);
        }
    }

    pub(crate) fn append_analysis(
        &mut self,
        board: &Board,
        our_color: Color,
        result: &ThinkResult,
    ) {
        if let Some(analysis) = self.analysis.as_mut() {
            analysis.append(board, our_color, self.ply, result);
        }
    }

    pub(crate) fn append_position(&mut self, position_lines: &[String]) {
        // The training reader deliberately does not implement CSA's full P1-P9
        // setup grammar. Preserve the exact base position before any embedded
        // moves so it can replay this record without guessing a start position.
        if let Ok(base_board) = base_board_from_csa_position(position_lines) {
            self.append(&format!(
                "'sekirei_initial_sfen: {}",
                board_to_sfen(&base_board)
            ));
        }
        for line in position_lines {
            self.append(line);
        }
    }

    /// Whether the game may continue. In best-effort mode a failed record
    /// never stops play; otherwise any record or analysis failure does.
    pub(crate) fn healthy(&self) -> bool {
        self.best_effort
            || (!self.write_failed && self.analysis.as_ref().is_none_or(AnalysisLog::healthy))
    }

    pub(crate) fn finish(&mut self) {
        if !self.write_failed {
            if let Err(error) = self.writer.flush() {
                sekirei_core::elog!("[csa] record final flush failed: {error}");
                self.write_failed = true;
            } else if let Err(error) = self.writer.get_ref().sync_data() {
                sekirei_core::elog!("[csa] record final sync failed: {error}");
                self.write_failed = true;
            }
        }
        if let Some(analysis) = self.analysis.as_mut() {
            analysis.finish();
        }
    }

    pub(crate) fn finish_with_result(&mut self, result: GameResult) {
        if let Some(analysis) = self.analysis.as_mut() {
            analysis.append_result(result);
        }
        self.result_written = true;
        self.finish();
    }
}

pub(crate) struct AnalysisLog {
    pub(crate) writer: BufWriter<File>,
    pub(crate) write_failed: bool,
}

impl AnalysisLog {
    pub(crate) fn open(
        directory: Option<&Path>,
        csa_name: &str,
        metadata: &RecordMetadata<'_>,
    ) -> Option<Self> {
        let directory = directory?;
        if let Err(error) = fs::create_dir_all(directory) {
            sekirei_core::elog!("[csa] analysis directory unavailable: {error}");
            return None;
        }
        let stem = csa_name.strip_suffix(".csa").unwrap_or(csa_name);
        let path = directory.join(format!("{stem}.analysis.jsonl"));
        let file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) => {
                sekirei_core::elog!("[csa] analysis log unavailable: {error}");
                return None;
            }
        };
        let mut log = Self {
            writer: BufWriter::new(file),
            write_failed: false,
        };
        let manifest_path = metadata
            .run_manifest
            .map(|path| json_string(&path.to_string_lossy()))
            .unwrap_or_else(|| "null".into());
        let header = format!(
            "{{\"schema\":\"sekirei.analysis-record.v3\",\"engine\":\"sekirei\",\"engine_version\":{},\"score_perspective\":\"side_to_move\",\"evaluation\":{},\"game_id\":{},\"user\":{},\"color\":{},\"session_id\":{},\"run_manifest_path\":{},\"search_backend\":\"alpha_beta\",\"hash_mb\":{},\"max_depth\":{},\"resign_score_cp\":{}}}",
            json_string(env!("CARGO_PKG_VERSION")),
            json_string(metadata.evaluation.as_str()),
            json_string(metadata.game_id),
            json_string(metadata.user),
            json_string(if metadata.color == Color::Black {
                "black"
            } else {
                "white"
            }),
            json_string(stem),
            manifest_path,
            metadata.hash_mb,
            metadata.max_depth,
            metadata.resign_score,
        );
        log.write_line(&header);
        log.finish();
        sekirei_core::elog!("[csa] recording analysis to {}", path.display());
        Some(log)
    }

    pub(crate) fn append(
        &mut self,
        board: &Board,
        our_color: Color,
        ply: u32,
        result: &ThinkResult,
    ) {
        use sekirei_core::sfen::board_to_sfen;
        let bestmove = result
            .csa_move
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".into());
        let line = format!(
            "{{\"type\":\"search\",\"ply\":{},\"side_to_move\":{},\"our_color\":{},\"sfen\":{},\"bestmove_csa\":{},\"score_cp\":{},\"score_kind\":{},\"bound\":{},\"completed_bound\":{},\"completed_iteration_valid\":{},\"abort_reason\":{},\"decision\":{},\"pv_csa\":{},\"root_candidates\":{},\"depth\":{},\"nodes\":{},\"elapsed_ms\":{},\"budget_ms\":{},\"time_left_before_ms\":{},\"byoyomi_ms\":{},\"hashfull\":{}}}",
            ply,
            json_string(if board.side_to_move == Color::Black {
                "black"
            } else {
                "white"
            }),
            json_string(if our_color == Color::Black {
                "black"
            } else {
                "white"
            }),
            json_string(&board_to_sfen(board)),
            bestmove,
            result.score,
            json_string(result.score_kind),
            json_string(result.bound),
            json_string(result.completed_bound),
            result.completed_iteration_valid,
            json_string(result.abort_reason),
            json_string(result.decision),
            result
                .pv_csa
                .as_ref()
                .map(|pv| format!(
                    "[{}]",
                    pv.iter()
                        .map(|mv| json_string(mv))
                        .collect::<Vec<_>>()
                        .join(",")
                ))
                .unwrap_or_else(|| "null".into()),
            root_candidates_json(&result.root_candidates),
            result.depth,
            result.nodes,
            result.elapsed_ms,
            result.budget_ms,
            result.time_left_before_ms,
            result.byoyomi_ms,
            result.hashfull
        );
        self.write_line(&line);
    }

    pub(crate) fn write_line(&mut self, line: &str) {
        // Report the first failure only; later lines would follow a gap.
        if self.write_failed {
            return;
        }
        let result = writeln!(self.writer, "{line}").and_then(|()| self.writer.flush());
        if let Err(error) = result {
            sekirei_core::elog!("[csa] analysis write failed: {error}");
            self.write_failed = true;
        }
    }

    pub(crate) fn healthy(&self) -> bool {
        !self.write_failed
    }

    pub(crate) fn finish(&mut self) {
        if self.write_failed {
            return;
        }
        if let Err(error) = self.writer.flush() {
            sekirei_core::elog!("[csa] analysis final flush failed: {error}");
            self.write_failed = true;
        } else if let Err(error) = self.writer.get_ref().sync_data() {
            sekirei_core::elog!("[csa] analysis final sync failed: {error}");
            self.write_failed = true;
        }
    }

    pub(crate) fn append_result(&mut self, result: GameResult) {
        let result = match result {
            GameResult::Win => "win",
            GameResult::Lose => "lose",
            GameResult::Draw => "draw",
            GameResult::Aborted => "aborted",
        };
        self.write_line(&format!(
            "{{\"type\":\"game_end\",\"result\":{}}}",
            json_string(result)
        ));
    }
}

impl Drop for AnalysisLog {
    fn drop(&mut self) {
        let _ = self.writer.flush();
    }
}

pub(crate) fn score_kind(score: i32) -> &'static str {
    if score.abs() >= sekirei_core::search::MATE_SCORE - 1000 {
        "mate"
    } else {
        "cp"
    }
}

pub(crate) fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Drop for GameRecord {
    fn drop(&mut self) {
        if !self.result_written {
            if let Some(analysis) = self.analysis.as_mut() {
                analysis.append_result(GameResult::Aborted);
            }
            self.result_written = true;
        }
        self.finish();
    }
}
