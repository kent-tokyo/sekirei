//! CSA move format parsing and serialisation.
//!
//! CSA coordinate system: file 1-9 (right to left from Black's view),
//! rank 1-9 (top to bottom). Drop: file=0, rank=0 → "00".

use sekirei_core::{
    board::Board,
    color::Color,
    movegen::{generate_legal_moves, is_in_check},
    mv::Move,
    piece::PieceKind,
    sfen::{PositionHistory, STARTPOS_SFEN},
    square::Square,
};

/// True only for a complete CSA move token, not the initial `+` / `-` side
/// marker that can appear in a CSA position block.
pub fn is_csa_move_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 7
        && matches!(bytes[0], b'+' | b'-')
        && bytes[1..5].iter().all(u8::is_ascii_digit)
        && csa_piece(&token[5..7]).is_some()
}

// ---- Coordinate helpers ----

/// CSA (file, rank) → Square.  Returns None for out-of-range values.
pub fn csa_square(file: u8, rank: u8) -> Option<Square> {
    if file == 0 || file > 9 || rank == 0 || rank > 9 {
        return None;
    }
    // Square::from_shogi uses 1-based file/rank identical to CSA
    Some(Square::from_shogi(file, rank))
}

/// CSA piece-name → PieceKind.
pub fn csa_piece(s: &str) -> Option<PieceKind> {
    Some(match s {
        "FU" => PieceKind::Fu,
        "KY" => PieceKind::Kyou,
        "KE" => PieceKind::Kei,
        "GI" => PieceKind::Gin,
        "KI" => PieceKind::Kin,
        "KA" => PieceKind::Kaku,
        "HI" => PieceKind::Hisha,
        "OU" => PieceKind::Ou,
        "TO" => PieceKind::Tokin,
        "NY" => PieceKind::Narikyo,
        "NK" => PieceKind::Narikei,
        "NG" => PieceKind::Narigin,
        "UM" => PieceKind::Uma,
        "RY" => PieceKind::Ryu,
        _ => return None,
    })
}

/// PieceKind → CSA piece-name.
pub(crate) fn piece_to_csa(k: PieceKind) -> &'static str {
    match k {
        PieceKind::Fu => "FU",
        PieceKind::Kyou => "KY",
        PieceKind::Kei => "KE",
        PieceKind::Gin => "GI",
        PieceKind::Kin => "KI",
        PieceKind::Kaku => "KA",
        PieceKind::Hisha => "HI",
        PieceKind::Ou => "OU",
        PieceKind::Tokin => "TO",
        PieceKind::Narikyo => "NY",
        PieceKind::Narikei => "NK",
        PieceKind::Narigin => "NG",
        PieceKind::Uma => "UM",
        PieceKind::Ryu => "RY",
    }
}

// ---- Parse CSA move token ----

/// Parse a CSA move token (e.g. `"+7776FU"`) and return the matching legal Move.
///
/// `token` format: `{color_char}{from_file}{from_rank}{to_file}{to_rank}{piece}`
///   - color_char: `+` (Black) or `-` (White)
///   - from: `00` = drop
///   - piece: CSA name of the piece **after** the move (promoted if promotion occurred)
pub fn csa_to_move(board: &mut Board, token: &str) -> Option<Move> {
    if !is_csa_move_token(token) {
        return None;
    }
    let bytes = token.as_bytes();

    let token_color = match bytes[0] {
        b'+' => Color::Black,
        b'-' => Color::White,
        _ => return None,
    };
    if token_color != board.side_to_move {
        return None;
    }

    let from_file = bytes[1] - b'0';
    let from_rank = bytes[2] - b'0';
    let to_file = bytes[3] - b'0';
    let to_rank = bytes[4] - b'0';
    let piece_str = &token[5..7];

    let to_sq = csa_square(to_file, to_rank)?;
    let kind_after = csa_piece(piece_str)?;

    let from = if from_file == 0 && from_rank == 0 {
        None // drop
    } else {
        Some(csa_square(from_file, from_rank)?)
    };

    // Find the legal move matching (from, to, piece-after-move)
    let legals = generate_legal_moves(board);
    legals.into_iter().find(|m| {
        if m.from != from || m.to != to_sq {
            return false;
        }
        let result_kind = if m.promote {
            m.piece_kind.promoted()
        } else {
            m.piece_kind
        };
        result_kind == kind_after
    })
}

/// Build a board from the CSA `BEGIN Position` block.
///
/// Floodgate normally sends the standard initial position, but relying on that
/// silently corrupts handicap/opening games and makes protocol bugs look like
/// search mates. Convert the position block to the engine's already-tested SFEN
/// parser instead of duplicating board construction here.
pub(crate) fn base_board_from_csa_position(lines: &[String]) -> Result<Board, String> {
    if lines.iter().any(|line| line == "PI") && !lines.iter().any(|line| line.starts_with("P1")) {
        if lines
            .iter()
            .any(|line| line.starts_with('P') && line != "PI")
        {
            return Err("CSA PI position has unsupported piece overrides".into());
        }
        let sides: Vec<_> = lines
            .iter()
            .filter(|line| line.as_str() == "+" || line.as_str() == "-")
            .collect();
        return match sides.as_slice() {
            [] => Ok(Board::startpos()),
            [side] if side.as_str() == "+" => Ok(Board::startpos()),
            [side] if side.as_str() == "-" => {
                Board::from_sfen(&STARTPOS_SFEN.replacen(" b ", " w ", 1))
            }
            _ => Err("CSA position has conflicting side-to-move markers".into()),
        };
    }
    let mut ranks = Vec::with_capacity(9);
    let mut hand = String::new();
    let mut side = None;

    for line in lines {
        if line.starts_with("P+") || line.starts_with("P-") {
            if line.len() != 6 {
                return Err(format!("invalid CSA hand line: {line}"));
            }
            let color = &line[1..2];
            let count: u32 = line[2..4]
                .parse()
                .map_err(|_| format!("invalid CSA hand count: {line}"))?;
            let kind =
                csa_piece(&line[4..]).ok_or_else(|| format!("unknown CSA hand piece: {line}"))?;
            if kind == PieceKind::Ou || !kind.is_hand_piece() {
                return Err(format!("invalid CSA hand piece: {line}"));
            }
            let ch = sfen_piece(kind, color == "+");
            if count > 1 {
                hand.push_str(&count.to_string());
            }
            hand.push_str(&ch);
        } else if line.len() >= 2 && line.as_bytes()[0] == b'P' {
            let rank = line.as_bytes()[1];
            if !(b'1'..=b'9').contains(&rank) {
                continue;
            }
            let mut row = String::new();
            let mut width = 0usize;
            for index in 0..9 {
                let start = 2 + index * 3;
                let cell = line
                    .get(start..line.len().min(start + 3))
                    .unwrap_or("")
                    .trim();
                if cell.is_empty() || cell == "*" {
                    row.push('1');
                    width += 1;
                    continue;
                }
                if cell.len() != 3 {
                    return Err(format!("invalid CSA position cell: {cell}"));
                }
                let color = match cell.as_bytes()[0] {
                    b'+' => true,
                    b'-' => false,
                    _ => return Err(format!("invalid CSA position color: {cell}")),
                };
                let kind = csa_piece(&cell[1..])
                    .ok_or_else(|| format!("unknown CSA position piece: {cell}"))?;
                row.push_str(&sfen_piece(kind, color));
                width += 1;
            }
            if width != 9 {
                return Err(format!("CSA position rank {} has wrong width", rank - b'0'));
            }
            ranks.push((rank - b'0', row));
        } else if line == "+" || line == "-" {
            side = Some(if line == "+" { 'b' } else { 'w' });
        } else if (line.starts_with('+') || line.starts_with('-')) && line.len() == 5 {
            let color = &line[..1];
            let kind =
                csa_piece(&line[3..]).ok_or_else(|| format!("unknown CSA hand piece: {line}"))?;
            let count = &line[1..3];
            let count: u32 = count
                .parse()
                .map_err(|_| format!("invalid CSA hand count: {line}"))?;
            let ch = sfen_piece(kind, color == "+");
            if ch.len() != 1 || kind == PieceKind::Ou {
                return Err(format!("invalid CSA hand piece: {line}"));
            }
            if count > 1 {
                hand.push_str(&count.to_string());
            }
            hand.push_str(&ch);
        }
    }

    if ranks.len() != 9 {
        return Err("CSA position is missing ranks".into());
    }
    ranks.sort_by_key(|(rank, _)| *rank);
    let board_part = ranks
        .into_iter()
        .map(|(_, row)| row)
        .collect::<Vec<_>>()
        .join("/");
    let sfen = format!(
        "{} {} {} 1",
        board_part,
        side.ok_or_else(|| "CSA position is missing side to move".to_owned())?,
        if hand.is_empty() { "-" } else { &hand }
    );
    Board::from_sfen(&sfen)
}

/// Apply a legal move to both the board and the repetition history.
pub fn do_move_with_history(board: &mut Board, history: &mut PositionHistory, mv: Move) {
    debug_assert_eq!(
        history.entries().last().map(|entry| entry.hash),
        Some(board.hash())
    );
    let mover = board.side_to_move;
    board.do_move(mv);
    history.push_after_move(board.hash(), mover, is_in_check(board, board.side_to_move));
}

fn position_move_token(line: &str) -> Result<Option<&str>, String> {
    let (token, time) = match line.split_once(',') {
        Some((token, time)) => (token, Some(time)),
        None => (line, None),
    };
    if is_csa_move_token(token) {
        if let Some(time) = time
            && time
                .strip_prefix('T')
                .and_then(|value| value.parse::<u64>().ok())
                .and_then(|units| units.checked_mul(1_000))
                .is_none()
        {
            return Err(format!("invalid CSA position move time: {line}"));
        }
        Ok(Some(token))
    } else if (token.starts_with('+') || token.starts_with('-')) && token.len() > 5 {
        Err(format!("invalid CSA position move: {line}"))
    } else {
        Ok(None)
    }
}

/// Reconstruct the position and all preceding moves supplied by the CSA server.
pub fn position_with_history_from_csa_position(
    lines: &[String],
) -> Result<(Board, PositionHistory), String> {
    let mut board = base_board_from_csa_position(lines)?;
    let mut history = PositionHistory::initial(board.hash());
    for line in lines {
        if let Some(token) = position_move_token(line)? {
            let mv = csa_to_move(&mut board, token)
                .ok_or_else(|| format!("illegal CSA position move: {line}"))?;
            do_move_with_history(&mut board, &mut history, mv);
        }
    }
    Ok((board, history))
}

/// Board-only adapter used by the standalone CSA replay binaries.
#[allow(dead_code)]
pub fn board_from_csa_position(lines: &[String]) -> Result<Board, String> {
    position_with_history_from_csa_position(lines).map(|(board, _)| board)
}

fn sfen_piece(kind: PieceKind, black: bool) -> String {
    let ch = match kind.unpromoted() {
        PieceKind::Fu => 'P',
        PieceKind::Kyou => 'L',
        PieceKind::Kei => 'N',
        PieceKind::Gin => 'S',
        PieceKind::Kin => 'G',
        PieceKind::Kaku => 'B',
        PieceKind::Hisha => 'R',
        PieceKind::Ou => 'K',
        _ => unreachable!(),
    };
    let ch = if black { ch } else { ch.to_ascii_lowercase() };
    if kind.is_promoted() {
        format!("+{ch}")
    } else {
        ch.to_string()
    }
}

/// Render a board as a CSA position diagram (`P1`..`P9`, `P+`/`P-` hands and
/// the side to move) so an operator can read or re-enter the current position.
pub fn board_to_csa_diagram(board: &Board) -> Vec<String> {
    let mut lines = Vec::with_capacity(12);
    for rank in 1u8..=9 {
        let mut line = format!("P{rank}");
        for file in (1u8..=9).rev() {
            match board.piece_at(Square::from_shogi(file, rank)) {
                Some(piece) => {
                    line.push(if piece.color == Color::Black {
                        '+'
                    } else {
                        '-'
                    });
                    line.push_str(piece_to_csa(piece.kind));
                }
                None => line.push_str(" * "),
            }
        }
        lines.push(line);
    }
    for (color, sign) in [(Color::Black, '+'), (Color::White, '-')] {
        let hand = board.hand(color);
        let mut line = format!("P{sign}");
        for kind in [
            PieceKind::Hisha,
            PieceKind::Kaku,
            PieceKind::Kin,
            PieceKind::Gin,
            PieceKind::Kei,
            PieceKind::Kyou,
            PieceKind::Fu,
        ] {
            for _ in 0..hand.get(kind) {
                line.push_str("00");
                line.push_str(piece_to_csa(kind));
            }
        }
        if line.len() > 2 {
            lines.push(line);
        }
    }
    lines.push(
        if board.side_to_move == Color::Black {
            "+"
        } else {
            "-"
        }
        .to_string(),
    );
    lines
}

/// Serialise a Move into CSA format: `"+7776FU"`.
///
/// `color` must be the side that made the move.
pub fn move_to_csa(m: Move, color: Color) -> String {
    let color_char = if color == Color::Black { '+' } else { '-' };

    let (from_file, from_rank) = match m.from {
        None => (0u8, 0u8),
        Some(sq) => (sq.file(), sq.rank()),
    };
    let (to_file, to_rank) = (m.to.file(), m.to.rank());

    let piece_after = if m.promote {
        m.piece_kind.promoted()
    } else {
        m.piece_kind
    };

    format!(
        "{}{}{}{}{}{}",
        color_char,
        from_file,
        from_rank,
        to_file,
        to_rank,
        piece_to_csa(piece_after)
    )
}

#[cfg(test)]
mod tests {

    #[test]
    fn csa_diagram_round_trips_through_the_position_parser() {
        let sfen = "lnsgk2nl/1r4gs1/p1pppp1pp/1p4p2/7P1/2P6/PP1PPPP1P/1SG4R1/LN2KGSNL b Bb 11";
        let board = Board::from_sfen(sfen).unwrap();
        let diagram = board_to_csa_diagram(&board);
        assert_eq!(diagram[0], "P1-KY-KE-GI-KI-OU *  * -KE-KY");
        assert_eq!(diagram.last().unwrap(), "+");
        assert!(diagram.contains(&"P+00KA".to_string()));
        assert!(diagram.contains(&"P-00KA".to_string()));
        let parsed = board_from_csa_position(&diagram).unwrap();
        assert_eq!(parsed.hash(), board.hash());
        let start: Vec<String> = board_to_csa_diagram(&Board::startpos())
            .into_iter()
            .map(|line| line.trim_end().to_string())
            .collect();
        assert_eq!(start, start_position());
    }
    use super::*;

    fn start_position() -> Vec<String> {
        [
            "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY",
            "P2 * -HI *  *  *  *  * -KA *",
            "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU",
            "P4 *  *  *  *  *  *  *  *  *",
            "P5 *  *  *  *  *  *  *  *  *",
            "P6 *  *  *  *  *  *  *  *  *",
            "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU",
            "P8 * +KA *  *  *  *  * +HI *",
            "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY",
            "+",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    #[test]
    fn csa_position_matches_startpos() {
        let parsed = board_from_csa_position(&start_position()).expect("valid CSA position");
        assert_eq!(parsed.hash(), Board::startpos().hash());
        assert_eq!(parsed.side_to_move, Color::Black);
    }

    #[test]
    fn csa_move_rejects_wrong_side() {
        let mut board = Board::startpos();
        assert!(csa_to_move(&mut board, "-3334FU").is_none());
    }

    #[test]
    fn csa_position_reads_hand_lines() {
        let mut lines = start_position();
        lines.push("P+00FU".into());
        let parsed = board_from_csa_position(&lines).expect("valid CSA hand");
        assert_eq!(parsed.hand(Color::Black).get(PieceKind::Fu), 1);
    }

    #[test]
    fn csa_pi_selects_standard_startpos() {
        let parsed = board_from_csa_position(&["PI".into(), "+".into()]).expect("valid PI");
        assert_eq!(parsed.hash(), Board::startpos().hash());
    }

    fn sparse_position(with_rook: bool) -> Vec<String> {
        let mut lines = Vec::new();
        for rank in 1..=9 {
            let mut row = format!("P{rank}");
            for file in (1..=9).rev() {
                row.push_str(match (file, rank) {
                    (5, 1) => "-OU",
                    (9, 9) => "+OU",
                    (4, 3) if with_rook => "+HI",
                    _ => " * ",
                });
            }
            lines.push(row);
        }
        lines.push("+".into());
        lines
    }

    #[test]
    fn csa_position_and_live_moves_preserve_fourfold_history() {
        use sekirei_core::sfen::RepetitionOutcome;

        let mut lines = sparse_position(false);
        let cycle = ["+9998OU", "-5152OU", "+9899OU", "-5251OU"];
        for _ in 0..2 {
            lines.extend(cycle.into_iter().map(str::to_owned));
        }
        let (mut board, mut history) =
            position_with_history_from_csa_position(&lines).expect("legal embedded moves");
        assert_eq!(history.entries().len(), 9);
        assert_eq!(history.entries().last().unwrap().hash, board.hash());
        assert_eq!(history.outcome_at_current_position(), None);
        for token in cycle {
            let mv = csa_to_move(&mut board, token).expect("legal live move");
            do_move_with_history(&mut board, &mut history, mv);
        }
        assert_eq!(history.entries().len(), 13);
        assert_eq!(history.entries().last().unwrap().hash, board.hash());
        assert_eq!(
            history.outcome_at_current_position(),
            Some(RepetitionOutcome::Draw)
        );
        assert_eq!(
            board_from_csa_position(&lines).unwrap().hash(),
            history.entries()[8].hash
        );
    }

    #[test]
    fn csa_position_records_perpetual_check_from_legal_moves() {
        use sekirei_core::sfen::RepetitionOutcome;

        let mut lines = sparse_position(true);
        let cycle = ["+4353HI", "-5141OU", "+5343HI", "-4151OU"];
        for _ in 0..3 {
            lines.extend(cycle.into_iter().map(str::to_owned));
        }
        let (board, history) =
            position_with_history_from_csa_position(&lines).expect("legal checking cycle");
        assert_eq!(history.entries().last().unwrap().hash, board.hash());
        assert_eq!(
            history.outcome_at_current_position(),
            Some(RepetitionOutcome::PerpetualCheck(Color::Black))
        );
    }

    #[test]
    fn csa_position_rejects_bad_embedded_moves_and_honors_pi_side() {
        let white = board_from_csa_position(&["PI".into(), "-".into()]).unwrap();
        assert_eq!(white.side_to_move, Color::White);
        assert!(board_from_csa_position(&["PI".into(), "+".into(), "-".into()]).is_err());
        assert!(board_from_csa_position(&["PI".into(), "P+00FU".into()]).is_err());
        assert!(board_from_csa_position(&["PI".into(), "+7776FU".into()]).is_ok());
        assert!(board_from_csa_position(&["PI".into(), "+7776FU,T1".into()]).is_ok());
        assert!(board_from_csa_position(&["PI".into(), "-7776FU".into()]).is_err());
        assert!(board_from_csa_position(&["PI".into(), "+7776F?".into()]).is_err());
        assert!(board_from_csa_position(&["PI".into(), "+7776FU,Tbad".into()]).is_err());
    }

    #[test]
    fn csa_piece_and_square_tables_cover_valid_and_invalid_tokens() {
        let pieces = [
            ("FU", PieceKind::Fu),
            ("KY", PieceKind::Kyou),
            ("KE", PieceKind::Kei),
            ("GI", PieceKind::Gin),
            ("KI", PieceKind::Kin),
            ("KA", PieceKind::Kaku),
            ("HI", PieceKind::Hisha),
            ("OU", PieceKind::Ou),
            ("TO", PieceKind::Tokin),
            ("NY", PieceKind::Narikyo),
            ("NK", PieceKind::Narikei),
            ("NG", PieceKind::Narigin),
            ("UM", PieceKind::Uma),
            ("RY", PieceKind::Ryu),
        ];
        for (token, kind) in pieces {
            assert_eq!(csa_piece(token), Some(kind));
        }
        assert_eq!(csa_piece("XX"), None);
        assert!(csa_square(1, 1).is_some());
        for (file, rank) in [(0, 1), (10, 1), (1, 0), (1, 10)] {
            assert!(csa_square(file, rank).is_none());
        }
        for token in ["+7776FU", "-3334FU", "+0088KA"] {
            assert!(is_csa_move_token(token));
        }
        for token in ["+", "+7776", "+777xFU", "+7776XX"] {
            assert!(!is_csa_move_token(token));
        }
    }

    #[test]
    fn move_parser_and_serializer_cover_normal_promotion_and_drop_moves() {
        let mut board = Board::startpos();
        let normal = csa_to_move(&mut board, "+7776FU").expect("legal pawn move");
        assert_eq!(move_to_csa(normal, Color::Black), "+7776FU");
        assert!(csa_to_move(&mut board, "+7776XX").is_none());
        assert!(csa_to_move(&mut board, "+0076FU").is_none());

        let mut promotion_board =
            Board::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b - 1").expect("promotion position");
        let promoted = csa_to_move(&mut promotion_board, "+5352TO").expect("legal promotion");
        assert!(promoted.promote);
        assert_eq!(move_to_csa(promoted, Color::Black), "+5352TO");

        let mut drop_board =
            Board::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b P 1").expect("drop position");
        let drop = csa_to_move(&mut drop_board, "+0055FU").expect("legal pawn drop");
        assert!(drop.from.is_none());
        assert_eq!(move_to_csa(drop, Color::Black), "+0055FU");
    }

    #[test]
    fn serializer_covers_every_piece_code_for_both_colors() {
        let kinds = [
            PieceKind::Fu,
            PieceKind::Kyou,
            PieceKind::Kei,
            PieceKind::Gin,
            PieceKind::Kin,
            PieceKind::Kaku,
            PieceKind::Hisha,
            PieceKind::Ou,
            PieceKind::Tokin,
            PieceKind::Narikyo,
            PieceKind::Narikei,
            PieceKind::Narigin,
            PieceKind::Uma,
            PieceKind::Ryu,
        ];
        let codes = [
            "FU", "KY", "KE", "GI", "KI", "KA", "HI", "OU", "TO", "NY", "NK", "NG", "UM", "RY",
        ];
        for (kind, code) in kinds.into_iter().zip(codes) {
            let mv = Move {
                from: Some(Square::from_shogi(7, 7)),
                to: Square::from_shogi(7, 6),
                piece_kind: kind,
                promote: false,
            };
            assert_eq!(move_to_csa(mv, Color::Black), format!("+7776{code}"));
            assert_eq!(move_to_csa(mv, Color::White), format!("-7776{code}"));
        }
    }

    #[test]
    fn csa_position_rejects_incomplete_and_invalid_setups() {
        assert!(board_from_csa_position(&["+".into()]).is_err());

        let mut bad_hand = start_position();
        bad_hand.push("P+00OU".into());
        assert!(board_from_csa_position(&bad_hand).is_err());

        let mut bad_count = start_position();
        bad_count.push("P+xxFU".into());
        assert!(board_from_csa_position(&bad_count).is_err());

        let mut missing_side = start_position();
        missing_side.retain(|line| line != "+");
        assert!(board_from_csa_position(&missing_side).is_err());
    }

    #[test]
    fn csa_position_rejects_malformed_rows_and_accepts_compact_hands() {
        let mut short_hand = start_position();
        short_hand.push("P+FU".into());
        assert!(board_from_csa_position(&short_hand).is_err());

        let mut doubled_hand = start_position();
        doubled_hand.push("P+02FU".into());
        let parsed = board_from_csa_position(&doubled_hand).expect("valid counted hand");
        assert_eq!(parsed.hand(Color::Black).get(PieceKind::Fu), 2);

        let mut ignored_rank = start_position();
        ignored_rank.insert(0, "P0+FU".into());
        assert!(board_from_csa_position(&ignored_rank).is_ok());

        let mut malformed_cell = start_position();
        malformed_cell[3] = "P4  X *  *  *  *  *  *  *  *".into();
        assert!(board_from_csa_position(&malformed_cell).is_err());

        let mut malformed_color = start_position();
        malformed_color[3] = "P4*FU *  *  *  *  *  *  *  *".into();
        assert!(board_from_csa_position(&malformed_color).is_err());

        let mut compact = start_position();
        compact.extend(["+02FU".into(), "-01KA".into()]);
        let parsed = board_from_csa_position(&compact).expect("valid compact hand syntax");
        assert_eq!(parsed.hand(Color::Black).get(PieceKind::Fu), 2);
        assert_eq!(parsed.hand(Color::White).get(PieceKind::Kaku), 1);

        for invalid in ["+xxFU", "+01XX", "+01OU"] {
            let mut lines = start_position();
            lines.push(invalid.into());
            assert!(
                board_from_csa_position(&lines).is_err(),
                "accepted {invalid}"
            );
        }
    }

    #[test]
    fn promoted_position_cells_round_trip_through_sfen() {
        let lines = [
            "P1 *  *  *  * -OU *  *  *  *",
            "P2 *  *  *  *  *  *  *  *  *",
            "P3 *  *  *  *  *  *  *  *  *",
            "P4 *  *  *  *  *  *  *  *  *",
            "P5+TO+NY+NK+NG+UM+RY *  *  *",
            "P6 *  *  *  *  *  *  *  *  *",
            "P7 *  *  *  *  *  *  *  *  *",
            "P8 *  *  *  *  *  *  *  *  *",
            "P9 *  *  *  * +OU *  *  *  *",
            "+",
        ]
        .map(str::to_owned);
        assert!(board_from_csa_position(&lines).is_ok());
    }
}
