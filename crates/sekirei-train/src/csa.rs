//! CSA v2.2 game-file parser.
//!
//! Supports the subset used on floodgate:
//!   - Startpos-based games. `PI` and `P1`..`P9` headers are only checked: any
//!     other setup (handicap, custom position, White to move) is rejected
//!     unless a `'sekirei_initial_sfen:` comment gives the position
//!   - Move lines: `+7776FU` / `-3334FU` / `+0076FU` (drop)
//!   - Result lines: `%TORYO`/`%TSUMI`/`%KACHI` (decisive), `%JISHOGI`/
//!     `%SENNICHITE` (drawn; or a Sekirei continuous-check result comment)
//!     all map to a definite `GameResult`; `%CHUDAN`,
//!     `%ILLEGAL_MOVE`, `%TIME_UP` and anything else map to
//!     `GameResult::Unknown` -- see `GameResult`'s doc for why those aren't
//!     treated as a real win/loss/draw signal
//!   - Time lines (`T<n>`), comment lines (`'...`) and metadata (`$...`) are ignored

use sekirei_core::{
    board::Board,
    color::Color,
    entering_king::{EnteringKingRule, check_declaration},
    movegen::generate_legal_moves,
    mv::Move,
    piece::PieceKind,
    square::Square,
};

// ---- Public types ----

/// `Unknown` covers everything that isn't a clean decisive or drawn result:
/// `%CHUDAN` (aborted/disconnect), `%ILLEGAL_MOVE`, `%TIME_UP` (timeout --
/// deliberately not treated as a loss, since running out of the clock
/// correlates weakly with the position itself), and anything unrecognized.
/// A WDL training signal must skip `Unknown` positions rather than guessing
/// a draw or a winner for them (see `trainer.rs`'s WDL mixing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    BlackWin,
    WhiteWin,
    Draw,
    Unknown,
}

pub struct CsaGame {
    /// Board immediately before the first move. Normally startpos; self-play
    /// CSA may set it through the explicit `sekirei_initial_sfen` comment.
    pub initial_board: Board,
    pub moves: Vec<Move>,
    pub result: GameResult,
    pub black_rate: Option<f32>,
    pub white_rate: Option<f32>,
    /// The ordered player labels from the CSA header, when both are present.
    pub players: Option<(String, String)>,
}

/// Whether a `P` line agrees with the even-game starting position.
fn is_startpos_setup(line: &str) -> bool {
    const ROWS: [&str; 9] = [
        "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY",
        "P2*-HI*****-KA*",
        "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU",
        "P4*********",
        "P5*********",
        "P6*********",
        "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU",
        "P8*+KA*****+HI*",
        "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY",
    ];
    let compact: String = line.split_whitespace().collect();
    // Bare `P+` / `P-` lines put no pieces in hand.
    matches!(compact.as_str(), "PI" | "P+" | "P-") || ROWS.contains(&compact.as_str())
}

// ---- Public entry point ----

/// Parse a CSA text string.  Returns `None` if the game is unplayable
/// (illegal move, board setup not supported, etc.).
pub fn parse_csa(text: &str) -> Option<CsaGame> {
    let mut moves = Vec::new();
    let mut result = GameResult::Unknown;
    let mut board = Board::startpos();
    let mut initial_board = board.clone();
    let mut black_rate: Option<f32> = None;
    let mut white_rate: Option<f32> = None;
    let mut black_name = None;
    let mut white_name = None;
    let mut perpetual_check_loser = None;
    let mut kachi_turn = None;
    let mut explicit_sfen = false;
    let mut other_setup = false;

    for line in text.lines() {
        let line = line.trim();
        if let Some(name) = line.strip_prefix("N+") {
            black_name = Some(name.trim()).filter(|name| !name.is_empty());
        }
        if let Some(name) = line.strip_prefix("N-") {
            white_name = Some(name.trim()).filter(|name| !name.is_empty());
        }
        if line.is_empty()
            || line.starts_with('$')
            || line.starts_with('V')
            || line.starts_with('N')
            || line.starts_with('T')
        {
            continue;
        }

        // Rating comment lines: 'black_rate:Name+hash:4479.0  or  'white_rate:Name+hash:1800.0
        if let Some(sfen) = line.strip_prefix("'sekirei_initial_sfen:") {
            // Sekirei self-play extension.  CSA itself has no SFEN header;
            // keep this a comment so ordinary CSA readers can ignore it.
            board = Board::from_sfen(sfen.trim()).ok()?;
            initial_board = board.clone();
            explicit_sfen = true;
            continue;
        }
        if line.starts_with("'black_rate:") {
            black_rate = line.rsplit(':').next().and_then(|s| s.parse().ok());
            continue;
        }
        if line.starts_with("'white_rate:") {
            white_rate = line.rsplit(':').next().and_then(|s| s.parse().ok());
            continue;
        }
        if let Some(loser) = line.strip_prefix("'sekirei_perpetual_check_loser:") {
            perpetual_check_loser = match loser.trim() {
                "black" => Some(sekirei_core::color::Color::Black),
                "white" => Some(sekirei_core::color::Color::White),
                _ => None,
            };
            continue;
        }
        if let Some(declarer) = line.strip_prefix("'sekirei_kachi_turn:") {
            if kachi_turn.is_some() {
                return None;
            }
            kachi_turn = Some(match declarer.trim() {
                "black" => Color::Black,
                "white" => Color::White,
                _ => return None,
            });
            continue;
        }
        if line.starts_with('\'') {
            continue;
        }

        if line.starts_with('P') {
            other_setup |= !is_startpos_setup(line);
            continue;
        }

        // Side-to-move declarations (`+` or `-` alone)
        if line == "+" || line == "-" {
            other_setup |= line == "-";
            continue;
        }

        // Result
        if line.starts_with('%') {
            result = match line {
                "%TORYO" => {
                    // The side that was about to move resigned → the other side won
                    if board.side_to_move == sekirei_core::color::Color::Black {
                        GameResult::WhiteWin
                    } else {
                        GameResult::BlackWin
                    }
                }
                "%TSUMI" => {
                    // Checkmate delivered — the player who just moved won
                    if board.side_to_move == sekirei_core::color::Color::Black {
                        GameResult::WhiteWin // white just delivered mate; black to move but already mated
                    } else {
                        GameResult::BlackWin
                    }
                }
                "%KACHI" => {
                    if let Some(declarer) = kachi_turn {
                        // Sekirei's marker means an in-turn declaration, not
                        // a server result attached to the previous move.
                        if board.side_to_move != declarer
                            || !check_declaration(&board, EnteringKingRule::CsaRule27).eligible()
                        {
                            return None;
                        }
                        if declarer == Color::Black {
                            GameResult::BlackWin
                        } else {
                            GameResult::WhiteWin
                        }
                    } else {
                        // 27-point (nyugyoku) win declaration: made after the
                        // declaring side's own move satisfies the entering-king
                        // point requirement, so by the time this tag is parsed
                        // side_to_move has already flipped to the opponent --
                        // same "the player who just moved won" shape as %TSUMI.
                        // Verified against a real floodgate KACHI game (its
                        // 'summary: comment names the mover, not side_to_move).
                        if board.side_to_move == sekirei_core::color::Color::Black {
                            GameResult::WhiteWin
                        } else {
                            GameResult::BlackWin
                        }
                    }
                }
                "%JISHOGI" => GameResult::Draw,
                "%SENNICHITE" => match perpetual_check_loser {
                    Some(sekirei_core::color::Color::Black) => GameResult::WhiteWin,
                    Some(sekirei_core::color::Color::White) => GameResult::BlackWin,
                    None => GameResult::Draw,
                },
                _ => GameResult::Unknown, // CHUDAN, ILLEGAL_MOVE, TIME_UP, etc.
            };
            break;
        }

        // Move line: `+7776FU` or `-3334FU`
        if line.starts_with('+') || line.starts_with('-') {
            let Some(&[sign, a, b, c, d, e, f]) = line.as_bytes().get(..7) else {
                return None;
            };
            if (sign == b'+') != (board.side_to_move == Color::Black)
                || ![a, b, c, d].iter().all(u8::is_ascii_digit)
            {
                return None;
            }
            let [from_file, from_rank, to_file, to_rank] = [a, b, c, d].map(|x| x - b'0');
            let name = [e, f];
            let piece_str = std::str::from_utf8(&name).ok()?;

            let to_sq = csa_square(to_file, to_rank)?;
            let kind = csa_piece(piece_str)?;

            let from = if from_file == 0 && from_rank == 0 {
                None // drop
            } else {
                Some(csa_square(from_file, from_rank)?)
            };

            // Find the matching legal move (handles promotion disambiguation)
            let Some(m) = find_legal_move(&mut board, from, to_sq, kind) else {
                if std::env::var_os("SEKIREI_CSA_DEBUG").is_some() {
                    eprintln!(
                        "CSA replay rejected move {line:?} after {} plies from side {:?}",
                        moves.len(),
                        board.side_to_move
                    );
                }
                return None;
            };
            board.do_move(m);
            moves.push(m);
        }
    }

    if moves.is_empty() || (other_setup && !explicit_sfen) {
        return None;
    }
    // Moves are stored independently of the temporary board used while
    // parsing. Replay them from the preserved initial board once before
    // exposing the game to the trainer. This rejects any parser/state drift
    // before a training epoch can mutate weights from a malformed record.
    let mut replay = initial_board.clone();
    for mv in &moves {
        if !generate_legal_moves(&mut replay).contains(mv) {
            if std::env::var_os("SEKIREI_CSA_DEBUG").is_some() {
                eprintln!("CSA replay validation rejected stored move {mv:?}");
            }
            return None;
        }
        replay.do_move(*mv);
    }
    Some(CsaGame {
        initial_board: initial_board.clone(),
        moves,
        result,
        black_rate,
        white_rate,
        players: black_name
            .zip(white_name)
            .map(|(black, white)| (black.to_owned(), white.to_owned())),
    })
}

// ---- Helpers ----

/// Convert CSA coordinates (file 1-9, rank 1-9) to `Square`.
fn csa_square(file: u8, rank: u8) -> Option<Square> {
    if file == 0 || file > 9 || rank == 0 || rank > 9 {
        return None;
    }
    // CSA file 9 = leftmost from Black's view = file_0=0
    Some(Square::from_fr(9 - file, rank - 1))
}

/// Convert CSA piece-name to `PieceKind`.
fn csa_piece(s: &str) -> Option<PieceKind> {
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

/// Find the legal move matching (from, to, piece after move).
/// `kind` in CSA is the piece kind AFTER the move (promoted if promotion occurred).
fn find_legal_move(
    board: &mut Board,
    from: Option<Square>,
    to: Square,
    kind_after: PieceKind,
) -> Option<Move> {
    let legals = generate_legal_moves(board);
    legals.into_iter().find(|m| {
        if m.from != from || m.to != to {
            return false;
        }
        // `kind_after` is the resulting kind; compute expected result
        let result_kind = if m.promote {
            m.piece_kind.promoted()
        } else {
            m.piece_kind
        };
        result_kind == kind_after
    })
}

// ---- Tests ----

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CSA: &str = "\
V2.2
N+TestBlack
N-TestWhite
$EVENT:test
$START_TIME:2024/01/01 00:00:00
PI
+
+7776FU
T1
-3334FU
T1
%TORYO
";

    #[test]
    fn parse_two_moves() {
        let game = parse_csa(SAMPLE_CSA).expect("parse failed");
        assert_eq!(game.moves.len(), 2);
        // After 2 moves it is Black's turn again; Black resigned → White wins
        assert_eq!(game.result, GameResult::WhiteWin);
    }

    #[test]
    fn sekirei_initial_sfen_comment_sets_the_replay_board() {
        let text = "V2.2\n'sekirei_initial_sfen: 9/9/9/9/4K4/9/9/9/4k4 b R 1\n+0054HI\n%TORYO\n";
        let game = parse_csa(text).expect("extended CSA must replay");
        assert_eq!(game.moves.len(), 1);
        assert_eq!(game.result, GameResult::BlackWin);
    }

    fn sample_with_ending(tag: &str) -> String {
        SAMPLE_CSA.replace("%TORYO", tag)
    }

    #[test]
    fn kachi_awards_win_to_the_side_that_just_moved() {
        // Same 2-move sequence as SAMPLE_CSA (Black then White; side_to_move
        // is Black again when the result tag is parsed) -- White made the
        // last move, so a 27-point declaration here means White won, same
        // as the %TORYO case above.
        let game = parse_csa(&sample_with_ending("%KACHI")).expect("parse failed");
        assert_eq!(game.result, GameResult::WhiteWin);
    }

    #[test]
    fn sekirei_in_turn_kachi_preserves_declaring_side() {
        let black =
            include_str!("../../sekirei-match-runner/tests/fixtures/entering_king_black.csa");
        let white =
            include_str!("../../sekirei-match-runner/tests/fixtures/entering_king_white.csa");
        assert_eq!(parse_csa(black).unwrap().result, GameResult::BlackWin);
        assert_eq!(parse_csa(white).unwrap().result, GameResult::WhiteWin);
        assert!(parse_csa(&black.replace("black\n%KACHI", "white\n%KACHI")).is_none());
        assert!(parse_csa(&black.replace("K1RPBPPP1", "K8")).is_none());
    }

    #[test]
    fn csa_client_custom_position_comment_replays_before_result() {
        let text = "V2.2\n'sekirei_initial_sfen: 4k4/9/9/9/9/9/9/9/K8 b - 1\nP1 *  *  *  * -OU *  *  *  *\nP9+OU *  *  *  *  *  *  *  *\n+\n+9998OU\n%TORYO\n";
        let game = parse_csa(text).expect("custom CSA position must replay");
        assert_eq!(game.result, GameResult::BlackWin);
        assert_eq!(game.moves.len(), 1);
        assert_eq!(
            sekirei_core::sfen::board_to_sfen(&game.initial_board),
            "4k4/9/9/9/9/9/9/9/K8 b - 1"
        );
    }

    #[test]
    fn sennichite_is_a_draw() {
        let game = parse_csa(&sample_with_ending("%SENNICHITE")).expect("parse failed");
        assert_eq!(game.result, GameResult::Draw);
    }

    #[test]
    fn sekirei_perpetual_check_comment_keeps_the_decisive_result() {
        let text = SAMPLE_CSA.replace(
            "%TORYO",
            "'sekirei_perpetual_check_loser: black\n%SENNICHITE",
        );
        let game = parse_csa(&text).expect("parse failed");
        assert_eq!(game.result, GameResult::WhiteWin);
    }

    #[test]
    fn time_up_is_unknown_not_a_loss() {
        // Deliberate: a timeout doesn't reliably reflect the position, so it
        // must not be treated as a real win/loss/draw signal (see
        // `GameResult`'s doc).
        let game = parse_csa(&sample_with_ending("%TIME_UP")).expect("parse failed");
        assert_eq!(game.result, GameResult::Unknown);
    }

    #[test]
    fn metadata_comments_and_all_clean_result_directions_are_preserved() {
        let one_move = |ending: &str| {
            format!(
                "V2.2\nN+Black\nN-White\nPI\n+\n'black_rate:Black+hash:2800.5\n'white_rate:White+hash:2700.25\n'ordinary comment\n+7776FU\n{ending}\n"
            )
        };

        for (ending, expected) in [
            ("%TORYO", GameResult::BlackWin),
            ("%TSUMI", GameResult::BlackWin),
            ("%KACHI", GameResult::BlackWin),
            ("%JISHOGI", GameResult::Draw),
        ] {
            let game = parse_csa(&one_move(ending)).expect("one-move fixture must parse");
            assert_eq!(game.result, expected, "ending {ending}");
            assert_eq!(game.black_rate, Some(2800.5));
            assert_eq!(game.white_rate, Some(2700.25));
            assert_eq!(game.players, Some(("Black".to_owned(), "White".to_owned())));
        }

        let white_loser = one_move("'sekirei_perpetual_check_loser: white\n%SENNICHITE");
        assert_eq!(
            parse_csa(&white_loser).unwrap().result,
            GameResult::BlackWin
        );
        let invalid_loser = one_move("'sekirei_perpetual_check_loser: invalid\n%SENNICHITE");
        assert_eq!(parse_csa(&invalid_loser).unwrap().result, GameResult::Draw);
    }

    #[test]
    fn helpers_reject_invalid_coordinates_and_cover_every_piece_token() {
        assert_eq!(csa_square(0, 1), None);
        assert_eq!(csa_square(10, 1), None);
        assert_eq!(csa_square(1, 0), None);
        assert_eq!(csa_square(1, 10), None);
        assert!(csa_square(9, 9).is_some());

        for (token, expected) in [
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
        ] {
            assert_eq!(csa_piece(token), Some(expected));
        }
        assert_eq!(csa_piece("XX"), None);
        assert!(parse_csa("V2.2\nPI\n%TORYO\n").is_none());
        for bad_move in ["+0076FU", "+7076FU", "+7700FU", "+7770FU", "+7776XX"] {
            assert!(parse_csa(&format!("V2.2\nPI\n{bad_move}\n%TORYO\n")).is_none());
        }

        let two_moves = |ending: &str| format!("V2.2\nPI\n+7776FU\n-3334FU\n{ending}\n");
        assert_eq!(
            parse_csa(&two_moves("%TORYO")).unwrap().result,
            GameResult::WhiteWin
        );
        assert_eq!(
            parse_csa(&two_moves("%TSUMI")).unwrap().result,
            GameResult::WhiteWin
        );
        assert_eq!(
            parse_csa(&two_moves("%KACHI")).unwrap().result,
            GameResult::WhiteWin
        );
    }

    #[test]
    fn rejects_setups_and_moves_it_cannot_replay_faithfully() {
        let rows = "PI\nP+\nP-\n\
            P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\nP2 * -HI *  *  *  *  * -KA * \n\
            P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\nP4 *  *  *  *  *  *  *  *  * \n\
            P5 *  *  *  *  *  *  *  *  * \nP6 *  *  *  *  *  *  *  *  * \n\
            P7+FU+FU+FU+FU+FU+FU+FU+FU+FU\nP8 * +KA *  *  *  *  * +HI * \n\
            P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n+\n";
        assert!(parse_csa(&format!("{rows}+7776FU,T3\n")).is_some());
        for bad in [
            // Handicap, hand pieces, a different row, White to move.
            "PI82HI\n+7776FU\n",
            "P+00FU\n+7776FU\n",
            "P1 *  *  *  * -OU *  *  *  * \n+7776FU\n",
            "PI\n-\n+7776FU\n",
            // Wrong mover, short line, and non-ASCII or non-digit text.
            "-7776FU\n",
            "+7776FU\n+3334FU\n",
            "+77\n",
            "+a776FU\n",
            "+7776Fあ\n",
            "+777あFU\n",
        ] {
            assert!(parse_csa(bad).is_none(), "{bad:?}");
        }
    }
}
