//! Japanese move notation: every text a legal move may be written as, and the
//! KIF form used for output.

use sekirei_core::board::Board;
use sekirei_core::color::Color;
use sekirei_core::mv::Move;
use sekirei_core::piece::PieceKind;
use sekirei_core::square::Square;

const WIDE: [char; 9] = ['１', '２', '３', '４', '５', '６', '７', '８', '９'];
const KANJI: [char; 9] = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// Names of a piece; the first is the one written in KIF.
fn names(kind: PieceKind) -> &'static [&'static str] {
    use PieceKind::*;
    match kind {
        Fu => &["歩"],
        Kyou => &["香"],
        Kei => &["桂"],
        Gin => &["銀"],
        Kin => &["金"],
        Kaku => &["角"],
        Hisha => &["飛"],
        Ou => &["玉", "王"],
        Tokin => &["と"],
        Narikyo => &["成香", "杏"],
        Narikei => &["成桂", "圭"],
        Narigin => &["成銀", "全"],
        Uma => &["馬"],
        Ryu => &["龍", "竜"],
    }
}

fn could_promote(m: Move, mover: Color) -> bool {
    let zone = |s: Square| match mover {
        Color::Black => s.rank() <= 3,
        Color::White => s.rank() >= 7,
    };
    m.from
        .is_some_and(|from| m.piece_kind.is_promotable() && (zone(from) || zone(m.to)))
}

/// The words 右左直上引寄 that truthfully describe a board move, from the
/// mover's point of view.
fn descriptions(m: Move, mover: Color) -> Vec<String> {
    let Some(from) = m.from else {
        return vec![String::new()];
    };
    let sign: i8 = if mover == Color::Black { 1 } else { -1 };
    // Positive: the piece starts to the mover's right, or moves forward.
    let right = (from.file() as i8 - m.to.file() as i8) * -sign;
    let forward = (from.rank() as i8 - m.to.rank() as i8) * sign;
    let mut side = vec![""];
    match right {
        r if r > 0 => side.push("右"),
        r if r < 0 => side.push("左"),
        _ if forward > 0 => side.push("直"),
        _ => {}
    }
    // Dragons and horses have no 直: the two of them are told apart by 右 and 左.
    if matches!(m.piece_kind, PieceKind::Uma | PieceKind::Ryu) && right == 0 {
        side.extend(["右", "左"]);
    }
    let motion = match forward {
        f if f > 0 => ["", "上", "行"].as_slice(),
        f if f < 0 => &["", "引"],
        _ => &["", "寄"],
    };
    side.iter()
        .flat_map(|s| motion.iter().map(move |v| format!("{s}{v}")))
        .collect()
}

/// Every text `m` may appear as. `legal` is the list of legal moves of the
/// position and `last` the destination of the previous move.
pub(crate) fn spellings(
    m: Move,
    mover: Color,
    legal: &[Move],
    last: Option<Square>,
) -> Vec<String> {
    let file = usize::from(m.to.file()) - 1;
    let rank = usize::from(m.to.rank()) - 1;
    let mut targets = vec![
        format!("{}{}", WIDE[file], KANJI[rank]),
        format!("{}{}", m.to.file(), KANJI[rank]),
        format!("{}{}", m.to.file(), m.to.rank()),
    ];
    if last == Some(m.to) {
        targets.extend(["同".to_string(), "同 ".to_string()]);
    }
    let suffixes: Vec<String> = if m.from.is_none() {
        let board_move = legal
            .iter()
            .any(|o| o.from.is_some() && o.to == m.to && o.piece_kind == m.piece_kind);
        // Without 打 the text means a move on the board, if there is one.
        if board_move {
            vec!["打".into()]
        } else {
            vec!["打".into(), String::new()]
        }
    } else {
        let promotion: &[&str] = if m.promote {
            &["成"]
        } else if could_promote(m, mover) {
            &["", "不成"]
        } else {
            &[""]
        };
        let origin = m
            .from
            .map(|f| format!("({}{})", f.file(), f.rank()))
            .unwrap_or_default();
        descriptions(m, mover)
            .iter()
            .flat_map(|d| {
                let origin = &origin;
                promotion
                    .iter()
                    .flat_map(move |p| [format!("{d}{p}"), format!("{d}{p}{origin}")])
            })
            .collect()
    };
    let mut out = Vec::new();
    for t in &targets {
        for n in names(m.piece_kind) {
            for s in &suffixes {
                out.push(format!("{t}{n}{s}"));
            }
        }
    }
    out
}

/// KIF text of `m`, such as `７六歩(77)`.
pub(crate) fn kif(m: Move, last: Option<Square>) -> String {
    let target = if last == Some(m.to) {
        "同　".to_string()
    } else {
        format!(
            "{}{}",
            WIDE[usize::from(m.to.file()) - 1],
            KANJI[usize::from(m.to.rank()) - 1]
        )
    };
    let name = names(m.piece_kind)[0];
    match m.from {
        None => format!("{target}{name}打"),
        Some(f) => {
            let promote = if m.promote { "成" } else { "" };
            format!("{target}{name}{promote}({}{})", f.file(), f.rank())
        }
    }
}

/// True if `board` is the normal starting position.
pub(crate) fn is_even_start(sfen: &str) -> bool {
    Board::from_sfen_rules_only(sfen).is_ok_and(|b| {
        Board::from_sfen_rules_only(
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        )
        .is_ok_and(|start| {
            (0..81).all(|i| b.piece_at(Square(i)) == start.piece_at(Square(i)))
                && b.side_to_move == start.side_to_move
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sekirei_core::movegen::generate_legal_moves;
    use sekirei_core::sfen::{move_from_usi, parse_position_cmd};

    fn spelled(position: &str, usi: &str) -> Vec<String> {
        let mut board = parse_position_cmd(position).unwrap();
        let m = move_from_usi(usi, &board).unwrap();
        let mover = board.side_to_move;
        let legal = generate_legal_moves(&mut board);
        spellings(m, mover, &legal, None)
    }

    #[test]
    fn two_golds_are_told_apart_from_the_movers_side() {
        // Black golds on 6i and 4i can both reach 5h.
        let right = spelled("startpos", "4i5h");
        let left = spelled("startpos", "6i5h");
        assert!(right.contains(&"５八金右".to_string()));
        assert!(!right.contains(&"５八金左".to_string()));
        assert!(left.contains(&"５八金左".to_string()));
        // White's right is Black's left.
        let white = spelled("startpos moves 7g7f", "6a5b");
        assert!(white.contains(&"５二金右".to_string()));
    }

    #[test]
    fn kif_writes_the_origin_and_same_square() {
        let board = parse_position_cmd("startpos").unwrap();
        let m = move_from_usi("7g7f", &board).unwrap();
        assert_eq!(kif(m, None), "７六歩(77)");
        assert_eq!(kif(m, Some(m.to)), "同　歩(77)");
    }

    #[test]
    fn promoted_pieces_and_drops() {
        // A dragon below 5五, a tokin, promoted lance, knight and silver, a horse.
        let position = "sfen 4k4/9/1+P+L+N+S3+B/9/9/9/4+R4/9/4K4 b G 1";
        for (usi, name) in [
            ("5g5e", "５五龍右"),
            ("5g5e", "５五竜"),
            ("8c8b", "８二と"),
            ("7c7b", "７二成香"),
            ("6c6b", "６二圭"),
            ("5c5b", "５二全"),
            ("1c2b", "２二馬"),
        ] {
            let all = spelled(position, usi);
            assert!(all.contains(&name.to_string()), "{usi} {name} {all:?}");
        }
        // Without 打 only if no gold on the board can reach the square.
        let drop = spelled("sfen 4k4/9/9/9/9/9/9/4G4/8K b G 1", "G*5g");
        assert!(drop.contains(&"５七金打".to_string()));
        assert!(!drop.contains(&"５七金".to_string()));
        assert!(spelled(position, "G*5e").contains(&"５五金".to_string()));
    }
}
