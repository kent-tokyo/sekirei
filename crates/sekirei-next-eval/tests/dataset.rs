//! Teacher records: signs, moves and keys on fixed lines, damaged bytes, and
//! the split.

use sekirei_next_eval::dataset::{MAGIC, RECORD_BYTES, Record, RecordError, SHARED, position_key};
use sekirei_next_eval::tokenizer::{TokenError, Tokens};
use sekirei_types::color::Color;

#[allow(dead_code)]
#[path = "../examples/tokenize_gensfen.rs"]
mod tokenize_gensfen;

use tokenize_gensfen::{convert, tokenize};

// White is a rook down and lost the game: both signs are negative for White.
const WHITE: &str = "4k4/9/9/9/9/9/9/9/4K3R w - 2\t-900\t-1\t1\t5a4b\tg1";
// The same game one ply earlier, for Black.
const BLACK: &str = "4k4/9/9/9/9/9/9/9/4K4 b R 1\t900\t1\t0\tR*1i\tg1";
// WHITE's position from another game, mirrored left to right.
const MIRROR: &str = "4k4/9/9/9/9/9/9/9/R3K4 w - 2\t-880\t0\t1\t5a6b\tg2";

#[test]
fn scores_results_and_moves_stay_with_the_side_to_move() {
    let (black, game) = convert(BLACK).unwrap();
    assert_eq!(
        (black.score, black.result, black.ply, game),
        (900, 1, 0, "g1")
    );
    assert_eq!(black.side, Color::Black);
    // A rook drop (own hand token 87) on 1i (token 8).
    assert_eq!(black.best, (87 * 81 + 8) * 2);

    let (white, _) = convert(WHITE).unwrap();
    assert_eq!(
        (white.score, white.result, white.side),
        (-900, -1, Color::White)
    );
    // White's 5a4b is 5i6h from White's own seat.
    let at = |file: u16, rank: u16| (file - 1) * 9 + rank - 1;
    assert_eq!(white.best, (at(5, 9) * 81 + at(6, 8)) * 2);
    let tokens = white.tokens.as_array();
    assert_eq!(tokens[usize::from(at(5, 9))], 8);
    assert_eq!(tokens[usize::from(at(9, 1))], 21); // Black's rook

    let promotion = "4k4/9/9/4S4/9/9/9/9/4K4 b - 1\t10\t0\t0\t5d5c+\tg3";
    let (promotion, _) = convert(promotion).unwrap();
    assert_eq!(promotion.best, (at(5, 4) * 81 + at(5, 3)) * 2 + 1);
}

#[test]
fn unusable_lines_are_dropped_with_a_reason() {
    let sfen = "4k4/9/9/9/9/9/9/9/4K4 b R 1";
    let line = |rest: &str| format!("{sfen}\t{rest}");
    for (line, reason) in [
        ("only one column".into(), "columns"),
        ("nonsense\t1\t1\t0\tR*1i\tg".into(), "sfen"),
        (
            "9/9/9/9/9/9/9/9/4K4 b R 1\t1\t1\t0\tR*1i\tg".into(),
            "no king",
        ),
        (line("x\t1\t0\tR*1i\tg"), "score"),
        (line("3000\t1\t0\tR*1i\tg"), "decisive score"),
        (line("1\t2\t0\tR*1i\tg"), "result"),
        (line("1\t1\t-1\tR*1i\tg"), "ply"),
        (line("1\t1\t0\t??\tg"), "move"),
        (
            // A second unpromoted pawn on the file.
            "4k4/9/9/9/9/9/4P4/9/4K4 b P 1\t1\t1\t0\tP*5e\tg".into(),
            "move",
        ),
        (
            "4k4/9/9/9/4R4/9/9/9/4K4 w - 1\t1\t1\t0\t5a4b\tg".into(),
            "in check",
        ),
    ] {
        assert_eq!(convert(&line), Err(reason), "{line}");
    }
}

#[test]
fn records_survive_bytes_and_damage_is_refused() {
    let (record, _) = convert(WHITE).unwrap();
    let bytes = record.to_bytes();
    assert_eq!(Record::from_bytes(&bytes), Ok(record));
    let with = |at: usize, value: u8| {
        let mut b: [u8; RECORD_BYTES] = bytes;
        b[at] = value;
        Record::from_bytes(&b).unwrap_err()
    };
    let token = TokenError::Piece {
        index: 0,
        token: 29,
    };
    assert_eq!(with(0, 29), RecordError::Tokens(token));
    assert_eq!(with(0, 29).to_string(), "token 0: no piece has ID 29");
    for (at, value, name) in [
        (95, 2, "side"),
        (96, 2, "result"),
        (97, 2, "flags"),
        (103, 255, "move"),
        (108, bytes[108] ^ 1, "key"),
        (0, 1, "key"), // valid tokens, but not the ones the key was made from
    ] {
        assert_eq!(with(at, value), RecordError::Field(name));
        assert_eq!(with(at, value).to_string(), format!("bad {name}"));
    }
}

#[test]
fn the_split_marks_shared_positions_and_refuses_shared_games() {
    let train = format!("{BLACK}\n{WHITE}\n");
    let (a, b, report) = tokenize(&train, &format!("{MIRROR}\nbroken\n")).unwrap();
    assert_eq!((a.len(), b.len()), (8 + 2 * RECORD_BYTES, 8 + RECORD_BYTES));
    assert_eq!((&a[..8], &b[..8]), (&MAGIC[..], &MAGIC[..]));
    assert_eq!(b[8 + 97], SHARED); // the mirror image is in the training part
    assert_eq!(report["train"]["records"], 2);
    assert_eq!(report["train"]["shared_with_training"], 0);
    assert_eq!(report["train"]["game_ids"], serde_json::json!(["g1"]));
    assert_eq!(report["validation"]["lines"], 2);
    assert_eq!(report["validation"]["dropped"]["columns"], 1);
    assert_eq!(report["validation"]["shared_with_training"], 1);
    assert_eq!(report["validation"]["entering_king"], 0);

    let entered = "4K4/9/9/9/9/9/9/k8/9 b - 1\t0\t0\t0\t5a4a\tg4";
    let (_, _, report) = tokenize(entered, "").unwrap();
    assert_eq!(report["train"]["entering_king"], 1);

    let error = tokenize(&train, WHITE).unwrap_err();
    assert_eq!(error, "game g1 is in both parts");
}

#[test]
fn keys_ignore_mirroring_but_not_hands() {
    let key = |line: &str| position_key(&convert(line).unwrap().0.tokens);
    assert_eq!(key(WHITE), key(MIRROR));
    assert_ne!(key(WHITE), key(BLACK));
    let empty = Tokens::from_slice("s95-v1", &[0; 95]).unwrap();
    assert_eq!(position_key(&empty), position_key(&empty.mirrored()));
}
