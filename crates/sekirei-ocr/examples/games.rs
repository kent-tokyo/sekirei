//! Prints random legal games as JSON lists of KIF moves, for accuracy tests.
//! `cargo run --release -p sekirei-ocr --example games -- 40 60 1`

use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::sfen::parse_position_cmd;

const WIDE: [char; 9] = ['１', '２', '３', '４', '５', '６', '７', '８', '９'];
const KANJI: [char; 9] = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];
const NAMES: [&str; 14] = [
    "歩", "香", "桂", "銀", "金", "角", "飛", "玉", "と", "成香", "成桂", "成銀", "馬", "龍",
];

fn main() {
    let args: Vec<u64> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let [games, plies, seed] = args[..] else {
        eprintln!("usage: games COUNT PLIES SEED");
        return;
    };
    let mut state = seed.max(1);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    let mut out = Vec::new();
    for _ in 0..games {
        let mut board = parse_position_cmd("startpos").expect("startpos");
        let mut last = None;
        let mut moves = Vec::new();
        for _ in 0..plies {
            let legal = generate_legal_moves(&mut board);
            if legal.is_empty() {
                break;
            }
            let m = legal[next() % legal.len()];
            let target = if last == Some(m.to) {
                "同　".to_string()
            } else {
                format!(
                    "{}{}",
                    WIDE[usize::from(m.to.file()) - 1],
                    KANJI[usize::from(m.to.rank()) - 1]
                )
            };
            let name = NAMES[m.piece_kind as usize];
            moves.push(match m.from {
                None => format!("\"{target}{name}打\""),
                Some(f) => format!(
                    "\"{target}{name}{}({}{})\"",
                    if m.promote { "成" } else { "" },
                    f.file(),
                    f.rank()
                ),
            });
            last = Some(m.to);
            board.do_move(m);
        }
        out.push(format!("[{}]", moves.join(",")));
    }
    println!("[{}]", out.join(","));
}
