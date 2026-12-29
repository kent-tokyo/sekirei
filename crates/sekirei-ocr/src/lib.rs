//! Reads Japanese shogi game records (kifu) from images.
//!
//! A small bundled network reads each text line, and only moves that are legal
//! in the game so far are considered. Everything runs locally.
//!
//! Supported: horizontal printed or screen text, such as KIF listings or
//! `▲７六歩 △３四歩`. Not supported: vertical text, handwriting, board
//! diagrams, and several columns whose reading order is not left to right.
//!
//! ```no_run
//! # let pixels = vec![255u8; 100 * 100];
//! let reader = sekirei_ocr::Reader::new();
//! let image = sekirei_ocr::Gray { width: 100, height: 100, pixels: &pixels };
//! let record = reader.read(image, sekirei_ocr::START_SFEN)?;
//! println!("{}", record.to_kif().unwrap_or_default());
//! # Ok::<(), String>(())
//! ```

mod ctc;
mod layout;
mod model;
mod notation;
#[cfg(all(target_arch = "wasm32", feature = "web"))]
mod web;

use std::collections::{HashMap, HashSet};

use sekirei_core::board::Board;
use sekirei_core::movegen::generate_legal_moves;
use sekirei_core::mv::Move;
use sekirei_core::sfen::{move_to_usi, parse_position_cmd};
use sekirei_core::square::Square;

pub use layout::Gray;

/// SFEN of an even game's starting position.
pub const START_SFEN: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// Games kept while reading, so that a later move can settle an earlier doubt.
const BEAM: usize = 32;
/// A move is unreadable if no legal move explains its text better than this
/// (natural log probability per character of its shortest spelling).
const UNREADABLE: f32 = -3.0;
/// Doubtful if the next best move is within this log probability.
const MARGIN: f32 = 2.0;

/// One move read from the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadMove {
    /// USI move, such as `7g7f`.
    pub usi: String,
    /// KIF text, such as `７六歩(77)`.
    pub kif: String,
    /// The text the network saw, before legal moves were considered.
    pub seen: String,
    /// The reading is not clear: check it against the image.
    pub doubtful: bool,
}

/// The game read from an image.
#[derive(Clone, Debug)]
pub struct Record {
    start_sfen: String,
    /// Moves in order.
    pub moves: Vec<ReadMove>,
    /// Text that no legal move explains. Reading stops there, because later
    /// moves depend on it.
    pub stopped_at: Option<String>,
}

impl Record {
    /// KIF of the moves read. `None` unless the game starts from the even
    /// position.
    pub fn to_kif(&self) -> Option<String> {
        if !notation::is_even_start(&self.start_sfen) {
            return None;
        }
        let mut out = String::from("手合割：平手\n手数----指手---------消費時間--\n");
        for (i, m) in self.moves.iter().enumerate() {
            out.push_str(&format!("{:>4} {}\n", i + 1, m.kif));
        }
        Some(out)
    }
}

/// A move-like stretch of one line.
struct Token {
    line: usize,
    start: usize,
    end: usize,
    text: String,
}

fn is_separator(c: char) -> bool {
    matches!(c, ' ' | '▲' | '△' | '▼' | '▽' | '☗' | '☖')
}

/// Finds the stretches of a line that look like moves: they name a piece and a
/// square, or say 同. Move numbers, times and headings do not.
fn tokens(line: usize, glyphs: &[ctc::Glyph], frames: usize) -> Vec<Token> {
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < glyphs.len() {
        if is_separator(glyphs[i].ch) {
            i += 1;
            continue;
        }
        let first = i;
        // A space inside an open parenthesis does not end the move.
        let mut open = false;
        while i < glyphs.len() && (!is_separator(glyphs[i].ch) || open && glyphs[i].ch == ' ') {
            open = (open || glyphs[i].ch == '(') && glyphs[i].ch != ')';
            i += 1;
        }
        match chunks.last_mut() {
            // "同 歩" is one move.
            Some(last) if glyphs[last.0..last.1].iter().map(|g| g.ch).eq(['同']) => last.1 = i,
            _ => chunks.push((first, i)),
        }
    }
    chunks
        .into_iter()
        .filter_map(|(a, b)| {
            let text: String = glyphs[a..b]
                .iter()
                .map(|g| g.ch)
                .filter(|&c| c != ' ')
                .collect();
            let piece = text
                .chars()
                .any(|c| "歩香桂銀金角飛玉王と杏圭全馬龍竜".contains(c));
            let same = text.contains('同');
            let square = text
                .chars()
                .any(|c| "１２３４５６７８９一二三四五六七八九".contains(c));
            if !(same
                || (piece && (square || text.contains(['打', '(']) || text.chars().count() >= 3)))
            {
                return None;
            }
            Some(Token {
                line,
                start: a.checked_sub(1).map_or(0, |p| glyphs[p].end),
                end: glyphs.get(b).map_or(frames, |g| g.start),
                text,
            })
        })
        .collect()
}

struct Path {
    board: Board,
    last: Option<Square>,
    moves: Vec<(Move, String, usize, bool)>,
    score: f32,
}

/// The bundled recognizer. Loading it is cheap; keep one for many images.
pub struct Reader {
    model: model::Model,
}

impl Default for Reader {
    fn default() -> Self {
        Self::new()
    }
}

impl Reader {
    /// Load the bundled weights.
    pub fn new() -> Self {
        Self {
            model: model::Model::bundled(),
        }
    }

    /// The text of each line as the network reads it, without any rules.
    pub fn read_text(&self, image: Gray) -> Vec<String> {
        layout::lines(image)
            .iter()
            .map(|line| {
                let probs = self.model.infer(&line.data, line.width);
                ctc::greedy(&self.model, &probs)
                    .iter()
                    .map(|g| g.ch)
                    .collect()
            })
            .collect()
    }

    /// Read the moves of an image, starting from `start_sfen`.
    ///
    /// Images of consecutive pages can be read one after another by passing the
    /// position reached so far.
    pub fn read(&self, image: Gray, start_sfen: &str) -> Result<Record, String> {
        let board = parse_position_cmd(&format!("sfen {start_sfen}"))?;
        let mut probs = Vec::new();
        let mut found = Vec::new();
        for line in layout::lines(image) {
            let p = self.model.infer(&line.data, line.width);
            let glyphs = ctc::greedy(&self.model, &p);
            found.extend(tokens(probs.len(), &glyphs, p.frames));
            probs.push(p);
        }

        let mut beam = vec![Path {
            board,
            last: None,
            moves: Vec::new(),
            score: 0.0,
        }];
        let mut stopped_at = None;
        for (index, token) in found.iter().enumerate() {
            let p = &probs[token.line];
            let mut next: Vec<(usize, Move, f32, bool)> = Vec::new();
            // Positions of the beam share most spellings: score each once.
            let mut cache: HashMap<String, Option<(f32, usize)>> = HashMap::new();
            for (parent, path) in beam.iter_mut().enumerate() {
                let legal = generate_legal_moves(&mut path.board);
                let mover = path.board.side_to_move;
                let mut scored: Vec<(Move, f32, usize)> = legal
                    .iter()
                    .filter_map(|&m| {
                        notation::spellings(m, mover, &legal, path.last)
                            .into_iter()
                            .filter_map(|text| {
                                *cache.entry(text).or_insert_with_key(|text| {
                                    let labels = self.labels(text)?;
                                    let score = ctc::score(p, token.start, token.end, &labels);
                                    Some((score, labels.len()))
                                })
                            })
                            .max_by(|a, b| a.0.total_cmp(&b.0))
                            .map(|(s, len)| (m, s, len))
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let Some(&(_, best, len)) = scored.first() else {
                    continue;
                };
                if best / (len as f32) < UNREADABLE {
                    continue;
                }
                let second = scored.get(1).map_or(f32::NEG_INFINITY, |s| s.1);
                let weak = best / (len as f32) < -0.3;
                for &(m, s, _) in scored.iter().take(BEAM).filter(|s| s.1 > best - 8.0) {
                    let doubtful = weak || s - second < MARGIN && s == best || s < best;
                    next.push((parent, m, path.score + s, doubtful));
                }
            }
            if next.is_empty() {
                // Headings above the record read as nonsense: skip them.
                if beam.iter().all(|path| path.moves.is_empty()) {
                    continue;
                }
                stopped_at = Some(token.text.clone());
                break;
            }
            next.sort_by(|a, b| b.2.total_cmp(&a.2));
            // Different move orders can reach one position: keep the best.
            let mut reached = HashSet::new();
            beam = next
                .into_iter()
                .filter_map(|(parent, m, score, doubtful)| {
                    let path = &beam[parent];
                    let mut board = path.board.clone();
                    board.do_move_for_search(m);
                    let mut moves = path.moves.clone();
                    moves.push((m, notation::kif(m, path.last), index, doubtful));
                    reached.insert((board.hash(), m.to)).then_some(Path {
                        board,
                        last: Some(m.to),
                        moves,
                        score,
                    })
                })
                .take(BEAM)
                .collect();
        }

        let moves = beam.first().map_or_else(Vec::new, |path| {
            path.moves
                .iter()
                .map(|(m, kif, token, doubtful)| ReadMove {
                    usi: move_to_usi(*m),
                    kif: kif.clone(),
                    seen: found[*token].text.clone(),
                    doubtful: *doubtful,
                })
                .collect()
        });
        Ok(Record {
            start_sfen: start_sfen.to_string(),
            moves,
            stopped_at,
        })
    }

    /// Class indices of `text`; `None` if the network cannot write it.
    fn labels(&self, text: &str) -> Option<Vec<usize>> {
        text.chars()
            .map(|c| {
                self.model
                    .charset
                    .iter()
                    .position(|&x| x == c)
                    .map(|i| i + 1)
            })
            .collect()
    }
}
