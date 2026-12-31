//! The opening benchmark: its positions, its measurements and their summary.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::book::BookState;
use crate::metrics::{percent, quantile, resampled_interval, shown};
use crate::split::Split;
use crate::strategy::{Opening, shape};
use crate::trace::{Score, ScoreBound, ScoreKind};

/// Schema of [`Position`] lines.
pub const POSITION_SCHEMA: &str = "sekirei-next-opening-position-v1";
/// Schema of [`Measurement`] lines.
pub const MEASUREMENT_SCHEMA: &str = "sekirei-next-opening-measurement-v1";
/// Schema of [`Lesson`] lines.
pub const LESSON_SCHEMA: &str = "sekirei-next-opening-lesson-v1";
/// Moves this close to the best one count as equally good.
pub const NEAR_CP: i32 = 20;

/// Positions listed with their moves.
const EXAMPLES: usize = 5;

/// Where the position lies relative to the book.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Still in the book.
    InBook,
    /// After the first position without a book move.
    Left,
    /// In the book again after leaving it.
    Rejoined,
}

/// One benchmark position.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    /// Always [`POSITION_SCHEMA`].
    pub schema: String,
    /// Unique name.
    pub position_id: String,
    /// The game, which also identifies the history.
    pub game_id: String,
    /// Smallest game of the group that must stay in one split.
    pub group_id: String,
    /// Entry of the source ledger.
    pub source: String,
    /// Its split.
    pub split: Split,
    /// Board, side to move and hands, without the move number.
    pub key: String,
    /// Moves from the initial position, space separated.
    pub moves_usi: String,
    /// Number of those moves.
    pub ply: u32,
    /// Type the whole opening of the game turned out to be.
    pub opening: Opening,
    /// Whether the side to move is in check.
    pub in_check: bool,
    /// What the development book offers.
    pub book_state: BookState,
    /// Relative to the book.
    pub phase: Phase,
    /// Plies since the book ended, unless still inside.
    pub exit_offset: Option<u32>,
    /// The book's move, if it has one.
    pub book_move: Option<String>,
}

impl Position {
    /// Band of the move number.
    pub fn band(&self) -> &'static str {
        match self.ply {
            0..=10 => "1〜10手",
            11..=20 => "11〜20手",
            21..=30 => "21〜30手",
            _ => "31手〜",
        }
    }
}

/// A move with its score for the side to move.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    /// The move.
    pub mv: String,
    /// Its score.
    pub score: Option<Score>,
}

/// What a search returned.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    /// Root moves in the order of the first iteration.
    pub initial_order: Vec<String>,
    /// The move returned.
    pub bestmove: Option<String>,
    /// Completed depth.
    pub depth: u32,
    /// Nodes used.
    pub nodes: u64,
    /// Time used.
    pub elapsed_us: u64,
}

/// Everything measured at one position.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    /// Always [`MEASUREMENT_SCHEMA`].
    pub schema: String,
    /// Run that wrote the record.
    pub run_id: String,
    /// The position.
    pub position_id: String,
    /// Legal moves ranked by the static policy of the engine.
    pub static_order: Vec<String>,
    /// Short search from empty tables.
    pub cold: Answer,
    /// Short search after the side to move searched its earlier turns.
    pub warm: Answer,
    /// The long search.
    pub reference: Answer,
    /// Best moves of a second long search that ranks several, at one depth.
    pub lines: Vec<Line>,
    /// Reference move minus each move in cp, both searched alone to one depth.
    /// `None` when that could not be measured.
    pub losses: BTreeMap<String, Option<i32>>,
}

/// A position to learn from.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lesson {
    /// Always [`LESSON_SCHEMA`].
    pub schema: String,
    /// `<source>-<game>+<ply>`.
    pub position_id: String,
    /// Board, side to move and hands.
    pub key: String,
    /// The move that led here.
    pub last_move: Option<String>,
    /// Moves played before.
    pub ply: u32,
    /// Root moves of a short search in the order it started with.
    pub order: Vec<String>,
    /// Best moves of a longer search, all scored at one depth.
    pub lines: Vec<Line>,
}

/// How much the reference move can be trusted.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Trust {
    /// Both long searches agree and the next move is clearly worse.
    Clear,
    /// The reference move is among several nearly equal ones.
    NearTie,
    /// The long searches disagree by more than a near tie.
    Unstable,
    /// The second long search has no usable scores.
    Unknown,
}

/// The value of an exact score that is no mate.
pub(crate) fn cp(score: Option<Score>) -> Option<i32> {
    score
        .filter(|s| s.kind == ScoreKind::Cp && s.bound == ScoreBound::Exact)
        .map(|s| s.value)
}

impl Measurement {
    /// How far to trust the reference move, and the moves that count as good
    /// as it: itself and the near ties of the second search.
    pub fn target(&self) -> Option<(Trust, BTreeSet<&str>)> {
        let reference = self.reference.bestmove.as_deref()?;
        let mut good = BTreeSet::from([reference]);
        // A later line can score above the first one, so take the best of all.
        let Some(top) = self.lines.iter().filter_map(|line| cp(line.score)).max() else {
            return Some((Trust::Unknown, good));
        };
        let near: BTreeSet<&str> = self
            .lines
            .iter()
            .filter(|line| cp(line.score).is_some_and(|value| top - value <= NEAR_CP))
            .map(|line| line.mv.as_str())
            .collect();
        let trust = match (near.contains(reference), near.len()) {
            (true, 1) => Trust::Clear,
            (true, _) => Trust::NearTie,
            (false, _) => Trust::Unstable,
        };
        if trust != Trust::Unstable {
            good.extend(near);
        }
        Some((trust, good))
    }
}

/// Read JSONL. The schema of every line must be `schema`.
pub fn read<T: DeserializeOwned>(text: &str, schema: &str) -> Result<Vec<T>, String> {
    #[derive(Deserialize)]
    struct Header {
        schema: String,
    }
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            let fail = |e: String| format!("line {}: {e}", i + 1);
            let header: Header = serde_json::from_str(line).map_err(|e| fail(e.to_string()))?;
            if header.schema != schema {
                return Err(fail(format!("unknown schema {}", header.schema)));
            }
            serde_json::from_str(line).map_err(|e| fail(e.to_string()))
        })
        .collect()
}

/// Everything wrong with a position set: repeated names or positions, and
/// positions, games or groups found in two splits.
pub fn check(positions: &[Position]) -> Vec<String> {
    let mut problems = Vec::new();
    let mut ids = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let mut place: BTreeMap<(&str, &str), Split> = BTreeMap::new();
    for p in positions {
        if !ids.insert(&p.position_id) {
            problems.push(format!("repeated position_id {}", p.position_id));
        }
        if !keys.insert(&p.key) {
            problems.push(format!(
                "{}: the position is already in the set",
                p.position_id
            ));
        }
        if p.moves_usi.split_whitespace().count() != p.ply as usize {
            problems.push(format!("{}: ply is not the number of moves", p.position_id));
        }
        if shape(&p.key).is_none() {
            problems.push(format!("{}: unreadable key", p.position_id));
        }
        for (what, value) in [
            ("position", &p.key),
            ("game", &p.game_id),
            ("group", &p.group_id),
        ] {
            if *place.entry((what, value)).or_insert(p.split) != p.split {
                problems.push(format!(
                    "{}: its {what} is also in another split",
                    p.position_id
                ));
            }
        }
    }
    problems
}

type Pair<'a> = (&'a Position, &'a Measurement);

/// Share of the positions where `hit` holds, with its interval over groups.
fn share(rows: &[Pair], hit: impl Fn(&Measurement) -> bool) -> String {
    let outcomes = rows
        .iter()
        .map(|(p, m)| (p.group_id.as_str(), f64::from(u8::from(hit(m)))));
    let hits = rows.iter().filter(|(_, m)| hit(m)).count();
    match resampled_interval(outcomes) {
        Some((low, high)) => format!(
            "{}（{:.1}〜{:.1}）",
            percent(hits, rows.len()),
            100.0 * low,
            100.0 * high
        ),
        None => "—".into(),
    }
}

fn rank(order: &[String], good: &BTreeSet<&str>) -> Option<usize> {
    order
        .iter()
        .position(|m| good.contains(m.as_str()))
        .map(|i| i + 1)
}

fn reference(m: &Measurement) -> BTreeSet<&str> {
    m.reference.bestmove.as_deref().into_iter().collect()
}

fn good(m: &Measurement) -> BTreeSet<&str> {
    m.target().map(|(_, good)| good).unwrap_or_default()
}

fn order_table(out: &mut String, rows: &[Pair]) {
    type Order = (&'static str, fn(&Measurement) -> &Vec<String>);
    type Goal = (&'static str, fn(&Measurement) -> BTreeSet<&str>);
    let orders: [Order; 3] = [
        ("A 根の初期順（履歴を引き継ぐ）", |m| {
            &m.warm.initial_order
        }),
        ("A' 根の初期順（履歴なし）", |m| {
            &m.cold.initial_order
        }),
        ("B 静的policy", |m| &m.static_order),
    ];
    let goals: [Goal; 2] = [("参照手", reference), ("同等の手", good)];
    out.push_str(
        "| 順位 | 目標 | 1位 | 3位以内 | 5位以内 | 中央値 |\n|---|---|---:|---:|---:|---:|\n",
    );
    for (name, order) in orders {
        for (goal, wanted) in goals {
            let within = |n| {
                share(rows, move |m| {
                    rank(order(m), &wanted(m)).is_some_and(|r| r <= n)
                })
            };
            let mut ranks: Vec<usize> = rows
                .iter()
                .filter_map(|(_, m)| rank(order(m), &wanted(m)))
                .collect();
            ranks.sort_unstable();
            let _ = writeln!(
                out,
                "| {name} | {goal} | {} | {} | {} | {} |",
                within(1),
                within(3),
                within(5),
                shown(quantile(&ranks, 0.5))
            );
        }
    }
}

/// Agreement and loss of one way to choose a move.
fn choice_row<'a>(
    out: &mut String,
    label: &str,
    rows: &[Pair<'a>],
    choice: impl Fn(&'a Position, &'a Measurement) -> Option<&'a str>,
) {
    let mut losses = Vec::new();
    let (mut same, mut fine, mut differ, mut missing) = (0, 0, 0, 0);
    for &(p, m) in rows {
        let Some(mv) = choice(p, m) else {
            continue;
        };
        fine += usize::from(good(m).contains(mv));
        if reference(m).contains(mv) {
            same += 1;
            continue;
        }
        differ += 1;
        match m.losses.get(mv).copied().flatten() {
            Some(loss) => losses.push(loss),
            None => missing += 1,
        }
    }
    losses.sort_unstable();
    let total = same + differ;
    let _ = writeln!(
        out,
        "| {label} | {total} | {} | {} | {} | {} | {} | {} |",
        percent(same, total),
        percent(fine, total),
        shown(quantile(&losses, 0.5)),
        shown(quantile(&losses, 0.9)),
        percent(losses.iter().filter(|&&l| l > 50).count(), total),
        percent(missing, differ),
    );
}

const CHOICE_HEAD: &str = "| 区分 | 局面 | 参照手と一致 | 同等の手と一致 | 損失の中央値 | p90 | 損失50 cp超 | 不一致のうち欠測 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n";

/// Markdown summary of one split. The sealed split shows only its size.
pub fn report(positions: &[Position], measurements: &[Measurement], split: Split) -> String {
    let members: Vec<&Position> = positions.iter().filter(|p| p.split == split).collect();
    let mut out = String::new();
    let distinct = |f: fn(&Position) -> &str| {
        let names: BTreeSet<&str> = members.iter().copied().map(f).collect();
        names.len()
    };
    let _ = writeln!(
        out,
        "## {split:?}\n\n局面 {}、棋譜 {}、群 {}",
        members.len(),
        distinct(|p| &p.game_id),
        distinct(|p| &p.group_id),
    );
    if split == Split::Sealed {
        out.push_str("\n封印集合なので測定値は出さない。\n");
        return out;
    }
    let by_id: BTreeMap<&str, &Measurement> = measurements
        .iter()
        .map(|m| (m.position_id.as_str(), m))
        .collect();
    let rows: Vec<Pair> = members
        .iter()
        .filter_map(|p| Some((*p, *by_id.get(p.position_id.as_str())?)))
        .filter(|(_, m)| m.target().is_some())
        .collect();
    let _ = writeln!(
        out,
        "測定済み {}、未測定 {}",
        rows.len(),
        members.len() - rows.len()
    );

    let mut trust: BTreeMap<Trust, usize> = BTreeMap::new();
    for (kind, _) in rows.iter().filter_map(|(_, m)| m.target()) {
        *trust.entry(kind).or_default() += 1;
    }
    let count = |kind| trust.get(&kind).copied().unwrap_or(0);
    let _ = writeln!(
        out,
        "参照手：明確 {}、僅差（{NEAR_CP} cp以内に複数） {}、不安定 {}、不明 {}\n",
        count(Trust::Clear),
        count(Trust::NearTie),
        count(Trust::Unstable),
        count(Trust::Unknown),
    );
    let trusted: Vec<Pair> = rows
        .iter()
        .copied()
        .filter(|(_, m)| {
            let kind = m.target().map(|(kind, _)| kind);
            matches!(kind, Some(Trust::Clear | Trust::NearTie))
        })
        .collect();
    out.push_str("全局面\n\n");
    order_table(&mut out, &rows);
    out.push_str("\n参照手が明確か僅差の局面だけ\n\n");
    order_table(&mut out, &trusted);

    let _ = write!(out, "\n短い探索（定跡OFF）\n\n{CHOICE_HEAD}");
    choice_row(
        &mut out,
        "全体（履歴を引き継ぐ）",
        &rows,
        |_, m| m.warm.bestmove.as_deref(),
    );
    choice_row(&mut out, "全体（履歴なし）", &rows, |_, m| {
        m.cold.bestmove.as_deref()
    });
    for (label, choice) in [
        (
            "明確・僅差だけ（履歴を引き継ぐ）",
            (|m| &m.warm) as fn(&Measurement) -> &Answer,
        ),
        ("明確・僅差だけ（履歴なし）", |m| &m.cold),
    ] {
        choice_row(&mut out, label, &trusted, |_, m| {
            choice(m).bestmove.as_deref()
        });
    }
    let mut strata: BTreeMap<String, Vec<Pair>> = BTreeMap::new();
    for &(p, m) in &rows {
        let shape = shape(&p.key);
        let mut add = |name: String| strata.entry(name).or_default().push((p, m));
        add(format!("戦型 {}", opening_name(p.opening)));
        add(format!("手数 {}", p.band()));
        if p.in_check {
            add("王手".into());
        }
        if shape.is_some_and(|s| s.in_hand > 0) {
            add("持ち駒あり".into());
        }
        if shape.is_some_and(|s| s.bishops_traded) {
            add("角交換".into());
        }
    }
    for (name, rows) in &strata {
        choice_row(&mut out, name, rows, |_, m| m.warm.bestmove.as_deref());
    }

    let _ = write!(out, "\n標準の定跡設定（定跡ON）\n\n{CHOICE_HEAD}");
    let phase = |wanted| -> Vec<Pair> {
        rows.iter()
            .copied()
            .filter(|(p, _)| p.phase == wanted)
            .collect()
    };
    choice_row(
        &mut out,
        "定跡手の直接採用",
        &phase(Phase::InBook),
        |p, _| p.book_move.as_deref(),
    );
    choice_row(
        &mut out,
        "離脱後の探索",
        &phase(Phase::Left),
        |_, m| m.warm.bestmove.as_deref(),
    );
    choice_row(
        &mut out,
        "再合流での定跡手",
        &phase(Phase::Rejoined),
        |p, _| p.book_move.as_deref(),
    );

    let mut worst: Vec<(i32, Pair)> = trusted
        .iter()
        .filter_map(|&(p, m)| {
            let loss = m.losses.get(m.warm.bestmove.as_deref()?).copied()??;
            Some((loss, (p, m)))
        })
        .collect();
    worst.sort_by_key(|&(loss, (p, _))| (std::cmp::Reverse(loss), &p.position_id));
    out.push_str("\n損失の大きい例（明確・僅差だけ、履歴を引き継ぐ）\n\n");
    out.push_str("| 局面 | 手順 | 選んだ手 | 参照手 | 損失 |\n|---|---|---|---|---:|\n");
    for (loss, (p, m)) in worst.iter().take(EXAMPLES) {
        let _ = writeln!(
            out,
            "| {} | `startpos moves {}` | {} | {} | {loss} |",
            p.position_id,
            p.moves_usi,
            m.warm.bestmove.as_deref().unwrap_or_default(),
            m.reference.bestmove.as_deref().unwrap_or_default(),
        );
    }

    let time = |f: fn(&Measurement) -> u64| {
        let mut times: Vec<u64> = rows.iter().map(|(_, m)| f(m)).collect();
        times.sort_unstable();
        format!(
            "{}／{}",
            shown(quantile(&times, 0.5)),
            shown(quantile(&times, 0.95))
        )
    };
    let _ = writeln!(
        out,
        "\n探索時間（µs、中央値／p95）：短い探索 {}、参照 {}",
        time(|m| m.warm.elapsed_us),
        time(|m| m.reference.elapsed_us),
    );
    out
}

/// An order of the root moves of each position, by name.
pub struct Order<'a> {
    /// Name in the table.
    pub name: &'a str,
    /// The order at one position.
    pub of: &'a dyn Fn(&Position, &Measurement) -> Vec<String>,
}

/// Markdown table of how often each order has the reference move near its top.
/// The first order is the one the others are compared with.
pub fn compare_orders(
    positions: &[Position],
    measurements: &[Measurement],
    split: Split,
    orders: &[Order],
) -> String {
    let by_id: BTreeMap<&str, &Measurement> = measurements
        .iter()
        .map(|m| (m.position_id.as_str(), m))
        .collect();
    let rows: Vec<Pair> = positions
        .iter()
        .filter(|p| p.split == split && split != Split::Sealed)
        .filter_map(|p| Some((p, *by_id.get(p.position_id.as_str())?)))
        .filter(|(_, m)| m.reference.bestmove.is_some())
        .collect();
    // Rank of the reference move and of the best near tie.
    let ranks: Vec<Vec<[Option<usize>; 2]>> = orders
        .iter()
        .map(|order| {
            rows.iter()
                .map(|&(p, m)| {
                    let order = (order.of)(p, m);
                    [rank(&order, &reference(m)), rank(&order, &good(m))]
                })
                .collect()
        })
        .collect();
    let within = |rank: Option<usize>, n: usize| rank.is_some_and(|r| r <= n);
    let percent_of = |list: &[[Option<usize>; 2]], goal: usize, n: usize| {
        percent(
            list.iter().filter(|r| within(r[goal], n)).count(),
            list.len(),
        )
    };
    let mut out = format!(
        "{split:?}：{}局面\n\n| 順位 | 1位 | 3位以内 | 5位以内 | 順位の中央値 | 同等の手が3位以内 | \
         3位以内の差（ポイント、95%区間） |\n|---|---:|---:|---:|---:|---:|---:|\n",
        rows.len()
    );
    for (order, list) in orders.iter().zip(&ranks) {
        let mut places: Vec<usize> = list.iter().filter_map(|r| r[0]).collect();
        places.sort_unstable();
        let gains: Vec<(&str, f64)> = rows
            .iter()
            .zip(list.iter().zip(&ranks[0]))
            .map(|((p, _), (new, old))| {
                let hit = |r: &[Option<usize>; 2]| f64::from(u8::from(within(r[0], 3)));
                (p.group_id.as_str(), 100.0 * (hit(new) - hit(old)))
            })
            .collect();
        let mean = gains.iter().map(|g| g.1).sum::<f64>() / gains.len().max(1) as f64;
        let gain = resampled_interval(gains)
            .filter(|_| order.name != orders[0].name)
            .map_or("—".into(), |(low, high)| {
                format!("{mean:+.1}（{low:+.1}〜{high:+.1}）")
            });
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {gain} |",
            order.name,
            percent_of(list, 0, 1),
            percent_of(list, 0, 3),
            percent_of(list, 0, 5),
            shown(quantile(&places, 0.5)),
            percent_of(list, 1, 3),
        );
    }
    out.push_str("\n5位以内に入らなかった参照手（明確・僅差の局面だけ）\n\n| 戦型 | 局面 |");
    for order in orders {
        let _ = write!(out, " {} |", order.name);
    }
    let _ = writeln!(out, "\n|---|---:|{}", "---:|".repeat(orders.len()));
    for opening in [
        Opening::BothStatic,
        Opening::Opposed,
        Opening::BothRanging,
        Opening::Unknown,
    ] {
        let members: Vec<usize> = (0..rows.len())
            .filter(|&i| rows[i].0.opening == opening)
            .filter(|&i| {
                let trust = rows[i].1.target().map(|(trust, _)| trust);
                matches!(trust, Some(Trust::Clear | Trust::NearTie))
            })
            .collect();
        let _ = write!(out, "| {} | {} |", opening_name(opening), members.len());
        for list in &ranks {
            let missed = members.iter().filter(|&&i| !within(list[i][0], 5)).count();
            let _ = write!(out, " {} |", percent(missed, members.len()));
        }
        out.push('\n');
    }
    out
}

fn opening_name(opening: Opening) -> &'static str {
    match opening {
        Opening::BothStatic => "相居飛車",
        Opening::Opposed => "対抗形",
        Opening::BothRanging => "相振り飛車",
        Opening::Unknown => "不明",
    }
}
