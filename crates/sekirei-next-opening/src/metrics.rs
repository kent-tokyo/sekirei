//! What the short search missed, and how much it cost.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::book::{BookPath, BookState};
use crate::trace::{Case, Role, Score, ScoreBound, ScoreKind, Search, Trace};

/// Why the short search did not return the reference move.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Miss {
    /// The reference move is not among the root moves of the first iteration.
    NotOrdered,
    /// The reference move takes the lead in the very iteration that the short
    /// budget interrupted, and its turn had not come. Searching it earlier
    /// could have found it.
    CutBeforeReached,
    /// As above, but its search in that iteration had finished; only the
    /// repetition with a wider window was missing.
    CutWhileResolving,
    /// The short search switched away from the reference move in the
    /// interrupted iteration, and more nodes undid the switch.
    SwitchedInCutIteration,
    /// Every completed iteration of the short search examined the reference
    /// move and preferred another; it takes the lead only deeper.
    RejectedThenReversed,
    /// The records do not settle it.
    Unknown,
}

impl Miss {
    /// All of them, in report order.
    pub const ALL: [Self; 6] = [
        Self::NotOrdered,
        Self::CutBeforeReached,
        Self::CutWhileResolving,
        Self::SwitchedInCutIteration,
        Self::RejectedThenReversed,
        Self::Unknown,
    ];

    /// Label in the report.
    pub fn label(self) -> &'static str {
        match self {
            Self::NotOrdered => "初期順位になし",
            Self::CutBeforeReached => "打ち切られた反復で未到達",
            Self::CutWhileResolving => "打ち切られた反復で再探索待ち",
            Self::SwitchedInCutIteration => "打ち切られた反復で乗り換え",
            Self::RejectedThenReversed => "完了した反復で読んだ後に逆転",
            Self::Unknown => "不明",
        }
    }
}

/// Whether a longer search still prefers the reference move.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stability {
    /// It does.
    Holds,
    /// It returns to the move of the short search.
    Reverted,
    /// It prefers a third move.
    Moved,
}

impl Stability {
    fn label(self) -> &'static str {
        match self {
            Self::Holds => "参照手のまま",
            Self::Reverted => "短い探索の手に戻る",
            Self::Moved => "別の手",
        }
    }
}

/// A loss above this is listed as clear.
pub const CLEAR_LOSS_CP: i32 = 50;

impl Comparison {
    /// Whether the reference move is better by more than [`CLEAR_LOSS_CP`] and
    /// a longer search agrees with it.
    pub fn is_clear_miss(&self) -> bool {
        self.loss > Some(CLEAR_LOSS_CP) && self.stability == Some(Stability::Holds)
    }
}

/// The short search of one position against its reference.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// Move of the short search.
    pub short: String,
    /// Move of the reference search.
    pub reference: String,
    /// One-based place of the reference move in the first iteration.
    pub initial_rank: Option<usize>,
    /// Set when the moves differ.
    pub miss: Option<Miss>,
    /// Reference move minus short move in cp, both searched alone to one depth
    /// within the reference budget.
    pub loss: Option<i32>,
    /// The same difference at the depth the short search completed.
    pub same_depth: Option<i32>,
    /// Whether a mate score kept `loss` from being a cp difference.
    pub loss_is_mate: bool,
    /// Result of the confirming search, when the moves differ.
    pub stability: Option<Stability>,
}

fn valid(search: &Search) -> Option<&str> {
    search.bestmove.as_deref().filter(|_| search.depth > 0)
}

/// Whether the longer search first repeats the shorter one exactly.
fn extends(short: &Search, reference: &Search) -> bool {
    short.initial_order == reference.initial_order
        && short.iterations.iter().filter(|it| it.completed).all(|a| {
            reference.iterations.iter().any(|b| {
                b.completed
                    && (a.depth, a.nodes, &a.bestmove, a.score)
                        == (b.depth, b.nodes, &b.bestmove, b.score)
            })
        })
}

fn miss(short: &Search, reference: &Search, wanted: &str) -> Miss {
    if short.initial_order.is_empty() || !extends(short, reference) {
        return Miss::Unknown;
    }
    if !short.initial_order.iter().any(|m| m == wanted) {
        return Miss::NotOrdered;
    }
    // The depth from which the reference move led to the end.
    let lead = reference
        .iterations
        .iter()
        .rev()
        .filter(|it| it.bestmove.is_some())
        .take_while(|it| it.bestmove.as_deref() == Some(wanted))
        .last()
        .map(|it| it.depth);
    match lead {
        None => Miss::Unknown,
        Some(depth) if depth <= short.depth => Miss::SwitchedInCutIteration,
        Some(depth) if depth > short.depth + 1 => Miss::RejectedThenReversed,
        Some(_) if short.interrupted_moves.iter().any(|m| m == wanted) => Miss::CutWhileResolving,
        Some(_) => Miss::CutBeforeReached,
    }
}

/// Reference move minus short move, when both have exact cp at one depth.
fn difference(case: &Case, role: Role, reference: &str, short: &str) -> (Option<i32>, bool) {
    let (Some(a), Some(b)) = (case.forced(role, reference), case.forced(role, short)) else {
        return (None, false);
    };
    let exact = |search: &Search| {
        search
            .score
            .filter(|s| s.bound == ScoreBound::Exact && search.depth > 0)
    };
    match (exact(a), exact(b)) {
        (Some(x), Some(y)) if x.kind == ScoreKind::Mate || y.kind == ScoreKind::Mate => {
            (None, true)
        }
        (Some(Score { value: x, .. }), Some(Score { value: y, .. })) if a.depth == b.depth => {
            (Some(x - y), false)
        }
        _ => (None, false),
    }
}

/// Compare the two searches of a position. `None` when either is missing or
/// completed no iteration.
pub fn compare(case: &Case) -> Option<Comparison> {
    let short = case.search(Role::Short)?;
    let reference = case.search(Role::Reference)?;
    let (a, b) = (valid(short)?, valid(reference)?);
    let differs = a != b;
    let (loss, loss_is_mate) = difference(case, Role::Loss, b, a);
    let confirm = case.search(Role::Confirm).and_then(valid);
    Some(Comparison {
        short: a.to_string(),
        reference: b.to_string(),
        initial_rank: short
            .initial_order
            .iter()
            .position(|m| m == b)
            .map(|i| i + 1),
        miss: differs.then(|| miss(short, reference, b)),
        loss,
        same_depth: difference(case, Role::SameDepth, b, a).0,
        loss_is_mate,
        stability: confirm.filter(|_| differs).map(|best| match best {
            best if best == b => Stability::Holds,
            best if best == a => Stability::Reverted,
            _ => Stability::Moved,
        }),
    })
}

/// Nearest-rank quantile of sorted values.
pub fn quantile<T: Copy>(sorted: &[T], q: f64) -> Option<T> {
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted.get(rank.max(1) - 1).copied()
}

/// 95% interval of a mean. Whole groups are redrawn, because positions of one
/// group resemble each other.
pub fn resampled_interval<'a>(
    outcomes: impl IntoIterator<Item = (&'a str, f64)>,
) -> Option<(f64, f64)> {
    let mut groups: BTreeMap<&str, (f64, u32)> = BTreeMap::new();
    for (name, value) in outcomes {
        let group = groups.entry(name).or_default();
        group.0 += value;
        group.1 += 1;
    }
    let groups: Vec<_> = groups.into_values().collect();
    if groups.is_empty() {
        return None;
    }
    // xorshift64 with a fixed seed, so that a report can be repeated.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut shares: Vec<f64> = (0..2_000)
        .map(|_| {
            let (mut sum, mut total) = (0.0, 0);
            for _ in 0..groups.len() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let group = groups[(state % groups.len() as u64) as usize];
                sum += group.0;
                total += group.1;
            }
            sum / f64::from(total)
        })
        .collect();
    shares.sort_by(f64::total_cmp);
    quantile(&shares, 0.025).zip(quantile(&shares, 0.975))
}

pub(crate) fn percent(part: usize, whole: usize) -> String {
    if whole == 0 {
        "—".into()
    } else {
        format!("{:.1}%", 100.0 * part as f64 / whole as f64)
    }
}

pub(crate) fn shown<T: ToString>(value: Option<T>) -> String {
    value.map_or("—".into(), |v| v.to_string())
}

fn group_row(out: &mut String, label: &str, total: usize, rows: &[&Comparison]) {
    let mut ranks: Vec<usize> = rows.iter().filter_map(|c| c.initial_rank).collect();
    ranks.sort_unstable();
    let within = |n| percent(ranks.iter().filter(|&&r| r <= n).count(), rows.len());
    let agree = rows.iter().filter(|c| c.miss.is_none()).count();
    let _ = writeln!(
        out,
        "| {label} | {total} | {} | {agree}（{}） | {} | {} | {} | {} |",
        rows.len(),
        percent(agree, rows.len()),
        within(1),
        within(3),
        within(5),
        shown(quantile(&ranks, 0.5)),
    );
}

/// Markdown tables for a whole trace. `examples` is the number of costly
/// positions listed.
pub fn report(trace: &Trace, examples: usize) -> String {
    let mut out = String::new();
    let paths: Vec<_> = trace
        .replays
        .iter()
        .map(|r| (r, BookPath::new(&r.states)))
        .collect();
    let mut exits: BTreeMap<BookState, usize> = BTreeMap::new();
    for (replay, path) in &paths {
        if let Some(exit) = path.exit {
            *exits.entry(replay.states[exit]).or_default() += 1;
        }
    }
    let count = |f: &dyn Fn(&BookPath) -> bool| paths.iter().filter(|(_, p)| f(p)).count();
    let mut exit_plies: Vec<usize> = paths.iter().filter_map(|(_, p)| p.exit).collect();
    exit_plies.sort_unstable();
    let _ = writeln!(
        out,
        "## 定跡\n\n- 棋譜 {}、初手から未登録 {}、途中離脱 {}、離脱なし {}、再合流 {}\n- 離脱手数の中央値 {}",
        paths.len(),
        count(&|p| p.never_in_book()),
        count(&|p| p.exit.is_some_and(|e| e > 0)),
        count(&|p| p.exit.is_none()),
        count(&|p| p.rejoined.is_some()),
        shown(quantile(&exit_plies, 0.5)),
    );
    for (state, n) in &exits {
        let _ = writeln!(out, "- 離脱理由 {state:?}: {n}");
    }

    let compared: Vec<(&Case, Option<Comparison>)> =
        trace.cases.iter().map(|c| (c, compare(c))).collect();
    let valid: Vec<&Comparison> = compared.iter().filter_map(|(_, c)| c.as_ref()).collect();
    out.push_str(
        "\n## 短い探索と参照の一致\n\n| 区分 | 局面 | 有効 | 一致 | 参照手が初期1位 | 3位以内 | 5位以内 | 初期順位の中央値 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    group_row(&mut out, "全体", compared.len(), &valid);
    let mut offsets: Vec<u32> = trace.cases.iter().map(|c| c.position.exit_offset).collect();
    offsets.sort_unstable();
    offsets.dedup();
    for offset in offsets {
        let group = || {
            compared
                .iter()
                .filter(|(c, _)| c.position.exit_offset == offset)
        };
        let rows: Vec<&Comparison> = group().filter_map(|(_, c)| c.as_ref()).collect();
        group_row(&mut out, &format!("離脱+{offset}"), group().count(), &rows);
    }

    let agreements = compared.iter().filter_map(|(case, c)| {
        Some((
            case.position.game_id.as_str(),
            f64::from(u8::from(c.as_ref()?.miss.is_none())),
        ))
    });
    if let Some((low, high)) = resampled_interval(agreements) {
        let _ = writeln!(
            out,
            "\n一致率の95%区間（棋譜単位の再標本化）: {:.1}〜{:.1}%",
            100.0 * low,
            100.0 * high
        );
    }

    out.push_str("\n## 見落としの原因\n\n| 原因 | 件数 | 同じ深さで参照手が上 | 同じ深さで同点以下 | 比較不能 | 長い探索でも参照手 | 元の手に戻る | 別の手 | 明確な見落とし |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for cause in Miss::ALL {
        let rows: Vec<_> = valid.iter().filter(|c| c.miss == Some(cause)).collect();
        let gap = |f: &dyn Fn(Option<i32>) -> bool| rows.iter().filter(|c| f(c.same_depth)).count();
        let kept = |s| rows.iter().filter(|c| c.stability == Some(s)).count();
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            cause.label(),
            rows.len(),
            gap(&|g| g.is_some_and(|g| g > 0)),
            gap(&|g| g.is_some_and(|g| g <= 0)),
            gap(&|g| g.is_none()),
            kept(Stability::Holds),
            kept(Stability::Reverted),
            kept(Stability::Moved),
            rows.iter().filter(|c| c.is_clear_miss()).count(),
        );
    }
    let _ = writeln!(
        out,
        "\n明確な見落とし：損失が{CLEAR_LOSS_CP} cpを超え、さらに長い探索でも参照手を選んだもの"
    );

    let missed: Vec<(&Case, &Comparison)> = compared
        .iter()
        .filter_map(|(case, c)| Some((*case, c.as_ref().filter(|c| c.miss.is_some())?)))
        .collect();
    let mut costly: Vec<_> = missed.iter().filter(|(_, c)| c.loss.is_some()).collect();
    costly.sort_by_key(|(_, c)| std::cmp::Reverse(c.loss));
    let mut losses: Vec<i32> = costly.iter().filter_map(|(_, c)| c.loss).collect();
    losses.sort_unstable();
    let _ = writeln!(
        out,
        "\n## 損失（参照手−短い探索の手、cp）\n\n- 不一致 {}、測定できた {}、詰みで除外 {}、欠測 {}\n- 中央値 {}、p90 {}、最大 {}、0以下 {}",
        missed.len(),
        losses.len(),
        missed.iter().filter(|(_, c)| c.loss_is_mate).count(),
        missed
            .iter()
            .filter(|(_, c)| c.loss.is_none() && !c.loss_is_mate)
            .count(),
        shown(quantile(&losses, 0.5)),
        shown(quantile(&losses, 0.9)),
        shown(losses.last()),
        losses.iter().filter(|&&l| l <= 0).count(),
    );

    let worst: Vec<_> = costly.iter().filter(|(_, c)| c.loss > Some(0)).collect();
    let _ = writeln!(out, "\n## 損失の大きい例");
    for (case, c) in worst.iter().take(examples) {
        example(&mut out, case, c);
    }
    let _ = writeln!(out, "\n## 明確な見落としの例");
    for (case, c) in worst
        .iter()
        .filter(|(_, c)| c.is_clear_miss())
        .take(examples)
    {
        example(&mut out, case, c);
    }
    out
}

fn example(out: &mut String, case: &Case, c: &Comparison) {
    let p = &case.position;
    let _ = writeln!(
        out,
        "\n- `{}`（{:?}）: 短い探索 {}、参照 {}（初期{}位）、損失 {}、同じ深さ {}、{}、長い探索では{}\n  `position {} moves {}`",
        p.position_id,
        p.book_state,
        c.short,
        c.reference,
        shown(c.initial_rank),
        shown(c.loss),
        shown(c.same_depth),
        c.miss.unwrap_or(Miss::Unknown).label(),
        c.stability.map_or("不明", Stability::label),
        p.start_sfen,
        p.moves_usi,
    );
}
