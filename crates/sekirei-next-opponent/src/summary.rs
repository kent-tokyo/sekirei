//! Which budgets still misplay each position.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::record::{Position, Record, Role, Score};

/// Centipawns per logistic unit, the trainer's teacher scale. A convention for
/// comparing moves, not a calibrated probability of winning a game.
const CP_SCALE: f64 = 600.0;

/// Win probability of the side to move.
pub fn win_probability(score: Score) -> f64 {
    match score {
        Score::Cp(cp) => 1.0 / (1.0 + (-f64::from(cp) / CP_SCALE).exp()),
        Score::Mate(true) => 1.0,
        Score::Mate(false) => 0.0,
    }
}

/// What the ladder of one position showed.
#[derive(Debug)]
pub struct Finding {
    /// The move most repeats of the largest rung chose.
    pub deep_move: String,
    /// Loss of win probability against `deep_move`, per chosen move.
    pub loss: BTreeMap<String, f64>,
    /// Chosen moves per rung, smallest rung first.
    pub rungs: Vec<(u64, Vec<String>)>,
    /// Smallest rung from which no repeat loses `threshold` or more; `None` if
    /// the largest rung still does.
    pub safe_from: Option<u64>,
}

/// Judge one position. `None` if a rung or a verification is missing.
pub fn finding(records: &[Record], id: &str, threshold: f64) -> Option<Finding> {
    let mut rungs: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut verified: BTreeMap<String, f64> = BTreeMap::new();
    for r in records.iter().filter(|r| r.position_id == id) {
        match r.role {
            Role::Ladder => rungs.entry(r.budget).or_default().push(r.mv.clone()),
            // The score is the opponent's: the mover keeps the rest.
            Role::Verify => {
                verified.insert(r.mv.clone(), 1.0 - win_probability(r.score));
            }
        }
    }
    let largest = rungs.values().next_back()?;
    let count = |mv: &String| largest.iter().filter(|m| *m == mv).count();
    // Ties go to the earliest repeat.
    let deep_move = largest.iter().rev().max_by_key(|mv| count(mv))?.clone();
    let best = *verified.get(&deep_move)?;
    let mut loss = BTreeMap::new();
    for mv in rungs.values().flatten() {
        loss.insert(mv.clone(), best - *verified.get(mv)?);
    }
    let mut safe_from = None;
    for (&budget, moves) in rungs.iter().rev() {
        if moves.iter().any(|mv| loss[mv] >= threshold) {
            break;
        }
        safe_from = Some(budget);
    }
    Some(Finding {
        deep_move,
        loss,
        rungs: rungs.into_iter().collect(),
        safe_from,
    })
}

/// A Markdown table per position.
pub fn report(suite: &[Position], records: &[Record], threshold: f64) -> String {
    let mut out = String::new();
    for p in suite {
        let _ = writeln!(out, "\n## {}\n", p.id);
        let Some(f) = finding(records, &p.id, threshold) else {
            out.push_str("incomplete records\n");
            continue;
        };
        let safe = f.safe_from.map_or("never".to_string(), |n| n.to_string());
        let _ = writeln!(
            out,
            "deep move {}, safe from {safe} nodes (loss < {threshold})\n",
            f.deep_move
        );
        out.push_str("| nodes | chosen (loss) | known trap |\n|---:|---|---:|\n");
        for (budget, moves) in &f.rungs {
            let chosen: Vec<String> = moves
                .iter()
                .map(|mv| format!("{mv} ({:+.3})", f.loss[mv]))
                .collect();
            let trap = p.trap.as_ref().map_or("-".to_string(), |t| {
                let n = moves.iter().filter(|m| *m == t).count();
                format!("{n}/{}", moves.len())
            });
            let _ = writeln!(out, "| {budget} | {} | {trap} |", chosen.join(", "));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::SCHEMA_VERSION;

    fn record(role: Role, budget: u64, mv: &str, score: i32) -> Record {
        Record {
            schema_version: SCHEMA_VERSION,
            position_id: "p".into(),
            role,
            budget,
            nodes: budget,
            mv: mv.into(),
            score: Score::Cp(score),
            depth: 1,
        }
    }

    #[test]
    fn safe_from_is_the_first_rung_of_the_clean_tail() {
        let mut records = vec![
            record(Role::Ladder, 1, "good", 0),
            record(Role::Ladder, 2, "trap", 0),
            record(Role::Ladder, 3, "good", 0),
            record(Role::Ladder, 4, "good", 0),
            record(Role::Verify, 9, "good", 0),
            // The opponent likes the position after the trap.
            record(Role::Verify, 9, "trap", 300),
        ];
        let f = finding(&records, "p", 0.05).unwrap();
        assert_eq!(f.deep_move, "good");
        assert_eq!(f.safe_from, Some(3));
        assert!(f.loss["trap"] > 0.1);
        records.pop();
        assert!(finding(&records, "p", 0.05).is_none());
    }

    #[test]
    fn mate_scores_are_certain() {
        assert_eq!(win_probability(Score::Mate(true)), 1.0);
        assert_eq!(win_probability(Score::Mate(false)), 0.0);
        assert_eq!(win_probability(Score::Cp(0)), 0.5);
    }
}
