//! What a repeated search says about a node that RFP cut.

/// How far a reported score can be trusted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bound {
    /// The score itself.
    Exact,
    /// The true score is at least this.
    Lower,
    /// The true score is at most this.
    Upper,
}

/// Why a repeated search ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndReason {
    /// It reached the target depth.
    Completed,
    /// It ran out of nodes.
    NodeLimit,
    /// It was stopped from outside.
    Aborted,
    /// The position or its history could not be rebuilt.
    HistoryMismatch,
    /// It proved a mate.
    Mate,
    /// The position is a game-ending repetition.
    Repetition,
    /// The side to move can declare an entering-king win.
    Declaration,
}

impl EndReason {
    /// The search did not finish, so its score says nothing.
    pub fn is_unfinished(self) -> bool {
        matches!(
            self,
            Self::NodeLimit | Self::Aborted | Self::HistoryMismatch
        )
    }

    /// The game is decided, so a score in centipawns does not apply.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Mate | Self::Repetition | Self::Declaration)
    }
}

/// Outcome of the comparison with the original beta.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// The score is below beta: the cutoff does not survive the deeper search.
    Overturned,
    /// The score is at least beta.
    Held,
    /// Unfinished, or a bound on the wrong side of beta.
    Unknown,
    /// Decided by mate, repetition or declaration; counted apart.
    Terminal,
}

/// Compare a repeated search with the beta of the node RFP cut. All scores are
/// from the side to move at that node.
pub fn classify(beta: i32, end: EndReason, result: Option<(Bound, i32)>) -> Outcome {
    if end.is_unfinished() {
        return Outcome::Unknown;
    }
    if end.is_terminal() {
        return Outcome::Terminal;
    }
    match result {
        Some((Bound::Exact | Bound::Upper, score)) if score < beta => Outcome::Overturned,
        Some((Bound::Exact | Bound::Lower, score)) if score >= beta => Outcome::Held,
        _ => Outcome::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::{Bound::*, EndReason::*, Outcome::*, classify};

    #[test]
    fn exact_scores_and_one_sided_bounds_around_beta() {
        for (bound, score, expected) in [
            (Exact, 99, Overturned),
            (Exact, 100, Held),
            (Exact, 101, Held),
            (Upper, 99, Overturned),
            (Upper, 100, Unknown),
            (Upper, 101, Unknown),
            (Lower, 99, Unknown),
            (Lower, 100, Held),
            (Lower, 101, Held),
        ] {
            assert_eq!(
                classify(100, Completed, Some((bound, score))),
                expected,
                "{bound:?} {score}"
            );
        }
        assert_eq!(classify(100, Completed, None), Unknown);
        assert_eq!(classify(i32::MIN, Completed, Some((Exact, i32::MIN))), Held);
    }

    #[test]
    fn unfinished_and_terminal_searches_ignore_the_score() {
        for end in [NodeLimit, Aborted, HistoryMismatch] {
            assert_eq!(classify(100, end, Some((Exact, 101))), Unknown);
            assert!(!end.is_terminal());
        }
        for end in [Mate, Repetition, Declaration] {
            assert_eq!(classify(100, end, Some((Exact, 900_000))), Terminal);
            assert_eq!(classify(100, end, None), Terminal);
        }
    }
}
