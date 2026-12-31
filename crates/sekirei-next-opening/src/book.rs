//! Book states, read from the decision log of the USI engine
//! (`BookDecisionLog`, schema `sekirei-book-decision-v1`).

use serde::{Deserialize, Serialize};

/// What the book offered at one position.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BookState {
    /// A move the engine would play from the book.
    Hit,
    /// The book is switched off.
    Off,
    /// The book is on but no file was loaded.
    NoFile,
    /// The book file could not be read.
    LoadFailure,
    /// Past the configured last book ply.
    PastMaxPly,
    /// The position is not in the book.
    Unseen,
    /// Every candidate has too few plays.
    LowConfidence,
    /// Every candidate is illegal.
    Illegal,
    /// Every candidate loses by perpetual check.
    PerpetualCheck,
    /// Candidates were rejected for different reasons.
    Mixed,
    /// The game has already ended by repetition.
    TerminalRepetition,
    /// The log does not settle the state, for example without a game history.
    Unknown,
}

/// One book decision of the engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Decision {
    /// Game the engine assigned it to.
    pub game_id: String,
    /// Moves played before the position.
    pub ply: u32,
    /// SHA-256 of the position's SFEN.
    pub state_sha256: String,
    /// The move the book would play.
    pub selected: Option<String>,
    /// Why, or why not.
    pub state: BookState,
}

#[derive(Deserialize)]
struct RawDecision {
    schema: String,
    game_id: String,
    ply: u32,
    state_sha256: String,
    selected_action: Option<String>,
    fallback_reason: Option<String>,
    candidates: Vec<RawCandidate>,
}

#[derive(Deserialize)]
struct RawCandidate {
    confidence_pass: bool,
    legal: bool,
    perpetual_check_loss: Option<bool>,
}

impl RawCandidate {
    fn rejection(&self) -> BookState {
        if !self.legal {
            BookState::Illegal
        } else if !self.confidence_pass {
            BookState::LowConfidence
        } else if self.perpetual_check_loss == Some(true) {
            BookState::PerpetualCheck
        } else {
            BookState::Unknown
        }
    }
}

/// Read one `decision` line of the log. Without the game history the engine
/// cannot judge repetitions, so states that depend on it become
/// [`BookState::Unknown`].
pub fn parse_decision(line: &str, history_known: bool) -> Result<Decision, String> {
    let raw: RawDecision = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if raw.schema != "sekirei-book-decision-v1" {
        return Err(format!("unknown schema {}", raw.schema));
    }
    let state = match (
        raw.selected_action.is_some(),
        raw.fallback_reason.as_deref(),
    ) {
        (true, None) => BookState::Hit,
        (false, Some("use_book_false")) => BookState::Off,
        (false, Some("book_unavailable")) => BookState::NoFile,
        (false, Some("load_failure")) => BookState::LoadFailure,
        (false, Some("past_book_max_ply")) => BookState::PastMaxPly,
        (false, Some("terminal_repetition")) => BookState::TerminalRepetition,
        (false, Some("unseen_state")) => BookState::Unseen,
        // The engine names one reason for the whole list; look at each move.
        (false, Some("low_confidence" | "no_legal_candidate" | "perpetual_check_loss")) => {
            let mut reasons = raw.candidates.iter().map(RawCandidate::rejection);
            match reasons.next() {
                Some(first) if reasons.all(|reason| reason == first) => first,
                Some(_) => BookState::Mixed,
                None => BookState::Unknown,
            }
        }
        _ => BookState::Unknown,
    };
    let needs_history = matches!(
        state,
        BookState::Hit
            | BookState::PerpetualCheck
            | BookState::TerminalRepetition
            | BookState::Mixed
    );
    Ok(Decision {
        game_id: raw.game_id,
        ply: raw.ply,
        state_sha256: raw.state_sha256,
        selected: raw.selected_action,
        state: if needs_history && !history_known {
            BookState::Unknown
        } else {
            state
        },
    })
}

/// How one replayed game moved through the book.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BookPath {
    /// First position without a book move, if the replay reached one.
    pub exit: Option<usize>,
    /// First later position that has a book move again.
    pub rejoined: Option<usize>,
}

impl BookPath {
    /// Follow the states of consecutive positions, starting with the first one.
    pub fn new(states: &[BookState]) -> Self {
        let exit = states.iter().position(|&state| state != BookState::Hit);
        let rejoined = exit.and_then(|exit| {
            let later = states[exit..].iter().position(|&s| s == BookState::Hit)?;
            Some(exit + later)
        });
        Self { exit, rejoined }
    }

    /// Whether the very first position already had no book move.
    pub fn never_in_book(&self) -> bool {
        self.exit == Some(0)
    }
}
