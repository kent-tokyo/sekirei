//! Text forms of the schema enums.

use sekirei_data::schema::{GamePhase, SideToMove};

#[test]
fn enums_print_their_schema_spelling() {
    assert_eq!(GamePhase::Opening.to_string(), "opening");
    assert_eq!(GamePhase::Middlegame.to_string(), "middlegame");
    assert_eq!(GamePhase::Endgame.to_string(), "endgame");
    assert_eq!(SideToMove::Black.to_string(), "black");
    assert_eq!(SideToMove::White.to_string(), "white");
}
