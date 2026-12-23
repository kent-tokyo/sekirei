use super::*;

#[test]
fn slider_probe_without_an_occupied_blocker_has_no_attacker() {
    let board = Board::startpos();
    let square = Square::from_shogi(5, 5);
    for direction in 0..8 {
        assert!(!first_slider_attacker(
            &board,
            square,
            Color::Black,
            Bitboard::EMPTY,
            direction,
            false,
        ));
    }
}
