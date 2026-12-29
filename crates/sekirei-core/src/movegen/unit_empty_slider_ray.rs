use super::*;

#[test]
fn slider_probe_without_an_occupied_blocker_has_no_attacker() {
    let square = Square::from_shogi(5, 5);
    for (direction, rays) in RAY_ATTACKS.iter().enumerate() {
        let ray = rays[square.index() as usize];
        assert!(!first_slider_attacker(ray, Bitboard::EMPTY, ray, direction));
    }
}
