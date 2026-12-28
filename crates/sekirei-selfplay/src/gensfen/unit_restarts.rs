use super::RestartPool;

fn read(name: &str, text: &str, selected: bool) -> Result<(), String> {
    let path = std::env::temp_dir().join(format!(
        "sekirei-restart-pool-{name}-{}",
        std::process::id()
    ));
    std::fs::write(&path, text).unwrap();
    let result = RestartPool::read(path.to_str().unwrap(), 512, 0, 7, selected).map(|_| ());
    std::fs::remove_file(path).unwrap();
    result
}

/// A legal game of 160 plies: both kings step back and forth.
fn game(id: &str, selected_ply: &str) -> String {
    let cycle = ["5i5h", "5a5b", "5h5i", "5b5a"];
    let moves: Vec<_> = (0..160).map(|i| format!("\"{}\"", cycle[i % 4])).collect();
    format!(
        "{{\"source_game_id\":\"{id}\",\"moves\":[{}]{selected_ply}}}\n",
        moves.join(",")
    )
}

#[test]
fn restart_pools_reject_unusable_sources() {
    assert_eq!(read("ok", &game("a", ""), false), Ok(()));
    assert_eq!(
        read("mid", &game("a", ",\"selected_ply\":60"), true),
        Err("both middle (40–99) and late (100+) restart pools must contain a game".into())
    );
    let both = game("a", ",\"selected_ply\":60") + &game("b", ",\"selected_ply\":120");
    assert_eq!(read("both", &both, true), Ok(()));
    for (name, text, selected, reason) in [
        ("json", "{\n".to_owned(), false, "line 1"),
        ("twice", game("a", "").repeat(2), false, "duplicate"),
        ("unnamed", game("", ""), false, "invalid"),
        (
            "spaced",
            game("a", "").replacen("5i5h", "5i5h ", 1),
            false,
            "malformed",
        ),
        (
            "illegal",
            game("a", "").replacen("5i5h", "5i5e", 1),
            false,
            "a: ",
        ),
        ("unselected", game("a", ""), true, "needs selected_ply"),
        (
            "early",
            game("a", ",\"selected_ply\":3"),
            true,
            "outside restart range",
        ),
    ] {
        let error = read(name, &text, selected).unwrap_err();
        assert!(error.contains(reason), "{name}: {error}");
    }
    assert!(RestartPool::read("/nonexistent/pool", 512, 0, 7, false).is_err());
}
