use std::{fs, process::Command};

#[test]
fn book_cli_filters_games_and_records_eligible_corpus() {
    let temp = tempfile::tempdir().unwrap();
    let games = temp.path().join("games");
    fs::create_dir(&games).unwrap();
    fs::write(
        games.join("balanced.csa"),
        "V2.2\n'black_rate:Black:2600\n'white_rate:White:2400\nPI\n+7776FU\n%TORYO\n",
    )
    .unwrap();
    fs::write(
        games.join("unbalanced.csa"),
        "V2.2\n'black_rate:Black:2600\n'white_rate:White:2000\nPI\n+2726FU\n%TORYO\n",
    )
    .unwrap();
    fs::write(games.join("unknown.csa"), "V2.2\nPI\n+5756FU\n%TORYO\n").unwrap();

    let book = temp.path().join("book.jsonl");
    let run = |gap: &str| {
        Command::new(env!("CARGO_BIN_EXE_train"))
            .arg("--games")
            .arg(&games)
            .arg("--build-book")
            .arg(&book)
            .args([
                "--min-rate",
                "0",
                "--book-min-count",
                "1",
                "--book-max-rating-gap",
                gap,
            ])
            .output()
            .unwrap()
    };
    let built = run("200");
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let manifest_path = book.with_extension("manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["input_corpus"]["parsed_game_count"], 3);
    assert_eq!(manifest["input_corpus"]["eligible_game_count"], 1);
    assert_eq!(manifest["effective_parameters"]["max_rating_gap"], 200.0);
    assert_eq!(manifest["observation_count"], 1);

    let original_book = fs::read_to_string(&book).unwrap();
    assert!(original_book.contains("\"action\":\"7g7f\""));
    assert!(!original_book.contains("\"action\":\"2g2f\""));
    assert!(!original_book.contains("\"action\":\"5g5f\""));
    let original_manifest = fs::read(&manifest_path).unwrap();
    assert!(!run("199").status.success());
    assert_eq!(fs::read_to_string(&book).unwrap(), original_book);
    assert_eq!(fs::read(&manifest_path).unwrap(), original_manifest);
}
