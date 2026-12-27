//! The `sekirei` library re-exports the workspace's public crates.

#[test]
fn core_types_are_the_same_types() {
    let board: sekirei_core::board::Board = sekirei::board::Board::startpos();
    assert_eq!(
        sekirei::sfen::board_to_sfen(&board),
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
    );
}

#[cfg(feature = "stats")]
#[test]
fn stats_are_available() {
    let even = sekirei::stats::Wdl {
        wins: 10,
        draws: 0,
        losses: 10,
    };
    assert_eq!(sekirei::stats::estimate(even).elo, 0.0);
}

#[cfg(feature = "data")]
#[test]
fn data_is_available() {
    assert_eq!(sekirei::data::schema::MAX_SCHEMA_VERSION, 11);
}

#[cfg(feature = "book")]
#[test]
fn book_is_available() {
    assert_eq!(sekirei::book::position_key("a b - 7"), "a b -");
}
