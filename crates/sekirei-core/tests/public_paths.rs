//! The types that moved to `sekirei-types` keep their `sekirei_core` paths and
//! signatures. `cargo-semver-checks` cannot follow a re-export into another
//! crate, so this compiles the old paths instead.

use sekirei_core::color::Color;
use sekirei_core::mv::{Move, MoveToken};
use sekirei_core::piece::{Piece, PieceKind};
use sekirei_core::square::{Direction, Square};

#[test]
fn moved_types_keep_their_paths_and_signatures() {
    let _: fn(Color) -> Color = Color::flip;
    let _: fn(Color) -> usize = Color::index;
    let _: (Color, Color) = (Color::Black, Color::White);

    let _: [fn(PieceKind) -> bool; 3] = [
        PieceKind::is_promotable,
        PieceKind::is_hand_piece,
        PieceKind::is_promoted,
    ];
    let _: [fn(PieceKind) -> PieceKind; 2] = [PieceKind::promoted, PieceKind::unpromoted];
    let _: fn(PieceKind) -> usize = PieceKind::index;
    let _: fn(u8) -> Option<PieceKind> = PieceKind::from_u8;
    let _: usize = PieceKind::COUNT;
    let _: fn(Color, PieceKind) -> Piece = Piece::new;

    let _: usize = Square::NUM;
    let _: fn(u8) -> Square = Square::from_index;
    let _: [fn(u8, u8) -> Square; 2] = [Square::from_fr, Square::from_shogi];
    let _: [fn(Square) -> u8; 5] = [
        Square::index,
        Square::file_0,
        Square::rank_0,
        Square::file,
        Square::rank,
    ];
    let _: fn(Square, Direction) -> Option<Square> = Square::step;
    let _: fn(Square) -> usize = Square::king_zone;
    let _: fn(Direction) -> (i8, i8) = Direction::delta;

    let _: fn(Square, Square, PieceKind, bool) -> Move = Move::normal;
    let _: fn(Square, PieceKind) -> Move = Move::drop;
    let _: fn(Move) -> bool = Move::is_drop;
    let _: fn(Move) -> u32 = Move::raw;
    let _: Option<MoveToken> = None;
}

/// Every free function, constant and type of the modules that moved to
/// `sekirei-nnue` is still reachable under its `sekirei_core` path.
#[test]
fn nnue_items_keep_their_paths() {
    use sekirei_core::halfkp::{self, HalfKpAcc, HalfKpNetwork};
    use sekirei_core::nnue::{self, EvalFileFormat, NnueAcc, NnueActivationSummary, NnueWeights};

    let _ = (
        nnue::BOARD_INPUT,
        nnue::HAND_THRESHOLDS,
        nnue::HAND_INPUT,
        nnue::INPUT,
        nnue::L1,
        nnue::L2,
        nnue::HAND_OFFSETS,
        nnue::HAND_MAX,
    );
    let _ = (
        nnue::hand_feature_index,
        nnue::weights,
        nnue::weights_active,
        nnue::load_weights,
        nnue::install_weights,
        nnue::load_evaluator,
        nnue::load_evaluator_bytes,
        nnue::read_weights,
        nnue::weights_file_len,
        nnue::read_weights_from_bytes,
        nnue::save_weights,
        nnue::weights_to_bytes,
        nnue::feature_index,
        nnue::feature_index_with_king,
    );
    let _ = (
        halfkp::FILE_VERSION,
        halfkp::PIECE_FEATURES,
        halfkp::INPUT_FEATURES,
        halfkp::HALF_DIMS,
        halfkp::HIDDEN,
        halfkp::DEFAULT_FV_SCALE,
        halfkp::MAX_EVAL,
        halfkp::MAX_FILE_BYTES,
        halfkp::TRANSFORMER_HASH,
        halfkp::NETWORK_HASH,
        halfkp::FILE_HASH,
    );
    let _ = (
        halfkp::board_feature,
        halfkp::hand_feature,
        halfkp::file_len,
        halfkp::is_halfkp_file,
        halfkp::is_halfkp_bytes,
        halfkp::read_network,
        halfkp::load_network,
        halfkp::install_network,
        halfkp::active_network,
        halfkp::is_active,
        halfkp::fv_scale,
        halfkp::set_fv_scale,
    );
    let _: Option<(
        HalfKpAcc,
        HalfKpNetwork,
        NnueAcc,
        NnueWeights,
        NnueActivationSummary,
        EvalFileFormat,
    )> = None;
}

#[cfg(feature = "evaluator_suspend")]
#[test]
fn evaluator_suspension_keeps_its_path() {
    use sekirei_core::nnue::{LoadedEvaluatorSuspension, suspend_loaded_evaluator};
    let _: fn() -> LoadedEvaluatorSuspension = suspend_loaded_evaluator;
}

#[test]
fn tt_write_snapshot_remains_constructible_by_downstream_users() {
    let snapshot = sekirei_core::tt::TtWriteSnapshot {
        attempted: 10,
        committed: 7,
        same_hash: 5,
        equal_depth_overwrites: 2,
        shallower_rejections: 1,
        collision_overwrites: 1,
    };
    assert_eq!(snapshot.attempted, 10);
}
