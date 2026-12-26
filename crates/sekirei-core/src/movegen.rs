//! Pseudo-legal and legal move generation, plus check detection.

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::color::Color;
use crate::mv::Move;
use crate::piece::PieceKind;
use crate::square::{Direction, Square};
use std::cell::RefCell;

mod threats;
pub(crate) use threats::{attacks_by_class, threat_class};

#[cfg(test)]
#[path = "movegen/unit_see_lva_groups.rs"]
mod see_lva_groups_tests;

#[cfg(test)]
#[path = "movegen/unit_attack_union.rs"]
mod attack_union_tests;

#[cfg(test)]
mod single_move_tests;

#[cfg(test)]
#[path = "movegen/unit_move_buffer.rs"]
mod move_buffer_tests;

#[cfg(test)]
#[path = "movegen/unit_king_capture.rs"]
mod king_capture_tests;

#[cfg(test)]
#[path = "movegen/unit_legality_probe.rs"]
mod legality_probe_tests;

#[cfg(test)]
#[path = "movegen/unit_diagnostic_coverage.rs"]
mod diagnostic_coverage_tests;

#[cfg(test)]
#[path = "movegen/unit_mate_in_one.rs"]
mod mate_in_one_tests;

#[cfg(test)]
#[path = "movegen/unit_empty_slider_ray.rs"]
mod empty_slider_ray_tests;

mod attacks;
pub use attacks::*;
mod see;
pub(crate) use see::*;
mod tables;
use tables::*;
mod pseudo;
pub(crate) use pseudo::*;
mod legal;
pub use legal::*;
mod constraints;
pub use constraints::*;
mod diagnostic;
pub use diagnostic::*;
mod lists;
pub use lists::*;
mod buffer;
pub use buffer::*;
mod mate_one;
pub use mate_one::*;
