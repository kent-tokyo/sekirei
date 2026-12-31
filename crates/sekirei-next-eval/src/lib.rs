//! Research on evaluation methods that could replace Sekirei's NNUE.
//!
//! Nothing here is linked into the engine. [`tokenizer`] turns a position into
//! the 95 tokens that a Transformer teacher would read, [`dataset`] stores them
//! with what the teacher said, and [`policy`] numbers the moves. The other modules study
//! reverse futility pruning. Phase 0 reads what the search
//! observed at reverse futility pruning (RFP) cutoffs, together with a deeper
//! search of each cut position, and counts how often the deeper search
//! disagrees with the cutoff:
//!
//! - [`input`] reads and checks the JSON Lines records,
//! - [`outcome`] decides what one repeated search says about beta,
//! - [`summary`] counts the outcomes by depth, slack and `improving`,
//! - [`predict`] compares simple predictors of the outcome.

#![forbid(unsafe_code)]

pub mod dataset;
pub mod input;
pub mod outcome;
pub mod policy;
pub mod predict;
pub mod summary;
pub mod tokenizer;
