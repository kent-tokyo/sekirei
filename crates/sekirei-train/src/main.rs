// Checkpoint metadata's `json!` invocation has grown past the default
// macro recursion limit (many `.meta.json` fields, several per-neuron
// arrays).
#![recursion_limit = "512"]

//! Sekirei NNUE trainer — supervised learning from CSA game files.
//!
//! # Usage
//!
//!   cargo run --release -p train -- --games /path/to/csa_dir --output weights.bin
//!
//! # Data
//!
//! Download floodgate game archives from:
//!   <http://wdoor.c.u-tokyo.ac.jp/shogi/>
//! Extract .csa files into a directory and pass it as --games.

mod artifact_io;
mod book;
mod cli;
mod csa;
mod dataset_reader;
mod diagnostics;
mod exporter;
mod position_dataset;
mod position_store;
mod positions;
mod scored;
mod teacher_cache;
mod trainer;

use cli::*;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sekirei_core::board::Board;
use sekirei_core::{
    eval::{NnueOutputMode, set_nnue_output_mode},
    nnue::{load_weights, save_weights},
    sfen::{board_to_sfen, move_from_usi, move_to_usi},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use artifact_io::{copy_atomic, write_atomic, write_atomic_stream};
use csa::{CsaGame, parse_csa};
use exporter::export_game;
use position_dataset::{PositionDataset, PositionStorage};
use scored::load_scored;
use trainer::{ConflictMaskLayer, FreezeLayer, LrSchedule, ReplayComponent, Trainer};

// ---- CLI argument parsing ----

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            std::process::exit(1);
        }
    };

    if args.positions_audit_only {
        if let Err(error) = load_position_inputs(&args) {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
        return;
    }

    let teacher_identity = match configure_teacher(&args) {
        Ok(identity) => identity,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    eprintln!("Teacher evaluator: {teacher_identity}");
    let initial_weights = match load_initial_weights(&args) {
        Ok(weights) => weights,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    if let Some((_, identity)) = &initial_weights {
        eprintln!("Initial weights: {identity} (fresh Adam state)");
    }

    let git_commit = git_commit_hash();

    // ---- explicit root-ranking mode ----
    // This is intentionally isolated from scalar CSA/positions training.
    if let Some(pair_path) = &args.ranking_pairs_path {
        run_ranking(
            &args,
            pair_path,
            initial_weights.as_ref(),
            git_commit.as_deref(),
        );
        return;
    }

    // ---- positions mode (shogiesa JSONL) ----
    if let Some(pos_path) = &args.positions_path {
        run_positions(
            &args,
            pos_path,
            &teacher_identity,
            initial_weights.as_ref(),
            git_commit.as_deref(),
        );
        return;
    }

    run_csa_games(
        &args,
        &teacher_identity,
        initial_weights.as_ref(),
        git_commit.as_deref(),
    );
}

#[cfg(test)]
#[path = "cli/tests.rs"]
mod tests;
