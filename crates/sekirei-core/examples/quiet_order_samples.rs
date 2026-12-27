//! Collect quiet candidates and a deeper own-NNUE search label.
//!
//! quiet_order_samples <r6.bin> <positions> [depth=10] [nodes=36000] [--verify-sfen]
//!
//! Input lines are USI positions (with an optional `position` prefix), SFEN,
//! or the six-column gensfen TSV. Each output line has a move-number-free
//! SFEN, the label's zero-based index, and the quiet rows in the order used to break V2 score ties.
//! A row contains the existing integer root key and three feature indices.
//! `--verify-sfen` expects each USI prefix followed by a tab and the expected SFEN.

use std::io::{BufRead, BufWriter, Write};
use std::path::Path;

use sekirei_core::search::quiet_order::feature_indices;
use sekirei_core::search::{SearchBound, SearchConfig, Searcher};
use sekirei_core::sfen::{board_to_sfen, parse_position_cmd_with_history};
use sekirei_core::tt::Tt;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::thread::Builder::new()
        .stack_size(sekirei_core::search::RECURSIVE_SEARCH_STACK_BYTES)
        .spawn(|| collect().map_err(|error| error.to_string()))?
        .join()
        .expect("sampling thread panicked")?;
    Ok(())
}

fn collect() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let verify_sfen = args.iter().any(|arg| arg == "--verify-sfen");
    args.retain(|arg| arg != "--verify-sfen");
    if !(2..=4).contains(&args.len()) {
        return Err(
            "usage: quiet_order_samples <r6.bin> <positions> [depth] [nodes] [--verify-sfen]"
                .into(),
        );
    }
    let depth: u32 = args.get(2).map_or(Ok(10), |value| value.parse())?;
    let nodes: u64 = args.get(3).map_or(Ok(36_000), |value| value.parse())?;
    if depth < 2 || nodes == 0 {
        return Err("depth must be at least two and node budget must be positive".into());
    }
    sekirei_core::halfkp::set_fv_scale(24)?;
    let format = sekirei_core::nnue::load_evaluator(Path::new(&args[0]))?;
    eprintln!("eval {} ({format:?})", args[0]);
    let positions = std::io::BufReader::new(std::fs::File::open(&args[1])?);
    let mut output = BufWriter::new(std::io::stdout().lock());
    let searcher = Searcher::new(Tt::new(16));
    for (line_no, line) in positions.lines().enumerate() {
        let input = line?;
        let input = input.trim();
        if input.is_empty() || input.starts_with('#') {
            continue;
        }
        let (input, expected) = if verify_sfen {
            let (prefix, sfen) = input.split_once('\t').ok_or_else(|| {
                format!("{}:{} expected a USI prefix and SFEN", args[1], line_no + 1)
            })?;
            (prefix, Some(sfen))
        } else {
            (input.split('\t').next().unwrap_or_default(), None)
        };
        let input = input.strip_prefix("position ").unwrap_or(input);
        let position = if input.starts_with("startpos") || input.starts_with("sfen ") {
            input.to_owned()
        } else {
            format!("sfen {input}")
        };
        let (mut board, history) = parse_position_cmd_with_history(&position)
            .map_err(|error| format!("{}:{} {error}", args[1], line_no + 1))?;
        if let Some(sfen) = expected
            && board_to_sfen(&board) != sfen
        {
            return Err(format!(
                "{}:{} move history does not reach expected SFEN",
                args[1],
                line_no + 1
            )
            .into());
        }
        searcher.clear_tt();
        let quiet = searcher.initial_v2_quiet_scores(&mut board);
        if quiet.len() < 2 {
            continue;
        }
        let (_, trace) = searcher.search_with_history_trace(
            &mut board,
            SearchConfig {
                max_depth: depth,
                node_limit: Some(nodes),
                ..SearchConfig::default()
            },
            &history,
        );
        let Some(iteration) = trace
            .last()
            .filter(|it| it.depth >= 2 && it.bound == SearchBound::Exact)
        else {
            continue;
        };
        let Some(label) = quiet
            .iter()
            .position(|(mv, _)| Some(*mv) == iteration.best_move)
        else {
            continue;
        };
        let sfen = board_to_sfen(&board);
        let key = sfen.rsplit_once(' ').ok_or("invalid generated SFEN")?.0;
        write!(output, "{key}\t{label}")?;
        for (mv, base) in quiet {
            let [piece, own, other] = feature_indices(&board, mv);
            write!(output, "\t{base},{piece},{own},{other}")?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
