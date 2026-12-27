//! Emit position key, HalfKP score, teacher score and signed king-zone features.
//!
//! king_zone_samples <nn.bin> <positions> [depth=10] [nodes=36000]

use std::io::{BufRead, BufWriter, Write};
use std::path::Path;

use sekirei_core::king_zone::KingZone;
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
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=4).contains(&args.len()) {
        return Err("usage: king_zone_samples <nn.bin> <positions> [depth] [nodes]".into());
    }
    let depth: u32 = args.get(2).map_or(Ok(10), |value| value.parse())?;
    let nodes: u64 = args.get(3).map_or(Ok(36_000), |value| value.parse())?;
    if depth < 2 || nodes == 0 {
        return Err("depth must be at least two and node budget must be positive".into());
    }
    sekirei_core::halfkp::set_fv_scale(24)?;
    let format = sekirei_core::nnue::load_evaluator(Path::new(&args[0]))?;
    let network = sekirei_core::halfkp::active_network().ok_or("expected HalfKP weights")?;
    eprintln!("eval {} ({format:?})", args[0]);

    let positions = std::io::BufReader::new(std::fs::File::open(&args[1])?);
    let mut out = BufWriter::new(std::io::stdout().lock());
    let searcher = Searcher::new(Tt::new(16));
    for (line_no, line) in positions.lines().enumerate() {
        let input = line?;
        let input = input.trim();
        if input.is_empty() || input.starts_with('#') {
            continue;
        }
        let input = input.split('\t').next().unwrap_or_default();
        let input = input.strip_prefix("position ").unwrap_or(input);
        let position = if input.starts_with("startpos") || input.starts_with("sfen ") {
            input.to_owned()
        } else {
            format!("sfen {input}")
        };
        let (mut board, history) = parse_position_cmd_with_history(&position)
            .map_err(|error| format!("{}:{} {error}", args[1], line_no + 1))?;
        let base = board.evaluate_halfkp(network, 24);
        let zone = KingZone::from_board(&board);
        searcher.clear_tt();
        let (_, trace) = searcher.search_with_history_trace(
            &mut board,
            SearchConfig {
                max_depth: depth,
                node_limit: Some(nodes),
                ..SearchConfig::default()
            },
            &history,
        );
        let Some(label) = trace
            .last()
            .filter(|it| it.depth >= 2 && it.bound == SearchBound::Exact && it.score.abs() < 3000)
        else {
            continue;
        };
        let sfen = board_to_sfen(&board);
        let key = sfen.rsplit_once(' ').ok_or("invalid generated SFEN")?.0;
        write!(out, "{key}\t{base}\t{}", label.score)?;
        for (index, sign) in zone.features(board.side_to_move) {
            write!(out, "\t{index}:{sign}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
