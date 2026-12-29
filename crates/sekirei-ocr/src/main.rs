//! `sekirei-ocr IMAGE.png...`: print the KIF of a game record in images.

use std::process::ExitCode;

fn load(path: &str) -> Result<(usize, usize, Vec<u8>), String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let size = reader.output_buffer_size().ok_or("image is too large")?;
    let mut buffer = vec![0; size];
    let info = reader.next_frame(&mut buffer).map_err(|e| e.to_string())?;
    let channels = info.color_type.samples();
    let gray = buffer[..info.buffer_size()]
        .chunks_exact(channels)
        .map(|p| {
            let luma = if channels >= 3 {
                (299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])) / 1000
            } else {
                u32::from(p[0])
            };
            // Transparent pixels show the white page behind them.
            let alpha = if channels % 2 == 0 {
                u32::from(p[channels - 1])
            } else {
                255
            };
            ((luma * alpha + 255 * (255 - alpha)) / 255) as u8
        })
        .collect();
    Ok((info.width as usize, info.height as usize, gray))
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let text = args.first().is_some_and(|a| a == "--text");
    if text {
        args.remove(0);
    }
    if args.is_empty() {
        eprintln!("usage: sekirei-ocr [--text] IMAGE.png...  (pages of one game, in order)");
        return ExitCode::FAILURE;
    }
    let reader = sekirei_ocr::Reader::new();
    let mut moves = Vec::new();
    let mut board = sekirei_core::sfen::parse_position_cmd("startpos").expect("startpos");
    for path in &args {
        let (width, height, pixels) = match load(path) {
            Ok(image) => image,
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let image = sekirei_ocr::Gray {
            width,
            height,
            pixels: &pixels,
        };
        if text {
            reader
                .read_text(image)
                .iter()
                .for_each(|line| println!("{line}"));
            continue;
        }
        let record = match reader.read(image, &sekirei_core::sfen::board_to_sfen(&board)) {
            Ok(record) => record,
            Err(error) => {
                eprintln!("{path}: {error}");
                return ExitCode::FAILURE;
            }
        };
        for m in &record.moves {
            match sekirei_core::sfen::move_from_usi(&m.usi, &board) {
                Ok(mv) => {
                    board.do_move(mv);
                }
                Err(error) => {
                    eprintln!("{path}: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let stopped = record.stopped_at.clone();
        moves.extend(record.moves);
        if let Some(seen) = stopped {
            eprintln!(
                "{path}: stopped after move {}: cannot read {seen:?}",
                moves.len()
            );
            break;
        }
    }
    if !text {
        println!("手合割：平手\n手数----指手---------消費時間--");
        for (i, m) in moves.iter().enumerate() {
            println!("{:>4} {}", i + 1, m.kif);
            if m.doubtful {
                eprintln!("check move {}: read {:?} as {}", i + 1, m.seen, m.kif);
            }
        }
    }
    ExitCode::SUCCESS
}
