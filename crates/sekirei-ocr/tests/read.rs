//! Reads a screenshot of a short KIF listing with the bundled weights.

use sekirei_ocr::{Gray, Reader, START_SFEN};

fn fixture(name: &str) -> (usize, usize, Vec<u8>) {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::File::open(path).unwrap();
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buffer).unwrap();
    let channels = info.color_type.samples();
    let gray = buffer[..info.buffer_size()]
        .chunks_exact(channels)
        .map(|p| p[0])
        .collect();
    (info.width as usize, info.height as usize, gray)
}

#[test]
fn reads_a_kif_screenshot() {
    let (width, height, pixels) = fixture("kif.png");
    let image = Gray {
        width,
        height,
        pixels: &pixels,
    };
    let record = Reader::new().read(image, START_SFEN).unwrap();
    let moves: Vec<&str> = record.moves.iter().map(|m| m.usi.as_str()).collect();
    assert_eq!(moves, ["7g7f", "3c3d", "8h2b+", "3a2b", "B*4e"]);
    assert_eq!(record.stopped_at, None);
    assert!(record.to_kif().unwrap().contains("4 同　銀(31)"));
}

#[test]
fn a_blank_page_has_no_moves() {
    let pixels = vec![255; 200 * 100];
    let image = Gray {
        width: 200,
        height: 100,
        pixels: &pixels,
    };
    let record = Reader::new().read(image, START_SFEN).unwrap();
    assert!(record.moves.is_empty());
}

#[test]
fn reads_light_text_on_a_dark_page() {
    let (width, height, mut pixels) = fixture("kif.png");
    for p in &mut pixels {
        *p = 255 - *p;
    }
    let image = Gray {
        width,
        height,
        pixels: &pixels,
    };
    let record = Reader::default().read(image, START_SFEN).unwrap();
    assert_eq!(record.moves.len(), 5);
    assert!(
        Reader::default()
            .read_text(image)
            .iter()
            .any(|line| line.contains('歩'))
    );
}

#[test]
fn stops_at_the_first_move_that_is_not_legal() {
    let (width, height, pixels) = fixture("kif.png");
    // The same listing twice: its first move cannot be played again.
    let twice = [pixels.clone(), pixels].concat();
    let image = Gray {
        width,
        height: height * 2,
        pixels: &twice,
    };
    let record = Reader::new().read(image, START_SFEN).unwrap();
    assert_eq!(record.moves.len(), 5);
    assert!(record.stopped_at.is_some());
}

#[test]
fn kif_is_only_written_for_even_games() {
    let pixels = vec![255; 64 * 64];
    let image = Gray {
        width: 64,
        height: 64,
        pixels: &pixels,
    };
    let lance_handicap = "lnsgkgsn1/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";
    let record = Reader::new().read(image, lance_handicap).unwrap();
    assert_eq!(record.to_kif(), None);
    assert!(Reader::new().read(image, "not a position").is_err());
}

#[test]
fn an_image_of_the_wrong_size_has_no_lines() {
    let image = Gray {
        width: 10,
        height: 10,
        pixels: &[0; 5],
    };
    assert!(Reader::new().read_text(image).is_empty());
}
