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
