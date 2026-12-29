# sekirei-ocr

Reads Japanese shogi game records (kifu) from images, in Pure Safe Rust. A small
network bundled with the crate reads each text line, and only moves that are
legal in the game so far are considered. Nothing leaves the machine.

```sh
cargo run --release -p sekirei-ocr --features cli -- page1.png page2.png > game.kif
```

```rust
let record = sekirei_ocr::Reader::new().read(image, sekirei_ocr::START_SFEN)?;
```

`image` is 8-bit grayscale. Moves the reader is unsure of are marked
`doubtful`, and reading stops at the first text no legal move explains.

## What it reads

- Horizontal printed or screen text: KIF listings, `▲７六歩 △３四歩`, numbered
  book style, light or dark background.
- Not supported: vertical text, handwriting, board diagrams, tilted photos, and
  several columns whose order is not left to right.

A move written without its starting square or 右左直上引寄 can be ambiguous; it
is then marked `doubtful`.

## Training

`scripts/ocr/` renders random move text with redistributable fonts and trains
the network; no game records or third-party images are used. See
[model/README.md](model/README.md) for the shipped weights and their accuracy.
