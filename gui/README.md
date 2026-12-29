# Sekirei GUI

A browser GUI for playing and analysing with Sekirei, built with React and
[shadcn/ui](https://ui.shadcn.com). The engine runs in a Web Worker through the
published [`sekirei-wasm`](../crates/sekirei-wasm/README.md) package; there is
no server and nothing leaves the browser.

```sh
cd gui
npm ci
npm run dev      # http://localhost:5173
npm test
npm run build    # static files in dist/
```

Needs Node.js 22 or later, a browser with WebAssembly SIMD, and, to build the
image reader, Rust with the `wasm32-unknown-unknown` target and
[wasm-pack](https://github.com/rustwasm/wasm-pack).

## Features

- Play as either side against the engine at three strengths, or move both sides.
  Even games and handicap games (駒落ち). Click, tap or drag pieces.
  Take back, resign, checkmate and repetition (including perpetual check).
- Analysis: up to four candidate lines you can replay on the board, an arrow for
  the best move, a win-rate bar, an evaluation graph, marks on bad moves after
  analysing the whole game, and a mate search up to 15 plies.
- Time controls (main time and byoyomi, or sudden death) and the 27-point
  entering-king declaration (入玉宣言).
- Replaced games are kept (the last 20) and can be reopened from the menu;
  overwriting later moves can be undone.
- On phones the best line is shown under the board, and a landscape layout puts
  the board beside the record.
- Records: import KIF (file or paste, UTF-8 or Shift_JIS), SFEN or a USI
  `position` command; export KIF; copy SFEN/USI.
- Keys: ←/→ one move, Home/End, `f` flips the board, Esc closes a replayed line.
- Optional NNUE: choose the released `.bin.xz` (menu → NNUE) or an unpacked
  weight file. No weight is bundled; without one the engine evaluates material
  only and plays weakly.
- The current game, settings and the weight file are kept in the browser
  (localStorage and IndexedDB) and restored on the next visit.

- Import a kifu from an image (choose or paste): the moves are read in the
  browser by [`sekirei-ocr`](../crates/sekirei-ocr/README.md), shown beside the
  image for correction, then loaded. Even games, horizontal printed or screen
  text.

## Limits

The browser engine searches on one thread, to depth 8 and 100,000 nodes per
move, so it is much weaker than the native USI binary. Entering-king
KI2/CSA records, KIF board diagrams and
variations are not implemented (only the main line of a KIF is read).
