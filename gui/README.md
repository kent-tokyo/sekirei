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

Needs Node.js 22 or later and a browser with WebAssembly SIMD.

## Features

- Play as either side against the engine at three strengths, or move both sides.
  Take back, resign, checkmate and repetition (including perpetual check).
- Analysis with up to four candidate lines, and an evaluation graph of the game.
- Record list with navigation, KIF export (even games), SFEN/USI copy and import.
- Optional NNUE: choose an unpacked weight file, for example `nn_r8` from the
  GitHub Release (`xz -d sekirei-halfkp-r8-v0.5.8.bin.xz`). No weight is
  bundled; without one the engine evaluates material only and plays weakly.

## Limits

The browser engine searches on one thread, to depth 8 and 100,000 nodes per
move, so it is much weaker than the native USI binary. Entering-king
declaration (入玉宣言) and clocks are not implemented.
