import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { beforeAll, describe, expect, it } from "vitest";
import { initSync } from "sekirei-wasm";
import { handlers } from "../engine/handlers";
import { kifMove } from "./notation";
import { outcomeOf, parsePositionText, toKif, type Ply } from "./game";
import { parseSfen } from "./sfen";
import { HANDICAPS } from "./handicap";
import { decodeKif, parseKif } from "./kif";
import { mistakeAt } from "./evaluation";

let start = "";
beforeAll(() => {
  const require = createRequire(import.meta.url);
  initSync({ module: readFileSync(require.resolve("sekirei-wasm/sekirei_wasm_bg.wasm")) });
  start = handlers.init(undefined).startSfen;
});

function play(sfen: string, moves: string[]): Ply[] {
  const ply = (state: ReturnType<typeof handlers.inspect>, usi?: string): Ply => ({
    sfen: state.sfen,
    usi,
    inCheck: state.inCheck,
    noMoves: state.legalMoves.length === 0,
  });
  const plies = [ply(handlers.inspect({ sfen }))];
  for (const usi of moves) plies.push(ply(handlers.apply({ sfen: plies.at(-1)!.sfen, usi }), usi));
  return plies;
}

describe("sfen and notation", () => {
  it("parses the start position and hands", () => {
    expect(parseSfen(start).board[8][4]).toMatchObject({ color: "b", kind: "K" });
    expect(parseSfen("4k4/9/9/9/9/9/9/9/4K4 b 2Pb 1").hands).toEqual({ b: { P: 2 }, w: { B: 1 } });
  });

  it("writes KIF moves including 同 and 成", () => {
    const plies = play(start, ["7g7f", "3c3d", "8h2b+", "3a2b", "B*4e"]);
    const text = toKif(plies, null)!;
    expect(text).toContain("７六歩(77)");
    expect(text).toContain("２二角成(88)");
    expect(text).toContain("同　銀(31)");
    expect(text).toContain("４五角打");
    expect(kifMove(start, "2g2f")).toBe("２六歩(27)");
  });

  it("reads position commands", () => {
    expect(parsePositionText("position startpos moves 7g7f", start)).toEqual({ sfen: start, moves: ["7g7f"] });
    expect(parsePositionText(`sfen ${start}`, start).sfen).toBe(start);
  });
});

describe("outcomes", () => {
  it("detects mate", () => {
    const plies = play("4k4/9/4P4/9/9/9/9/9/4K4 b G 1", ["G*5b"]);
    expect(outcomeOf(plies)).toEqual({ winner: "b", reason: "詰み" });
  });

  it("detects a fourfold repetition", () => {
    const cycle = ["2h3h", "8b7b", "3h2h", "7b8b"];
    expect(outcomeOf(play(start, [...cycle, ...cycle]))).toBeNull();
    expect(outcomeOf(play(start, [...cycle, ...cycle, ...cycle]))).toEqual({ reason: "千日手" });
  });

  it("makes perpetual check a loss for the checker", () => {
    const cycle = ["5a4a", "5e4e", "4a5a", "4e5e"];
    const sfen = "4k4/9/9/9/4R4/9/9/9/K8 w - 1";
    // White king steps aside, the rook follows with check every time.
    const plies = play(sfen, [...cycle, ...cycle, ...cycle]);
    expect(outcomeOf(plies)).toEqual({ winner: "w", reason: "連続王手の千日手" });
  });
});

describe("kif import", () => {
  it("round-trips an exported game", () => {
    const moves = ["7g7f", "3c3d", "8h2b+", "3a2b", "B*4e"];
    expect(parseKif(toKif(play(start, moves), null)!)).toEqual({ sfen: HANDICAPS.平手, moves });
  });

  it("round-trips a handicap game", () => {
    const plies = play(HANDICAPS.二枚落ち, ["6a7b", "7g7f"]);
    expect(parseKif(toKif(plies, null)!)).toEqual({ sfen: HANDICAPS.二枚落ち, moves: ["6a7b", "7g7f"] });
  });

  it("accepts every handicap position", () => {
    for (const sfen of Object.values(HANDICAPS)) expect(handlers.inspect({ sfen }).legalMoves.length).toBeGreaterThan(0);
  });

  it("reads times, resignation and Shift_JIS", () => {
    const text = "手合割：平手\n   1 ７六歩(77)   ( 0:01/00:00:01)\n   2 ８四歩(83)\n   3 投了\n";
    expect(parseKif(text).moves).toEqual(["7g7f", "8c8d"]);
    const sjis = new Uint8Array([0x93, 0x8a, 0x97, 0xb9]); // 投了
    expect(decodeKif(sjis)).toBe("投了");
  });
});

describe("mistakes", () => {
  it("flags a large drop for the mover only", () => {
    const plies = play(start, ["7g7f", "3c3d"]);
    expect(mistakeAt(plies, { 0: 0, 1: -1500 }, 1)).toBe("悪手");
    expect(mistakeAt(plies, { 1: -1500, 2: -1500 }, 2)).toBeNull();
    expect(mistakeAt(plies, { 1: 0, 2: 300 }, 2)).toBe("疑問手");
  });
});

describe("mate search", () => {
  it("finds a mate in one", () => {
    const result = handlers.mate({ sfen: "4k4/9/4P4/9/9/9/9/9/4K4 b G 1" });
    expect(result).toMatchObject({ outcome: "mate", plies: 1 });
    expect(result.solutions).toContain("▲５二金打");
  });
});
