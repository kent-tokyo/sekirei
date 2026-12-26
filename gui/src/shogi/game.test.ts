import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { beforeAll, describe, expect, it } from "vitest";
import { initSync } from "sekirei-wasm";
import { handlers } from "../engine/handlers";
import { kifMove } from "./notation";
import { outcomeOf, parsePositionText, toKif, type Ply } from "./game";
import { parseSfen } from "./sfen";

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
    const text = toKif(plies, start, null)!;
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
