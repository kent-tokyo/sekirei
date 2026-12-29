import { parseSfen, positionKey, type Color } from "./sfen";
import { handicapOf } from "./handicap";
import { kifMove } from "./notation";

export interface Ply {
  /** Position after `usi`. */
  sfen: string;
  /** Move that led here; absent for the initial position. */
  usi?: string;
  inCheck: boolean;
  /** No legal move for the side to move. */
  noMoves: boolean;
}

export interface Outcome {
  /** Absent for a draw. */
  winner?: Color;
  reason: "詰み" | "投了" | "千日手" | "連続王手の千日手" | "時間切れ" | "入玉宣言";
}

const other = (color: Color): Color => (color === "b" ? "w" : "b");

/** Result implied by the moves themselves (mate or fourfold repetition). */
export function outcomeOf(plies: Ply[]): Outcome | null {
  const last = plies[plies.length - 1];
  const side = parseSfen(last.sfen).side;
  if (last.noMoves) return { winner: other(side), reason: "詰み" };

  const key = positionKey(last.sfen);
  const seen = plies.flatMap((ply, i) => (positionKey(ply.sfen) === key ? [i] : []));
  if (seen.length < 4) return null;

  // Perpetual check: one side gave check with every move since the first occurrence.
  const cycle = plies.slice(seen[seen.length - 4] + 1);
  const sides = cycle.map((ply) => ({ ...ply, mover: other(parseSfen(ply.sfen).side) }));
  for (const color of ["b", "w"] as const) {
    if (sides.filter((p) => p.mover === color).every((p) => p.inCheck)) {
      return { winner: other(color), reason: "連続王手の千日手" };
    }
  }
  return { reason: "千日手" };
}

export function outcomeText(outcome: Outcome): string {
  if (!outcome.winner) return `${outcome.reason}で引き分け`;
  return `${outcome.winner === "b" ? "先手" : "後手"}の勝ち（${outcome.reason}）`;
}

/** KIF for even and handicap games. Returns null for other start positions. */
export function toKif(plies: Ply[], outcome: Outcome | null): string | null {
  const handicap = handicapOf(plies[0].sfen);
  if (!handicap) return null;
  const lines = [`手合割：${handicap}`, "手数----指手---------消費時間--"];
  for (let i = 1; i < plies.length; i++) {
    lines.push(`${String(i).padStart(4)} ${kifMove(plies[i - 1].sfen, plies[i].usi!, plies[i - 1].usi)}`);
  }
  if (outcome) {
    const word =
      { 連続王手の千日手: "反則負け", 時間切れ: "切れ負け", 入玉宣言: "入玉勝ち" }[outcome.reason as string] ?? outcome.reason;
    lines.push(`${String(plies.length).padStart(4)} ${word}`);
  }
  return lines.join("\n") + "\n";
}

/** Accepts an SFEN, `startpos`, or a USI `position` command. */
export function parsePositionText(text: string, startSfen: string): { sfen: string; moves: string[] } {
  const tokens = text.trim().split(/\s+/);
  if (tokens[0] === "position") tokens.shift();
  const movesAt = tokens.indexOf("moves");
  const head = movesAt < 0 ? tokens : tokens.slice(0, movesAt);
  const moves = movesAt < 0 ? [] : tokens.slice(movesAt + 1);
  if (head[0] === "sfen") head.shift();
  const sfen = head[0] === "startpos" ? startSfen : head.join(" ");
  if (!sfen) throw new Error("局面がありません");
  return { sfen, moves };
}
