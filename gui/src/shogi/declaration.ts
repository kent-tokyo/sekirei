import { HAND_ORDER, parseSfen, type Color } from "./sfen";

export interface Declaration {
  /** The king has entered the enemy camp, so declaring is worth offering. */
  entered: boolean;
  ok: boolean;
  points: number;
  needed: number;
  pieces: number;
  missing: string[];
}

/** Entering-king declaration by the 27-point rule used on Floodgate and at the WCSC (even games). */
export function declarationOf(sfen: string, inCheck: boolean): Declaration {
  const { board, side, hands } = parseSfen(sfen);
  const camp = side === "b" ? [0, 1, 2] : [6, 7, 8];
  let entered = false;
  let pieces = 0;
  let points = 0;
  for (const row of camp) {
    for (const piece of board[row]) {
      if (piece?.color !== side) continue;
      if (piece.kind === "K") entered = true;
      else {
        pieces++;
        points += value(piece.kind);
      }
    }
  }
  for (const kind of HAND_ORDER) points += (hands[side as Color][kind] ?? 0) * value(kind);

  const needed = side === "b" ? 28 : 27;
  const missing: string[] = [];
  if (!entered) missing.push("玉が敵陣に入っていません");
  if (inCheck) missing.push("王手がかかっています");
  if (pieces < 10) missing.push(`敵陣の駒が${10 - pieces}枚足りません`);
  if (points < needed) missing.push(`点数が${needed - points}点足りません`);
  return { entered, ok: missing.length === 0, points, needed, pieces, missing };
}

const value = (kind: string) => (kind === "R" || kind === "B" ? 5 : 1);
