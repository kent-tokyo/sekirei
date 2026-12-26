// Display-side SFEN/USI parsing. Legality is decided only by sekirei-wasm.

export type Color = "b" | "w";
export type Kind = "P" | "L" | "N" | "S" | "G" | "B" | "R" | "K";
export interface Piece {
  color: Color;
  kind: Kind;
  promoted: boolean;
}
export type Hand = Partial<Record<Kind, number>>;
export interface Position {
  /** board[row][col]; row 0 is rank a, col 0 is file 9. */
  board: (Piece | null)[][];
  side: Color;
  hands: Record<Color, Hand>;
}
export interface Square {
  row: number;
  col: number;
}
export interface Move {
  from: Square | null;
  to: Square;
  drop: Kind | null;
  promote: boolean;
}

export const HAND_ORDER: Kind[] = ["R", "B", "G", "S", "N", "L", "P"];

export function parseSfen(sfen: string): Position {
  const [rows, side, hand] = sfen.trim().split(/\s+/);
  const board = rows.split("/").map((text) => {
    const row: (Piece | null)[] = [];
    let promoted = false;
    for (const ch of text) {
      if (ch === "+") promoted = true;
      else if (/\d/.test(ch)) row.push(...Array<null>(Number(ch)).fill(null));
      else {
        const kind = ch.toUpperCase() as Kind;
        row.push({ color: ch === kind ? "b" : "w", kind, promoted });
        promoted = false;
      }
    }
    return row;
  });
  const hands: Record<Color, Hand> = { b: {}, w: {} };
  if (hand && hand !== "-") {
    for (const [, count, ch] of hand.matchAll(/(\d*)([a-zA-Z])/g)) {
      const kind = ch.toUpperCase() as Kind;
      hands[ch === kind ? "b" : "w"][kind] = Number(count || 1);
    }
  }
  return { board, side: side as Color, hands };
}

export function parseSquare(text: string): Square {
  return { row: text.charCodeAt(1) - 97, col: 9 - Number(text[0]) };
}

export function parseMove(usi: string): Move {
  if (usi[1] === "*") {
    return { from: null, to: parseSquare(usi.slice(2, 4)), drop: usi[0] as Kind, promote: false };
  }
  return {
    from: parseSquare(usi.slice(0, 2)),
    to: parseSquare(usi.slice(2, 4)),
    drop: null,
    promote: usi.endsWith("+"),
  };
}

export const sameSquare = (a: Square, b: Square) => a.row === b.row && a.col === b.col;

/** Position identity for repetition: everything but the move number. */
export const positionKey = (sfen: string) => sfen.trim().split(/\s+/).slice(0, 3).join(" ");
