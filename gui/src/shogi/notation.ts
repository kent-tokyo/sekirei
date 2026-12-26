import { parseMove, parseSfen, sameSquare, type Color, type Kind, type Piece } from "./sfen";

export const KANJI_RANKS = "一二三四五六七八九";
const WIDE_DIGITS = "１２３４５６７８９";
const BASE: Record<Kind, string> = {
  P: "歩", L: "香", N: "桂", S: "銀", G: "金", B: "角", R: "飛", K: "玉",
};
const PROMOTED: Partial<Record<Kind, string>> = {
  P: "と", L: "成香", N: "成桂", S: "成銀", B: "馬", R: "龍",
};

export const pieceName = (kind: Kind, promoted: boolean) =>
  promoted ? (PROMOTED[kind] ?? BASE[kind]) : BASE[kind];

/** One-character face for the board. */
export function pieceFace(piece: Piece): string {
  if (piece.promoted) return { P: "と", L: "杏", N: "圭", S: "全", B: "馬", R: "龍", G: "金", K: "玉" }[piece.kind];
  if (piece.kind === "K") return piece.color === "b" ? "玉" : "王";
  return BASE[piece.kind];
}

export const sideMark = (color: Color) => (color === "b" ? "▲" : "△");

/** KIF move text such as `７六歩(77)`, without the side mark. */
export function kifMove(sfen: string, usi: string, previousUsi?: string): string {
  const move = parseMove(usi);
  const same = previousUsi !== undefined && sameSquare(parseMove(previousUsi).to, move.to);
  const target = same ? "同　" : WIDE_DIGITS[8 - move.to.col] + KANJI_RANKS[move.to.row];
  if (move.drop) return `${target}${BASE[move.drop]}打`;
  const from = move.from!;
  const piece = parseSfen(sfen).board[from.row][from.col]!;
  const name = pieceName(piece.kind, piece.promoted);
  return `${target}${name}${move.promote ? "成" : ""}(${9 - from.col}${from.row + 1})`;
}

/** Japanese labels for a sequence of moves starting at `sfen`. */
export function pvLabels(
  sfen: string,
  moves: string[],
  apply: (sfen: string, usi: string) => string,
  previousUsi?: string,
): string[] {
  let current = sfen;
  let previous = previousUsi;
  return moves.map((usi) => {
    const label = sideMark(parseSfen(current).side) + kifMove(current, usi, previous);
    current = apply(current, usi);
    previous = usi;
    return label;
  });
}
