import { HANDICAPS, type Handicap } from "./handicap";
import { KANJI_RANKS } from "./notation";

const WIDE = "１２３４５６７８９";
const DROP: Record<string, string> = { 歩: "P", 香: "L", 桂: "N", 銀: "S", 金: "G", 角: "B", 飛: "R" };
const END = /^(投了|中断|詰み|千日手|持将棋|切れ負け|反則勝ち|反則負け|入玉勝ち|不戦勝|不戦敗|不詰)/;

const square = (file: number, rank: number) => `${file}${String.fromCharCode(96 + rank)}`;

/** Reads the main line of a KIF record. Board diagrams and KI2 are not supported. */
export function parseKif(text: string): { sfen: string; moves: string[] } {
  let sfen: string = HANDICAPS.平手;
  const moves: string[] = [];
  let previous = "";
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    const header = trimmed.match(/^手合割[：:](.*)$/);
    if (header) {
      const name = header[1].trim() as Handicap;
      if (!(name in HANDICAPS)) throw new Error(`対応していない手合割です: ${name}`);
      sfen = HANDICAPS[name];
      continue;
    }
    if (trimmed.startsWith("|")) throw new Error("局面図のある棋譜には対応していません");
    if (trimmed.startsWith("変化")) break;
    const entry = trimmed.match(/^\d+\s+(.+)$/);
    if (!entry) continue;
    const body = entry[1];
    if (END.test(body)) break;

    const move = body.match(/^(同[\s　]*|[１-９1-9][一二三四五六七八九])([^\s(]+?)(?:\(([1-9])([1-9])\))?(?:\s|\(|\+|$)/);
    if (!move) throw new Error(`読めない指し手です: ${line.trim()}`);
    const [, target, piece, file, rank] = move;
    const to = target.startsWith("同")
      ? previous
      : square(WIDE.indexOf(target[0]) + 1 || Number(target[0]), KANJI_RANKS.indexOf(target[1]) + 1);
    if (!to) throw new Error("最初の手が「同」になっています");
    if (piece.endsWith("打")) {
      const kind = DROP[piece[0]];
      if (!kind) throw new Error(`打てない駒です: ${piece}`);
      moves.push(`${kind}*${to}`);
    } else {
      if (!file) throw new Error(`移動元がありません: ${line.trim()}`);
      const promote = piece.endsWith("成") && !piece.endsWith("不成");
      moves.push(square(Number(file), Number(rank)) + to + (promote ? "+" : ""));
    }
    previous = to;
  }
  if (!moves.length && !/手合割/.test(text)) throw new Error("棋譜が見つかりません");
  return { sfen, moves };
}

/** KIF files are UTF-8 (.kifu) or Shift_JIS (.kif). */
export function decodeKif(bytes: Uint8Array): string {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder("shift_jis").decode(bytes);
  }
}

export const looksLikeKif = (text: string) => /手合割|手数-+指手|^\s*1\s+[１-９1-9同]/m.test(text);
