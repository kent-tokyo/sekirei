import type { Outcome } from "@/shogi/game";
import type { Color } from "@/shogi/sfen";
import { loadJson, saveJson } from "./storage";

export interface StoredGame {
  id: number;
  sfen: string;
  moves: string[];
  engineSide: Color | "none";
  resigned: Outcome | null;
  evals: Record<number, number>;
}

export const MAX_HISTORY = 20;

const sameRecord = (a: StoredGame, b: Pick<StoredGame, "sfen" | "moves">) =>
  a.sfen === b.sfen && a.moves.join(" ") === b.moves.join(" ");

/** Newest first; a record that is already stored moves to the top. */
export function addGame(history: StoredGame[], game: StoredGame): StoredGame[] {
  return [game, ...history.filter((old) => !sameRecord(old, game))].slice(0, MAX_HISTORY);
}

export const loadHistory = () => loadJson<StoredGame[]>("history", []);
export const saveHistory = (history: StoredGame[]) => saveJson("history", history);
