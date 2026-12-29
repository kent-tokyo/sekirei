import type { Ply } from "./game";
import { parseSfen } from "./sfen";

/** Rough win probability of Black for a centipawn score. */
export const winRate = (score: number) => 1 / (1 + Math.exp(-score / 600));

export type Mistake = "悪手" | "疑問手";

/** Judges ply `i` from the Black-view evaluations before and after it. */
export function mistakeAt(plies: Ply[], evals: Record<number, number>, i: number): Mistake | null {
  if (i < 1 || !(i in evals) || !(i - 1 in evals)) return null;
  const sign = parseSfen(plies[i - 1].sfen).side === "b" ? 1 : -1;
  const loss = sign * (winRate(evals[i - 1]) - winRate(evals[i]));
  return loss >= 0.25 ? "悪手" : loss >= 0.12 ? "疑問手" : null;
}
