export interface EvaluatorInfo {
  id: string;
  sha256?: string;
}

export interface Candidate {
  /** Centipawns from the side to move; absent for mate scores. */
  scoreCp?: number;
  matePlies?: number;
  winner?: "b" | "w";
  depth: number;
  /** Japanese move text of the principal variation. */
  pv: string[];
  /** The same moves in USI, and the position after each of them. */
  moves: string[];
  sfens: string[];
}

export interface Analysis {
  candidates: Candidate[];
  nodes: number;
  evaluatorId: string;
}

export interface MateResult {
  outcome: "mate" | "no_mate" | "unknown";
  plies?: number;
  /** Japanese text of the first moves that force mate. */
  solutions: string[];
  usi: string[];
  /** Set when the position cannot be searched (e.g. already in check). */
  invalid?: string;
}

export interface PositionState {
  sfen: string;
  legalMoves: string[];
  inCheck: boolean;
}

export interface Requests {
  init: [undefined, { startSfen: string; engineVersion: string }];
  inspect: [{ sfen: string }, PositionState];
  apply: [{ sfen: string; usi: string }, PositionState];
  think: [{ sfen: string; depth: number; nodes: number }, { usi: string }];
  analyze: [{ sfen: string; depth: number; nodes: number; lines: number; lastMove?: string }, Analysis];
  mate: [{ sfen: string }, MateResult];
  loadEvaluator: [{ bytes: Uint8Array }, EvaluatorInfo];
}
export type RequestType = keyof Requests;
