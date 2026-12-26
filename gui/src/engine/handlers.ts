import {
  analyzePositionMultiPv,
  applyMove,
  computerMove,
  legalMoves,
  loadEvaluator,
  packageInfo,
  startSfen,
} from "sekirei-wasm";
import { pvLabels } from "../shogi/notation";
import type { Candidate, PositionState, Requests, RequestType } from "./protocol";

function inspect(sfen: string): PositionState {
  // A one-node search is the cheapest way the API reports check.
  const probe = analyzePositionMultiPv(sfen, 1, 1, 1);
  const inCheck = probe.inCheck;
  probe.free();
  return { sfen, legalMoves: Array.from(legalMoves(sfen) as ArrayLike<string>), inCheck };
}

export const handlers: {
  [K in RequestType]: (args: Requests[K][0]) => Requests[K][1];
} = {
  init: () => {
    const info = packageInfo();
    const engineVersion = info.engineVersion;
    info.free();
    return { startSfen: startSfen(), engineVersion };
  },
  inspect: ({ sfen }) => inspect(sfen),
  apply: ({ sfen, usi }) => inspect(applyMove(sfen, usi)),
  think: ({ sfen, depth, nodes }) => {
    const result = computerMove(sfen, depth, nodes);
    const usi = result.bestMove;
    result.free();
    return { usi };
  },
  analyze: ({ sfen, depth, nodes, lines, lastMove }) => {
    const result = analyzePositionMultiPv(sfen, depth, nodes, lines);
    const candidates: Candidate[] = [];
    for (let i = 0; i < result.candidateCount; i++) {
      const c = result.candidate(i)!;
      candidates.push({
        scoreCp: c.scoreCp,
        matePlies: c.matePlies,
        winner: c.winner,
        depth: c.depth,
        pv: pvLabels(sfen, Array.from(c.principalVariation), applyMove, lastMove),
      });
      c.free();
    }
    const out = { candidates, nodes: result.nodes, evaluatorId: result.evaluatorId };
    result.free();
    return out;
  },
  loadEvaluator: ({ bytes }) => {
    const result = loadEvaluator(bytes);
    const { evaluatorId, weightSha256 } = result;
    result.free();
    return { id: evaluatorId, sha256: weightSha256 };
  },
};
