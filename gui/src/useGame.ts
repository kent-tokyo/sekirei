import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Engine } from "@/engine/client";
import type { Analysis, EvaluatorInfo, MateResult, PositionState } from "@/engine/protocol";
import {
  clearNetworkFile,
  loadJson,
  loadNetworkFile,
  saveJson,
  saveNetworkFile,
} from "@/lib/storage";
import { addGame, loadHistory, saveHistory, type StoredGame } from "@/lib/history";
import { unxz } from "@/lib/unxz";
import { newClock, remaining, spend, type Clock, type TimeControl } from "@/shogi/clock";
import { declarationOf } from "@/shogi/declaration";
import { HANDICAPS, handicapOf, type Handicap } from "@/shogi/handicap";
import { looksLikeKif, parseKif } from "@/shogi/kif";
import { outcomeOf, parsePositionText, type Outcome, type Ply } from "@/shogi/game";
import { parseSfen, type Color } from "@/shogi/sfen";

export const LEVELS = {
  weak: { label: "弱", depth: 2, nodes: 2_000 },
  normal: { label: "中", depth: 4, nodes: 20_000 },
  strong: { label: "強（ブラウザ版の上限）", depth: 8, nodes: 100_000 },
} as const;
export type Level = keyof typeof LEVELS;

/** "none" lets the user move both sides (analysis and free play). */
export type EngineSide = Color | "none";

const toPly = (state: PositionState, usi?: string): Ply => ({
  sfen: state.sfen,
  usi,
  inCheck: state.inCheck,
  noMoves: state.legalMoves.length === 0,
});

/** Anything but a named handicap start; positions from a record count as even. */
const isEven = (sfen: string) => (handicapOf(sfen) ?? "平手") === "平手";

const report = (error: unknown) => toast.error((error as Error).message);

interface SavedGame {
  sfen: string;
  moves: string[];
  cursor: number;
  engineSide: EngineSide;
  level: Level;
  resigned: Outcome | null;
  evals: Record<number, number>;
  clock?: Clock | null;
}

export interface NewGame {
  side: EngineSide;
  level: Level;
  handicap: Handicap;
  time: TimeControl;
}

export function useGame() {
  const [engine, setEngine] = useState<Engine | null>(null);
  const [startSfen, setStartSfen] = useState("");
  const [version, setVersion] = useState("");
  const [evaluator, setEvaluator] = useState<EvaluatorInfo>({ id: "material" });
  const [plies, setPlies] = useState<Ply[]>([]);
  const [cursor, setCursor] = useState(0);
  const [legalMoves, setLegalMoves] = useState<string[]>([]);
  const [engineSide, setEngineSide] = useState<EngineSide>("w");
  const [level, setLevel] = useState<Level>("normal");
  const [resigned, setResigned] = useState<Outcome | null>(null);
  const [analysisOn, setAnalysisOn] = useState(false);
  const [lines, setLines] = useState(3);
  const [analysis, setAnalysis] = useState<{ sfen: string; result: Analysis } | null>(null);
  /** Sente-view evaluation per ply index. */
  const [evals, setEvals] = useState<Record<number, number>>({});
  const [review, setReview] = useState<number | null>(null);
  const [mate, setMate] = useState<{ sfen: string; result: MateResult | null } | null>(null);
  /** Guards persistence until the saved game has been restored. */
  const [restored, setRestored] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [history, setHistory] = useState<StoredGame[]>(loadHistory);
  const [clock, setClock] = useState<Clock | null>(null);
  /** When the side to move started its turn. */
  const [turnStart, setTurnStart] = useState(() => Date.now());
  /** Bumped whenever the game is replaced, to drop late engine answers. */
  const generation = useRef(0);

  const current = plies[cursor];
  const atEnd = cursor === plies.length - 1;
  const outcome = useMemo(
    () => (plies.length ? (outcomeOf(plies.slice(0, cursor + 1)) ?? (atEnd ? resigned : null)) : null),
    [plies, cursor, atEnd, resigned],
  );
  const side: Color = current ? parseSfen(current.sfen).side : "b";
  // The clock belongs to the latest position, whatever is being looked at.
  const last = plies.at(-1);
  const turn: Color = last ? parseSfen(last.sfen).side : "b";
  const over = useMemo(() => (plies.length ? (outcomeOf(plies) ?? resigned) : null), [plies, resigned]);
  const engineTurn = !!current && atEnd && !outcome && side === engineSide;

  const boot = useCallback(async () => {
    const next = new Engine();
    const info = await next.call("init", undefined);
    return { next, info };
  }, []);

  const load = useCallback(
    async (target: Engine, sfen: string, moves: string[]) => {
      const loaded: Ply[] = [toPly(await target.call("inspect", { sfen }))];
      for (const usi of moves) {
        const previous = loaded[loaded.length - 1];
        const state = await target.call("inspect", { sfen: previous.sfen });
        if (!state.legalMoves.includes(usi)) throw new Error(`${loaded.length}手目 ${usi} は指せません`);
        loaded.push(toPly(await target.call("apply", { sfen: previous.sfen, usi }), usi));
      }
      generation.current++;
      setClock(null);
      setPlies(loaded);
      setCursor(loaded.length - 1);
      setResigned(null);
      setEvals({});
      setAnalysis(null);
      setReview(null);
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    let created: Engine | null = null;
    boot()
      .then(async ({ next, info }) => {
        created = next;
        if (cancelled) return next.terminate();
        setStartSfen(info.startSfen);
        setVersion(info.engineVersion);
        const stored = await loadNetworkFile().catch(() => undefined);
        if (stored) {
          try {
            setEvaluator(await next.call("loadEvaluator", { bytes: stored.bytes }));
          } catch (error) {
            toast.error(`保存した評価関数を読み込めませんでした: ${(error as Error).message}`);
          }
        }
        if (cancelled) return;
        const saved = loadJson<SavedGame | null>("game", null);
        try {
          await load(next, saved?.sfen ?? info.startSfen, saved?.moves ?? []);
          if (saved) {
            setEngineSide(saved.engineSide);
            setLevel(saved.level);
            setResigned(saved.resigned);
            setEvals(saved.evals);
            setCursor(Math.min(saved.cursor, saved.moves.length));
            setClock(saved.clock ?? null);
            // Time while the page was closed is not counted.
            setTurnStart(Date.now());
          }
        } catch {
          await load(next, info.startSfen, []);
        }
        setEngine(next);
        setRestored(true);
      })
      .catch((error) => !cancelled && report(error));
    return () => {
      cancelled = true;
      created?.terminate();
    };
  }, [boot, load]);

  useEffect(() => {
    if (!restored || !plies.length) return;
    const game: SavedGame = {
      sfen: plies[0].sfen,
      moves: plies.slice(1).map((ply) => ply.usi!),
      cursor,
      engineSide,
      level,
      resigned,
      evals,
      clock,
    };
    saveJson("game", game);
  }, [restored, plies, cursor, engineSide, level, resigned, evals, clock]);

  useEffect(() => saveHistory(history), [history]);

  /** Keeps the game being replaced, so that it can be reopened. */
  const remember = useCallback(() => {
    if (plies.length < 2) return;
    const game: StoredGame = {
      id: Date.now(),
      sfen: plies[0].sfen,
      moves: plies.slice(1).map((ply) => ply.usi!),
      engineSide,
      resigned,
      evals,
    };
    setHistory((old) => addGame(old, game));
  }, [plies, engineSide, resigned, evals]);

  /** Charges the running turn to the clock and starts the next one. */
  const punch = useCallback(
    (mover: Color) => {
      const now = Date.now();
      setClock((old) => old && spend(old, mover, now - turnStart));
      setTurnStart(now);
    },
    [turnStart],
  );

  // Flag fall.
  useEffect(() => {
    if (!clock || over) return;
    const left = remaining(clock, turn, Date.now() - turnStart).total;
    const timer = setTimeout(() => {
      generation.current++;
      setResigned({ winner: turn === "b" ? "w" : "b", reason: "時間切れ" });
      setCursor(plies.length - 1);
    }, left);
    return () => clearTimeout(timer);
  }, [clock, over, turn, turnStart, plies.length]);

  // Legal moves of the shown position.
  useEffect(() => {
    setLegalMoves([]);
    if (!engine || !current || outcome) return;
    let cancelled = false;
    engine
      .call("inspect", { sfen: current.sfen })
      .then((state) => !cancelled && setLegalMoves(state.legalMoves))
      .catch((error) => !cancelled && report(error));
    return () => {
      cancelled = true;
    };
  }, [engine, current, outcome]);

  const play = useCallback(
    async (usi: string) => {
      if (!engine || !current) return;
      const game = generation.current;
      const state = await engine.call("apply", { sfen: current.sfen, usi });
      if (game !== generation.current) return;
      // Playing from an earlier position replaces the rest of the record.
      if (cursor < plies.length - 1 && plies[cursor + 1].usi !== usi) {
        remember();
        toast("この先の手順を置き換えました", {
          action: {
            label: "元に戻す",
            onClick: () => {
              generation.current++;
              setPlies(plies);
              setCursor(cursor);
              setResigned(resigned);
              setEvals(evals);
              setReview(null);
              setTurnStart(Date.now());
            },
          },
        });
      }
      // Branching from a finished game continues without a clock.
      if (over) setClock(null);
      else punch(turn);
      setPlies([...plies.slice(0, cursor + 1), toPly(state, usi)]);
      setCursor(cursor + 1);
      setResigned(null);
      // The record changed, so a running review is obsolete.
      generation.current++;
      setReview(null);
      setEvals((old) => Object.fromEntries(Object.entries(old).filter(([i]) => Number(i) <= cursor)));
    },
    [engine, current, plies, cursor, resigned, evals, remember, punch, over, turn],
  );

  /** Declares a win by an entering king, or says what is still missing. */
  const declare = useCallback(() => {
    if (!current) return false;
    const declaration = declarationOf(current.sfen, current.inCheck);
    if (!declaration.ok) {
      toast.error(`宣言できません: ${declaration.missing.join("、")}`);
      return false;
    }
    generation.current++;
    setResigned({ winner: parseSfen(current.sfen).side, reason: "入玉宣言" });
    return true;
  }, [current]);
  const canDeclare =
    !!current && atEnd && !outcome && isEven(plies[0].sfen) && declarationOf(current.sfen, current.inCheck).entered;

  // Computer's turn.
  const playRef = useRef(play);
  playRef.current = play;
  useEffect(() => {
    if (!engine || !engineTurn || !current) return;
    if (isEven(plies[0].sfen) && declarationOf(current.sfen, current.inCheck).ok) {
      declare();
      return;
    }
    let cancelled = false;
    setThinking(true);
    const { depth, nodes } = LEVELS[level];
    // The answer can arrive after a new game was loaded but before this effect
    // is cleaned up, so check the generation as well.
    const game = generation.current;
    engine
      .call("think", { sfen: current.sfen, depth, nodes })
      .then(({ usi }) => (cancelled || game !== generation.current ? undefined : playRef.current(usi)))
      .catch((error) => !cancelled && report(error))
      .finally(() => !cancelled && setThinking(false));
    return () => {
      cancelled = true;
      setThinking(false);
    };
  }, [engine, engineTurn, current, level, plies, declare]);

  const evaluate = useCallback(
    async (target: Engine, sfen: string, count: number, lastMove?: string) => {
      const result = await target.call("analyze", { sfen, depth: 8, nodes: 100_000, lines: count, lastMove });
      const best = result.candidates[0];
      const sign = parseSfen(sfen).side === "b" ? 1 : -1;
      let score: number | undefined;
      if (best?.scoreCp !== undefined) score = sign * best.scoreCp;
      else if (best?.winner) score = best.winner === "b" ? 30_000 : -30_000;
      return { result, score };
    },
    [],
  );

  // Live analysis of the shown position.
  useEffect(() => {
    if (!engine || !current || !analysisOn || outcome || review !== null) return;
    let cancelled = false;
    const game = generation.current;
    evaluate(engine, current.sfen, lines, current.usi)
      .then(({ result, score }) => {
        if (cancelled || game !== generation.current) return;
        setAnalysis({ sfen: current.sfen, result });
        if (score !== undefined) setEvals((old) => ({ ...old, [cursor]: score }));
      })
      .catch((error) => !cancelled && report(error));
    return () => {
      cancelled = true;
    };
  }, [engine, current, cursor, analysisOn, outcome, lines, review, evaluate]);

  const reviewGame = useCallback(async () => {
    if (!engine) return;
    const game = generation.current;
    try {
      for (let i = 0; i < plies.length; i++) {
        setReview(i);
        if (plies[i].noMoves) {
          const mated = parseSfen(plies[i].sfen).side;
          setEvals((old) => ({ ...old, [i]: mated === "b" ? -30_000 : 30_000 }));
          continue;
        }
        const { score } = await evaluate(engine, plies[i].sfen, 1);
        if (game !== generation.current) return;
        if (score !== undefined) setEvals((old) => ({ ...old, [i]: score }));
      }
    } catch (error) {
      report(error);
    } finally {
      if (game === generation.current) setReview(null);
    }
  }, [engine, plies, evaluate]);

  const newGame = useCallback(
    async ({ side: next, level: strength, handicap, time }: NewGame) => {
      if (!engine) return;
      remember();
      setEngineSide(next);
      setLevel(strength);
      await load(engine, HANDICAPS[handicap], [])
        .then(() => {
          setClock(newClock(time));
          setTurnStart(Date.now());
        })
        .catch(report);
    },
    [engine, load, remember],
  );

  /** Accepts KIF, SFEN, or a USI position command. */
  const importText = useCallback(
    async (text: string) => {
      if (!engine) return false;
      try {
        const { sfen, moves } = looksLikeKif(text) ? parseKif(text) : parsePositionText(text, startSfen);
        await load(engine, sfen, moves);
        remember();
        setEngineSide("none");
        return true;
      } catch (error) {
        report(error);
        return false;
      }
    },
    [engine, startSfen, load, remember],
  );

  const openGame = useCallback(
    async (game: StoredGame) => {
      if (!engine) return;
      try {
        await load(engine, game.sfen, game.moves);
        remember();
        setEngineSide(game.engineSide);
        setResigned(game.resigned);
        setEvals(game.evals);
      } catch (error) {
        report(error);
      }
    },
    [engine, load, remember],
  );
  const removeGame = useCallback((id: number) => setHistory((old) => old.filter((game) => game.id !== id)), []);

  const searchMate = useCallback(async () => {
    if (!engine || !current) return;
    const { sfen } = current;
    setMate({ sfen, result: null });
    try {
      const result = await engine.call("mate", { sfen });
      setMate({ sfen, result });
    } catch (error) {
      setMate(null);
      report(error);
    }
  }, [engine, current]);

  /** Take back to the previous human turn. */
  const undo = useCallback(() => {
    let target = cursor - 1;
    while (target > 0 && parseSfen(plies[target].sfen).side === engineSide) target--;
    if (target < 0) return;
    if (over?.reason === "時間切れ") setClock(null);
    else punch(turn);
    generation.current++;
    setPlies(plies.slice(0, target + 1));
    setCursor(target);
    setResigned(null);
    setReview(null);
    setEvals((old) => Object.fromEntries(Object.entries(old).filter(([i]) => Number(i) <= target)));
  }, [cursor, plies, engineSide, punch, turn, over]);

  const resign = useCallback(() => {
    const loser = engineSide === "none" ? side : engineSide === "b" ? "w" : "b";
    generation.current++;
    setResigned({ winner: loser === "b" ? "w" : "b", reason: "投了" });
    setCursor(plies.length - 1);
  }, [engineSide, side, plies.length]);

  /** Networks can be loaded only once per wasm instance, so swap workers. */
  const swapEngine = useCallback(
    (next: Engine, info: EvaluatorInfo) => {
      engine?.terminate();
      setEngine(next);
      setEvaluator(info);
      setAnalysis(null);
      setMate(null);
      setEvals({});
      setReview(null);
      generation.current++;
    },
    [engine],
  );

  const loadNetwork = useCallback(
    async (file: File) => {
      try {
        const bytes = await unxz(new Uint8Array(await file.arrayBuffer()));
        const { next } = await boot();
        const info = await next.call("loadEvaluator", { bytes }).catch((error) => {
          next.terminate();
          throw error;
        });
        swapEngine(next, info);
        await saveNetworkFile({ name: file.name, bytes }).catch(() =>
          toast.warning("保存できなかったため、次回は読み込み直してください"),
        );
        toast.success(`評価関数を読み込みました: ${file.name}`);
      } catch (error) {
        report(error);
      }
    },
    [boot, swapEngine],
  );

  const removeNetwork = useCallback(async () => {
    try {
      await clearNetworkFile();
      const { next } = await boot();
      swapEngine(next, { id: "material" });
    } catch (error) {
      report(error);
    }
  }, [boot, swapEngine]);

  return {
    version,
    startSfen,
    evaluator,
    plies,
    cursor,
    setCursor,
    current,
    side,
    legalMoves,
    outcome,
    engineSide,
    setEngineSide,
    level,
    setLevel,
    thinking,
    humanTurn: !engineTurn && !outcome,
    analysisOn,
    setAnalysisOn,
    lines,
    setLines,
    analysis: analysis && analysis.sfen === current?.sfen ? analysis.result : null,
    evals,
    review,
    reviewGame,
    play,
    newGame,
    importText,
    mate: mate && mate.sfen === current?.sfen ? mate : null,
    searchMate,
    removeNetwork,
    undo,
    resign,
    loadNetwork,
    history,
    openGame,
    removeGame,
    declare,
    canDeclare,
    clock,
    turnStart,
    turn,
    over,
  };
}
export type Game = ReturnType<typeof useGame>;
