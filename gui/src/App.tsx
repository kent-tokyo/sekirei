import {
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Copy,
  Cpu,
  Download,
  FileUp,
  Flag,
  FlipVertical2,
  History,
  ExternalLink,
  Menu,
  Moon,
  Plus,
  Sun,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  X,
  Crown,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { AnalysisPanel, scoreText } from "@/components/AnalysisPanel";
import { Board } from "@/components/Board";
import { ClockText } from "@/components/ClockText";
import { HistorySheet } from "@/components/HistorySheet";
import { ImportDialog } from "@/components/ImportDialog";
import { NewGameDialog } from "@/components/NewGameDialog";
import { RecordPanel } from "@/components/RecordPanel";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Toaster } from "@/components/ui/sonner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import type { Candidate } from "@/engine/protocol";
import { playPieceSound } from "@/lib/sound";
import { loadJson, saveJson } from "@/lib/storage";
import { winRate } from "@/shogi/evaluation";
import { outcomeText, toKif } from "@/shogi/game";
import { handicapOf } from "@/shogi/handicap";
import { LEVELS, useGame, type NewGame } from "@/useGame";

function useSetting<T>(key: string, initial: () => T) {
  const [value, setValue] = useState<T>(() => loadJson(key, initial()));
  useEffect(() => saveJson(key, value), [key, value]);
  return [value, setValue] as const;
}

/** A principal variation being replayed on the board, without touching the record. */
interface Preview {
  root: string;
  candidate: Candidate;
  step: number;
}

function IconButton({ label, icon: Icon, ...props }: { label: string; icon: LucideIcon } & React.ComponentProps<typeof Button>) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="outline" size="icon" aria-label={label} {...props}>
          <Icon />
        </Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

export default function App() {
  const game = useGame();
  const [dark, setDark] = useSetting("dark", () => window.matchMedia("(prefers-color-scheme: dark)").matches);
  const [sound, setSound] = useSetting("sound", () => true);
  const [flipped, setFlipped] = useSetting("flipped", () => false);
  const [tab, setTab] = useSetting("tab", () => "record");
  const [dialog, setDialog] = useState<"new" | "import" | "resign" | "history" | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const network = useRef<HTMLInputElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const { current, plies, cursor, setCursor } = game;
  const shown = preview && preview.root === current?.sfen ? preview : null;

  // Click for each new move, but not when loading or browsing a record.
  const heard = useRef({ length: 0, sfen: "" });
  useEffect(() => {
    const before = heard.current;
    heard.current = { length: plies.length, sfen: plies.at(-1)?.sfen ?? "" };
    if (sound && plies.length === before.length + 1 && plies.at(-2)?.sfen === before.sfen) playPieceSound();
  }, [plies, sound]);

  const lastPly = plies.length - 1;
  const go = (to: number) => setCursor(Math.max(0, Math.min(lastPly, to)));
  const step = (to: number) => shown && setPreview({ ...shown, step: Math.max(0, Math.min(shown.candidate.moves.length, to)) });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || target.closest("input, textarea, [role=dialog], [role=menu], [role=listbox], [role=tablist], [role=group]")) return;
      const at = shown ? shown.step : cursor;
      const move = shown ? step : go;
      if (e.key === "ArrowLeft") move(at - 1);
      else if (e.key === "ArrowRight") move(at + 1);
      else if (e.key === "Home") move(0);
      else if (e.key === "End") move(shown ? shown.candidate.moves.length : lastPly);
      else if (e.key === "f") setFlipped((value) => !value);
      else if (e.key === "Escape") setPreview(null);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const start = (options: NewGame) => {
    setFlipped(options.side === "b");
    setPreview(null);
    game.newGame(options);
  };

  const copy = (value: string, what: string) =>
    navigator.clipboard.writeText(value).then(
      () => toast.success(`${what}をコピーしました`),
      () => toast.error("コピーできませんでした"),
    );
  const usi = () => {
    const first = plies[0].sfen;
    const head = handicapOf(first) === "平手" ? "startpos" : `sfen ${first}`;
    const moves = plies.slice(1).map((p) => p.usi);
    return `position ${head}${moves.length ? ` moves ${moves.join(" ")}` : ""}`;
  };
  function downloadKif() {
    const kif = toKif(plies, game.outcome);
    if (!kif) return toast.error("KIF は平手と駒落ちの棋譜だけ書き出せます");
    const url = URL.createObjectURL(new Blob([kif], { type: "text/plain;charset=utf-8" }));
    Object.assign(document.createElement("a"), { href: url, download: "sekirei.kifu" }).click();
    URL.revokeObjectURL(url);
  }

  const status = !current
    ? "エンジンを起動しています…"
    : shown
      ? `読み筋 ${shown.step}/${shown.candidate.moves.length}`
      : game.outcome
        ? outcomeText(game.outcome)
        : game.thinking
          ? "Sekirei が考えています…"
          : `${game.side === "b" ? "先手" : "後手"}番${current.inCheck ? "（王手）" : ""}`;
  const opponent =
    game.engineSide === "none" ? "自由に指す" : `コンピュータ: ${game.engineSide === "b" ? "先手" : "後手"}・${LEVELS[game.level].label.replace(/（.*/, "")}`;
  const score = game.evals[cursor];
  const best = game.analysisOn ? game.analysis?.candidates[0] : undefined;
  const clockFor = (color: "b" | "w") =>
    game.clock && <ClockText clock={game.clock} side={color} since={game.turn === color && !game.over ? game.turnStart : null} />;

  const boardSfen = !current ? undefined : shown && shown.step ? shown.candidate.sfens[shown.step - 1] : current.sfen;
  const boardLast = shown && shown.step ? shown.candidate.moves[shown.step - 1] : current?.usi;
  const hint = shown
    ? shown.candidate.moves[shown.step]
    : game.analysisOn
      ? game.analysis?.candidates[0]?.moves[0]
      : undefined;

  return (
    <TooltipProvider>
      <div className="mx-auto flex min-h-dvh max-w-6xl flex-col gap-2 p-2 sm:p-4 lg:grid lg:h-dvh lg:min-h-[34rem] lg:grid-cols-[minmax(0,1fr)_24rem] lg:grid-rows-[auto_minmax(0,1fr)_auto] lg:gap-x-3 short:grid short:h-dvh short:min-h-0 short:grid-cols-[auto_minmax(0,1fr)] short:grid-rows-[auto_auto_minmax(0,1fr)] short:gap-x-3 short:p-2">
        <header className="flex items-center justify-between gap-2 lg:col-span-2 short:col-span-1 short:col-start-2 short:row-start-1">
          <div className="flex min-w-0 items-baseline gap-2">
            <h1 className="text-xl font-bold">Sekirei</h1>
            <span className="text-muted-foreground text-xs">{game.version && `v${game.version}`}</span>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant="outline">評価関数: {game.evaluator.id === "material" ? "駒得" : game.evaluator.id}</Badge>
            <Button size="sm" onClick={() => setDialog("new")} disabled={!current}>
              <Plus /> 対局
            </Button>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="outline" size="icon" aria-label="メニュー" disabled={!current}>
                  <Menu />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-56">
                <DropdownMenuItem onSelect={() => setDialog("import")}>
                  <FileUp /> 棋譜を読み込む
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setDialog("history")}>
                  <History /> 対局の履歴
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={downloadKif}>
                  <Download /> KIF を保存
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => copy(usi(), "棋譜（USI）")}>
                  <Copy /> USI をコピー
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => copy(current!.sfen, "局面（SFEN）")}>
                  <Copy /> SFEN をコピー
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={() => network.current?.click()}>
                  <Upload /> NNUE を読み込む
                </DropdownMenuItem>
                <DropdownMenuItem asChild>
                  <a href="https://github.com/kent-tokyo/sekirei/releases/latest" target="_blank" rel="noreferrer">
                    <ExternalLink /> NNUE を入手（GitHub）
                  </a>
                </DropdownMenuItem>
                {game.evaluator.id !== "material" && (
                  <DropdownMenuItem onSelect={game.removeNetwork}>
                    <Cpu /> 駒得に戻す
                  </DropdownMenuItem>
                )}
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={() => setSound(!sound)}>
                  {sound ? <VolumeX /> : <Volume2 />} 駒音を{sound ? "消す" : "鳴らす"}
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setDark(!dark)}>
                  {dark ? <Sun /> : <Moon />} {dark ? "明るい配色" : "暗い配色"}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
            <input
              ref={network}
              type="file"
              aria-label="評価関数ファイル"
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files?.[0];
                if (picked) game.loadNetwork(picked);
                e.target.value = "";
              }}
            />
          </div>
        </header>

          <section className="mx-auto flex w-full max-w-[34rem] flex-col gap-1.5 lg:col-start-1 lg:row-start-2 lg:max-w-[max(18rem,min(34rem,calc((100dvh-17rem)*0.9)))] short:col-start-1 short:row-span-3 short:row-start-1 short:w-[calc((100dvh-9rem)*0.9+1rem)] short:max-w-[50vw]">
            <div className="flex items-baseline justify-between gap-2">
              <p role="status" aria-label="対局の状態" className="font-medium">
                {status}
              </p>
              <span className="text-muted-foreground text-xs">{opponent}</span>
            </div>
            <div
              className="bg-muted flex h-4 shrink-0 overflow-hidden rounded-full border text-[10px] leading-4 short:hidden"
              role="meter"
              aria-label="形勢（先手の勝率の目安）"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={score === undefined ? undefined : Math.round(winRate(score) * 100)}
            >
              {score === undefined ? (
                <span className="text-muted-foreground w-full text-center">形勢は検討をオンにすると表示します</span>
              ) : (
                <>
                  <div className="bg-neutral-900 pl-2 text-white transition-[width] dark:bg-neutral-700" style={{ width: `${winRate(score) * 100}%` }}>
                    {winRate(score) > 0.2 && `▲${Math.round(winRate(score) * 100)}%`}
                  </div>
                  <div className="flex-1 bg-white pr-2 text-right text-neutral-900">
                    {winRate(score) < 0.8 && `△${100 - Math.round(winRate(score) * 100)}%`}
                  </div>
                </>
              )}
            </div>
            {boardSfen ? (
              <Board
                sfen={boardSfen}
                lastMove={boardLast}
                legalMoves={shown ? [] : game.legalMoves}
                interactive={!shown && game.humanTurn}
                flipped={flipped}
                hint={hint}
                clocks={game.clock ? { b: clockFor("b"), w: clockFor("w") } : undefined}
                onMove={game.play}
              />
            ) : (
              <div className="bg-muted aspect-[10/11] animate-pulse rounded-md" />
            )}

          </section>

          <nav aria-label="手の操作" className="flex flex-col gap-1 lg:col-start-1 lg:row-start-3 short:col-start-2 short:row-start-2">
            {shown ? (
              <div className="flex items-center justify-center gap-1">
                <IconButton label="読み筋を1手戻る" icon={ChevronLeft} disabled={shown.step === 0} onClick={() => step(shown.step - 1)} />
                <IconButton label="読み筋を1手進む" icon={ChevronRight} disabled={shown.step === shown.candidate.moves.length} onClick={() => step(shown.step + 1)} />
                <Button variant="secondary" onClick={() => setPreview(null)}>
                  <X /> 読み筋を閉じる
                </Button>
              </div>
            ) : (
              <div className="flex flex-wrap items-center justify-center gap-1">
                <IconButton label="最初へ" icon={ChevronFirst} disabled={cursor === 0} onClick={() => go(0)} />
                <IconButton label="1手戻る" icon={ChevronLeft} disabled={cursor === 0} onClick={() => go(cursor - 1)} />
                <IconButton label="1手進む" icon={ChevronRight} disabled={cursor >= lastPly} onClick={() => go(cursor + 1)} />
                <IconButton label="最後へ" icon={ChevronLast} disabled={cursor >= lastPly} onClick={() => go(lastPly)} />
                <span className="w-2" />
                <IconButton label="待った" icon={Undo2} disabled={cursor === 0} onClick={game.undo} />
                <IconButton label="投了" icon={Flag} disabled={!!game.outcome || plies.length < 2} onClick={() => setDialog("resign")} />
                {game.canDeclare && (
                  <Button variant="secondary" onClick={game.declare}>
                    <Crown /> 入玉宣言
                  </Button>
                )}
                <IconButton label="盤を反転" icon={FlipVertical2} onClick={() => setFlipped(!flipped)} />
              </div>
            )}
            {best && !shown && (
              <button
                type="button"
                data-testid="best-line"
                onClick={() => setTab("analysis")}
                className="flex items-center gap-2 rounded-md border px-2 py-1 text-left text-sm lg:hidden"
              >
                <Badge>{scoreText(best, game.side)}</Badge>
                <span className="truncate">{best.pv.join(" ")}</span>
              </button>
            )}
          </nav>

          <Tabs value={tab} onValueChange={setTab} className="min-h-0 flex-1 lg:col-start-2 lg:row-span-2 lg:row-start-2 short:col-start-2 short:row-start-3">
            <TabsList className="w-full">
              <TabsTrigger value="record">棋譜</TabsTrigger>
              <TabsTrigger value="analysis">検討</TabsTrigger>
            </TabsList>
            <TabsContent value="record" className="min-h-0">
              <RecordPanel game={game} />
            </TabsContent>
            <TabsContent value="analysis" className="min-h-0 lg:overflow-y-auto short:overflow-y-auto">
              <AnalysisPanel game={game} onPreview={(candidate) => current && setPreview({ root: current.sfen, candidate, step: Math.min(1, candidate.moves.length) })} />
            </TabsContent>
          </Tabs>

        <HistorySheet
          open={dialog === "history"}
          onOpenChange={(open) => setDialog(open ? "history" : null)}
          games={game.history}
          onOpenGame={game.openGame}
          onRemove={game.removeGame}
        />
        <NewGameDialog game={game} open={dialog === "new"} onOpenChange={(open) => setDialog(open ? "new" : null)} onStart={start} />
        <ImportDialog open={dialog === "import"} onOpenChange={(open) => setDialog(open ? "import" : null)} onImport={game.importText} />
        <AlertDialog open={dialog === "resign"} onOpenChange={(open) => !open && setDialog(null)}>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>投了しますか？</AlertDialogTitle>
              <AlertDialogDescription>
                {game.engineSide === "none" ? "手番の側の負けになります。" : "この対局はあなたの負けになります。"}
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>続ける</AlertDialogCancel>
              <AlertDialogAction onClick={game.resign}>投了する</AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
        <Toaster theme={dark ? "dark" : "light"} position="top-center" />
      </div>
    </TooltipProvider>
  );
}
