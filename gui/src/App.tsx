import { FlipVertical2, Flag, Moon, Sun, Undo2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { AnalysisPanel } from "@/components/AnalysisPanel";
import { Board } from "@/components/Board";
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
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Toaster } from "@/components/ui/sonner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { outcomeText } from "@/shogi/game";
import { LEVELS, useGame, type EngineSide, type Level } from "@/useGame";

function useDarkMode() {
  const [dark, setDark] = useState(() => window.matchMedia("(prefers-color-scheme: dark)").matches);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  return [dark, setDark] as const;
}

export default function App() {
  const game = useGame();
  const [dark, setDark] = useDarkMode();
  const [flipped, setFlipped] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  const start = (side: EngineSide) => {
    setFlipped(side === "b");
    game.newGame(side);
  };

  const status = !game.current
    ? "エンジンを起動しています…"
    : game.outcome
      ? outcomeText(game.outcome)
      : game.thinking
        ? "Sekirei が考えています…"
        : `${game.side === "b" ? "先手" : "後手"}番${game.current.inCheck ? "（王手）" : ""}`;

  return (
    <div className="mx-auto flex min-h-dvh max-w-6xl flex-col gap-4 p-3 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-3">
          <h1 className="text-2xl font-bold">Sekirei</h1>
          <span className="text-muted-foreground text-sm">{game.version && `v${game.version}`}</span>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="outline">評価関数: {game.evaluator.id === "material" ? "駒得" : game.evaluator.id}</Badge>
          <input
            ref={file}
            type="file"
            aria-label="評価関数ファイル"
            className="hidden"
            onChange={(e) => {
              const picked = e.target.files?.[0];
              if (picked) game.loadNetwork(picked);
              e.target.value = "";
            }}
          />
          <Button variant="outline" size="sm" onClick={() => file.current?.click()}>
            <Upload /> NNUE を読み込む
          </Button>
          <Button variant="ghost" size="icon" aria-label="配色を切り替える" onClick={() => setDark(!dark)}>
            {dark ? <Sun /> : <Moon />}
          </Button>
        </div>
      </header>

      <main className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_24rem]">
        <section className="flex flex-col items-center gap-3">
          <p role="status" className="text-lg font-medium">
            {status}
          </p>
          {game.current && (
            <Board
              sfen={game.current.sfen}
              lastMove={game.current.usi}
              legalMoves={game.legalMoves}
              interactive={game.humanTurn}
              flipped={flipped}
              onMove={game.play}
            />
          )}
        </section>

        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardTitle>対局</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <div className="grid grid-cols-2 gap-2">
                <div className="flex flex-col gap-1">
                  <Label htmlFor="side">コンピュータ</Label>
                  <Select value={game.engineSide} onValueChange={(v) => game.setEngineSide(v as EngineSide)}>
                    <SelectTrigger id="side" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="w">後手を持つ</SelectItem>
                      <SelectItem value="b">先手を持つ</SelectItem>
                      <SelectItem value="none">指さない</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                <div className="flex flex-col gap-1">
                  <Label htmlFor="level">強さ</Label>
                  <Select value={game.level} onValueChange={(v) => game.setLevel(v as Level)}>
                    <SelectTrigger id="level" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {Object.entries(LEVELS).map(([key, { label }]) => (
                        <SelectItem key={key} value={key}>
                          {label}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button onClick={() => start(game.engineSide)}>新しい対局</Button>
                <Button variant="outline" onClick={game.undo} disabled={game.cursor === 0}>
                  <Undo2 /> 待った
                </Button>
                <AlertDialog>
                  <AlertDialogTrigger asChild>
                    <Button variant="outline" disabled={!!game.outcome || game.plies.length < 2}>
                      <Flag /> 投了
                    </Button>
                  </AlertDialogTrigger>
                  <AlertDialogContent>
                    <AlertDialogHeader>
                      <AlertDialogTitle>投了しますか？</AlertDialogTitle>
                      <AlertDialogDescription>この対局はあなたの負けになります。</AlertDialogDescription>
                    </AlertDialogHeader>
                    <AlertDialogFooter>
                      <AlertDialogCancel>続ける</AlertDialogCancel>
                      <AlertDialogAction onClick={game.resign}>投了する</AlertDialogAction>
                    </AlertDialogFooter>
                  </AlertDialogContent>
                </AlertDialog>
                <Button variant="outline" size="icon" aria-label="盤を反転" title="盤を反転" onClick={() => setFlipped(!flipped)}>
                  <FlipVertical2 />
                </Button>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent>
              <Tabs defaultValue="record">
                <TabsList className="w-full">
                  <TabsTrigger value="record">棋譜</TabsTrigger>
                  <TabsTrigger value="analysis">検討</TabsTrigger>
                </TabsList>
                <TabsContent value="record">
                  <RecordPanel game={game} />
                </TabsContent>
                <TabsContent value="analysis">
                  <AnalysisPanel game={game} />
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>
        </div>
      </main>
      <Toaster theme={dark ? "dark" : "light"} position="top-center" />
    </div>
  );
}
