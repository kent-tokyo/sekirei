import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { Candidate } from "@/engine/protocol";
import type { Color } from "@/shogi/sfen";
import type { Game } from "@/useGame";

/** Sente-view score text, so the sign means the same on every move. */
function scoreText(candidate: Candidate, side: Color): string {
  if (candidate.scoreCp !== undefined) {
    const score = side === "b" ? candidate.scoreCp : -candidate.scoreCp;
    return score > 0 ? `+${score}` : String(score);
  }
  return `${candidate.winner === "b" ? "先手" : "後手"}勝ち ${candidate.matePlies}手`;
}

export function AnalysisPanel({ game }: { game: Game }) {
  const data = game.plies.map((_, ply) => ({
    ply,
    score: ply in game.evals ? Math.max(-3000, Math.min(3000, game.evals[ply])) : null,
  }));

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-2">
          <Switch id="analysis" checked={game.analysisOn} onCheckedChange={game.setAnalysisOn} />
          <Label htmlFor="analysis">検討する</Label>
        </div>
        <div className="flex items-center gap-2">
          <Label htmlFor="lines">候補手</Label>
          <Select value={String(game.lines)} onValueChange={(v) => game.setLines(Number(v))}>
            <SelectTrigger id="lines" className="w-20">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {[1, 2, 3, 4].map((n) => (
                <SelectItem key={n} value={String(n)}>
                  {n}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      {game.analysisOn && !game.outcome && !game.analysis && (
        <p className="text-muted-foreground text-sm">解析中…</p>
      )}
      {game.analysisOn && game.analysis && (
        <ol className="flex flex-col gap-2">
          {game.analysis.candidates.map((candidate, i) => (
            <li key={i} className="rounded-md border p-2 text-sm">
              <div className="mb-1 flex items-center gap-2">
                <Badge variant={i === 0 ? "default" : "secondary"}>{scoreText(candidate, game.side)}</Badge>
                <span className="text-muted-foreground text-xs">深さ {candidate.depth}</span>
              </div>
              <p className="break-words">{candidate.pv.join(" ")}</p>
            </li>
          ))}
        </ol>
      )}

      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium">評価値（先手から見た値、±3000で打ち切り）</h3>
        <Button size="sm" variant="outline" onClick={game.reviewGame} disabled={game.review !== null || game.plies.length < 2}>
          {game.review === null ? "棋譜全体を解析" : `解析中 ${game.review + 1}/${game.plies.length}`}
        </Button>
      </div>
      <ChartContainer config={{ score: { label: "評価値", color: "var(--chart-1)" } }} className="h-48 w-full">
        <LineChart data={data} margin={{ left: 0, right: 8, top: 8 }} onClick={(e) => e?.activeLabel !== undefined && game.setCursor(Number(e.activeLabel))}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="ply" type="number" domain={[0, "dataMax"]} allowDecimals={false} />
          <YAxis domain={[-3000, 3000]} width={44} />
          <ReferenceLine y={0} stroke="var(--border)" />
          <ReferenceLine x={game.cursor} stroke="var(--muted-foreground)" strokeDasharray="3 3" />
          <ChartTooltip content={<ChartTooltipContent hideLabel />} />
          <Line dataKey="score" stroke="var(--color-score)" strokeWidth={2} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
        </LineChart>
      </ChartContainer>
    </div>
  );
}
