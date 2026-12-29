import { Search } from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { MATE_PLIES } from "@/engine/handlers";
import type { Candidate } from "@/engine/protocol";
import type { Color } from "@/shogi/sfen";
import type { Game } from "@/useGame";

/** Black-view score text, so the sign means the same on every move. */
function scoreText(candidate: Candidate, side: Color): string {
  if (candidate.scoreCp !== undefined) {
    const score = side === "b" ? candidate.scoreCp : -candidate.scoreCp;
    return score > 0 ? `+${score}` : String(score);
  }
  return `${candidate.winner === "b" ? "先手" : "後手"}勝ち ${candidate.matePlies}手`;
}

function MateLine({ game }: { game: Game }) {
  if (!game.mate) return null;
  const { result } = game.mate;
  const text = !result
    ? "詰みを探しています…"
    : (result.invalid ??
      (result.outcome === "mate"
        ? `${result.plies}手詰め: ${result.solutions.join("、")}`
        : result.outcome === "no_mate"
          ? `${MATE_PLIES}手以内の詰みはありません`
          : "探索の上限に達しました（詰みは不明）"));
  return (
    <p role="status" aria-label="詰み探索" className="rounded-md border p-2 text-sm">
      {text}
    </p>
  );
}

export function AnalysisPanel({ game, onPreview }: { game: Game; onPreview: (candidate: Candidate) => void }) {
  const data = game.plies.map((_, ply) => ({
    ply,
    score: ply in game.evals ? Math.max(-3000, Math.min(3000, game.evals[ply])) : null,
  }));

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Switch id="analysis" checked={game.analysisOn} onCheckedChange={game.setAnalysisOn} />
          <Label htmlFor="analysis">検討する</Label>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground text-sm">候補手</span>
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            value={String(game.lines)}
            onValueChange={(v) => v && game.setLines(Number(v))}
            aria-label="候補手の数"
          >
            {[1, 2, 3, 4].map((n) => (
              <ToggleGroupItem key={n} value={String(n)}>
                {n}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </div>
      </div>

      {game.analysisOn && !game.outcome && !game.analysis && <p className="text-muted-foreground text-sm">解析中…</p>}
      {game.analysisOn && game.analysis && (
        <ol className="flex flex-col gap-2">
          {game.analysis.candidates.map((candidate, i) => (
            <li key={i}>
              <button
                type="button"
                onClick={() => onPreview(candidate)}
                title="読み筋を盤で再生"
                className="hover:bg-muted w-full rounded-md border p-2 text-left text-sm"
              >
                <span className="mb-1 flex items-center gap-2">
                  <Badge variant={i === 0 ? "default" : "secondary"}>{scoreText(candidate, game.side)}</Badge>
                  <span className="text-muted-foreground text-xs">深さ {candidate.depth}</span>
                </span>
                <span data-testid="pv" className="line-clamp-2 break-words">
                  {candidate.pv.join(" ")}
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}

      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" onClick={game.reviewGame} disabled={game.review !== null || game.plies.length < 2}>
          {game.review === null ? "棋譜全体を解析" : `解析中 ${game.review + 1}/${game.plies.length}`}
        </Button>
        <Button size="sm" variant="outline" onClick={game.searchMate} disabled={!!game.outcome || (game.mate !== null && !game.mate.result)}>
          <Search /> 詰みを探す
        </Button>
      </div>
      <MateLine game={game} />

      <div>
        <h3 className="text-muted-foreground mb-1 text-xs">評価値（先手から見た値、±3000で打ち切り）</h3>
        <ChartContainer config={{ score: { label: "評価値", color: "#ea580c" } }} className="h-40 w-full">
          <LineChart
            data={data}
            margin={{ left: 0, right: 8, top: 8 }}
            onClick={(e) => e?.activeLabel !== undefined && game.setCursor(Number(e.activeLabel))}
          >
            <CartesianGrid vertical={false} />
            <XAxis dataKey="ply" type="number" domain={[0, "dataMax"]} allowDecimals={false} />
            <YAxis domain={[-3000, 3000]} width={44} />
            <ReferenceLine y={0} stroke="var(--muted-foreground)" />
            <ReferenceLine x={game.cursor} stroke="var(--muted-foreground)" strokeDasharray="3 3" />
            <ChartTooltip content={<ChartTooltipContent hideLabel />} />
            <Line dataKey="score" stroke="var(--color-score)" strokeWidth={2.5} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
          </LineChart>
        </ChartContainer>
      </div>
    </div>
  );
}
