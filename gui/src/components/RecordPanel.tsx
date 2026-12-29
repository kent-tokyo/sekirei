import { useEffect, useRef } from "react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { mistakeAt } from "@/shogi/evaluation";
import { outcomeText } from "@/shogi/game";
import { kifMove, sideMark } from "@/shogi/notation";
import { parseSfen } from "@/shogi/sfen";
import type { Game } from "@/useGame";

export function RecordPanel({ game }: { game: Game }) {
  const list = useRef<HTMLDivElement>(null);
  const { plies, cursor, setCursor } = game;

  // Scroll only the list: scrollIntoView would also scroll the page and hide the board.
  useEffect(() => {
    const box = list.current;
    const row = box?.querySelector<HTMLElement>("[aria-current]");
    if (!box || !row) return;
    const offset = row.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (offset < 0) box.scrollTop += offset;
    else if (offset + row.offsetHeight > box.clientHeight) box.scrollTop += offset + row.offsetHeight - box.clientHeight;
  }, [cursor, plies.length]);

  return (
    <div ref={list} className="h-72 overflow-y-auto rounded-md border lg:h-full short:h-full">
      <ol className="p-1 text-sm">
        {plies.map((ply, i) => {
          const mistake = mistakeAt(plies, game.evals, i);
          return (
            <li key={i}>
              <button
                type="button"
                aria-current={i === cursor ? "step" : undefined}
                onClick={() => setCursor(i)}
                className={cn("hover:bg-muted flex w-full items-center gap-3 rounded px-2 py-1 text-left", i === cursor && "bg-accent font-medium")}
              >
                <span className="text-muted-foreground w-8 text-right tabular-nums">{i}</span>
                <span>
                  {i === 0 ? "開始局面" : sideMark(parseSfen(plies[i - 1].sfen).side) + kifMove(plies[i - 1].sfen, ply.usi!, plies[i - 1].usi)}
                </span>
                {mistake && (
                  <Badge variant={mistake === "悪手" ? "destructive" : "secondary"} className="ml-auto">
                    {mistake}
                  </Badge>
                )}
              </button>
            </li>
          );
        })}
        {game.outcome && cursor === plies.length - 1 && (
          <li className="text-muted-foreground px-2 py-1">{outcomeText(game.outcome)}</li>
        )}
      </ol>
    </div>
  );
}
