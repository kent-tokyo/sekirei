import { ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, Copy, Download } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { kifMove, sideMark } from "@/shogi/notation";
import { outcomeText, toKif } from "@/shogi/game";
import { parseSfen, positionKey } from "@/shogi/sfen";
import type { Game } from "@/useGame";

export function RecordPanel({ game }: { game: Game }) {
  const [text, setText] = useState("");
  const active = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    // Recent Chromium returns a promise here, which is not a valid effect cleanup.
    active.current?.scrollIntoView({ block: "nearest" });
  }, [game.cursor]);

  const { plies, cursor, setCursor } = game;
  const start = plies[0]?.sfen ?? "";
  const even = !!start && positionKey(start) === positionKey(game.startSfen);
  const usi = `position ${even ? "startpos" : `sfen ${start}`}${
    plies.length > 1 ? ` moves ${plies.slice(1).map((p) => p.usi).join(" ")}` : ""
  }`;

  const copy = (value: string, what: string) =>
    navigator.clipboard.writeText(value).then(
      () => toast.success(`${what}をコピーしました`),
      () => toast.error("コピーできませんでした"),
    );

  function downloadKif() {
    const kif = toKif(plies, game.startSfen, game.outcome);
    if (!kif) return;
    const url = URL.createObjectURL(new Blob([kif], { type: "text/plain;charset=utf-8" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: "sekirei.kifu" });
    link.click();
    URL.revokeObjectURL(url);
  }

  const nav = [
    { label: "最初へ", icon: ChevronFirst, to: 0 },
    { label: "1手戻る", icon: ChevronLeft, to: Math.max(0, cursor - 1) },
    { label: "1手進む", icon: ChevronRight, to: Math.min(plies.length - 1, cursor + 1) },
    { label: "最後へ", icon: ChevronLast, to: plies.length - 1 },
  ];

  return (
    <div className="flex flex-col gap-3">
      <div className="flex gap-1">
        {nav.map(({ label, icon: Icon, to }) => (
          <Button key={label} variant="outline" size="icon" aria-label={label} title={label} disabled={to === cursor} onClick={() => setCursor(to)}>
            <Icon />
          </Button>
        ))}
      </div>
      <ScrollArea className="h-72 rounded-md border">
        <ol className="p-1 text-sm">
          {plies.map((ply, i) => (
            <li key={i}>
              <button
                type="button"
                ref={i === cursor ? active : undefined}
                onClick={() => setCursor(i)}
                className={cn("hover:bg-muted flex w-full gap-3 rounded px-2 py-1 text-left", i === cursor && "bg-accent font-medium")}
              >
                <span className="text-muted-foreground w-8 text-right tabular-nums">{i}</span>
                <span>
                  {i === 0 ? "開始局面" : sideMark(parseSfen(plies[i - 1].sfen).side) + kifMove(plies[i - 1].sfen, ply.usi!, plies[i - 1].usi)}
                </span>
              </button>
            </li>
          ))}
          {game.outcome && cursor === plies.length - 1 && (
            <li className="text-muted-foreground px-2 py-1">{outcomeText(game.outcome)}</li>
          )}
        </ol>
      </ScrollArea>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" onClick={downloadKif} disabled={!even} title={even ? undefined : "KIF は平手の棋譜だけ書き出せます"}>
          <Download /> KIF を保存
        </Button>
        <Button size="sm" variant="outline" onClick={() => copy(usi, "棋譜（USI）")}>
          <Copy /> USI をコピー
        </Button>
        <Button size="sm" variant="outline" onClick={() => copy(game.current!.sfen, "局面（SFEN）")}>
          <Copy /> SFEN をコピー
        </Button>
      </div>
      <Textarea
        aria-label="読み込む局面"
        placeholder="SFEN または position startpos moves 7g7f …"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <Button size="sm" disabled={!text.trim()} onClick={async () => (await game.importText(text)) && setText("")}>
        読み込む
      </Button>
    </div>
  );
}
