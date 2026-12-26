import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { KANJI_RANKS, pieceFace, pieceName } from "@/shogi/notation";
import {
  HAND_ORDER,
  parseMove,
  parseSfen,
  sameSquare,
  type Color,
  type Kind,
  type Piece,
  type Square,
} from "@/shogi/sfen";

type Selection = { from: Square } | { drop: Kind } | null;

const usiSquare = ({ row, col }: Square) => `${9 - col}${String.fromCharCode(97 + row)}`;

interface Props {
  sfen: string;
  lastMove?: string;
  legalMoves: string[];
  interactive: boolean;
  flipped: boolean;
  onMove: (usi: string) => void;
}

export function Board({ sfen, lastMove, legalMoves, interactive, flipped, onMove }: Props) {
  const [selection, setSelection] = useState<Selection>(null);
  const [promotion, setPromotion] = useState<string | null>(null);
  useEffect(() => {
    setSelection(null);
    setPromotion(null);
  }, [sfen]);

  const position = parseSfen(sfen);
  const last = lastMove ? parseMove(lastMove) : null;
  const prefix = !selection
    ? null
    : "drop" in selection
      ? `${selection.drop}*`
      : usiSquare(selection.from);
  const targets = prefix
    ? legalMoves.filter((m) => m.startsWith(prefix)).map((m) => parseMove(m).to)
    : [];

  function clickSquare(square: Square) {
    if (!interactive) return;
    if (prefix && targets.some((t) => sameSquare(t, square))) {
      const usi = prefix + usiSquare(square);
      const plain = legalMoves.includes(usi);
      const promoted = legalMoves.includes(`${usi}+`);
      if (plain && promoted) setPromotion(usi);
      else onMove(plain ? usi : `${usi}+`);
      setSelection(null);
      return;
    }
    const piece = position.board[square.row][square.col];
    const same = selection && "from" in selection && sameSquare(selection.from, square);
    setSelection(piece?.color === position.side && !same ? { from: square } : null);
  }

  const order = [...Array(9).keys()];
  const view = flipped ? [...order].reverse() : order;
  const bottom: Color = flipped ? "w" : "b";
  const top: Color = flipped ? "b" : "w";

  const hand = (color: Color) => (
    <div
      className="bg-muted/60 flex min-h-12 flex-wrap items-center gap-1 rounded-md px-2 py-1"
      aria-label={`${color === "b" ? "先手" : "後手"}の持ち駒`}
    >
      <span className="text-muted-foreground mr-2 text-sm">{color === "b" ? "▲先手" : "△後手"}</span>
      {HAND_ORDER.map((kind) => {
        const count = position.hands[color][kind];
        if (!count) return null;
        const selected = selection && "drop" in selection && selection.drop === kind && position.side === color;
        return (
          <Button
            key={kind}
            variant={selected ? "default" : "outline"}
            size="sm"
            aria-label={`持ち駒 ${pieceName(kind, false)}`}
            disabled={!interactive || position.side !== color}
            onClick={() => setSelection(selected ? null : { drop: kind })}
            className="text-base disabled:opacity-100"
          >
            {pieceName(kind, false)}
            {count > 1 && <span className="text-xs">{count}</span>}
          </Button>
        );
      })}
    </div>
  );

  const piece = (p: Piece) => (
    <span
      className={cn(
        "font-serif leading-none font-semibold",
        p.promoted && "text-red-700 dark:text-red-400",
        (p.color === "w") !== flipped && "rotate-180",
      )}
    >
      {pieceFace(p)}
    </span>
  );

  return (
    <div className="flex w-full max-w-[min(34rem,calc(100dvh-14rem))] min-w-72 flex-col gap-2">
      {hand(top)}
      <div className="grid grid-cols-[1fr_1.25rem] grid-rows-[1.25rem_1fr]">
        <div className="text-muted-foreground grid grid-cols-9 text-center text-xs">
          {view.map((col) => (
            <span key={col}>{9 - col}</span>
          ))}
        </div>
        <span />
        <div className="border-foreground/60 grid aspect-[10/11] grid-cols-9 grid-rows-9 border bg-amber-100 dark:bg-amber-950/60">
          {view.map((row) =>
            view.map((col) => {
              const square = { row, col };
              const p = position.board[row][col];
              const isTarget = targets.some((t) => sameSquare(t, square));
              const isSelected = selection && "from" in selection && sameSquare(selection.from, square);
              return (
                <button
                  key={`${row}-${col}`}
                  type="button"
                  data-square={usiSquare(square)}
                  aria-label={`${9 - col}${KANJI_RANKS[row]} ${p ? (p.color === "b" ? "先手" : "後手") + pieceName(p.kind, p.promoted) : "空き"}`}
                  onClick={() => clickSquare(square)}
                  className={cn(
                    "border-foreground/30 relative flex items-center justify-center border text-[clamp(1.1rem,4.5vmin,2rem)]",
                    last && sameSquare(last.to, square) && "bg-orange-300/60 dark:bg-orange-600/40",
                    isSelected && "bg-sky-300/70 dark:bg-sky-600/50",
                    isTarget && "bg-emerald-300/50 dark:bg-emerald-600/40",
                  )}
                >
                  {p && piece(p)}
                  {isTarget && !p && <span className="size-2 rounded-full bg-emerald-700/70" />}
                </button>
              );
            }),
          )}
        </div>
        <div className="text-muted-foreground grid grid-rows-9 place-items-center text-xs">
          {view.map((row) => (
            <span key={row}>{KANJI_RANKS[row]}</span>
          ))}
        </div>
      </div>
      {hand(bottom)}

      <Dialog open={promotion !== null} onOpenChange={(open) => !open && setPromotion(null)}>
        <DialogContent className="sm:max-w-xs" aria-describedby={undefined}>
          <DialogHeader>
            <DialogTitle>成りますか？</DialogTitle>
          </DialogHeader>
          <div className="grid grid-cols-2 gap-2">
            <Button onClick={() => (onMove(`${promotion}+`), setPromotion(null))}>成る</Button>
            <Button variant="outline" onClick={() => (onMove(promotion!), setPromotion(null))}>
              成らない
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
