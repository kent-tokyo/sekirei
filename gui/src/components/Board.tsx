import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { Koma } from "@/components/Piece";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { KANJI_RANKS, pieceName } from "@/shogi/notation";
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
const prefixOf = (selection: NonNullable<Selection>) =>
  "drop" in selection ? `${selection.drop}*` : usiSquare(selection.from);

interface Props {
  sfen: string;
  lastMove?: string;
  legalMoves: string[];
  interactive: boolean;
  flipped: boolean;
  /** Move to point at with an arrow. */
  hint?: string;
  /** Shown at the end of each side's hand. */
  clocks?: Record<Color, ReactNode>;
  onMove: (usi: string) => void;
}

export function Board({ sfen, lastMove, legalMoves, interactive, flipped, hint, clocks, onMove }: Props) {
  const [selection, setSelection] = useState<Selection>(null);
  const [promotion, setPromotion] = useState<string | null>(null);
  const [drag, setDrag] = useState<{ piece: Piece; x: number; y: number; size: number } | null>(null);
  /** Swallows the click that follows a drag. */
  const dragged = useRef(false);
  const stopDrag = useRef(() => {});
  useEffect(() => {
    setSelection(null);
    setPromotion(null);
    return () => stopDrag.current();
  }, [sfen]);

  const position = parseSfen(sfen);
  const last = lastMove ? parseMove(lastMove) : null;
  const drop = hint ? parseMove(hint) : null;
  const prefix = selection && prefixOf(selection);
  const targets = prefix ? legalMoves.filter((m) => m.startsWith(prefix)).map((m) => parseMove(m).to) : [];

  function move(from: NonNullable<Selection>, to: string) {
    const usi = prefixOf(from) + to;
    const plain = legalMoves.includes(usi);
    const promoted = legalMoves.includes(`${usi}+`);
    if (!plain && !promoted) return false;
    if (plain && promoted) setPromotion(usi);
    else onMove(plain ? usi : `${usi}+`);
    setSelection(null);
    return true;
  }

  function clickSquare(square: Square) {
    if (!interactive || dragged.current) return;
    if (selection && move(selection, usiSquare(square))) return;
    const piece = position.board[square.row][square.col];
    const same = selection && "from" in selection && sameSquare(selection.from, square);
    setSelection(piece?.color === position.side && !same ? { from: square } : null);
  }

  function startDrag(event: ReactPointerEvent, from: NonNullable<Selection>, piece: Piece) {
    dragged.current = false;
    if (!interactive || piece.color !== position.side || event.button !== 0) return;
    const { clientX: x0, clientY: y0 } = event;
    const size = event.currentTarget.getBoundingClientRect().width;
    const onPointerMove = (e: PointerEvent) => {
      if (!dragged.current && Math.hypot(e.clientX - x0, e.clientY - y0) < 8) return;
      dragged.current = true;
      setSelection(from);
      setDrag({ piece, x: e.clientX, y: e.clientY, size });
    };
    const onPointerUp = (e: PointerEvent) => {
      stopDrag.current();
      if (!dragged.current) return;
      const target = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-square]");
      if (!target || !move(from, target.dataset.square!)) setSelection(null);
    };
    stopDrag.current = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", stopDrag.current);
      setDrag(null);
    };
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", stopDrag.current);
  }

  const order = [...Array(9).keys()];
  const view = flipped ? [...order].reverse() : order;
  const bottom: Color = flipped ? "w" : "b";
  const top: Color = flipped ? "b" : "w";

  const hand = (color: Color) => {
    const toMove = position.side === color;
    return (
      <div
        className={cn(
          "bg-muted/60 flex h-11 short:h-9 items-center gap-0.5 overflow-x-auto rounded-md border border-transparent px-2",
          toMove && "border-primary/60",
        )}
        aria-label={`${color === "b" ? "先手" : "後手"}の持ち駒`}
      >
        <span className={cn("text-muted-foreground mr-1 shrink-0 text-sm", toMove && "text-foreground font-bold")}>
          {color === "b" ? "▲先手" : "△後手"}
        </span>
        {HAND_ORDER.map((kind) => {
          const count = position.hands[color][kind];
          if (!count) return null;
          const piece: Piece = { color, kind, promoted: false };
          const selected = toMove && selection && "drop" in selection && selection.drop === kind;
          return (
            <Button
              key={kind}
              variant={selected ? "default" : "ghost"}
              aria-label={`持ち駒 ${pieceName(kind, false)}`}
              disabled={!interactive || !toMove}
              onPointerDown={(e) => startDrag(e, { drop: kind }, piece)}
              onClick={() => !dragged.current && setSelection(selected ? null : { drop: kind })}
              className={cn("h-10 short:h-8 gap-0 px-0.5 has-[>svg]:px-0.5 disabled:opacity-100", interactive && toMove && "touch-none")}
            >
              <Koma piece={piece} className="size-8" />
              {count > 1 && <span className="text-sm font-bold">{count}</span>}
            </Button>
          );
        })}
        {clocks && <span className="ml-auto shrink-0 pl-1">{clocks[color]}</span>}
      </div>
    );
  };

  /** Centre of a square in the 9×9 arrow overlay. */
  const centre = ({ row, col }: Square) => (flipped ? [8.5 - col, 8.5 - row] : [col + 0.5, row + 0.5]);
  const arrow = () => {
    if (!hint) return null;
    const { from, to } = parseMove(hint);
    const [x2, y2] = centre(to);
    const [x1, y1] = from ? centre(from) : [x2, y2];
    return (
      <svg viewBox="0 0 9 9" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 size-full" data-testid="hint">
        <defs>
          <marker id="head" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="2.6" markerHeight="2.6" orient="auto">
            <path d="M0 0 L10 5 L0 10 Z" fill="#2563eb" />
          </marker>
        </defs>
        {from ? (
          <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#2563eb" strokeWidth="0.16" strokeOpacity="0.75" markerEnd="url(#head)" />
        ) : (
          <circle cx={x2} cy={y2} r="0.38" fill="none" stroke="#2563eb" strokeWidth="0.14" />
        )}
      </svg>
    );
  };

  return (
    <div className="flex w-full flex-col gap-1.5 select-none">
      {hand(top)}
      <div className="grid grid-cols-[1fr_1rem] grid-rows-[1rem_auto]">
        <div className="text-muted-foreground grid grid-cols-9 text-center text-xs">
          {view.map((col) => (
            <span key={col}>{9 - col}</span>
          ))}
        </div>
        <span />
        <div className="relative aspect-[10/11] border-2 border-[#6b4a21] bg-linear-to-br from-[#eecb85] to-[#dcae62] dark:from-[#8a6a38] dark:to-[#6f532a]">
          <div className="grid size-full grid-cols-9 grid-rows-9">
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
                    onPointerDown={(e) => p && startDrag(e, { from: square }, p)}
                    onClick={() => clickSquare(square)}
                    className={cn(
                      "relative flex min-h-0 min-w-0 items-center justify-center border border-[#6b4a21]/60",
                      last?.from && sameSquare(last.from, square) && "bg-orange-500/25",
                      last && sameSquare(last.to, square) && "bg-orange-500/45",
                      isSelected && "bg-sky-400/70",
                      isTarget && "bg-emerald-500/40",
                      interactive && p?.color === position.side && "cursor-grab touch-none",
                    )}
                  >
                    {p && <Koma piece={p} inverted={(p.color === "w") !== flipped} className="h-[92%] w-[92%]" />}
                    {!p && drop?.drop && sameSquare(drop.to, square) && (
                      <span className="absolute inset-0 flex items-center justify-center opacity-55" data-testid="drop-hint">
                        <Koma
                          piece={{ color: position.side, kind: drop.drop, promoted: false }}
                          inverted={(position.side === "w") !== flipped}
                          className="h-[92%] w-[92%]"
                        />
                      </span>
                    )}
                    {isTarget && !p && <span className="size-1/4 rounded-full bg-emerald-800/70" />}
                  </button>
                );
              }),
            )}
          </div>
          {arrow()}
        </div>
        <div className="text-muted-foreground grid grid-rows-9 place-items-center text-xs">
          {view.map((row) => (
            <span key={row}>{KANJI_RANKS[row]}</span>
          ))}
        </div>
      </div>
      {hand(bottom)}

      {drag && (
        <div
          className="pointer-events-none fixed z-50 -translate-x-1/2 -translate-y-1/2"
          style={{ left: drag.x, top: drag.y, width: drag.size }}
        >
          <Koma piece={drag.piece} inverted={(drag.piece.color === "w") !== flipped} className="w-full" />
        </div>
      )}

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
