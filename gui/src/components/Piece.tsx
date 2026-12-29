import { cn } from "@/lib/utils";
import { pieceFace } from "@/shogi/notation";
import type { Piece } from "@/shogi/sfen";

/** A pentagonal koma. `inverted` points it toward the bottom of the screen. */
export function Koma({ piece, inverted, className }: { piece: Piece; inverted?: boolean; className?: string }) {
  return (
    <svg viewBox="0 0 100 110" className={cn("drop-shadow-sm", inverted && "rotate-180", className)} aria-hidden>
      <path d="M50 5 L84 21 L95 105 L5 105 L16 21 Z" className="fill-[#f6dca4] stroke-[#8a6330] stroke-2 dark:fill-[#d9bb80]" />
      <text
        x="50"
        y="66"
        textAnchor="middle"
        dominantBaseline="middle"
        className={cn("font-serif text-[58px] font-bold", piece.promoted ? "fill-red-700" : "fill-neutral-900")}
      >
        {pieceFace(piece)}
      </text>
    </svg>
  );
}
