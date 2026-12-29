import { useEffect, useState } from "react";
import { clockText, type Clock } from "@/shogi/clock";
import type { Color } from "@/shogi/sfen";

interface Props {
  clock: Clock;
  side: Color;
  /** Start of the turn, or null while this side's clock is stopped. */
  since: number | null;
}

/** Ticks on its own so that the rest of the page is not redrawn. */
export function ClockText({ clock, side, since }: Props) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (since === null) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 200);
    return () => clearInterval(timer);
  }, [since]);
  return (
    <span role="timer" aria-label={`${side === "b" ? "先手" : "後手"}の残り時間`} className="font-mono text-sm tabular-nums">
      {clockText(clock, side, since === null ? 0 : Math.max(0, now - since))}
    </span>
  );
}
