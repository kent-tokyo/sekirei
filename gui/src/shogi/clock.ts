import type { Color } from "./sfen";

export const TIME_CONTROLS = {
  none: { label: "なし", main: 0, byoyomi: 0 },
  "30s": { label: "1手30秒", main: 0, byoyomi: 30 },
  "3m": { label: "3分切れ負け", main: 180, byoyomi: 0 },
  "5m30": { label: "5分＋秒読み30秒", main: 300, byoyomi: 30 },
  "10m30": { label: "10分＋秒読み30秒", main: 600, byoyomi: 30 },
  "15m60": { label: "15分＋秒読み60秒", main: 900, byoyomi: 60 },
} as const;
export type TimeControl = keyof typeof TIME_CONTROLS;

/** Times are in milliseconds. */
export interface Clock {
  control: TimeControl;
  main: Record<Color, number>;
}

export function newClock(control: TimeControl): Clock | null {
  if (control === "none") return null;
  const main = TIME_CONTROLS[control].main * 1000;
  return { control, main: { b: main, w: main } };
}

export const byoyomiMs = (clock: Clock) => TIME_CONTROLS[clock.control].byoyomi * 1000;

/** What `side` has left after spending `elapsed` of its current turn. */
export function remaining(clock: Clock, side: Color, elapsed: number) {
  const main = Math.max(0, clock.main[side] - elapsed);
  const byoyomi = Math.max(0, byoyomiMs(clock) - Math.max(0, elapsed - clock.main[side]));
  return { main, byoyomi, total: main + byoyomi };
}

/** Ends a turn: main time is spent, byoyomi starts full again next turn. */
export function spend(clock: Clock, side: Color, elapsed: number): Clock {
  return { ...clock, main: { ...clock.main, [side]: remaining(clock, side, elapsed).main } };
}

export function clockText(clock: Clock, side: Color, elapsed: number): string {
  const { main, byoyomi } = remaining(clock, side, elapsed);
  if (main === 0 && byoyomiMs(clock) > 0) return `秒読み ${Math.ceil(byoyomi / 1000)}`;
  const seconds = Math.ceil(main / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
