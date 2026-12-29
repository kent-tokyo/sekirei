/** Start positions. In handicap games White (上手) gives pieces and moves first. */
const lower = "PPPPPPPPP/1B5R1/LNSGKGSNL";
const handicap = (back: string, second: string) => `${back}/${second}/ppppppppp/9/9/9/${lower} w - 1`;
const BACK = "lnsgkgsnl";

export const HANDICAPS = {
  平手: `${BACK}/1r5b1/ppppppppp/9/9/9/${lower} b - 1`,
  香落ち: handicap("lnsgkgsn1", "1r5b1"),
  角落ち: handicap(BACK, "1r7"),
  飛車落ち: handicap(BACK, "7b1"),
  飛香落ち: handicap("lnsgkgsn1", "7b1"),
  二枚落ち: handicap(BACK, "9"),
  四枚落ち: handicap("1nsgkgsn1", "9"),
  六枚落ち: handicap("2sgkgs2", "9"),
} as const;
export type Handicap = keyof typeof HANDICAPS;

export function handicapOf(sfen: string): Handicap | undefined {
  const key = (s: string) => s.split(" ").slice(0, 3).join(" ");
  return (Object.keys(HANDICAPS) as Handicap[]).find((name) => key(HANDICAPS[name]) === key(sfen));
}
