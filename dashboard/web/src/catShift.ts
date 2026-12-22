import { CATS, type Cat } from "./types";

export interface CatShift {
  cat: Cat;
  d: number; // change in P(win category), a minus b
}

/** Categories whose P(win) moves by at least `min` between lineups a and b, biggest first. */
export function catShifts(a: Record<Cat, number>, b: Record<Cat, number>, min = 0.02) {
  const all = CATS.map((cat) => ({ cat, d: a[cat] - b[cat] })).filter((x) => Math.abs(x.d) >= min);
  return {
    gains: all.filter((x) => x.d > 0).sort((x, y) => y.d - x.d),
    costs: all.filter((x) => x.d < 0).sort((x, y) => x.d - y.d),
  };
}
