// The League page's small helpers: manager lookup, head-to-head from either side, category leads.
// The numbers themselves come from analysis/league_state.py (/api/league).
import type { Cat, HeadToHead, LeagueManager, LeagueResponse } from "./types";

export const LOW = new Set<Cat>(["TO"]);       // lower is better
export const isPct = (c: Cat) => c === "FG%" || c === "FT%";

export type Mgrs = Map<number, LeagueManager>;
export const managerMap = (d: LeagueResponse): Mgrs => new Map(d.managers.map((m) => [m.id, m]));

/** The selected team's manager this season (highlighted everywhere), if the team is in the payload. */
export const managerOfTeam = (d: LeagueResponse, team: number) => d.managers.find((m) => m.team_id === team)?.id ?? null;

/** A head-to-head entry as seen from `a` (the API stores each pair once, from the lower id). */
export function pairRecord(h2h: HeadToHead[], a: number, b: number): HeadToHead | null {
  const lo = Math.min(a, b), hi = Math.max(a, b);
  const h = h2h.find((x) => x.a === lo && x.b === hi);
  if (!h) return null;
  if (h.a === a) return h;
  const flipRes = (r: "W" | "L" | "T") => (r === "W" ? "L" : r === "L" ? "W" : "T");
  const [s0, s1, ...rest] = h.last.score.split("-");
  return {
    ...h, a: h.b, b: h.a, w: h.l, l: h.w, cat_w: h.cat_l, cat_l: h.cat_w,
    playoff: { w: h.playoff.l, l: h.playoff.w, t: h.playoff.t },
    last: { ...h.last, result: flipRes(h.last.result), score: s1 != null ? [s1, s0, ...rest].join("-") : h.last.score },
  };
}

/** Who leads a category and by how much, in [-1, 1]: positive = the first side leads. Counting stats: the
 * difference over the larger total; FG%/FT%: 10 percentage points fills the bar. TO: fewer leads. */
export function catLead(cat: Cat, a: number | null, b: number | null): number | null {
  if (a == null || b == null) return null;
  let d = isPct(cat) ? (a - b) / 0.1 : (a - b) / Math.max(Math.abs(a), Math.abs(b), 1);
  if (LOW.has(cat)) d = -d;
  if (Math.abs(a - b) < 1e-9) return 0;
  return Math.max(-1, Math.min(1, d));
}

/** Background for a rank heatmap cell: blue for the top of the league, red for the bottom, clear in the middle. */
export function rankTint(rank: number | null, n: number): string | undefined {
  if (rank == null || n < 2) return undefined;
  const t = (rank - 1) / (n - 1);                    // 0 best .. 1 worst
  const s = Math.round(Math.abs(t - 0.5) * 2 * 55);  // up to 55% strength at the ends
  if (s < 6) return undefined;
  return `color-mix(in srgb, var(${t < 0.5 ? "--series-1" : "--neg"}) ${s}%, transparent)`;
}

/** Background for a head-to-head cell: blue when the row manager leads, red when behind; stronger with more games. */
export function recordTint(w: number, l: number, t: number): string | undefined {
  const n = w + l + t;
  if (!n) return undefined;
  const p = (w + 0.5 * t) / n - 0.5;                 // -0.5 .. 0.5
  const s = Math.round(Math.min(1, Math.abs(p) * 2) * Math.min(1, n / 6) * 55);
  if (s < 6) return undefined;
  return `color-mix(in srgb, var(${p > 0 ? "--series-1" : "--neg"}) ${s}%, transparent)`;
}
