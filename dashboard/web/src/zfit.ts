// Team fit: the z-score model of analysis/trade_eval.py, applied game by game.
//
// Per-game z in each category = (stat − pool mean) / pool sd, against this season's top-156 players
// (TO counts negative; FG% / FT% are makes above the pool's rate on the player's attempts).
// Fit = the sum over the categories you build for (trade_eval's zT). z-scores are linear in the
// stats, so the average of a window's per-game z equals the z of that window's average line.
import type { Cat, FormRow } from "./types";
import { CATS } from "./types";

export interface ZScores {
  season: number;
  pool_size: number;
  fg_rate: number;
  ft_rate: number;
  params: Record<Cat, { mean: number; sd: number }>;
  players: { name: string; nba_player_id: number; espn_player_id: number | null; gp: number; z: Record<Cat, number> }[];
}

/** Your build (docs/trade_2026-11-16_boozer_brown.md): punt REB, BLK, FG%, TO. */
export const MY_BUILD: Cat[] = ["PTS", "AST", "3PM", "STL", "FT%"];

export function gameZ(g: FormRow, z: ZScores): Record<Cat, number> {
  const p = z.params;
  const n = (cat: Cat, v: number) => (v - p[cat].mean) / p[cat].sd;
  return {
    PTS: n("PTS", g.pts),
    REB: n("REB", g.reb),
    AST: n("AST", g.ast),
    "3PM": n("3PM", g.fg3m),
    STL: n("STL", g.stl),
    BLK: n("BLK", g.blk),
    TO: -n("TO", g.tov),
    "FG%": n("FG%", g.fgm - z.fg_rate * g.fga),
    "FT%": n("FT%", g.ftm - z.ft_rate * g.fta),
  };
}

export const fitOf = (zs: Record<Cat, number>, cats: Cat[]) => cats.reduce((t, c) => t + zs[c], 0);

/** Add or remove one category, keeping CATS order and at least one category. */
export function toggleCat(cats: Cat[], c: Cat): Cat[] {
  const next = cats.includes(c) ? cats.filter((x) => x !== c) : CATS.filter((x) => x === c || cats.includes(x));
  return next.length ? next : cats;
}

/** Mean per-category z over games (null when there are none). */
export function meanZ(games: Record<Cat, number>[]): Record<Cat, number> | null {
  if (!games.length) return null;
  const out = Object.fromEntries(CATS.map((c) => [c, 0])) as Record<Cat, number>;
  for (const g of games) for (const c of CATS) out[c] += g[c] / games.length;
  return out;
}

/** Replacement level: the average fit of the players ranked 157-180 by that fit (as in trade_eval). */
export function replacement(z: ZScores, cats: Cat[]) {
  return replacementLevel(z.players.map((p) => fitOf(p.z, cats)), z.pool_size);
}

/** Average of the values ranked poolSize+1 .. poolSize+24 (best first): trade_eval's repl9 / replT. */
export function replacementLevel(values: number[], poolSize: number) {
  const band = [...values].sort((a, b) => b - a).slice(poolSize, poolSize + 24);
  return band.length ? band.reduce((t, v) => t + v, 0) / band.length : NaN;
}

/** Where a fit value would rank among this season's players (1 = best). */
export function rankOf(value: number, z: ZScores, cats: Cat[]) {
  return 1 + z.players.filter((p) => fitOf(p.z, cats) > value).length;
}
