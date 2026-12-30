// Trade analyzer math: analysis/trade_eval.py's value model, done in the browser on /api/trade-values
// (the static site can't run the Python model for an arbitrary trade).
//
// - now / talent: per-category z (this season; trade_eval Model.talent). A side's value = the sum over
//   its players; a category set's value = the sum over those categories.
// - dynasty: VAR for year k = max(fit of the projected line − replacement, 0) × projected share of games,
//   where replacement = average fit of the players ranked 157-180 by that fit this season (trade_eval's
//   repl9 / replT). Horizon h sums years 0..h−1, each discounted by d^k (trade_eval prints d = 1 and 0.85).
// - partner's view: notebooks/trade_market.ipynb's acceptance model.
// Keep equivalent to trade_eval (Model.dynasty, zscore_season) and analysis/trade_values.py.
import type { Cat, TradePlayer, TradeValuesResponse } from "./types";
import { CATS } from "./types";
import { replacementLevel } from "./zfit";

export const fitVec = (z: number[] | null | undefined, cats: Cat[]) =>
  z ? cats.reduce((t, c) => t + z[CATS.indexOf(c)], 0) : 0;

/** Replacement level for a category set: average fit of the players ranked 157-180 (as trade_eval). */
export const replacementFor = (tv: TradeValuesResponse, cats: Cat[]) =>
  replacementLevel(tv.pool.map((z) => fitVec(z, cats)), tv.pool_size);

/** Value above replacement per projected season (trade_eval Model.dynasty VAR9 / VART). */
export const varByYear = (p: TradePlayer, cats: Cat[], repl: number) =>
  (p.dynasty ?? []).map((y) => Math.max(fitVec(y.z, cats) - repl, 0) * y.g);

/** Sum of the first `years` seasons of VAR, season k discounted by disc^k. */
export const varTotal = (p: TradePlayer, cats: Cat[], repl: number, years: number, disc = 1) =>
  varByYear(p, cats, repl).slice(0, years).reduce((t, v, k) => t + v * disc ** k, 0);

/** Per-category sum of a vector over players (missing vectors count as 0). */
export function sumVec(ps: TradePlayer[], key: "now" | "talent"): number[] {
  const out = CATS.map(() => 0);
  for (const p of ps) for (let i = 0; i < out.length; i++) out[i] += p[key]?.[i] ?? 0;
  return out;
}

export const sumRating = (ps: TradePlayer[]) => ps.reduce((t, p) => t + (p.espn_rating ?? 0), 0);

/** How trade_eval's lineups value a player for a team building `cats`: build value + 0.3 × the other
 *  categories, on talent (League.player's val_targets). */
export const lineupValue = (p: TradePlayer, cats: Cat[]) => {
  const t = fitVec(p.talent, cats);
  return t + 0.3 * (fitVec(p.talent, CATS) - t);
};

/** Cheapest to drop first: lineup value plus value after this season; players with no projection next, franchise players last
 *  (analysis/dynasty.py; the same order as trade_eval.by_drop_cost). */
export const byDropCost = (ps: TradePlayer[], cats: Cat[]) => {
  const cost = (p: TradePlayer) => (p.franchise ? 2e9 : p.talent ? lineupValue(p, cats) + (p.future ?? 0) : 1e9);
  return [...ps].sort((a, b) => cost(a) - cost(b));
};

/** Free agents who have played this season and are signed to an NBA team, best 9-cat talent first
 *  (trade_eval fills open spots this way). */
export const bestFreeAgents = (tv: TradeValuesResponse) =>
  tv.players.filter((p) => p.fantasy_team_id == null && p.nba_team != null && p.talent && p.gp > 0)
    .sort((a, b) => fitVec(b.talent, CATS) - fitVec(a.talent, CATS));

/** Drops and free-agent pickups a team needs after a trade, on real roster spots (an injured player who
 *  can't be simulated still fills one). Over the limit: drop down to it, so open spots absorb incoming
 *  players first. Fewer players than before: refill to the old count (at most the limit), so a team never
 *  both drops and refills. nOut includes chosen drops. Same rule as analysis/trade_eval.py roster_moves(). */
export function rosterMoves(nBefore: number, nOut: number, nIn: number, limit: number) {
  const after = nBefore - nOut + nIn;
  const drops = Math.max(after - limit, 0);
  return { drops, pickups: Math.max(Math.min(nBefore, limit) - (after - drops), 0) };
}

// ---------------------------------------------------------------- partner's acceptance (trade_market.ipynb)
type Mode = "talent" | "form";
/** The partner's simulated P(playoffs) as is, and its change with the trade, per simulated projection. */
export interface PartnerSim { asIs: Partial<Record<Mode, number>>; change: Partial<Record<Mode, number>> }

export interface Acceptance {
  role: "seller" | "buyer";
  roleKnown: boolean;                 // true only when both projections were simulated (the notebook's rule)
  now: number;                        // their 9-cat talent value gained (rest of season)
  dyn: number;                        // their 5-year 9-cat VAR gained, 0.85 discount
  espn: number;                       // their ESPN rater gained
  playoffDrop: number | null;         // simulated change in their playoff odds (null = not simulated)
  likely: boolean;
  reasons: { ok: boolean; text: string }[];
}

export function acceptance(
  received: TradePlayer[], sent: TradePlayer[], tv: TradeValuesResponse,
  sim?: PartnerSim | null,
): Acceptance {
  const r9 = replacementFor(tv, CATS);
  const now = fitVec(sumVec(received, "talent"), CATS) - fitVec(sumVec(sent, "talent"), CATS);
  const dyn = received.reduce((t, p) => t + varTotal(p, CATS, r9, 5, 0.85), 0)
    - sent.reduce((t, p) => t + varTotal(p, CATS, r9, 5, 0.85), 0);
  const espn = sumRating(received) - sumRating(sent);
  // seller: under 10% playoff odds in BOTH projections; with one projection the call is unconfirmed (buyer rule)
  const roleKnown = sim?.asIs.talent != null && sim?.asIs.form != null;
  const role = roleKnown && Math.max(sim!.asIs.talent!, sim!.asIs.form!) < 0.1 ? "seller" : "buyer";
  const changes = Object.values(sim?.change ?? {}).filter((v): v is number => v != null);
  const playoffDrop = changes.length ? Math.min(...changes) : null;
  const f = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
  const reasons: { ok: boolean; text: string }[] = [];
  if (role === "seller") {
    reasons.push({ ok: dyn >= 0, text: `5-year value ${f(dyn)} (a seller wants ≥ 0)` });
  } else {
    reasons.push({ ok: now >= 0, text: `rest-of-season 9-cat value ${f(now)} (wants ≥ 0)` });
    reasons.push({ ok: dyn >= -1, text: `5-year value ${f(dyn)} (accepts a loss of up to 1.0)` });
  }
  reasons.push({ ok: espn >= -0.5, text: `ESPN player rater ${f(espn)} (won't look worse than −0.5 on ESPN)` });
  if (role === "buyer" && playoffDrop != null) {
    reasons.push({ ok: playoffDrop >= -0.02, text: `simulated playoff odds ${playoffDrop >= 0 ? "+" : "−"}${Math.abs(100 * playoffDrop).toFixed(1)} pts (a contender won't lose more than 2)` });
  }
  return { role, roleKnown, now, dyn, espn, playoffDrop, likely: reasons.every((x) => x.ok), reasons };
}
