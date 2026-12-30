// Is each model doing its job? One reading of the live checks, shared by the Welcome and Model health pages.
import type { BreakoutResponse, ModelHealthResponse } from "./types";
import { monthDay } from "./format";

export type Status = "ok" | "check" | "early" | "none";
export const PILL: Record<Status, [string, string]> = {
  ok: ["Healthy", "pill-good"], check: ["Check", "pill-warning"], early: ["Too early", "pill-quiet"], none: ["No data", "pill-quiet"],
};

/** "4% less error than the old formula", "about the same error as the old formula". */
export function errorVsOld(gain: number): string {
  const n = Math.round(Math.abs(gain));
  return n === 0 ? "about the same error as the old formula" : `${n}% ${gain > 0 ? "less" : "more"} error than the old formula`;
}

export type ModelKey = "projections" | "breakouts" | "similar";
export interface ModelState { status: Status; latest: string }

/** Fantasy weeks the live version was scored on every game day. Under 2 is too early to judge. */
export const fullWeeks = (health: ModelHealthResponse | null) => {
  const wins = health?.windows ?? [], live = wins[wins.length - 1]?.version;
  return (health?.scorecard?.weeks ?? wins.filter((x) => x.version === live)).filter((x) => x.complete).length;
};
/** The old formula is clearly ahead over the season so far (the whole likely range), with enough full weeks to say so. */
export const losingSeason = (health: ModelHealthResponse | null) => fullWeeks(health) >= 2 && health?.scorecard?.overall.verdict === "worse";

export function modelStatus(health: ModelHealthResponse | null, healthError: string | null, breakouts: BreakoutResponse | null,
  breakoutError: string | null): Record<ModelKey, ModelState> {
  const waiting = (data: unknown, error: string | null) => (error ? "couldn't load" : data ? null : "loading…");
  const w = health?.windows[health.windows.length - 1];
  const done = fullWeeks(health);
  const all = health?.scorecard?.overall;
  const sofar = all && `${errorVsOld(all.gain)} so far`;
  const t = breakouts?.track;
  const s = health?.similar;
  const last = s?.windows[s.windows.length - 1];
  return {
    projections: {
      status: !w ? "none" : health!.retrain.flag || losingSeason(health) ? "check" : done < 2 ? "early" : "ok",
      latest: !w ? waiting(health, healthError) ?? "nothing scored yet" : sofar ?? `${done} full week${done === 1 ? "" : "s"} checked`,
    },
    breakouts: {
      status: !t ? "none" : t.flag ? "check" : t.lists.length < (t.flag_lists ?? 8) ? "early" : "ok",
      latest: !t ? waiting(breakouts, breakoutError) ?? breakouts?.track_note ?? breakouts?.note ?? "nothing scored yet" : t.total ? `${t.total.grew} of ${t.total.n} broke out, ${t.total.expected.toFixed(1)} expected`
        : t.next_grade ? `the first list is graded on ${monthDay(t.next_grade)}` : "no lists yet",
    },
    similar: {
      status: !last ? "none" : s!.flag ? "check" : s!.windows.length < 2 ? "early" : "ok",
      latest: last ? `lookalikes scored ${last.alike.toFixed(2)} out of 1, others at the position ${last.position.toFixed(2)}` : waiting(health, healthError) ?? s?.note ?? "no finished check yet",
    },
  };
}
