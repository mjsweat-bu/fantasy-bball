// Is each model doing its job? One reading of the live checks, shared by the Welcome and Model health pages.
import type { BreakoutResponse, ModelHealthResponse } from "./types";
import { monthDay } from "./format";

export type Status = "ok" | "check" | "early" | "none";
export const PILL: Record<Status, [string, string]> = {
  ok: ["Healthy", "pill-good"], check: ["Check", "pill-warning"], early: ["Too early", "pill-quiet"], none: ["No data", "pill-quiet"],
};
export type ModelKey = "projections" | "breakouts" | "similar";
export interface ModelState { status: Status; latest: string }

export function modelStatus(health: ModelHealthResponse | null, healthError: string | null, breakouts: BreakoutResponse | null,
  breakoutError: string | null): Record<ModelKey, ModelState> {
  const waiting = (data: unknown, error: string | null) => (error ? "couldn't load" : data ? null : "loading…");
  const w = health?.windows[health.windows.length - 1];
  const done = health?.windows.filter((x) => x.complete).length ?? 0;
  const t = breakouts?.track;
  const s = health?.similar;
  const last = s?.windows[s.windows.length - 1];
  return {
    projections: {
      status: !w ? "none" : health!.retrain.flag ? "check" : done < 2 ? "early" : "ok",
      latest: !w ? waiting(health, healthError) ?? "nothing scored yet" : `${done} complete week${done === 1 ? "" : "s"} scored; the flag needs 2`,
    },
    breakouts: {
      status: !t ? "none" : t.flag ? "check" : t.lists.length < (t.flag_lists ?? 8) ? "early" : "ok",
      latest: !t ? waiting(breakouts, breakoutError) ?? breakouts?.track_note ?? breakouts?.note ?? "nothing scored yet" : t.total ? `${t.total.grew} of ${t.total.n} broke out, ${t.total.expected.toFixed(1)} expected`
        : t.next_grade ? `first grade ${monthDay(t.next_grade)}` : "no lists yet",
    },
    similar: {
      status: !last ? "none" : s!.flag ? "check" : s!.windows.length < 2 ? "early" : "ok",
      latest: last ? `latest match ${last.alike.toFixed(2)}, same position ${last.position.toFixed(2)}` : waiting(health, healthError) ?? s?.note ?? "no finished check yet",
    },
  };
}
