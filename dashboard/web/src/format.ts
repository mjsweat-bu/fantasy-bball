import type { Cat } from "./types";

export const pct = (x: number | null | undefined, digits = 0) =>
  x == null ? "–" : `${(100 * x).toFixed(digits)}%`;

/** Percentage points with a sign: 0.044 -> "+4.4" */
export const pts = (x: number, digits = 1) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(digits)}`;

export const ratio = (x: number | null | undefined) =>
  x == null || Number.isNaN(x) ? "–" : x.toFixed(3).replace(/^0/, "");

/** A category value: ratios as .470, per-game lines to 1 decimal, week totals to whole numbers. */
export function catValue(cat: Cat, v: number, total = false) {
  if (cat === "FG%" || cat === "FT%") return ratio(v);
  return total ? Math.round(v).toLocaleString() : v.toFixed(1);
}

const asDate = (iso: string) => new Date(iso.length === 10 ? `${iso}T12:00:00` : iso);

export const dayLabel = (iso: string) =>
  asDate(iso).toLocaleDateString(undefined, { weekday: "short", month: "numeric", day: "numeric" });

export const weekday = (iso: string) => asDate(iso).toLocaleDateString(undefined, { weekday: "short" });

export const monthDay = (iso: string) => asDate(iso).toLocaleDateString(undefined, { month: "numeric", day: "numeric" });

export const tipTime = (iso: string) =>
  asDate(iso).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });

export const STATUS_SHORT: Record<string, string> = {
  ACTIVE: "",
  DAY_TO_DAY: "DTD",
  QUESTIONABLE: "Q",
  PROBABLE: "P",
  DOUBTFUL: "D",
  OUT: "OUT",
  INJURY_RESERVE: "IR",
  SUSPENSION: "SUSP",
};
