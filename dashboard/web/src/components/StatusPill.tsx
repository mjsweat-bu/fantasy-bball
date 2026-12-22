import { STATUS_SHORT } from "../format";

/** Injury tag: red when he can't play, yellow when it's in doubt, nothing when healthy. */
export function StatusPill({ s }: { s: string | null }) {
  const short = s ? STATUS_SHORT[s] ?? s : "";
  if (!short) return null;
  return <span className={`pill ${s === "OUT" || s === "INJURY_RESERVE" || s === "SUSPENSION" ? "pill-critical" : "pill-warning"}`}>{short}</span>;
}
