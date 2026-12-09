import type { LineupResponse } from "../types";
import { pct, pts } from "../format";

/** Diverging bars: P(win week) of the best lineup with each player starting minus without him. */
export function ImpactChart({ data }: { data: LineupResponse }) {
  const rows = data.players
    .map((p) => ({ ...p, d: p.p_win_with - p.p_win_without }))
    .sort((a, b) => b.d - a.d);
  const max = Math.max(0.01, ...rows.map((r) => Math.abs(r.d)));

  return (
    <section className="card" aria-labelledby="impact-h">
      <div className="card-head">
        <h2 id="impact-h">What each start is worth</h2>
        <span className="muted">P(win week) with him starting − without, in points</span>
      </div>
      <div className="legend small">
        <span><i className="sw sw-pos" /> starting him helps</span>
        <span><i className="sw sw-neg" /> starting him hurts (FG%, FT%, TO)</span>
      </div>
      <ul className="impact">
        {rows.map((r) => {
          const w = (Math.abs(r.d) / max) * 50;
          const title =
            `${r.name}: ${pct(r.p_win_with, 1)} with, ${pct(r.p_win_without, 1)} without` +
            (r.if_out.length ? ` · if he's ruled out, start ${r.if_out.join(", ")}` : "");
          return (
            <li key={r.name} className="impact-row" title={title} tabIndex={0}>
              <span className="impact-name">
                {r.name}
                {r.start ? <span className="muted"> · {r.start}</span> : null}
              </span>
              <span className="impact-track">
                <span className="impact-zero" />
                <span
                  className={`impact-bar ${r.d >= 0 ? "pos" : "neg"}`}
                  style={r.d >= 0 ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }}
                />
              </span>
              <span className="impact-val num">{pts(r.d)}</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
