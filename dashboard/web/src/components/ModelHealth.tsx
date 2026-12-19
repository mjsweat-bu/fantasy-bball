import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { HealthMetrics, HealthWindow, ModelHealthResponse } from "../types";
import { monthDay } from "../format";

const STAT_LABEL: Record<string, string> = {
  pts: "PTS", reb: "REB", ast: "AST", stl: "STL", blk: "BLK", tov: "TO", fg3m: "3PM",
  fgm: "FGM", fga: "FGA", ftm: "FTM", fta: "FTA",
};
const label = (k: string) =>
  k === "pplay_logloss" ? "P(plays) log loss"
    : k === "pplay_brier" ? "P(plays) Brier"
      : k === "mae_minutes" ? "Minutes MAE"
        : k.startsWith("dev_") ? `${STAT_LABEL[k.slice(4)] ?? k.slice(4)} deviance` : k;
const digits = (k: string) => (k.startsWith("pplay") ? 4 : 3);
const fmt = (k: string, v: number | null | undefined) => (v == null ? "–" : v.toFixed(digits(k)));
const fmtDiff = (k: string, v: number | null | undefined) =>
  v == null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits(k))}`;
/** Every metric is an error (lower is better), so a negative diff (model − v0) is the model winning. */
const diffClass = (v: number | null | undefined) => (v == null ? "muted" : v < 0 ? "delta-up" : "delta-down");

const TILES = ["pplay_brier", "mae_minutes", "dev_pts"];
const CHART = ["pplay_brier", "mae_minutes", "dev_pts", "dev_reb", "dev_ast", "dev_fg3m"];
const COLORS = ["var(--series-1)", "var(--series-2)", "#6f4fc2", "#1f9e89", "#c2477a", "#8a6d1f"];

const weekName = (w: HealthWindow) => (w.week != null ? `Week ${w.week}` : `${monthDay(w.start)} – ${monthDay(w.end)}`);
const span = (w: HealthWindow) => `${monthDay(w.start)} – ${monthDay(w.end)}${w.complete ? "" : " (partial)"}`;

type Mode = "pct" | "raw";
type Row = { name: string; w: HealthWindow } & Record<string, number | null | string | HealthWindow>;

function diffValue(w: HealthWindow, k: string, mode: Mode): number | null {
  const d = w.metrics.diff?.[k], base = w.metrics.v0?.[k];
  if (d == null) return null;
  if (mode === "raw") return d;
  return base ? (100 * d) / base : null;
}

function HealthTip({ active, payload, mode }: { active?: boolean; payload?: { payload: Row }[]; mode: Mode }) {
  if (!active || !payload?.length) return null;
  const w = payload[0].payload.w;
  return (
    <div className="tip">
      <div className="tip-head">{weekName(w)} · {span(w)}</div>
      <div className="muted small">{w.rows.toLocaleString()} player-games, {w.played.toLocaleString()} played</div>
      {CHART.map((k, i) => {
        const d = w.metrics.diff?.[k], pct = diffValue(w, k, "pct");
        return (
          <div key={k} className="tip-row small">
            <span className="sw" style={{ background: COLORS[i] }} /> {label(k)}:{" "}
            <span className={diffClass(d)}>{fmtDiff(k, d)}</span>
            {pct != null && <span className="muted">({pct > 0 ? "+" : ""}{pct.toFixed(1)}%)</span>}
            {mode === "pct" && pct == null && <span className="muted">(no v0)</span>}
          </div>
        );
      })}
    </div>
  );
}

function Tile({ k, w }: { k: string; w: HealthWindow }) {
  const d = w.metrics.diff?.[k];
  return (
    <div className="mh-tile">
      <div className="muted small">{label(k)}</div>
      <div className="mh-value num">{fmt(k, w.metrics.model[k])}</div>
      <div className={`small ${diffClass(d)}`}>
        {d == null ? "no v0 to compare" : <>{fmtDiff(k, d)} vs v0 · {d < 0 ? "model better" : d > 0 ? "v0 better" : "even"}</>}
      </div>
    </div>
  );
}

function MetricTable({ w, version }: { w: HealthWindow; version: string }) {
  const keys = Object.keys(w.metrics.model);
  const row = (m: HealthMetrics | null, k: string) => fmt(k, m?.[k]);
  return (
    <table className="table compact">
      <thead>
        <tr><th>Metric</th><th className="num">v{version}</th><th className="num">v0</th><th className="num">Diff</th></tr>
      </thead>
      <tbody>
        {keys.map((k) => (
          <tr key={k}>
            <td>{label(k)}</td>
            <td className="num">{row(w.metrics.model, k)}</td>
            <td className="num">{row(w.metrics.v0, k)}</td>
            <td className={`num ${diffClass(w.metrics.diff?.[k])}`}>{fmtDiff(k, w.metrics.diff?.[k])}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Is the served projection model still beating the v0 bar? Weekly model − v0 on finished games (lower is better). */
export function ModelHealth({ data }: { data: ModelHealthResponse }) {
  const [mode, setMode] = useState<Mode>("pct");
  const wins = data.windows;
  const latest = wins[wins.length - 1];
  const rows = useMemo<Row[]>(() => wins.map((w) => {
    const r: Row = { name: w.week != null ? `Wk ${w.week}${w.complete ? "" : "*"}` : monthDay(w.start), w } as Row;
    for (const k of CHART) r[k] = diffValue(w, k, mode);
    return r;
  }), [wins, mode]);

  if (!latest) {
    return (
      <section className="card span-2" aria-labelledby="mh-empty-h">
        <div className="card-head"><h2 id="mh-empty-h">No finished games yet</h2></div>
        <p>{data.note ?? "No served projections have been scored yet."}</p>
        {data.source && <p className="muted small">Source: {data.source}.</p>}
      </section>
    );
  }
  const v = latest.version;
  return (
    <>
      {data.retrain.flag ? (
        <section className="card span-2 mh-flag" role="alert">
          <span className="pill pill-warning">Retrain flag</span>{" "}
          v{v} lost to v0 on <strong>{data.retrain.metrics.map(label).join(" and ")}</strong> in each of the last{" "}
          {data.retrain.weeks.length} complete weeks ({data.retrain.weeks.map((x) => (x != null ? `week ${x}` : "?")).join(", ")}).
          Check for drift: re-run the backtest and consider retraining.
        </section>
      ) : (
        <p className="span-2 muted small mh-rule">No retrain flag (raised when {data.retrain.rule.replace(/\b(pplay_\w+|mae_minutes|dev_\w+)\b/g, (k) => label(k))}).</p>
      )}

      <section className="card span-2" aria-labelledby="mh-latest-h">
        <div className="card-head">
          <h2 id="mh-latest-h">Latest week: {weekName(latest)}</h2>
          <span className="muted">{span(latest)} · fbb-projection v{v} vs v0 · lower is better</span>
        </div>
        <div className="mh-tiles">
          {TILES.map((k) => <Tile key={k} k={k} w={latest} />)}
        </div>
        <details className="mh-details">
          <summary className="small">Every metric this week</summary>
          <MetricTable w={latest} version={v} />
        </details>
      </section>

      <section className="card span-2" aria-labelledby="mh-trend-h">
        <div className="card-head">
          <h2 id="mh-trend-h">Model − v0 by week</h2>
          <div className="seg small-seg" aria-label="Scale">
            {([["pct", "% of v0"], ["raw", "Raw diff"]] as const).map(([k, t]) => (
              <button key={k} type="button" className={k === mode ? "on" : ""} aria-pressed={k === mode} onClick={() => setMode(k)}>{t}</button>
            ))}
          </div>
        </div>
        <div className="legend small">
          {CHART.map((k, i) => <span key={k}><span className="sw" style={{ background: COLORS[i] }} /> {label(k)}</span>)}
        </div>
        <div className="chart-box">
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={rows} margin={{ top: 12, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid vertical={false} className="grid" />
              <XAxis dataKey="name" tick={{ className: "tick" }} axisLine={{ className: "axis" }} tickLine={false} />
              <YAxis tick={{ className: "tick" }} axisLine={false} tickLine={false} width={52}
                tickFormatter={(x: number) => (mode === "pct" ? `${x}%` : String(x))} />
              <ReferenceLine y={0} stroke="var(--ink-2)" strokeDasharray="4 3" />
              <Tooltip content={<HealthTip mode={mode} />} cursor={{ className: "cursor" }} isAnimationActive={false} />
              {CHART.map((k, i) => (
                <Line key={k} type="linear" dataKey={k} name={label(k)} stroke={COLORS[i]} strokeWidth={k === "pplay_brier" || k === "mae_minutes" ? 2.5 : 1.5}
                  dot={{ r: 3, fill: COLORS[i], strokeWidth: 0 }} connectNulls={false} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="muted small">
          Below the dashed line the model beats v0 (every metric is an error, TO included). "% of v0" scales each diff by
          v0's value so the lines share an axis. * = partial week (served or scored for only some of its game days).
          Weeks are the league's fantasy weeks; only games before today with box scores count.
        </p>
      </section>
    </>
  );
}
