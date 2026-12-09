import { useMemo, useState } from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FormRow } from "../types";
import { STATUS_SHORT, monthDay, ratio } from "../format";

type Stat = "PTS" | "REB" | "AST" | "3PM" | "STL" | "BLK" | "TO" | "MIN" | "FG%" | "FT%";
const STATS: Stat[] = ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%", "MIN"];
const COUNT: Record<Exclude<Stat, "FG%" | "FT%">, (r: FormRow) => number> = {
  PTS: (r) => r.pts, REB: (r) => r.reb, AST: (r) => r.ast, "3PM": (r) => r.fg3m,
  STL: (r) => r.stl, BLK: (r) => r.blk, TO: (r) => r.tov, MIN: (r) => r.minutes,
};
const isRatio = (s: Stat): s is "FG%" | "FT%" => s === "FG%" || s === "FT%";
const LOWER_IS_BETTER = new Set<Stat>(["TO"]);

/** Average over games; FG%/FT% as total makes / total attempts (never an average of percentages). */
function agg(games: FormRow[], s: Stat): number | null {
  if (!games.length) return null;
  if (isRatio(s)) {
    const [m, a] = s === "FG%" ? ["fgm", "fga"] as const : ["ftm", "fta"] as const;
    const att = games.reduce((t, g) => t + g[a], 0);
    return att ? games.reduce((t, g) => t + g[m], 0) / att : null;
  }
  return games.reduce((t, g) => t + COUNT[s](g), 0) / games.length;
}
const one = (g: FormRow, s: Stat) => agg([g], s);
const fmt = (s: Stat, v: number | null) => (v == null ? "–" : isRatio(s) ? ratio(v) : v.toFixed(1));

function Sparkline({ values }: { values: (number | null)[] }) {
  const pts = values.map((v, i) => [i, v] as const).filter((p): p is readonly [number, number] => p[1] != null);
  if (pts.length < 2) return <svg className="spark" aria-hidden />;
  const ys = pts.map((p) => p[1]);
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const W = 80, H = 22, n = values.length - 1 || 1;
  const xy = pts.map(([i, v]) => [(i / n) * (W - 4) + 2, H - 3 - ((v - lo) / span) * (H - 6)]);
  const last = xy[xy.length - 1];
  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden>
      <polyline points={xy.map((p) => p.join(",")).join(" ")} fill="none" strokeWidth={1.5} className="spark-line" />
      <circle cx={last[0]} cy={last[1]} r={2.5} className="spark-dot" />
    </svg>
  );
}

interface ChartRow { label: string; value: number | null; roll: number | null; g: FormRow }

function FormTooltip({ active, payload, stat }: { active?: boolean; payload?: { payload: ChartRow }[]; stat: Stat }) {
  if (!active || !payload?.length) return null;
  const r = payload[0].payload;
  const g = r.g;
  return (
    <div className="tip">
      <div className="tip-head">
        {monthDay(g.game_date)} {g.is_home ? "vs" : "@"} {g.opponent} {g.result ? `· ${g.result}` : ""}
      </div>
      <div className="tip-row"><i className="key key-bar" /> <strong>{fmt(stat, r.value)}</strong> <span className="muted">{stat} this game</span></div>
      <div className="tip-row"><i className="key key-line" /> <strong>{fmt(stat, r.roll)}</strong> <span className="muted">last-5 average</span></div>
      <div className="tip-row muted">
        {Math.round(g.minutes)} min · {g.pts} pts · {g.fgm}-{g.fga} FG · {g.ftm}-{g.fta} FT
      </div>
    </div>
  );
}

export function RecentForm({ rows }: { rows: FormRow[] }) {
  const [stat, setStat] = useState<Stat>("PTS");
  const [window, setWindow] = useState(15);
  const byPlayer = useMemo(() => {
    const m = new Map<string, FormRow[]>();
    for (const r of rows) m.set(r.player_name, [...(m.get(r.player_name) ?? []), r]);
    return m;
  }, [rows]);

  const list = useMemo(() => {
    const out = [...byPlayer.entries()].map(([name, games]) => {
      const season = agg(games, stat), last5 = agg(games.slice(-5), stat);
      const delta = season != null && last5 != null ? last5 - season : null;
      // relative change, so FG% and PTS sort on one scale; flipped where lower is better
      const rel = delta == null || !season ? 0 : (delta / Math.abs(season)) * (LOWER_IS_BETTER.has(stat) ? -1 : 1);
      return { name, games, season, last5, delta, rel, status: games[0].injury_status };
    });
    // injured players (stale last-5) go to the bottom; the rest hottest first
    const hurt = (s: string | null) => (s === "OUT" || s === "INJURY_RESERVE" || s === "SUSPENSION" ? 1 : 0);
    return out.sort((a, b) => hurt(a.status) - hurt(b.status) || b.rel - a.rel);
  }, [byPlayer, stat]);

  const [picked, setPicked] = useState<string | null>(null);
  const sel = list.find((p) => p.name === picked) ?? list[0];

  const chart: ChartRow[] = useMemo(() => {
    if (!sel) return [];
    const g = sel.games;
    return g.map((x, i) => ({ label: monthDay(x.game_date), value: one(x, stat), roll: agg(g.slice(Math.max(0, i - 4), i + 1), stat), g: x }))
      .slice(-window);
  }, [sel, stat, window]);

  if (!sel) return null;
  const lastGame = sel.games[sel.games.length - 1];
  const daysSince = Math.round((Date.now() - new Date(`${lastGame.game_date}T12:00:00`).getTime()) / 86_400_000);

  return (
    <section className="card span-2" aria-labelledby="form-h">
      <div className="card-head">
        <h2 id="form-h">Recent form</h2>
        <span className="muted">NBA game logs, last 5 games vs season, hottest first (injured last)</span>
      </div>
      <div className="seg" role="tablist" aria-label="Stat">
        {STATS.map((s) => (
          <button key={s} role="tab" aria-selected={s === stat} className={s === stat ? "on" : ""} onClick={() => setStat(s)}>
            {s}
          </button>
        ))}
      </div>
      <div className="form-layout">
        <ul className="form-list" aria-label="Roster">
          {list.map((p) => {
            const better = p.delta == null || Math.abs(p.rel) < 0.05 ? null : p.rel > 0;
            const tag = STATUS_SHORT[p.status ?? "ACTIVE"];
            return (
              <li key={p.name}>
                <button className={`form-row ${p.name === sel.name ? "on" : ""}`} onClick={() => setPicked(p.name)}>
                  <span className="form-name">
                    {p.name}
                    {tag ? <span className="muted small"> · {tag}</span> : null}
                  </span>
                  <Sparkline values={p.games.slice(-10).map((g) => one(g, stat))} />
                  <span className="num form-l5">{fmt(stat, p.last5)}</span>
                  <span className={`num small form-delta ${better == null ? "muted" : better ? "delta-up" : "delta-down"}`}>
                    {p.delta == null ? "" : `${p.delta >= 0 ? "▲" : "▼"} ${isRatio(stat) ? ratio(Math.abs(p.delta)) : Math.abs(p.delta).toFixed(1)}`}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
        <div className="form-detail">
          <div className="form-detail-head">
            <div>
              <h3>{sel.name}</h3>
              <span className="muted small">
                {sel.games.length} games · last played {monthDay(lastGame.game_date)}
                {daysSince > 4 ? ` (${daysSince} days ago)` : ""}
              </span>
            </div>
            <div className="seg small-seg" aria-label="Games shown">
              {[10, 15, 82].map((n) => (
                <button key={n} className={n === window ? "on" : ""} onClick={() => setWindow(n)}>
                  {n === 82 ? "Season" : `Last ${n}`}
                </button>
              ))}
            </div>
          </div>
          <div className="legend small">
            <span><i className="sw sw-bar" /> {stat} per game</span>
            <span><i className="sw sw-line" /> last-5 average</span>
            <span><i className="sw sw-ref" /> season average {fmt(stat, sel.season)}</span>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <ComposedChart data={chart} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                <CartesianGrid vertical={false} className="grid" />
                <XAxis dataKey="label" tickLine={false} axisLine={{ className: "axis" }} tick={{ className: "tick" }} interval="preserveStartEnd" minTickGap={8} />
                <YAxis tickLine={false} axisLine={false} tick={{ className: "tick" }} width={44}
                  tickFormatter={(v: number) => (isRatio(stat) ? ratio(v) : String(v))}
                  domain={isRatio(stat) ? [0, 1] : [0, "auto"]} allowDecimals={!isRatio(stat) ? false : true} />
                <Tooltip content={<FormTooltip stat={stat} />} cursor={{ className: "cursor" }} isAnimationActive={false} />
                {sel.season != null && <ReferenceLine y={sel.season} className="ref" strokeWidth={1} ifOverflow="extendDomain" />}
                <Bar dataKey="value" maxBarSize={24} radius={[4, 4, 0, 0]} className="bar-series" isAnimationActive={false} />
                <Line dataKey="roll" type="monotone" strokeWidth={2} dot={false} className="line-series" isAnimationActive={false} connectNulls />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="table-scroll">
          <table className="table compact">
            <caption className="muted small">Last 5 vs season (per game; FG% and FT% from total makes and attempts)</caption>
            <thead>
              <tr>
                <th scope="col" />
                {STATS.map((s) => <th key={s} scope="col" className="num">{s}</th>)}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Last 5</th>
                {STATS.map((s) => <td key={s} className="num">{fmt(s, agg(sel.games.slice(-5), s))}</td>)}
              </tr>
              <tr>
                <th scope="row">Season</th>
                {STATS.map((s) => <td key={s} className="num muted">{fmt(s, agg(sel.games, s))}</td>)}
              </tr>
            </tbody>
          </table>
          </div>
        </div>
      </div>
    </section>
  );
}
