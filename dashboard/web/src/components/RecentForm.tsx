import { useEffect, useMemo, useState } from "react";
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
import type { Cat, FormRow } from "../types";
import { STATUS_SHORT, monthDay, ratio } from "../format";
import { fitOf, gameZ, type ZScores } from "../zfit";
import { Sparkline } from "./Sparkline";

type Stat = "FIT" | "PTS" | "REB" | "AST" | "3PM" | "STL" | "BLK" | "TO" | "MIN" | "FG%" | "FT%";
const BASE_STATS: Stat[] = ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%", "MIN"];
const COUNT: Record<Exclude<Stat, "FG%" | "FT%" | "FIT">, (r: FormRow) => number> = {
  PTS: (r) => r.pts, REB: (r) => r.reb, AST: (r) => r.ast, "3PM": (r) => r.fg3m,
  STL: (r) => r.stl, BLK: (r) => r.blk, TO: (r) => r.tov, MIN: (r) => r.minutes,
};
const isRatio = (s: Stat): s is "FG%" | "FT%" => s === "FG%" || s === "FT%";
const LOWER_IS_BETTER = new Set<Stat>(["TO"]);
const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

export interface FitConfig { z: ZScores; cats: Cat[]; repl: number }

/** Average over games. FG%/FT%: total makes / total attempts. FIT: mean per-game fit (= fit of the average line). */
function makeAgg(fit?: FitConfig) {
  return (games: FormRow[], s: Stat): number | null => {
    if (!games.length) return null;
    if (s === "FIT") {
      if (!fit) return null;
      return games.reduce((t, g) => t + fitOf(gameZ(g, fit.z), fit.cats), 0) / games.length;
    }
    if (isRatio(s)) {
      const [m, a] = s === "FG%" ? (["fgm", "fga"] as const) : (["ftm", "fta"] as const);
      const att = games.reduce((t, g) => t + g[a], 0);
      return att ? games.reduce((t, g) => t + g[m], 0) / att : null;
    }
    return games.reduce((t, g) => t + COUNT[s](g), 0) / games.length;
  };
}
const fmt = (s: Stat, v: number | null) => (v == null ? "–" : isRatio(s) ? ratio(v) : s === "FIT" ? signed(v) : v.toFixed(1));

interface ChartRow { label: string; value: number | null; pos: number | null; neg: number | null; roll: number | null; g: FormRow }

function FormTooltip({ active, payload, stat, fit }: { active?: boolean; payload?: { payload: ChartRow }[]; stat: Stat; fit?: FitConfig }) {
  if (!active || !payload?.length) return null;
  const r = payload[0].payload;
  const g = r.g;
  const zs = stat === "FIT" && fit ? gameZ(g, fit.z) : null;
  return (
    <div className="tip">
      <div className="tip-head">
        {monthDay(g.game_date)} {g.is_home ? "vs" : "@"} {g.opponent} {g.result ? `· ${g.result}` : ""}
      </div>
      <div className="tip-row"><i className="key key-bar" /> <strong>{fmt(stat, r.value)}</strong> <span className="muted">{stat === "FIT" ? "fit" : stat} this game</span></div>
      <div className="tip-row"><i className="key key-line" /> <strong>{fmt(stat, r.roll)}</strong> <span className="muted">last-5 average</span></div>
      {zs && fit && (
        <div className="tip-row muted tip-wrap">
          {fit.cats.map((c) => `${c} ${signed(zs[c])}`).join(" · ")}
        </div>
      )}
      <div className="tip-row muted">
        {Math.round(g.minutes)} min · {g.pts} pts · {g.fgm}-{g.fga} FG · {g.ftm}-{g.fta} FT
      </div>
    </div>
  );
}

interface Props {
  rows: FormRow[];
  fit?: FitConfig;
  focus?: { name: string; seq: number };      // set from the Team fit panel: show this player's fit
}

export function RecentForm({ rows, fit, focus }: Props) {
  const STATS: Stat[] = fit ? ["FIT", ...BASE_STATS] : BASE_STATS;
  const [chosen, setChosen] = useState<Stat | null>(null);
  const stat: Stat = chosen ?? (fit ? "FIT" : "PTS");
  const [window, setWindow] = useState(15);
  const [picked, setPicked] = useState<string | null>(null);
  const agg = useMemo(() => makeAgg(fit), [fit]);

  useEffect(() => {
    if (!focus) return;
    setPicked(focus.name);
    if (fit) setChosen("FIT");
    document.getElementById("form-h")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [focus?.seq]);  // eslint-disable-line react-hooks/exhaustive-deps

  const byPlayer = useMemo(() => {
    const m = new Map<string, FormRow[]>();
    for (const r of rows) m.set(r.player_name, [...(m.get(r.player_name) ?? []), r]);
    return m;
  }, [rows]);

  const list = useMemo(() => {
    const out = [...byPlayer.entries()].map(([name, games]) => {
      const season = agg(games, stat), last5 = agg(games.slice(-5), stat);
      const delta = season != null && last5 != null ? last5 - season : null;
      // relative change, so FG% and PTS sort on one scale (FIT is already in z units); flipped where lower is better
      const rel = delta == null ? 0 : stat === "FIT" ? delta : !season ? 0 : (delta / Math.abs(season)) * (LOWER_IS_BETTER.has(stat) ? -1 : 1);
      return { name, games, season, last5, delta, rel, status: games[0].injury_status };
    });
    // injured players (stale last-5) go to the bottom; the rest hottest first
    const hurt = (s: string | null) => (s === "OUT" || s === "INJURY_RESERVE" || s === "SUSPENSION" ? 1 : 0);
    return out.sort((a, b) => hurt(a.status) - hurt(b.status) || b.rel - a.rel);
  }, [byPlayer, stat, agg]);

  const sel = list.find((p) => p.name === picked) ?? list[0];

  const chart: ChartRow[] = useMemo(() => {
    if (!sel) return [];
    const g = sel.games;
    return g.map((x, i) => {
      const value = agg([x], stat);
      return {
        label: monthDay(x.game_date), value, g: x,
        pos: value != null && value >= 0 ? value : null, neg: value != null && value < 0 ? value : null,
        roll: agg(g.slice(Math.max(0, i - 4), i + 1), stat),
      };
    }).slice(-window);
  }, [sel, stat, window, agg]);

  if (!sel) return null;
  const lastGame = sel.games[sel.games.length - 1];
  const daysSince = Math.round((Date.now() - new Date(`${lastGame.game_date}T12:00:00`).getTime()) / 86_400_000);
  const isFit = stat === "FIT" && !!fit;
  const tableStats = STATS;

  return (
    <section className="card span-2" aria-labelledby="form-h">
      <div className="card-head">
        <h2 id="form-h">Recent form</h2>
        <span className="muted">NBA game logs, last 5 games vs season, hottest first (injured last)</span>
      </div>
      <div className="seg" role="tablist" aria-label="Stat">
        {STATS.map((s) => (
          <button key={s} role="tab" aria-selected={s === stat} className={s === stat ? "on" : ""} onClick={() => setChosen(s)}
            title={s === "FIT" && fit ? `Team fit: sum of per-game z-scores in ${fit.cats.join(", ")}` : undefined}>
            {s}
          </button>
        ))}
      </div>
      {isFit && (
        <p className="small muted fit-note">
          FIT = sum of per-game z-scores in <strong className="ink">{fit!.cats.join(", ")}</strong> (change the categories in Team fit above).
          Replacement level is {signed(fit!.repl)}.
        </p>
      )}
      <div className="form-layout">
        <ul className="form-list" aria-label="Roster">
          {list.map((p) => {
            const better = p.delta == null || Math.abs(p.rel) < (stat === "FIT" ? 0.25 : 0.05) ? null : p.rel > 0;
            const tag = STATUS_SHORT[p.status ?? "ACTIVE"];
            return (
              <li key={p.name}>
                <button className={`form-row ${p.name === sel.name ? "on" : ""}`} onClick={() => setPicked(p.name)}>
                  <span className="form-name">
                    {p.name}
                    {tag ? <span className="muted small"> · {tag}</span> : null}
                  </span>
                  <Sparkline values={p.games.slice(-10).map((g) => agg([g], stat))} refValue={isFit ? fit!.repl : undefined} />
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
            {isFit ? (
              <>
                <span><i className="sw sw-pos" /> game helped your build</span>
                <span><i className="sw sw-neg" /> game hurt it</span>
              </>
            ) : (
              <span><i className="sw sw-bar" /> {stat} per game</span>
            )}
            <span><i className="sw sw-line" /> last-5 average</span>
            <span><i className="sw sw-ref" /> season {isFit ? "fit" : "average"} {fmt(stat, sel.season)}</span>
            {isFit && <span><i className="sw sw-repl" /> replacement level {signed(fit!.repl)}</span>}
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <ComposedChart data={chart} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                <CartesianGrid vertical={false} className="grid" />
                <XAxis dataKey="label" tickLine={false} axisLine={{ className: "axis" }} tick={{ className: "tick" }} interval="preserveStartEnd" minTickGap={8} />
                <YAxis tickLine={false} axisLine={false} tick={{ className: "tick" }} width={44}
                  tickFormatter={(v: number) => (isRatio(stat) ? ratio(v) : String(v))}
                  domain={isRatio(stat) ? [0, 1] : isFit ? ["auto", "auto"] : [0, "auto"]} allowDecimals={isRatio(stat) || isFit} />
                <Tooltip content={<FormTooltip stat={stat} fit={fit} />} cursor={{ className: "cursor" }} isAnimationActive={false} />
                {isFit && <ReferenceLine y={0} className="axis-zero" strokeWidth={1} />}
                {isFit && <ReferenceLine y={fit!.repl} className="ref-repl" strokeWidth={1} ifOverflow="extendDomain" />}
                {sel.season != null && <ReferenceLine y={sel.season} className="ref" strokeWidth={1} ifOverflow="extendDomain" />}
                {isFit ? (
                  <>
                    {/* one slot per game: positive and negative games are separate series so each keeps its color
                        and its rounded data-end (top for helped, bottom for hurt) */}
                    <Bar dataKey="pos" stackId="fit" maxBarSize={24} radius={[4, 4, 0, 0]} className="bar-series" isAnimationActive={false} />
                    <Bar dataKey="neg" stackId="fit" maxBarSize={24} radius={[0, 0, 4, 4]} className="bar-series-neg" isAnimationActive={false} />
                  </>
                ) : (
                  <Bar dataKey="value" maxBarSize={24} radius={[4, 4, 0, 0]} className="bar-series" isAnimationActive={false} />
                )}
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
                  {tableStats.map((s) => <th key={s} scope="col" className="num">{s}</th>)}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Last 5</th>
                  {tableStats.map((s) => <td key={s} className="num">{fmt(s, agg(sel.games.slice(-5), s))}</td>)}
                </tr>
                <tr>
                  <th scope="row">Season</th>
                  {tableStats.map((s) => <td key={s} className="num muted">{fmt(s, agg(sel.games, s))}</td>)}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
