// Player map: every player with 5+ games this season (the z-score pool's minimum) as a dot.
// x = 9-cat value (sum of his season z over the 9 categories), y = value in your build (sum over the
// categories picked in Team fit), coloured by fantasy owner. The dashed line is the selected team's
// 10th-best player by build value: anyone above it would crack that team's top 10.
// Same idea as notebooks/position_market.ipynb, as one interactive chart.
import { memo, useMemo, useState } from "react";
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import type { Cat, MapLine, MapPlayer, PlayerMapResponse, Team } from "../types";
import { CATS } from "../types";
import { ratio } from "../format";
import { fitOf, toggleCat, type ZScores } from "../zfit";

type Own = "you" | "fa" | "other";
type OwnFilter = "all" | "mine" | "others" | "fa" | number;     // number = one specific fantasy team
const POSITIONS = ["PG", "SG", "SF", "PF", "C"] as const;
const GROUPS: Record<string, string[]> = { G: ["PG", "SG"], F: ["SF", "PF"] };   // C is its own group
const TOP_N = 10;
const OWN_ORDER: Own[] = ["other", "fa", "you"];                 // drawn in this order: yours on top
const DOT_R: Record<Own, number> = { other: 3.5, fa: 4.5, you: 6 };

interface Dot { x: number; y: number; p: MapPlayer; own: Own }

const signed = (v: number, d = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`;
const ordinal = (n: number) => `${n}${n % 10 === 1 && n !== 11 ? "st" : n % 10 === 2 && n !== 12 ? "nd" : n % 10 === 3 && n !== 13 ? "rd" : "th"}`;
const initials = (name: string) => name.split(/\s+/).filter(Boolean).map((w) => w[0]).slice(0, 2).join("").toUpperCase();

/** Headshot, loaded only when the card shows (hotlinked; nothing is downloaded or stored):
 *  NBA CDN by nba_player_id, then ESPN by espn_player_id, then initials. Fixed size, so the card doesn't jump.
 *  The NBA CDN answers an id it has no photo for with a grey silhouette (HTTP 200), not an error, so
 *  ESPN is only reached when the NBA request fails outright (blocked, offline). */
function Headshot({ p }: { p: MapPlayer }) {
  const sources = [
    `https://cdn.nba.com/headshots/nba/latest/260x190/${p.nba_player_id}.png`,
    ...(p.espn_player_id != null ? [`https://a.espncdn.com/i/headshots/nba/players/full/${p.espn_player_id}.png`] : []),
  ];
  const [i, setI] = useState(0);
  const [loaded, setLoaded] = useState(false);
  return (
    <div className={loaded ? "map-face has-photo" : "map-face"} aria-hidden>
      {!loaded && <span className="map-initials">{initials(p.player_name)}</span>}
      {i < sources.length && (
        <img key={sources[i]} src={sources[i]} alt="" width={78} height={57} decoding="async"
          referrerPolicy="no-referrer" onLoad={() => setLoaded(true)} onError={() => { setLoaded(false); setI((k) => k + 1); }} />
      )}
    </div>
  );
}

const STAT_COLS: { key: keyof MapLine; label: string }[] = [
  { key: "gp", label: "GP" }, { key: "min", label: "MIN" }, { key: "pts", label: "PTS" }, { key: "reb", label: "REB" },
  { key: "ast", label: "AST" }, { key: "fg3m", label: "3PM" }, { key: "stl", label: "STL" }, { key: "blk", label: "BLK" },
  { key: "tov", label: "TO" }, { key: "fg_pct", label: "FG%" }, { key: "ft_pct", label: "FT%" },
];
const cell = (k: keyof MapLine, v: number | null) =>
  v == null ? "–" : k === "gp" ? String(v) : k === "fg_pct" || k === "ft_pct" ? ratio(v) : v.toFixed(1);

function MapCard({ d, data, ownerName, cats }: { d: Dot; data: PlayerMapResponse; ownerName: string; cats: Cat[] }) {
  const p = d.p;
  return (
    <div className="tip map-card">
      <div className="map-card-head">
        <Headshot key={p.nba_player_id} p={p} />
        <div>
          <div className="tip-head">{p.player_name}</div>
          <div className="muted">{p.nba_team ?? "–"} · {p.positions.length ? p.positions.join(", ") : "no ESPN positions"}</div>
          <div><i className={`map-key dot-${d.own}`} /> {ownerName}</div>
          <div className="muted">9-cat {signed(d.x)} · build {signed(d.y)} <span className="small">({cats.join(" ")})</span></div>
        </div>
      </div>
      <table className="table compact map-stats">
        <thead>
          <tr>
            <th scope="col" />
            {STAT_COLS.map((c) => <th key={c.key} scope="col" className="num">{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {data.windows.map((w) => {
            const line = p.stats[w.key];
            return (
              <tr key={w.key}>
                <th scope="row" className="nowrap">{w.label}</th>
                {STAT_COLS.map((c) => <td key={c.key} className="num">{line ? cell(c.key, line[c.key]) : "–"}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="muted small">Per game, regular season. FG%/FT% from total makes and attempts. Last N = this season.</div>
    </div>
  );
}

/** The dots, memoized so hovering (tooltip state) doesn't redraw ~500 circles. */
const Dots = memo(function Dots({ series }: { series: Record<Own, Dot[]> }) {
  return (
    <>
      {OWN_ORDER.map((o) => (
        <Scatter key={o} data={series[o]} isAnimationActive={false} className={`dot-${o}`}
          shape={(props: { cx?: number; cy?: number }) => (
            <circle cx={props.cx} cy={props.cy} r={DOT_R[o]} className={`map-dot dot-${o}`} />
          )} />
      ))}
    </>
  );
});

interface Props {
  data: PlayerMapResponse;
  z: ZScores;
  cats: Cat[];
  onCats: (c: Cat[]) => void;
  team: number;
  teams: Team[];
}

export function PlayerMap({ data, z, cats, onCats, team, teams }: Props) {
  const [pos, setPos] = useState<string>("All");
  const [own, setOwn] = useState<OwnFilter>("all");
  const names = useMemo(() => new Map(teams.map((t) => [t.team_id, t.team_name])), [teams]);
  const myName = names.get(team) ?? `Team ${team}`;

  // every player in the z-score pool (5+ games), placed by his season z
  const all = useMemo(() => {
    const zBy = new Map(z.players.map((p) => [p.nba_player_id, p.z]));
    const out: Dot[] = [];
    for (const p of data.players) {
      const zs = zBy.get(p.nba_player_id);
      if (!zs) continue;
      const o: Own = p.fantasy_team_id === team ? "you" : p.fantasy_team_id == null ? "fa" : "other";
      out.push({ x: fitOf(zs, CATS), y: fitOf(zs, cats), p, own: o });
    }
    return out;
  }, [data, z, cats, team]);

  // the bar: the selected team's 10th-best player by build value (all positions)
  const bar = useMemo(() => {
    const mine = all.filter((d) => d.own === "you").sort((a, b) => b.y - a.y).slice(0, TOP_N);
    return mine.length ? { y: mine[mine.length - 1].y, name: mine[mine.length - 1].p.player_name, n: mine.length } : null;
  }, [all]);

  const shown = useMemo(() => {
    const posOk = (d: Dot) =>
      pos === "All" || d.p.positions.some((x) => (GROUPS[pos] ?? [pos]).includes(x));
    const ownOk = (d: Dot) =>
      own === "all" || (own === "mine" && d.own === "you") || (own === "fa" && d.own === "fa") ||
      (own === "others" && d.own === "other") || (typeof own === "number" && d.p.fantasy_team_id === own);
    return all.filter((d) => posOk(d) && ownOk(d));
  }, [all, pos, own]);

  const series = useMemo(() => {
    const s: Record<Own, Dot[]> = { other: [], fa: [], you: [] };
    for (const d of shown) s[d.own].push(d);
    return s;
  }, [shown]);

  const clear = bar ? shown.filter((d) => d.y >= bar.y) : [];
  const count = (o: Own) => clear.filter((d) => d.own === o).length;
  const ownerName = (p: MapPlayer) =>
    p.fantasy_team_id == null ? "Free agent" : names.get(p.fantasy_team_id) ?? `Team ${p.fantasy_team_id}`;
  const others = teams.filter((t) => t.team_id !== team);

  return (
    <section className="card span-2" aria-labelledby="map-h">
      <div className="card-head">
        <h2 id="map-h">Player map</h2>
        <span className="muted">
          every player with 5+ games this season · season z-scores vs the top {z.pool_size}
          {data.roster_as_of && <> · rosters as of {new Date(data.roster_as_of).toLocaleString(undefined, { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" })}</>}
        </span>
      </div>

      <div className="map-controls">
        <div className="seg small-seg" role="group" aria-label="Position">
          {["All", ...POSITIONS, "G", "F"].map((k) => (
            <button key={k} className={k === pos ? "on" : ""} aria-pressed={k === pos} onClick={() => setPos(k)}
              title={GROUPS[k] ? `${k}: eligible at ${GROUPS[k].join(" or ")}` : k === "All" ? "All positions" : `ESPN-eligible at ${k}`}>
              {k}
            </button>
          ))}
        </div>
        <div className="seg small-seg" role="group" aria-label="Owner">
          {([["all", "All players"], ["mine", "My team"], ["others", "Other teams"], ["fa", "Free agents"]] as const).map(([k, label]) => (
            <button key={k} className={own === k ? "on" : ""} aria-pressed={own === k} onClick={() => setOwn(k)}>{label}</button>
          ))}
        </div>
        <select className={`map-team ${typeof own === "number" ? "on" : ""}`} aria-label="One other fantasy team"
          value={typeof own === "number" ? own : ""} onChange={(e) => setOwn(e.target.value ? Number(e.target.value) : "all")}>
          <option value="">One team…</option>
          {others.map((t) => <option key={t.team_id} value={t.team_id}>{t.team_name}</option>)}
        </select>
      </div>

      <div className="chips map-cats" role="group" aria-label="Categories you build for (shared with Team fit)">
        <span className="muted small">Build:</span>
        {CATS.map((c) => (
          <button key={c} className={`chip ${cats.includes(c) ? "on" : ""}`} aria-pressed={cats.includes(c)}
            onClick={() => { const n = toggleCat(cats, c); if (n !== cats) onCats(n); }}>
            {cats.includes(c) ? "✓ " : ""}{c}
          </button>
        ))}
      </div>

      <p className="small map-count">
        {bar ? (
          <><strong>{clear.length} of {shown.length}</strong> clear the bar · yours {count("you")} · FAs {count("fa")} · other teams {count("other")}</>
        ) : (
          <>{shown.length} players · {myName} has no player with 5+ games yet, so there's no bar.</>
        )}
      </p>

      <div className="legend small">
        <span><i className="map-key dot-you" /> {myName}</span>
        <span><i className="map-key dot-fa" /> free agent</span>
        <span><i className="map-key dot-other" /> other team</span>
        {bar && <span><i className="sw sw-ref map-dash" /> {myName}'s {ordinal(bar.n)}-best by build value: {bar.name} ({signed(bar.y)})</span>}
      </div>

      <div className="chart-box">
        <ResponsiveContainer width="100%" height={560}>
          <ScatterChart margin={{ top: 10, right: 16, bottom: 24, left: 8 }}>
            <CartesianGrid className="grid" />
            <XAxis type="number" dataKey="x" name="9-cat value" tickLine={false} axisLine={{ className: "axis" }} tick={{ className: "tick" }}
              domain={["auto", "auto"]} tickCount={7} allowDecimals={false}
              label={{ value: "9-cat value (sum of season z, all 9 categories)", position: "insideBottom", offset: -14, className: "tick" }} />
            <YAxis type="number" dataKey="y" name="Build value" tickLine={false} axisLine={false} tick={{ className: "tick" }} width={52}
              domain={["auto", "auto"]} tickCount={7} allowDecimals={false}
              label={{ value: `Value in your build (${cats.join(" + ")})`, angle: -90, position: "insideLeft", offset: 10, style: { textAnchor: "middle" }, className: "tick" }} />
            <ReferenceLine x={0} className="axis-zero" />
            <ReferenceLine y={0} className="axis-zero" />
            {bar && <ReferenceLine y={bar.y} className="ref map-bar" strokeDasharray="5 4" strokeWidth={1.2} ifOverflow="extendDomain" />}
            <Tooltip isAnimationActive={false} cursor={false} allowEscapeViewBox={{ x: false, y: false }}
              content={({ active, payload }) => {
                const d = active ? (payload?.[0]?.payload as Dot | undefined) : undefined;
                return d ? <MapCard d={d} data={data} ownerName={ownerName(d.p)} cats={cats} /> : null;
              }} />
            <Dots series={series} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="muted small fit-note">
        Positions are ESPN eligibility; a player shows under every position he can play (G = PG or SG, F = SF or PF).
        Values are season z-scores from the Team fit model (FG%/FT% as makes above the league rate on his attempts, TO counts
        against). Build categories are shared with Team fit. Headshots: NBA.com, else ESPN.
      </p>
    </section>
  );
}
