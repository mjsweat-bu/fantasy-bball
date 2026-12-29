import { useMemo, useState } from "react";
import type { Cat, FormRow } from "../types";
import { CATS } from "../types";
import { STATUS_SHORT, monthDay } from "../format";
import { MY_BUILD, fitOf, gameZ, meanZ, rankOf, toggleCat, type ZScores } from "../zfit";
import { Sparkline } from "./Sparkline";

const WATCH_MARGIN = 1.5;   // fit within this of replacement level = watch
const FALLING = -2;         // recent fit this far below the player's season fit = watch
const signed = (v: number | null | undefined, d = 1) =>
  v == null || !Number.isFinite(v) ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`;
const isHurt = (s: string | null) => s === "OUT" || s === "INJURY_RESERVE" || s === "SUSPENSION";

type Verdict = { key: "fits" | "watch" | "drop" | "hurt" | "few"; icon: string; text: string; why: string };

function verdict(recent: number | null, trend: number | null, repl: number, games: number, status: string | null): Verdict {
  if (isHurt(status)) return { key: "hurt", icon: "✚", text: "Injured", why: "Fit is from games before the injury; IR him if a slot is free." };
  if (recent == null || games < 3) return { key: "few", icon: "·", text: "Too few games", why: "Fewer than 3 games this season." };
  if (recent < repl) return { key: "drop", icon: "▼", text: "Below replacement", why: "Recent fit is below the players ranked 157-180: a free agent may fit better right now. Fit ignores long-term value." };
  if (recent < repl + WATCH_MARGIN) return { key: "watch", icon: "◆", text: "Watch", why: `Within ${WATCH_MARGIN} of replacement level.` };
  if (trend != null && trend <= FALLING) return { key: "watch", icon: "◆", text: "Watch", why: `Recent fit is ${Math.abs(trend).toFixed(1)} below his season fit.` };
  return { key: "fits", icon: "▲", text: "Fits", why: "Comfortably above replacement level." };
}

/** Diverging wash for a z cell: blue helps, red hurts, gray near zero (text stays ink). */
function cellStyle(z: number) {
  const a = Math.min(Math.abs(z) / 2, 1) * 38;   // up to 38% at |z| >= 2
  if (Math.abs(z) < 0.15) return undefined;
  return { background: `color-mix(in srgb, var(${z > 0 ? "--series-1" : "--neg"}) ${a.toFixed(0)}%, transparent)` };
}

interface Props {
  rows: FormRow[];
  z: ZScores;
  cats: Cat[];
  onCats: (c: Cat[]) => void;
  repl: number;
  isMyTeam: boolean;
  onFocus: (name: string) => void;
}

export function TeamFit({ rows, z, cats, onCats, repl, isMyTeam, onFocus }: Props) {
  const [n, setN] = useState(10);

  const players = useMemo(() => {
    const by = new Map<string, FormRow[]>();
    for (const r of rows) by.set(r.player_name, [...(by.get(r.player_name) ?? []), r]);
    return [...by.entries()].map(([name, games]) => {
      const zs = games.map((g) => gameZ(g, z));
      const fits = zs.map((x) => fitOf(x, cats));
      const recentZ = meanZ(zs.slice(-n)), seasonZ = meanZ(zs);
      const recent = recentZ ? fitOf(recentZ, cats) : null;
      const season = seasonZ ? fitOf(seasonZ, cats) : null;
      const trend = recent != null && season != null && games.length > n ? recent - season : null;
      const rolling = fits.map((_, i) => {
        const w = fits.slice(Math.max(0, i - 4), i + 1);
        return w.reduce((t, v) => t + v, 0) / w.length;
      });
      const status = games[0].injury_status;
      return {
        name, games, recentZ, recent, season, trend, rolling, status,
        last: games[games.length - 1].game_date,
        v: verdict(recent, trend, repl, games.length, status),
      };
    }).sort((a, b) => Number(isHurt(a.status)) - Number(isHurt(b.status)) || (b.recent ?? -99) - (a.recent ?? -99));
  }, [rows, z, cats, n, repl]);

  const drops = players.filter((p) => p.v.key === "drop");
  const watch = players.filter((p) => p.v.key === "watch");
  const toggle = (c: Cat) => {
    const next = toggleCat(cats, c);
    if (next !== cats) onCats(next);
  };
  const same = (a: Cat[], b: Cat[]) => a.length === b.length && a.every((c) => b.includes(c));

  return (
    <section className="card span-2" aria-labelledby="fit-h">
      <div className="card-head">
        <h2 id="fit-h">Team fit</h2>
        <span className="muted">per-game z-scores vs this season's top {z.pool_size}, summed over the categories you build for</span>
      </div>

      <div className="fit-controls">
        <div className="chips" role="group" aria-label="Categories you build for">
          {CATS.map((c) => (
            <button key={c} className={`chip ${cats.includes(c) ? "on" : ""}`} aria-pressed={cats.includes(c)} onClick={() => toggle(c)}>
              {cats.includes(c) ? "✓ " : ""}{c}
            </button>
          ))}
        </div>
        <div className="fit-presets">
          {isMyTeam && (
            <button className={`btn small-btn ${same(cats, MY_BUILD) ? "on" : ""}`} onClick={() => onCats(MY_BUILD)}
              title="PTS, AST, 3PM, STL, FT% (punt REB, BLK, FG%, TO)">Your build</button>
          )}
          <button className={`btn small-btn ${same(cats, CATS) ? "on" : ""}`} onClick={() => onCats(CATS)}>All 9</button>
          <div className="seg small-seg" aria-label="Recent window">
            {[5, 10, 15].map((k) => (
              <button key={k} className={k === n ? "on" : ""} onClick={() => setN(k)}>Last {k}</button>
            ))}
          </div>
        </div>
      </div>

      <p className="small fit-summary">
        Replacement level for these {cats.length} categories is <strong>{signed(repl, 2)}</strong> (average fit of the players
        ranked 157-180, roughly the best free agents).{" "}
        {drops.length > 0 ? (
          <>Over the last {n} games, <strong className="warn-text">{drops.map((p) => p.name).join(", ")}</strong> {drops.length === 1 ? "has" : "have"} fit
            below that. Fit looks only at these games, so see Roster before you drop anyone: a franchise player in a slump is still a franchise player.</>
        ) : (
          <>Nobody healthy is below it over the last {n} games.</>
        )}
        {watch.length > 0 && <> Watch: {watch.map((p) => p.name).join(", ")}.</>}
      </p>

      <div className="table-scroll">
        <table className="table fit-table">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col" className="num" title="Mean per-game fit over the window">Last {n}</th>
              <th scope="col" className="num" title="Where that fit would rank among this season's players">Rank</th>
              <th scope="col" className="num">Season</th>
              <th scope="col" className="num" title="Last N minus season">Trend</th>
              <th scope="col">5-game fit, season <span className="muted">(— replacement)</span></th>
              {cats.map((c) => <th key={c} scope="col" className="num zc">{c}</th>)}
              <th scope="col">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => {
              const tag = STATUS_SHORT[p.status ?? "ACTIVE"];
              return (
                <tr key={p.name} className={`fit-row v-${p.v.key}`}>
                  <th scope="row">
                    <button className="linkish" onClick={() => onFocus(p.name)} title="Show his fit game by game in Recent form">
                      {p.name}
                    </button>
                    <div className="muted small">
                      {p.games.length} gp · last {monthDay(p.last)}{tag ? ` · ${tag}` : ""}
                    </div>
                  </th>
                  <td className="num"><strong>{signed(p.recent)}</strong></td>
                  <td className="num muted">{p.recent == null ? "–" : `#${rankOf(p.recent, z, cats)}`}</td>
                  <td className="num">{signed(p.season)}</td>
                  <td className={`num ${p.trend == null ? "muted" : p.trend >= 0.5 ? "delta-up" : p.trend <= -0.5 ? "delta-down" : "muted"}`}>
                    {p.trend == null ? "–" : `${p.trend >= 0 ? "▲" : "▼"} ${Math.abs(p.trend).toFixed(1)}`}
                  </td>
                  <td><Sparkline values={p.rolling} refValue={repl} width={120} /></td>
                  {cats.map((c) => {
                    const v = p.recentZ?.[c];
                    return (
                      <td key={c} className="num zc" style={v == null ? undefined : cellStyle(v)} title={`${c}: ${signed(v, 2)} z per game, last ${n}`}>
                        {signed(v)}
                      </td>
                    );
                  })}
                  <td className={`verdict-cell vk-${p.v.key}`} title={p.v.why}>
                    <span aria-hidden>{p.v.icon}</span> {p.v.text}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Fit is trade_eval's target z (zT) measured game by game; a window's fit equals the fit of its average line.
        FG% and FT% count makes above the league rate on his attempts; TO counts against. Click a name to chart it.
      </p>
    </section>
  );
}
