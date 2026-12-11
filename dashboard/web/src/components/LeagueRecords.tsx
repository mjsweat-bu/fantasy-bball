import type { ReactNode } from "react";
import type { Cat, GameRef, LeagueResponse, StreakRec } from "../types";
import { CATS } from "../types";
import { catValue, seasonLabel, winPct } from "../format";
import type { Mgrs } from "../league";

const when = (season: number, week: number) => `${seasonLabel(season)} wk ${week}`;
/** Photo finishes can be decided in the 4th decimal of FG% / FT%. */
const fine = (c: Cat, v: number) => (c === "FG%" || c === "FT%" ? v.toFixed(4).replace(/^0/, "") : catValue(c, v, true));

function Game({ g, me, children }: { g: GameRef; me: number | null; children?: ReactNode }) {
  const mine = me != null && (g.winner === me || g.loser === me);
  return (
    <li className={`lg-rec ${mine ? "is-me" : ""}`}>
      <span className="lg-rec-score num">{g.score}</span>
      <span className="lg-rec-body">
        <strong>{g.winner_team}</strong> <span className="muted">over</span> {g.loser_team}
        <span className="muted small"> · {when(g.season, g.week)}{g.stage === "playoff" ? " · playoffs" : ""}</span>
        {children}
      </span>
    </li>
  );
}

function Streak({ s, mgrs, me }: { s: StreakRec; mgrs: Mgrs; me: number | null }) {
  const same = s.from.season === s.to.season;
  return (
    <li className={`lg-rec ${s.manager === me ? "is-me" : ""}`}>
      <span className={`lg-rec-score num ${s.kind === "W" ? "delta-up" : "delta-down"}`}>{s.length}</span>
      <span className="lg-rec-body">
        <strong>{mgrs.get(s.manager)?.team_name}</strong>
        {s.active && <span className="pill lg-pill-live">active</span>}
        <span className="muted small"> · {when(s.from.season, s.from.week)} to {same ? `wk ${s.to.week}` : when(s.to.season, s.to.week)}</span>
      </span>
    </li>
  );
}

/** The records book: blowouts, photo finishes, streaks, best single weeks, best category seasons. */
export function LeagueRecords({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const r = data.records;
  const sweeps = data.all_time.reduce((t, x) => t + x.sweeps, 0);
  return (
    <section className="card span-2" id="lg-records" aria-labelledby="lg-records-h">
      <div className="card-head">
        <h2 id="lg-records-h">Records book</h2>
        <span className="muted">category records from {seasonLabel(data.seasons.find((s) => s.format === "categories")?.season ?? data.season)}; streaks span every season</span>
      </div>
      <div className="lg-rec-grid">
        <div>
          <h3 className="lg-h3">Biggest blowouts</h3>
          <p className="muted small">{sweeps} clean 9-0 sweep{sweeps === 1 ? "" : "s"} in league history.</p>
          <ul className="lg-recs">{r.blowouts.map((g, i) => <Game key={i} g={g} me={me} />)}</ul>
        </div>
        <div>
          <h3 className="lg-h3">Photo finishes</h3>
          <p className="muted small">Won by one category, and that category by a hair: flip it and the week flips.</p>
          <ul className="lg-recs">
            {r.closest.map((g, i) => (
              <Game key={i} g={g} me={me}>
                <div className="small">{g.cat} {fine(g.cat, g.winner_value)} to {fine(g.cat, g.loser_value)}</div>
              </Game>
            ))}
          </ul>
        </div>
        <div>
          <h3 className="lg-h3">Longest win streaks</h3>
          <ul className="lg-recs">{r.streaks.win.map((s, i) => <Streak key={i} s={s} mgrs={mgrs} me={me} />)}</ul>
          <h3 className="lg-h3">Longest losing streaks</h3>
          <ul className="lg-recs">{r.streaks.loss.map((s, i) => <Streak key={i} s={s} mgrs={mgrs} me={me} />)}</ul>
        </div>
        <div>
          <h3 className="lg-h3">Best category seasons</h3>
          <ul className="lg-recs">
            {r.season_cats.map((s, i) => (
              <li key={i} className={`lg-rec ${s.manager === me ? "is-me" : ""}`}>
                <span className="lg-rec-score num">{winPct(s.pct)}</span>
                <span className="lg-rec-body">
                  <strong>{s.team}</strong>
                  <span className="muted small"> · {seasonLabel(s.season)} · {s.w}-{s.l}{s.t ? `-${s.t}` : ""} in {s.weeks} weeks</span>
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>
      <h3 className="lg-h3">Best single weeks</h3>
      <div className="table-scroll">
        <table className="table compact lg-table">
          <thead>
            <tr><th scope="col">Cat</th><th scope="col" className="num">Record</th><th scope="col">Team</th><th scope="col">When</th><th scope="col" className="lg-hide-sm">Next best</th></tr>
          </thead>
          <tbody>
            {CATS.map((c) => {
              const [top, ...rest] = r.week_highs[c] ?? [];
              if (!top) return null;
              return (
                <tr key={c} className={top.manager === me ? "is-me" : ""}>
                  <th scope="row">{c === "TO" ? "TO (most)" : c}</th>
                  <td className="num"><strong>{catValue(c, top.value, true)}</strong></td>
                  <td>{top.team}</td>
                  <td className="muted nowrap">{when(top.season, top.week)}</td>
                  <td className="muted small lg-hide-sm">{rest.map((x) => `${catValue(c, x.value, true)} ${x.team}`).join(" · ")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">Single weeks: regular-season 7-day weeks only, so the short opening week and two-week weeks
        don't count. TO is the most turnovers in a week: the record nobody wants. Streaks count every game played across
        seasons, consolation games included; games with no stats are skipped. Team names are the ones used that season.</p>
    </section>
  );
}
