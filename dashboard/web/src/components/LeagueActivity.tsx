import { useState } from "react";
import type { LeagueResponse } from "../types";
import type { Mgrs } from "../league";

/** Moves (adds) and trades per manager, this season and all-time, from ESPN's season counters. */
export function LeagueActivity({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const [span, setSpan] = useState<"season" | "all">("season");
  const faab = data.all_time.some((r) => r.faab > 0);
  const rows = data.all_time
    .filter((r) => span === "all" || r.moves_season != null)
    .map((r) => ({ ...r, mv: span === "season" ? r.moves_season ?? 0 : r.moves, tr: span === "season" ? r.trades_season ?? 0 : r.trades }))
    .sort((a, b) => b.mv - a.mv);
  const max = Math.max(1, ...rows.map((r) => r.mv));
  const tradesTotal = rows.reduce((t, r) => t + r.tr, 0);
  return (
    <section className="card" id="lg-activity" aria-labelledby="lg-activity-h">
      <div className="card-head">
        <h2 id="lg-activity-h">Activity</h2>
        <div className="seg small-seg" aria-label="Period">
          <button className={span === "season" ? "on" : ""} onClick={() => setSpan("season")}>This season</button>
          <button className={span === "all" ? "on" : ""} onClick={() => setSpan("all")}>All-time</button>
        </div>
      </div>
      <div className="table-scroll">
      <table className="table compact lg-table lg-wrap">
        <thead>
          <tr>
            <th scope="col">Manager</th>
            <th scope="col" className="bar-col">Moves</th>
            <th scope="col" className="num">Trades</th>
            {faab && span === "all" && <th scope="col" className="num">FAAB</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const m = mgrs.get(r.manager);
            return (
              <tr key={r.manager} className={`${r.manager === me ? "is-me" : ""} ${m?.active ? "" : "lg-former"}`}>
                <th scope="row"><div className="lg-name">{m?.team_name}</div></th>
                <td className="bar-col">
                  <div className="hbar" role="img" aria-label={`${r.mv} moves`}>
                    <div className="hbar-fill" style={{ width: `${(r.mv / max) * 100}%` }} />
                  </div>
                  <span className="hbar-label">{r.mv}</span>
                </td>
                <td className="num">{r.tr || "–"}</td>
                {faab && span === "all" && <td className="num">${r.faab}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
      <p className="muted small">
        Moves are players added (free agents and waivers); trades count each team in a deal, so {tradesTotal} here is
        about {Math.round(tradesTotal / 2)} deals.
        {!faab && " Nobody has spent any FAAB in any season, so it isn't shown."}
      </p>
    </section>
  );
}

/** Weeks lost because of the bench: the loss flips with the benched players who played on days a starter didn't. */
export function LeagueBench({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const b = data.bench;
  const rows = [...b.managers].sort((x, y) => y.weeks_lost - x.weeks_lost || y.games_left - x.games_left);
  const firstCat = data.seasons.find((s) => s.format === "categories")?.season;
  return (
    <section className="card" id="lg-bench" aria-labelledby="lg-bench-h">
      <div className="card-head">
        <h2 id="lg-bench-h">Lost to the bench</h2>
        <span className="muted">{firstCat ? `since ${firstCat - 1}-${String(firstCat).slice(2)}` : ""}</span>
      </div>
      {rows.length ? (
        <>
          <div className="table-scroll">
          <table className="table compact lg-table lg-wrap">
            <thead>
              <tr>
                <th scope="col">Manager</th>
                <th scope="col" className="num" title="Weeks lost that the bench would have won">Weeks lost</th>
                <th scope="col" className="num">This season</th>
                <th scope="col" className="num" title="Games by benched players on days a starter didn't play">Games left</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const m = mgrs.get(r.manager);
                return (
                  <tr key={r.manager} className={`${r.manager === me ? "is-me" : ""} ${m?.active ? "" : "lg-former"}`}>
                    <th scope="row"><div className="lg-name">{m?.team_name}</div></th>
                    <td className="num"><strong>{r.weeks_lost || "–"}</strong></td>
                    <td className="num">{r.season_weeks_lost || "–"}</td>
                    <td className="num">{r.games_left}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          </div>
          {b.weeks.length > 0 && (
            <>
              <h3 className="lg-h3">Most recent</h3>
              <ul className="lg-recs">
                {b.weeks.slice(0, 6).map((w, i) => (
                  <li key={i} className={`lg-rec ${w.manager === me ? "is-me" : ""}`}>
                    <span className="lg-rec-score num delta-down">{w.score}</span>
                    <span className="lg-rec-body">
                      <strong>{w.team}</strong> <span className="muted">vs</span> {w.opp_team}
                      <span className="muted small"> · {w.season - 1}-{String(w.season).slice(2)} wk {w.week} · {w.with_bench} with {w.games_left} bench game{w.games_left === 1 ? "" : "s"}</span>
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
          <p className="muted small">A loss that would have been a win had the benched players who played filled the slots of
            starters who didn't, best first. Every game played counts, regular season, playoffs and consolation games alike;
            games with no stats on either side don't. Positions are ignored, so a few of those swaps may not have been legal.</p>
        </>
      ) : (
        <p className="muted">No finished category weeks yet.</p>
      )}
    </section>
  );
}
