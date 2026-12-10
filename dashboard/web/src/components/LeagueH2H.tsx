import { useState } from "react";
import type { LeagueResponse } from "../types";
import { seasonLabel, wlt } from "../format";
import { pairRecord, recordTint, type Mgrs } from "../league";

/** Manager x manager all-time records (row's record against the column). Hover or tap a cell for the detail. */
export function LeagueH2H({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const [former, setFormer] = useState(false);
  // default detail: you against this week's opponent
  const opp = (() => {
    const m = data.this_week.matchups.find((x) => x.home.manager === me || x.away.manager === me);
    return m ? (m.home.manager === me ? m.away.manager : m.home.manager) : null;
  })();
  const [cell, setCell] = useState<[number, number] | null>(me != null && opp != null ? [me, opp] : null);
  const people = data.managers.filter((m) => m.active || former);
  // you first, then by all-time win %
  const pct = new Map(data.all_time.map((r) => [r.manager, r.pct ?? 0]));
  people.sort((a, b) => (a.id === me ? -1 : b.id === me ? 1 : (pct.get(b.id) ?? 0) - (pct.get(a.id) ?? 0)));
  const sel = cell ? pairRecord(data.h2h, cell[0], cell[1]) : null;
  const A = cell ? mgrs.get(cell[0]) : undefined, B = cell ? mgrs.get(cell[1]) : undefined;
  const short = (id: number) => mgrs.get(id)?.abbrev || mgrs.get(id)?.team_name.slice(0, 4) || "?";
  return (
    <section className="card span-2" id="lg-h2h" aria-labelledby="lg-h2h-h">
      <div className="card-head">
        <h2 id="lg-h2h-h">Head-to-head</h2>
        <label className="small muted">
          <input type="checkbox" checked={former} onChange={(e) => setFormer(e.target.checked)} /> former managers
        </label>
      </div>
      <div className="lg-h2h-layout">
        <div className="table-scroll">
          <table className="lg-matrix" aria-label="All-time head-to-head records: row against column">
            <thead>
              <tr>
                <th scope="col" className="lg-sticky" />
                {people.map((m) => (
                  <th key={m.id} scope="col" className={m.id === me ? "is-me-col" : ""} title={`${m.team_name} (${m.name})`}>{short(m.id)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {people.map((r) => (
                <tr key={r.id} className={r.id === me ? "is-me" : ""}>
                  <th scope="row" className="lg-sticky lg-matrix-row" title={r.name}>
                    <span className="lg-matrix-abbr">{short(r.id)}</span> <span className="lg-matrix-team">{r.team_name}</span>
                  </th>
                  {people.map((c) => {
                    if (c.id === r.id) return <td key={c.id} className="lg-diag" aria-hidden />;
                    const h = pairRecord(data.h2h, r.id, c.id);
                    const on = cell?.[0] === r.id && cell?.[1] === c.id;
                    return (
                      <td key={c.id} style={{ background: h ? recordTint(h.w, h.l, h.t) : undefined }} className={on ? "on" : ""}>
                        <button type="button" className="lg-cell" onMouseEnter={() => setCell([r.id, c.id])} onFocus={() => setCell([r.id, c.id])}
                          onClick={() => setCell([r.id, c.id])}
                          aria-label={`${r.team_name} against ${c.team_name}: ${h ? wlt(h.w, h.l, h.t) : "never played"}`}>
                          {h ? wlt(h.w, h.l, h.t) : "·"}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="lg-h2h-detail" aria-live="polite">
          {cell && A && B ? (
            sel ? (
              <>
                <div className="tip-head">{A.team_name} <span className="muted">vs</span> {B.team_name}</div>
                <div className="lg-big">{wlt(sel.w, sel.l, sel.t)}</div>
                <div className="muted small">regular season + playoffs, every season</div>
                <ul className="lg-facts small">
                  {sel.cat_games > 0 && <li>Categories: <strong>{wlt(sel.cat_w, sel.cat_l, sel.cat_t)}</strong> over {sel.cat_games} category-era meetings</li>}
                  {sel.playoff.w + sel.playoff.l > 0 && <li>Playoffs: <strong>{wlt(sel.playoff.w, sel.playoff.l, sel.playoff.t)}</strong></li>}
                  <li>Last met: {seasonLabel(sel.last.season)} week {sel.last.week}, {sel.last.result === "W" ? "won" : sel.last.result === "L" ? "lost" : "tied"} {sel.last.score}{sel.last.stage === "playoff" ? " (playoffs)" : ""}</li>
                </ul>
                <div className="muted small">{A.name} vs {B.name}</div>
              </>
            ) : (
              <p className="muted">{A.team_name} and {B.team_name} have never met in a game that counts.</p>
            )
          ) : (
            <p className="muted">Hover or tap a cell.</p>
          )}
        </div>
      </div>
      <p className="muted small">Row against column, by manager across every team name. Blue: the row leads; red: trails;
        stronger with more games. Consolation games and games with no stats don't count.</p>
    </section>
  );
}
