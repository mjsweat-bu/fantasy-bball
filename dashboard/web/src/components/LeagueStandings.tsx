import type { LeagueResponse } from "../types";
import { signed, wlt } from "../format";
import type { Mgrs } from "../league";

/** This season's standings with the category record, the all-play record and luck. */
export function LeagueStandings({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const rows = data.standings;
  return (
    <section className="card" id="lg-standings" aria-labelledby="lg-standings-h">
      <div className="card-head">
        <h2 id="lg-standings-h">Standings</h2>
        <span className="muted">top {data.seasons.find((s) => s.season === data.season)?.playoff_teams ?? 6} make the playoffs</span>
      </div>
      <div className="table-scroll">
        <table className="table compact lg-table">
          <thead>
            <tr>
              <th scope="col" className="num">#</th>
              <th scope="col">Team</th>
              <th scope="col" className="num">W-L-T</th>
              <th scope="col" className="num" title="Categories won-lost-tied">Cats</th>
              <th scope="col" className="num" title="Every week against every other team">All-play</th>
              <th scope="col" className="num" title="Wins minus all-play expected wins">Luck</th>
              <th scope="col">Streak</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const m = mgrs.get(r.manager);
              const cut = r.seed === (data.seasons.find((s) => s.season === data.season)?.playoff_teams ?? 6);
              return (
                <tr key={r.team_id} className={`${r.manager === me ? "is-me" : ""} ${cut ? "lg-cut" : ""}`}>
                  <td className="num muted">{r.seed ?? "–"}</td>
                  <th scope="row">
                    <div className="lg-name">{r.team_name}</div>
                    <div className="muted small">{m?.name}</div>
                  </th>
                  <td className="num"><strong>{wlt(r.w, r.l, r.t)}</strong></td>
                  <td className="num">{wlt(r.cat_w, r.cat_l, r.cat_t)}</td>
                  <td className="num">{wlt(r.ap_w, r.ap_l, r.ap_t)}</td>
                  <td className={`num ${r.luck != null && r.luck >= 0.75 ? "delta-up" : r.luck != null && r.luck <= -0.75 ? "delta-down" : ""}`}>{signed(r.luck)}</td>
                  <td className={r.streak?.startsWith("W") ? "delta-up" : r.streak?.startsWith("L") ? "delta-down" : "muted"}>{r.streak ?? "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">The line marks the playoff cut. All-play: each finished week scored against all 11 other teams
        (more categories won = a win), the record you'd have with no schedule luck.</p>
    </section>
  );
}

/** Actual wins against all-play expected wins: who the schedule has helped and hurt. */
export function LeagueLuck({ data, me }: { data: LeagueResponse; me: number | null }) {
  const rows = data.standings.filter((r) => r.luck != null).sort((a, b) => b.luck! - a.luck!);
  const max = Math.max(1, ...rows.map((r) => Math.abs(r.luck!)));
  return (
    <section className="card" id="lg-luck" aria-labelledby="lg-luck-h">
      <div className="card-head">
        <h2 id="lg-luck-h">Lucky / unlucky</h2>
        <span className="muted">wins minus all-play expected wins</span>
      </div>
      {rows.length ? (
        <>
          <div className="lg-luck-axis muted small" aria-hidden><span>← unlucky</span><span>lucky →</span></div>
          <ul className="impact">
            {rows.map((r) => {
              const v = r.luck!;
              const games = r.w + r.l + r.t;
              return (
                <li key={r.team_id} className={`impact-row ${r.manager === me ? "is-me" : ""}`} tabIndex={0}
                  title={`${r.team_name}: ${wlt(r.w, r.l, r.t)}, all-play ${wlt(r.ap_w, r.ap_l, r.ap_t)} → ${r.exp_w?.toFixed(1)} expected wins in ${games} weeks`}>
                  <span className="impact-name">{r.team_name}</span>
                  <span className="impact-track">
                    <span className="impact-zero" />
                    <span className={`impact-bar ${v >= 0 ? "pos" : "neg"}`}
                      style={v >= 0 ? { left: "50%", width: `${(v / max) * 50}%` } : { right: "50%", width: `${(-v / max) * 50}%` }} />
                  </span>
                  <span className="impact-val num">{signed(v)}</span>
                </li>
              );
            })}
          </ul>
          <p className="muted small">+1.5 means 1.5 more wins than this team's weekly results would earn against an average
            schedule. Ties count half.</p>
        </>
      ) : (
        <p className="muted">No finished weeks yet.</p>
      )}
    </section>
  );
}
