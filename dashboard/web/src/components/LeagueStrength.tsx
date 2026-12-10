import { useState } from "react";
import type { Cat, LeagueResponse } from "../types";
import { CATS } from "../types";
import { catValue } from "../format";
import { rankTint, type Mgrs } from "../league";

/** Teams x 9 categories this season, coloured by rank: what each team is built on and what it punts. */
export function LeagueStrength({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const [show, setShow] = useState<"rank" | "value">("rank");
  const rows = data.standings.filter((r) => r.ranks && r.cats);
  const n = rows.length;
  const avg = (r: (typeof rows)[number]) => CATS.reduce((t, c) => t + (r.ranks![c] ?? n), 0) / CATS.length;
  const sorted = [...rows].sort((a, b) => avg(a) - avg(b));
  const weeks = data.standings.reduce((t, r) => Math.max(t, r.w + r.l + r.t), 0);
  const tag = (r: (typeof rows)[number], good: boolean) =>
    CATS.filter((c) => r.ranks![c] != null && (good ? r.ranks![c]! <= 2 : r.ranks![c]! >= n - 1)) as Cat[];
  return (
    <section className="card span-2" id="lg-strength" aria-labelledby="lg-strength-h">
      <div className="card-head">
        <h2 id="lg-strength-h">Category strength</h2>
        <div className="seg small-seg" aria-label="Cell shows">
          <button className={show === "rank" ? "on" : ""} onClick={() => setShow("rank")}>Rank</button>
          <button className={show === "value" ? "on" : ""} onClick={() => setShow("value")}>Per week</button>
        </div>
      </div>
      {n ? (
        <>
          <div className="table-scroll">
            <table className="table compact lg-heat">
              <thead>
                <tr>
                  <th scope="col">Team</th>
                  {CATS.map((c) => <th key={c} scope="col" className="num">{c}</th>)}
                  <th scope="col" className="lg-heat-tags">Strong · weak</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((r) => (
                  <tr key={r.team_id} className={r.manager === me ? "is-me" : ""}>
                    <th scope="row" className="lg-sticky">
                      <div className="lg-name" title={mgrs.get(r.manager)?.name}>{r.team_name}</div>
                    </th>
                    {CATS.map((c) => (
                      <td key={c} className="num lg-heat-cell" style={{ background: rankTint(r.ranks![c], n) }}
                        title={`${r.team_name} ${c}: ${catValue(c, r.cats![c] ?? NaN)}${c.endsWith("%") ? "" : " per week"}, rank ${r.ranks![c]} of ${n}`}>
                        {show === "rank" ? r.ranks![c] : r.cats![c] == null ? "–" : catValue(c, r.cats![c]!)}
                      </td>
                    ))}
                    <td className="small lg-heat-tags">
                      <span className="delta-up">{tag(r, true).join(" ")}</span>
                      {tag(r, true).length > 0 && tag(r, false).length > 0 && " · "}
                      <span className="delta-down">{tag(r, false).join(" ")}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            Finished weeks this season ({weeks}), ranked 1 (best, blue) to {n} (worst, red); TO: fewest is best. Counting
            categories per week, FG% / FT% from total makes and attempts. Sorted by average rank. "Weak" is a bottom-two
            rank: often a punt.
          </p>
        </>
      ) : (
        <p className="muted">No finished weeks yet.</p>
      )}
    </section>
  );
}
