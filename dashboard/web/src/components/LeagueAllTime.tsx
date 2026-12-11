import { useMemo, useState } from "react";
import type { AllTimeRow, LeagueResponse } from "../types";
import { seasonLabel, signed, winPct, wlt } from "../format";
import type { Mgrs } from "../league";

type Key = "pct" | "cat_pct" | "titles" | "finals" | "playoffs" | "best_finish" | "luck" | "seasons" | "sweeps";
const COLS: { key: Key; label: string; title: string; asc?: boolean }[] = [
  { key: "seasons", label: "Yrs", title: "Seasons in the league" },
  { key: "pct", label: "Win %", title: "Regular season, every season (ties half)" },
  { key: "cat_pct", label: "Cat %", title: "Categories won, regular season, 2022 on (ties half)" },
  { key: "playoffs", label: "Playoffs", title: "Playoff appearances (finished seasons)" },
  { key: "finals", label: "Finals", title: "Reached the final (ESPN final rank 1 or 2)" },
  { key: "titles", label: "Titles", title: "Champion (ESPN final rank 1)" },
  { key: "best_finish", label: "Best", title: "Best final rank", asc: true },
  { key: "luck", label: "Luck", title: "Wins minus all-play expected wins, regular season, 2022 on" },
  { key: "sweeps", label: "9-0s", title: "9-0 wins (and 9-0 losses), 2022 on" },
];

/** Every manager's record over every season: managers, not teams, carry across seasons. */
export function LeagueAllTime({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const [sort, setSort] = useState<Key>("pct");
  const col = COLS.find((c) => c.key === sort)!;
  const rows = useMemo(() => {
    const v = (r: AllTimeRow) => r[sort] as number | null;
    return [...data.all_time].sort((a, b) => {
      const x = v(a), y = v(b);
      if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;
      return col.asc ? x - y : y - x;
    });
  }, [data.all_time, sort, col.asc]);
  const first = data.seasons[0]?.season, last = data.seasons[data.seasons.length - 1]?.season;
  const unplayed = new Set(data.seasons.filter((s) => s.finished && !s.playoffs_played).map((s) => s.season));
  const voids = data.seasons.reduce((t, s) => t + s.void_games, 0);
  const pointsSeasons = data.seasons.filter((s) => s.format === "points").map((s) => seasonLabel(s.season));
  const firstCat = data.seasons.find((s) => s.format === "categories")?.season;
  return (
    <section className="card span-2" id="lg-alltime" aria-labelledby="lg-alltime-h">
      <div className="card-head">
        <h2 id="lg-alltime-h">All-time, by manager</h2>
        <span className="muted">{first && last && `${seasonLabel(first)} to ${seasonLabel(last)}`} · click a column to sort</span>
      </div>
      <div className="table-scroll">
        <table className="table compact lg-table">
          <thead>
            <tr>
              <th scope="col" className="lg-sticky">Manager</th>
              <th scope="col" className="num" title="Regular season, every season">W-L-T</th>
              {COLS.map((c) => (
                <th key={c.key} scope="col" className="num" title={c.title} aria-sort={c.key === sort ? (c.asc ? "ascending" : "descending") : undefined}>
                  <button type="button" className={`lg-sort ${c.key === sort ? "on" : ""}`} onClick={() => setSort(c.key)}>{c.label}</button>
                </th>
              ))}
              <th scope="col" className="num" title="Winners-bracket playoff games">Playoff W-L</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const m = mgrs.get(r.manager);
              return (
                <tr key={r.manager} className={`${r.manager === me ? "is-me" : ""} ${m?.active ? "" : "lg-former"}`}>
                  <th scope="row" className="lg-sticky">
                    <div className="lg-name">{m?.team_name}</div>
                    <div className="muted small">{!m?.active && <span className="pill lg-pill">former</span>}{m?.name}{m && m.teams.length > 1 && <span title={m.teams.join(" · ")}> · {m.teams.length} team names</span>}</div>
                  </th>
                  <td className="num">{wlt(r.w, r.l, r.t)}</td>
                  <td className="num">{r.seasons}</td>
                  <td className="num"><strong>{winPct(r.pct)}</strong></td>
                  <td className="num">{winPct(r.cat_pct)}</td>
                  <td className="num">{r.playoffs || "–"}</td>
                  <td className="num">{r.finals || "–"}</td>
                  <td className="num" title={r.title_seasons.map(seasonLabel).join(", ")}>
                    {r.titles ? <strong>{r.titles}</strong> : "–"}
                    {r.titles > 0 && <span className="muted small"> ({r.title_seasons.map((s) => `’${String(s).slice(2)}${unplayed.has(s) ? "*" : ""}`).join(", ")})</span>}
                  </td>
                  <td className="num">{r.best_finish ?? "–"}</td>
                  <td className={`num ${r.luck != null && r.luck >= 2 ? "delta-up" : r.luck != null && r.luck <= -2 ? "delta-down" : ""}`}>{signed(r.luck)}</td>
                  <td className="num">{r.sweeps || r.swept ? <>{r.sweeps}<span className="muted">/{r.swept}</span></> : "–"}</td>
                  <td className="num">{r.playoff.w + r.playoff.l ? wlt(r.playoff.w, r.playoff.l, r.playoff.t) : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        W-L-T is the regular season of every season{pointsSeasons.length > 0 && ` (${pointsSeasons.join(" and ")} ${pointsSeasons.length > 1 ? "were points leagues" : "was a points league"})`};
        category numbers start in {firstCat ? seasonLabel(firstCat) : "–"}. Playoffs count winners-bracket games only, not consolation games; a tied playoff game sends the better seed through.
        {voids > 0 && ` ${voids} games where neither side had any stats are left out.`}
        {unplayed.size > 0 && ` * ${[...unplayed].map(seasonLabel).join(", ")}: no playoffs were played (the NBA shut down), and ESPN's final ranks just follow the seeds. That title counts, marked *, but the season adds nothing to Playoffs, Finals or Best.`}
        {" "}Co-owners share their team's record with its primary owner.
      </p>
    </section>
  );
}
