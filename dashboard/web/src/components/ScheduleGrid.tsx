import type { Day, ScheduleRow } from "../types";
import { STATUS_SHORT, monthDay, weekday } from "../format";

const SLOT_ORDER = ["PG", "SG", "SF", "PF", "C", "G", "F", "UT", "BE", "IR"];
const isOut = (s: string | null) => s === "OUT" || s === "INJURY_RESERVE" || s === "SUSPENSION";

interface Props {
  rows: ScheduleRow[];
  days: Day[];
  week: number;
  selected: string;
  onSelect: (date: string) => void;
}

/** Roster x game days of one fantasy week: who plays when, back-to-backs, and open slots. */
export function ScheduleGrid({ rows, days, week, selected, onSelect }: Props) {
  const weekDays = days.filter((d) => d.mp === week);
  const players = [...new Map(rows.map((r) => [r.player_id, r])).values()].sort(
    (a, b) =>
      SLOT_ORDER.indexOf(a.lineup_slot) - SLOT_ORDER.indexOf(b.lineup_slot) ||
      a.player_name.localeCompare(b.player_name),
  );
  const cell = new Map(rows.map((r) => [`${r.player_id}|${r.game_date}`, r]));
  const asOf = rows[0]?.as_of;
  const gamesLeft = (pid: number) =>
    weekDays.filter((d) => cell.get(`${pid}|${d.date}`)?.opponent).length;

  return (
    <section className="card" aria-labelledby="sched-h">
      <div className="card-head">
        <h2 id="sched-h">Week {week} schedule</h2>
        <span className="muted">
          click a day to simulate it{asOf ? ` · rosters as of ${new Date(asOf).toLocaleString()}` : ""}
        </span>
      </div>
      <div className="table-scroll">
        <table className="table sched">
          <thead>
            <tr>
              <th scope="col">Player</th>
              {weekDays.map((d) => (
                <th key={d.date} scope="col" className={`day-col ${d.date === selected ? "sel" : ""}`}>
                  <button className="day-btn" onClick={() => onSelect(d.date)} aria-pressed={d.date === selected}>
                    <span>{weekday(d.date)}</span>
                    <span className="muted">{monthDay(d.date)}</span>
                  </button>
                </th>
              ))}
              <th scope="col" className="num">Games</th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => (
              <tr key={p.player_id} className={isOut(p.injury_status) ? "is-out" : ""}>
                <th scope="row" className="nowrap">
                  <span className="slot small">{p.lineup_slot}</span> {p.player_name}
                  {STATUS_SHORT[p.injury_status ?? "ACTIVE"] ? (
                    <span className="muted small"> · {STATUS_SHORT[p.injury_status ?? "ACTIVE"]}</span>
                  ) : null}
                </th>
                {weekDays.map((d) => {
                  const r = cell.get(`${p.player_id}|${d.date}`);
                  return (
                    <td key={d.date} className={`gcell ${r?.opponent ? "has-game" : ""} ${d.date === selected ? "sel" : ""}`}>
                      {r?.opponent ? (
                        <>
                          {r.is_home ? "" : "@"}
                          {r.opponent}
                          {r.is_back_to_back ? <sup title="Second night of a back-to-back"> b2b</sup> : null}
                        </>
                      ) : (
                        <span className="muted" aria-label="no game">·</span>
                      )}
                    </td>
                  );
                })}
                <td className="num">{gamesLeft(p.player_id)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Healthy with a game</th>
              {weekDays.map((d) => (
                <td key={d.date} className={`num ${d.date === selected ? "sel" : ""}`}>
                  <strong>{d.mine}</strong>
                  {d.mine < 7 && <div className="small warn-text">{7 - d.mine} open</div>}
                  {d.mine > 7 && <div className="small muted">{d.mine - 7} sit</div>}
                </td>
              ))}
              <td />
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
  );
}
