import type { BreakoutResponse } from "../types";
import { monthDay, pct } from "../format";
import { Headshot } from "./Headshot";
import { StatusPill } from "./StatusPill";

const z = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

/** Free agents whose role is growing, best chance first (Start/sit page, under the waiver search). */
export function BreakoutWatch({ data, error }: { data: BreakoutResponse | null; error: string | null }) {
  return (
    <section className="card" aria-labelledby="breakout-h">
      <div className="card-head">
        <h2 id="breakout-h">Breakout watch</h2>
        <span className="muted">free agents whose role may grow in the next 4 weeks{data?.as_of && <> · as of {monthDay(data.as_of)}</>}</span>
      </div>
      {error && <p className="error">{error}</p>}
      {!data && !error && <p className="muted small">Loading…</p>}
      {data?.note && <p className="muted small">No list right now: {data.note}.</p>}
      {data && !data.note && !data.players.length && <p className="muted small">No free agent to list.</p>}
      {data && data.players.length > 0 && (
        <>
          <div className="table-scroll">
            <table className="table compact">
              <thead>
                <tr>
                  <th scope="col">Player</th>
                  <th scope="col" className="num">Chance</th>
                  <th scope="col" className="num">Minutes: season → last 5</th>
                  <th scope="col" className="num">Value: season → last 5</th>
                  <th scope="col">Teammates out</th>
                </tr>
              </thead>
              <tbody>
                {data.players.map((p) => (
                  <tr key={p.espn_player_id}>
                    <th scope="row">
                      <div className="sim-who">
                        <Headshot nbaId={p.nba_player_id} espnId={p.espn_player_id} name={p.player_name} small />
                        <div>
                          <div>{p.player_name} <StatusPill s={p.injury_status} /></div>
                          <div className="muted small">{p.team} · {p.positions?.replace(/,/g, "/") || "–"}</div>
                        </div>
                      </div>
                    </th>
                    <td className="num"><strong>{pct(p.chance)}</strong></td>
                    <td className="num nowrap">{p.td_minutes.toFixed(0)} → {p.l5_minutes.toFixed(0)}</td>
                    <td className="num nowrap">{z(p.td_z)} → {z(p.l5_z)}</td>
                    <td className="small">{p.teammates_out ?? "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            <strong>Chance</strong> that over the next {data.horizon} days he plays 8+ games with 4+ more minutes than his season
            average and is worth a roster spot. Most won't: in three past seasons {pct(data.tested.grew)} of each week's
            top {data.top} did, against {pct(data.tested.last5)} for the best last-5 lines (which did better in one of the three) and{" "}
            {pct(data.tested.random)} for a random free agent. Value is per-game 9-category z. Teammates out are context, not part of the chance.
          </p>
        </>
      )}
    </section>
  );
}

/** How the finished lists did (Model health page). */
export function BreakoutTrack({ data, error }: { data: BreakoutResponse | null; error: string | null }) {
  const t = data?.track;
  return (
    <section className="card span-2" aria-labelledby="breakout-track-h">
      <div className="card-head">
        <h2 id="breakout-track-h">Breakout alerts: did they come true?</h2>
        <span className="muted">one list a week, graded after {data?.horizon ?? 28} days</span>
      </div>
      {error && <p className="error">{error}</p>}
      {!data && !error && <p className="muted small">Loading…</p>}
      {data && !t && <p className="muted small">Nothing to grade: {data.track_note ?? data.note}.</p>}
      {t && !t.total && <p className="muted small">No list is old enough yet.{t.next_grade && <> The first is graded on {monthDay(t.next_grade)}.</>}</p>}
      {t?.total && (
        <>
          <p>
            <strong>{t.total.grew} of {t.total.n}</strong> alerts broke out ({pct(t.total.grew / t.total.n)}); the model expected{" "}
            {t.total.expected.toFixed(1)}. The best last-5 lines: {t.total.last5_grew}. All free agents: {pct(t.total.all_grew / t.total.all_n)}.
          </p>
          <div className="table-scroll">
            <table className="table compact">
              <thead>
                <tr>
                  <th scope="col">List</th><th scope="col" className="num">Broke out</th><th scope="col" className="num">Expected</th>
                  <th scope="col" className="num">Useful</th><th scope="col" className="num">Last-5 list</th><th scope="col">Who</th>
                </tr>
              </thead>
              <tbody>
                {t.lists.map((x) => (
                  <tr key={x.date}>
                    <th scope="row">{monthDay(x.date)}</th>
                    <td className="num">{x.grew} of {x.n}</td><td className="num">{x.expected.toFixed(1)}</td>
                    <td className="num">{x.useful}</td><td className="num">{x.last5_grew}</td><td className="small">{x.names.join(", ") || "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">Useful: worth a roster spot over 8+ games, with or without more minutes. A list has 10 players, so judge the total, not a week.</p>
        </>
      )}
    </section>
  );
}
