// Model health for the two models that aren't projections: the breakout alerts and Similar players.
import type { BreakoutResponse, ModelHealthResponse, SimilarHealth } from "../types";
import { PILL, modelStatus, type ModelState } from "../modelStatus";
import { monthDay, pct } from "../format";

/** One line per model: is it doing its job? Details are in the cards below. */
export function HealthSummary({ health, healthError, breakouts, breakoutError }: {
  health: ModelHealthResponse | null; healthError: string | null; breakouts: BreakoutResponse | null; breakoutError: string | null;
}) {
  const m = modelStatus(health, healthError, breakouts, breakoutError);
  const rows: [string, string, ModelState][] = [
    ["Player projections", "be closer to the real results than the old formula", m.projections],
    ["Breakout alerts", "spot free agents about to get a bigger role", m.breakouts],
    ["Similar players", "find players who keep resembling the star", m.similar],
  ];
  return (
    <section className="card span-2" aria-labelledby="mh-sum-h">
      <div className="card-head"><h2 id="mh-sum-h">Are the models doing their jobs?</h2></div>
      <div className="table-scroll">
        <table className="table compact">
          <thead><tr><th scope="col">Model</th><th scope="col">Its job</th><th scope="col">Status</th><th scope="col">Latest result</th></tr></thead>
          <tbody>
            {rows.map(([name, job, { status, latest }]) => (
              <tr key={name}>
                <th scope="row"><strong>{name}</strong></th><td>{job}</td>
                <td><span className={`pill ${PILL[status][1]}`}>{PILL[status][0]}</span></td><td>{latest}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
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
      {t?.flag && (
        <p role="alert"><span className="pill pill-warning">Check</span> Fewer than half the breakouts the model expected, over {t.lists.length} lists.</p>
      )}
      {t && !t.total && <p>No list is old enough yet.{t.next_grade && <> The first is graded on {monthDay(t.next_grade)}.</>}</p>}
      {t?.total && (
        <>
          <p>
            <strong>{t.total.grew} of {t.total.n}</strong> alerts broke out ({pct(t.total.grew / t.total.n)}); the model expected{" "}
            {t.total.expected.toFixed(1)}. Picking the hottest players instead would have found {t.total.last5_grew}, and picking at random hits {pct(t.total.all_grew / t.total.all_n)} of the time.
          </p>
          <div className="table-scroll">
            <table className="table compact">
              <thead>
                <tr>
                  <th scope="col">List</th><th scope="col" className="num">Broke out</th><th scope="col" className="num">Expected</th>
                  <th scope="col" className="num">Useful</th><th scope="col" className="num">Hottest players</th><th scope="col">Who</th>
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
          <p className="muted small">Useful: played well enough for a roster spot over 8+ games, even without extra minutes. Hottest players: how many you'd have found by picking the best last five games. A list has only 10 players, so judge the total, not one week.</p>
        </>
      )}
      {t?.open && t.open.length > 0 && (
        <p className="small">
          Still running (too early to judge):{" "}
          {t.open.map((o, i) => (
            <span key={o.date}>{i > 0 && "; "}{monthDay(o.date)}: {o.played ? `${o.on_pace} of ${o.n} on pace` : "no games yet"}</span>
          ))}.
        </p>
      )}
      {data && (
        <p className="muted small">
          In past seasons {pct(data.tested.grew)} of alerts broke out, against {pct(data.tested.last5)} when picking the hottest players. On pace: playing enough,
          and well enough, so far. The warning light needs {t?.flag_lists ?? 8} graded lists.
        </p>
      )}
    </section>
  );
}

/** Do Similar players' lookalikes stay alike once the games are played? */
export function SimilarTrack({ data }: { data: SimilarHealth | undefined }) {
  return (
    <section className="card span-2" aria-labelledby="similar-track-h">
      <div className="card-head">
        <h2 id="similar-track-h">Similar players: do they stay alike?</h2>
        <span className="muted">one check a week, over the next {data?.horizon ?? 28} days of games</span>
      </div>
      {!data && <p className="muted small">Not in this update.</p>}
      {data?.note && <p className="muted small">Nothing to show: {data.note}.</p>}
      {data?.flag && (
        <p role="alert"><span className="pill pill-warning">Check</span> In each of the last two checks, lookalikes scored under {data.flag_below} or no better than other players at the position.</p>
      )}
      {data && !data.note && !data.windows.length && <p>No check is finished yet.</p>}
      {data && data.windows.length > 0 && (
        <div className="table-scroll">
          <table className="table compact">
            <thead>
              <tr>
                <th scope="col">Picked on</th><th scope="col" className="num">Lookalikes</th><th scope="col" className="num">Others at the position</th>
                <th scope="col" className="num">Stars checked</th><th scope="col">Picked from</th>
              </tr>
            </thead>
            <tbody>
              {data.windows.map((w) => (
                <tr key={w.date}>
                  <th scope="row">{monthDay(w.date)}</th>
                  <td className="num"><strong>{w.alike.toFixed(2)}</strong></td><td className="num">{w.position.toFixed(2)}</td>
                  <td className="num">{w.stars}</td><td>{w.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && !data.note && (
        <p className="muted small">
          For each top-50 star, we check whether his cheaper lookalikes had the same strengths and weaknesses in the games that followed. A score of 1 is a perfect
          match, 0 is no resemblance. Past seasons averaged {data.tested.alike.toFixed(2)} for lookalikes and {data.tested.position.toFixed(2)} for other players at the position; the lowest
          week for lookalikes was {data.tested.low.toFixed(2)}. The warning light comes on after two checks in a row under {data.flag_below}, or no better than the position.
          {data.next && <> Next check: {monthDay(data.next)}.</>}
        </p>
      )}
    </section>
  );
}
