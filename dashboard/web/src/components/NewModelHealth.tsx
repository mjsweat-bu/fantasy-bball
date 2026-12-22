// Model health for the two models that aren't projections: the breakout alerts and Similar players.
import type { BreakoutResponse, ModelHealthResponse, SimilarHealth } from "../types";
import { monthDay, pct } from "../format";

type Status = "ok" | "check" | "early" | "none";
const PILL: Record<Status, [string, string]> = {
  ok: ["Healthy", "pill-good"], check: ["Check", "pill-warning"], early: ["Too early", "pill-quiet"], none: ["No data", "pill-quiet"],
};

/** One line per model: is it doing its job? Details are in the cards below. */
export function HealthSummary({ health, healthError, breakouts, breakoutError }: {
  health: ModelHealthResponse | null; healthError: string | null; breakouts: BreakoutResponse | null; breakoutError: string | null;
}) {
  const waiting = (data: unknown, error: string | null) => (error ? "couldn't load" : data ? null : "loading…");
  const w = health?.windows[health.windows.length - 1];
  const done = health?.windows.filter((x) => x.complete).length ?? 0;
  const t = breakouts?.track;
  const s = health?.similar;
  const last = s?.windows[s.windows.length - 1];
  const rows: [string, string, Status, string][] = [
    ["Projections", "beats the old formula (v0)", !w ? "none" : health!.retrain.flag ? "check" : done < 2 ? "early" : "ok",
      !w ? waiting(health, healthError) ?? "nothing scored yet" : `${done} complete week${done === 1 ? "" : "s"} scored; the flag needs 2`],
    ["Breakout alerts", "listed players get a bigger role", !t ? "none" : t.flag ? "check" : t.lists.length < (t.flag_lists ?? 8) ? "early" : "ok",
      !t ? waiting(breakouts, breakoutError) ?? breakouts?.track_note ?? breakouts?.note ?? "nothing scored yet" : t.total ? `${t.total.grew} of ${t.total.n} broke out, ${t.total.expected.toFixed(1)} expected`
        : t.next_grade ? `first grade ${monthDay(t.next_grade)}` : "no lists yet"],
    ["Similar players", "lookalikes stay alike", !last ? "none" : s!.flag ? "check" : s!.windows.length < 2 ? "early" : "ok",
      last ? `latest match ${last.alike.toFixed(2)}, same position ${last.position.toFixed(2)}` : waiting(health, healthError) ?? s?.note ?? "no finished check yet"],
  ];
  return (
    <section className="card span-2" aria-labelledby="mh-sum-h">
      <div className="card-head"><h2 id="mh-sum-h">All models</h2></div>
      <div className="table-scroll">
        <table className="table compact">
          <thead><tr><th scope="col">Model</th><th scope="col">Its job</th><th scope="col">Status</th><th scope="col">Latest</th></tr></thead>
          <tbody>
            {rows.map(([name, job, st, latest]) => (
              <tr key={name}>
                <th scope="row"><strong>{name}</strong></th><td>{job}</td>
                <td><span className={`pill ${PILL[st][1]}`}>{PILL[st][0]}</span></td><td>{latest}</td>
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
        <p role="alert"><span className="pill pill-warning">Check</span> Less than half the breakouts the model expected, over {t.lists.length} lists.</p>
      )}
      {t && !t.total && <p>No list is old enough yet.{t.next_grade && <> The first is graded on {monthDay(t.next_grade)}.</>}</p>}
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
      {t?.open && t.open.length > 0 && (
        <p className="small">
          Still running (early read, small samples):{" "}
          {t.open.map((o, i) => (
            <span key={o.date}>{i > 0 && "; "}{monthDay(o.date)}: {o.played ? `${o.on_pace} of ${o.n} on pace` : "no games yet"}</span>
          ))}.
        </p>
      )}
      {data && (
        <p className="muted small">
          Past seasons: {pct(data.tested.grew)} of alerts broke out, {pct(data.tested.last5)} of the best last-5 lines. On pace = the minutes and
          value bars are met so far. The flag needs {t?.flag_lists ?? 8} graded lists.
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
        <p role="alert"><span className="pill pill-warning">Check</span> Lookalikes matched under {data.flag_below}, or no better than players at the same position, in each of the last two checks.</p>
      )}
      {data && !data.note && !data.windows.length && <p>No check is finished yet.</p>}
      {data && data.windows.length > 0 && (
        <div className="table-scroll">
          <table className="table compact">
            <thead>
              <tr>
                <th scope="col">Picked on</th><th scope="col" className="num">Lookalikes</th><th scope="col" className="num">Same position</th>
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
          How closely the real category shape of each top-50 star's cheaper lookalikes matched his (1 = identical), against cheaper players at
          his position. Past seasons averaged {data.tested.alike.toFixed(2)} and {data.tested.position.toFixed(2)}; the lowest week was {data.tested.low.toFixed(2)}.
          Two weeks running under {data.flag_below}, or no better than position, raise the flag.{data.next && <> Next check: {monthDay(data.next)}.</>} Lookalikes are picked
          from box scores until the week before has 5+ days of served projections, then from those.
        </p>
      )}
    </section>
  );
}
