// The player projections' part of Model health: are they closer to the real results than the old formula they replaced?
// Written for readers without statistics: percent less error with a likely range. Metric names stay in "Technical details".
import type { Gain, HealthMetrics, HealthWindow, ModelHealthResponse, Scorecard, Verdict } from "../types";
import { errorVsOld, fullWeeks, losingSeason } from "../modelStatus";
import { monthDay } from "../format";

const PLAYING_TIME = ["play", "minutes"];
const CATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "fg_pct", "ft_pct", "tov"];
const NAME: Record<string, string> = {
  play: "Who will play", minutes: "Minutes", pts: "Points", reb: "Rebounds", ast: "Assists", fg3m: "Threes", stl: "Steals", blk: "Blocks",
  fg_pct: "Field goals", ft_pct: "Free throws", tov: "Turnovers",
};
const VERDICT: Record<Verdict, [string, string]> = {
  better: ["Better", "pill-good"], close: ["Too close to call", "pill-quiet"], worse: ["Worse", "pill-warning"],
};
const SMALL = 10;               // a gain under this many percent is called small

const whole = (v: number) => Math.round(Math.abs(v));
/** "4% less error", "3% more error", "about even". */
const errorText = (g: number) => (whole(g) === 0 ? "about even" : `${whole(g)}% ${g > 0 ? "less" : "more"} error`);
/** "2% to 6% better", "5% worse to 3% better". */
function rangeText(lo: number | null, hi: number | null): string {
  if (lo == null || hi == null) return "too few days for a range";
  if (lo >= 0) return `${whole(lo)}% to ${whole(hi)}% better`;
  if (hi <= 0) return `${whole(hi)}% to ${whole(lo)}% worse`;
  const side = (v: number) => (whole(v) === 0 ? "under 1%" : `${whole(v)}%`);
  return `${side(lo)} worse to ${side(hi)} better`;
}
const pill = (g: Gain): [string, string] => (g.lo == null ? ["Too early", "pill-quiet"] : VERDICT[g.verdict]);
const testName = (t: NonNullable<Scorecard["tested"]>) => `${t.season - 1}-${String(t.season).slice(2)} test`;
const days = (a: string, b: string) => (a === b ? monthDay(a) : `${monthDay(a)} – ${monthDay(b)}`);

function headline(c: Scorecard, early: boolean): string {
  const v = c.overall.verdict;
  if (early) return v === "better" ? "Early signs are good" : v === "worse" ? "Early signs are poor" : "Too early to tell";
  if (v === "better") return c.overall.gain < SMALL ? "Yes, by a small margin" : "Yes, clearly";
  return v === "worse" ? "No, the old formula is doing better" : "Too close to call";
}

function expected(c: Scorecard): string | null {
  const { tested, overall: { gain, lo, hi } } = c;
  if (!tested || lo == null || hi == null) return null;
  const t = tested.overall.gain, name = testName(tested);
  if (t >= lo && t <= hi) return `That's in line with the ${name}.`;
  if (gain < 0) return `In the ${name}, they had ${errorText(t)}.`;
  return `That's a ${t > hi ? "smaller" : "bigger"} gain than in the ${name}.`;
}

interface RangeRow { key: string; name: string; sub?: string; g: Gain; tested?: number }

/** One line per row: a dot for the result, a bar for its likely range, a diamond for the test, on one shared scale. */
function RangeChart({ groups, test }: { groups: { title?: string; rows: RangeRow[] }[]; test: string | null }) {
  const all = groups.flatMap((x) => x.rows);
  const vals = all.flatMap((r) => [r.g.gain, r.g.lo ?? r.g.gain, r.g.hi ?? r.g.gain, r.tested ?? 0]);
  const min = Math.floor(Math.min(-2, ...vals) / 5) * 5, max = Math.ceil(Math.max(2, ...vals) / 5) * 5;
  const x = (v: number) => `${(100 * (v - min)) / (max - min)}%`;
  const zero = { left: x(0) };
  return (
    <div className="mh-range">
      <div className="legend small" aria-hidden>
        <span><span className="mh-key-dot" /> this season</span>
        <span><span className="mh-key-bar" /> likely range</span>
        {test && <span><span className="mh-key-test" /> {test}</span>}
      </div>
      <div className="mh-row mh-axis small muted" aria-hidden>
        <span />
        <span className="mh-ends"><span style={{ right: `calc(100% - ${x(0)})` }}>← worse</span><span style={{ left: x(0) }}>better →</span></span>
        <span />
      </div>
      {groups.map((grp, i) => (
        <div key={grp.title ?? i} role="list" aria-label={grp.title}>
          {grp.title && <h3 className="mh-sub">{grp.title}</h3>}
          {grp.rows.map(({ key, name, sub, g, tested: t }) => (
            <div key={key} className="mh-row" role="listitem"
              title={`${name}: ${errorVsOld(g.gain)}. Likely range: ${rangeText(g.lo, g.hi)}.${t != null && test ? ` ${test}: ${errorText(t)}.` : ""}`}>
              <span className="mh-name"><strong>{name}</strong>{sub && <span className="muted small">{sub}</span>}</span>
              <span className="mh-track" aria-hidden>
                <span className="mh-zero" style={zero} />
                {g.lo != null && g.hi != null && <span className="mh-bar" style={{ left: x(g.lo), right: `calc(100% - ${x(g.hi)})` }} />}
                {t != null && <span className="mh-test" style={{ left: x(t) }} />}
                <span className="mh-dot" style={{ left: x(g.gain) }} />
              </span>
              <span className="mh-result">
                <span><strong className="mh-gain">{errorText(g.gain)}</strong> <span className={`pill ${pill(g)[1]}`}>{pill(g)[0]}</span></span>
                <span className="muted small">{rangeText(g.lo, g.hi)}</span>
              </span>
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}

function Tile({ title, value, note }: { title: string; value: string; note: string }) {
  return (
    <div className="mh-tile">
      <div className="muted small">{title}</div>
      <div className="mh-value">{value}</div>
      <div className="small">{note}</div>
    </div>
  );
}

// ---- the technical fold-out: every metric of the latest week, every player
const STAT_LABEL: Record<string, string> = {
  pts: "PTS", reb: "REB", ast: "AST", stl: "STL", blk: "BLK", tov: "TO", fg3m: "3PM", fgm: "FGM", fga: "FGA", ftm: "FTM", fta: "FTA",
};
const label = (k: string) =>
  k === "pplay_logloss" ? "P(plays) log loss"
    : k === "pplay_brier" ? "P(plays) Brier"
      : k === "mae_minutes" ? "Minutes MAE"
        : k.startsWith("dev_") ? `${STAT_LABEL[k.slice(4)] ?? k.slice(4)} deviance` : k;
const digits = (k: string) => (k.startsWith("pplay") ? 4 : 3);
const fmt = (k: string, v: number | null | undefined) => (v == null ? "–" : v.toFixed(digits(k)));
const fmtDiff = (k: string, v: number | null | undefined) =>
  v == null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits(k))}`;
/** Every metric is an error (lower is better), so a negative diff (model − v0) is the model winning. */
const diffClass = (v: number | null | undefined) => (v == null ? "muted" : v < 0 ? "delta-up" : "delta-down");

function Technical({ w, card, rule }: { w: HealthWindow; card: Scorecard | null | undefined; rule: string }) {
  const at = (m: HealthMetrics | null, k: string) => fmt(k, m?.[k]);
  return (
    <details className="card span-2 mh-details">
      <summary><strong>Technical details</strong> <span className="muted small">how the numbers above are calculated, and the raw metrics</span></summary>
      <ul className="small">
        <li>Model: fbb-projection v{w.version}. Old formula: the v0 baseline, a weighted blend of season, last-15-day and last-season averages, plus a missed-games lookup for P(plays).</li>
        <li>
          Percent less error = 1 − model / v0. Categories: Poisson deviance of P(plays) × line, missed games counted as 0; FG and FT average makes
          and attempts. Overall: the mean of the nine categories. Who will play: Brier score. Minutes: mean absolute error in games played.
        </li>
        <li>Likely range: a 95% bootstrap interval that resamples whole dates and whole players (1,000 draws).</li>
        {card && (
          <li>
            Only players projected for {card.min_minutes}+ minutes (the average of both methods). Deviance blows up when a projection is near zero, so a few
            deep-bench games could otherwise decide a week.
            {card.tested && <> The {testName(card.tested)} is scored the same way, from {monthDay(card.tested.since)} on; over that whole season, on players averaging 10+ minutes, the gain was {card.tested.final_test.toFixed(1)}%.</>}
          </li>
        )}
        <li>Retrain flag: {rule}, all players (diff = model − v0).</li>
      </ul>
      <h3 className="mh-sub">Latest week, all players: {w.week != null ? `week ${w.week}, ` : ""}{days(w.start, w.end)}{w.complete ? "" : " (partial)"}</h3>
      <p className="muted small">{w.rows.toLocaleString()} player-games, {w.played.toLocaleString()} played. Every metric is an error: lower is better, so a negative diff means the model wins.</p>
      <div className="table-scroll">
        <table className="table compact">
          <thead>
            <tr><th scope="col">Metric</th><th scope="col" className="num">v{w.version}</th><th scope="col" className="num">v0</th><th scope="col" className="num">Diff</th></tr>
          </thead>
          <tbody>
            {Object.keys(w.metrics.model).map((k) => (
              <tr key={k}>
                <th scope="row">{label(k)}</th><td className="num">{at(w.metrics.model, k)}</td><td className="num">{at(w.metrics.v0, k)}</td>
                <td className={`num ${diffClass(w.metrics.diff?.[k])}`}>{fmtDiff(k, w.metrics.diff?.[k])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

const FLAGGED: Record<string, string> = { pplay_brier: "who plays", mae_minutes: "minutes" };

export function ModelHealth({ data }: { data: ModelHealthResponse }) {
  const latest = data.windows[data.windows.length - 1];
  if (!latest) {
    return (
      <section className="card span-2" aria-labelledby="mh-empty-h">
        <div className="card-head"><h2 id="mh-empty-h">No finished games yet</h2></div>
        <p>{data.note ?? "None of the projected games have been played yet."}</p>
      </section>
    );
  }
  const c = data.scorecard;
  const early = fullWeeks(data) < 2;
  const t = c?.tested;
  const test = t ? testName(t) : null;
  const min = c?.items.minutes;
  const warn = data.retrain.flag || losingSeason(data);
  return (
    <>
      {warn && (
        <section className="card span-2 mh-flag" role="alert">
          <span className="pill pill-warning">Warning</span>{" "}
          {data.retrain.flag
            ? <>For {data.retrain.weeks.length} full weeks in a row, the old formula has been better at predicting{" "}
              <strong>{data.retrain.metrics.map((k) => FLAGGED[k] ?? k).join(" and ")}</strong>.</>
            : <>Since {c && monthDay(c.start)}, the old formula has been more accurate.</>}{" "}
          The model needs a review and may need an update.
        </section>
      )}

      <section className="card span-2" aria-labelledby="mh-latest-h">
        <div className="card-head"><h2 id="mh-latest-h">Are the projections better than the old formula?</h2></div>
        {!c ? <p>There's nothing to compare yet: the old formula has no projections for these games.</p> : (
          <>
            <p className="mh-verdict">{headline(c, early)}</p>
            <p>
              Since {monthDay(c.start)}, the projections have had <strong>{errorVsOld(c.overall.gain)}</strong>.{" "}
              {expected(c)}{" "}
              {c.overall.verdict === "better" && c.overall.gain < SMALL && "It's a small edge, spread over many games, so you won't notice it on any one night."}
            </p>
            <div className="mh-tiles">
              <Tile title={`This season, ${days(c.start, c.end)}`} value={errorText(c.overall.gain)} note={`Likely range: ${rangeText(c.overall.lo, c.overall.hi)}`} />
              {t && <Tile title={`${testName(t)}, before it went live`} value={errorText(t.overall.gain)} note={`Likely range: ${rangeText(t.overall.lo, t.overall.hi)}`} />}
              {min?.model != null && min.v0 != null && (
                <Tile title="Average miss on a player's minutes" value={`${min.model.toFixed(1)} min`} note={`Old formula: ${min.v0.toFixed(1)} min`} />
              )}
            </div>
            <p className="muted small">
              <strong>Error</strong> is how far the projections land from what players really did, with big misses counting extra. The <strong>old formula</strong> averages his season, his last
              15 days and last season. The <strong>likely range</strong> shows how much luck could be involved: more games make it narrower.
              {t && <> The <strong>{test}</strong> used games the model had never seen.</>}
            </p>
            <p className="muted small">
              Counts players projected for {c.min_minutes} minutes or more: {c.player_games.toLocaleString()} projections over {c.days} day{c.days === 1 ? "" : "s"} of games.
              Injury reports aren't graded here; Start/sit adds them on top.
            </p>
          </>
        )}
        {!warn && (
          <p className="muted small">
            Warning light: off. It comes on when the old formula is better at predicting who plays, or for how many minutes, two full weeks in a row, or
            when it's clearly ahead overall.
          </p>
        )}
      </section>

      {c && (
        <section className="card span-2" aria-labelledby="mh-items-h">
          <div className="card-head">
            <h2 id="mh-items-h">Where are they better?</h2>
            <span className="muted">since {monthDay(c.start)}, compared with the old formula</span>
          </div>
          <RangeChart test={test} groups={[
            { title: "Playing time", rows: PLAYING_TIME.map((k) => ({ key: k, name: NAME[k], g: c.items[k], tested: t?.items[k] })) },
            { title: "The nine categories", rows: CATS.map((k) => ({ key: k, name: NAME[k], g: c.items[k], tested: t?.items[k] })) },
          ]} />
          <p className="muted small">
            The upright line means no difference. If a bar crosses it, the gap could be luck, so we call it too close. Single rows jump around more than the overall number: trust that one most.
          </p>
        </section>
      )}

      {c && c.weeks.length > 0 && (
        <section className="card span-2" aria-labelledby="mh-trend-h">
          <div className="card-head">
            <h2 id="mh-trend-h">Is it holding up week by week?</h2>
            <span className="muted">all nine categories together</span>
          </div>
          <RangeChart test={test} groups={[{ rows: c.weeks.map((w) => ({
            key: w.start, name: w.week != null ? `Week ${w.week}` : days(w.start, w.end),
            sub: w.week != null ? `${days(w.start, w.end)}${w.complete ? "" : " (partial)"}` : undefined, g: w, tested: t?.overall.gain,
          })) }]} />
          <p className="muted small">One week is a small sample, so expect the dots to move. The sign of trouble is several weeks in a row on the “worse” side.</p>
        </section>
      )}

      <Technical w={latest} card={c} rule={data.retrain.rule} />
    </>
  );
}
