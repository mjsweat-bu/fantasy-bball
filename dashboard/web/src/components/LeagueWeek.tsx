import type { LeagueMatchup, LeagueResponse, LeagueSide } from "../types";
import { CATS } from "../types";
import { catValue, seasonLabel, wlt } from "../format";
import { catLead, type Mgrs } from "../league";

const asOf = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString(undefined, { weekday: "short", month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" }) : null;

function Side({ s, mgrs, right }: { s: LeagueSide; mgrs: Mgrs; right?: boolean }) {
  const m = s.manager != null ? mgrs.get(s.manager) : undefined;
  return (
    <div className={`lg-side ${right ? "right" : ""}`}>
      <div className="lg-side-name" title={s.team_name ?? ""}>{s.team_name ?? `Team ${s.team_id}`}</div>
      <div className="muted small lg-side-sub">
        {m?.name}
        {m && m.co_owners.length > 0 && <> + {m.co_owners.join(", ")}</>}
      </div>
      <div className="small lg-side-sub">
        {wlt(s.w, s.l, s.t)}{s.seed != null && <span className="muted"> · seed {s.seed}</span>}
      </div>
    </div>
  );
}

function Card({ m, mgrs, me }: { m: LeagueMatchup; mgrs: Mgrs; me: number | null }) {
  const mine = me != null && (m.home.manager === me || m.away.manager === me);
  const { home: h, away: a, ties } = m.score;
  const lead = h != null && a != null ? Math.sign(h - a) : 0;
  const hc = m.home.cats, ac = m.away.cats;
  const homeAbbrev = m.home.manager != null ? mgrs.get(m.home.manager)?.abbrev : null;
  return (
    <article className={`lg-match ${mine ? "is-me" : ""}`} aria-label={`${m.home.team_name} vs ${m.away.team_name}`}>
      <div className="lg-match-head">
        <Side s={m.home} mgrs={mgrs} />
        <div className="lg-score" aria-label={`Category score ${h ?? 0} to ${a ?? 0}${ties ? `, ${ties} tied` : ""}`}>
          <span className={lead > 0 ? "lead" : ""}>{h ?? "–"}</span>
          <span className="muted">–</span>
          <span className={lead < 0 ? "lead" : ""}>{a ?? "–"}</span>
          {ties ? <div className="muted small lg-ties">{ties} tied</div> : null}
          {m.stage !== "regular" && <div className="small lg-stage">{m.stage === "playoff" ? "Playoff" : "Consolation"}</div>}
        </div>
        <Side s={m.away} mgrs={mgrs} right />
      </div>
      {hc && ac ? (
        <ul className="lg-cats">
          {CATS.map((c) => {
            const d = catLead(c, hc[c], ac[c]);
            return (
              <li key={c} className="lg-cat-row" title={`${c}: ${hc[c] == null ? "–" : catValue(c, hc[c]!, true)} vs ${ac[c] == null ? "–" : catValue(c, ac[c]!, true)}${c === "TO" ? " (fewer wins)" : ""}`}>
                <span className="lg-cat-name">{c}</span>
                <span className={`num ${d != null && d > 0 ? "lead" : ""}`}>{hc[c] == null ? "–" : catValue(c, hc[c]!, true)}</span>
                <span className="lg-track" aria-hidden>
                  <span className="lg-zero" />
                  {d != null && d !== 0 && (
                    <span className="lg-fill" style={d > 0 ? { right: "50%", width: `${Math.max(Math.abs(d) * 50, 2)}%` } : { left: "50%", width: `${Math.max(Math.abs(d) * 50, 2)}%` }} />
                  )}
                </span>
                <span className={`num ${d != null && d < 0 ? "lead" : ""}`}>{ac[c] == null ? "–" : catValue(c, ac[c]!, true)}</span>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted small">No stats yet this week.</p>
      )}
      <p className="muted small lg-match-foot">
        {m.h2h ? (
          <>
            All-time: {homeAbbrev ?? "home"} {wlt(m.h2h.w, m.h2h.l, m.h2h.t)} · last met {seasonLabel(m.h2h.last.season)} wk {m.h2h.last.week}
            {" "}({m.h2h.last.result} {m.h2h.last.score}{m.h2h.last.stage === "playoff" ? ", playoffs" : ""})
          </>
        ) : (
          "First meeting of these two managers."
        )}
      </p>
    </article>
  );
}

/** Every matchup this week: both teams, the category score so far, and who leads each category by how much. */
export function LeagueWeek({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const wk = data.this_week;
  const cards = [...wk.matchups].sort((x, y) => {
    const mx = me != null && (x.home.manager === me || x.away.manager === me) ? 0 : 1;
    const my = me != null && (y.home.manager === me || y.away.manager === me) ? 0 : 1;
    return mx - my;
  });
  const when = asOf(data.as_of);
  return (
    <section className="card span-2" id="lg-week" aria-labelledby="lg-week-h">
      <div className="card-head">
        <h2 id="lg-week-h">{wk.playoffs ? "Playoffs" : "This week"}{wk.week != null && ` · week ${wk.week}`}{data.regular_weeks && !wk.playoffs ? ` of ${data.regular_weeks}` : ""}</h2>
        <span className="muted">category score so far{when && <> · as of {when}</>}</span>
      </div>
      {cards.length ? (
        <div className="lg-cards">
          {cards.map((m) => <Card key={m.matchup_id} m={m} mgrs={mgrs} me={me} />)}
        </div>
      ) : (
        <p className="muted">No matchups this week.</p>
      )}
      <p className="muted small">The bar points to whoever leads the category: its length is the lead over the bigger total
        (FG% / FT%: 10 points fills it). TO: fewer leads. Scores update when the league database is refreshed.</p>
    </section>
  );
}
