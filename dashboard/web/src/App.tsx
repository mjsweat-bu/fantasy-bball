import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError, breakoutsUrl, formUrl, getJSON, leagueUrl, lineupUrl, modelHealthUrl, playerMapUrl, postApi, rosterUrl, scheduleUrl, setTeamInUrl, setTradeInUrl, setViewInUrl, teamFromUrl,
  tradeFromUrl, tradeValuesUrl, viewFromUrl, waiversUrl, type TradeState, type View,
} from "./api";
import { Login } from "./components/Login";
import { STATIC } from "./staticData";
import { visits, type Version } from "./visits";

// refresh: the site workflow's refresh-job result (absent in sites built before it was recorded). A rebuild
// triggered by a push skips the refresh ("skipped"), so it can't tell whether the last scheduled one failed.
interface StaticMeta { generated_at: string; sims: number; days: string[]; weeks: number[]; refresh?: string | null }
const fmtUpdated = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { weekday: "short", month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" });
import type { BreakoutResponse, Day, FormRow, LeagueResponse, LineupResponse, ModelHealthResponse, PlayerMapResponse, RosterResponse, ScheduleRow, TeamsResponse, TradeValuesResponse, WaiverResponse } from "./types";
import { dayLabel, monthDay, weekday } from "./format";
import { LineupCard } from "./components/LineupCard";
import { CategoryOdds } from "./components/CategoryOdds";
import { PlayersTable } from "./components/PlayersTable";
import { ImpactChart } from "./components/ImpactChart";
import { Compared } from "./components/Compared";
import { RecentForm } from "./components/RecentForm";
import { ScheduleGrid } from "./components/ScheduleGrid";
import { Waivers } from "./components/Waivers";
import { TeamFit } from "./components/TeamFit";
import { PlayerMap } from "./components/PlayerMap";
import { Trade } from "./components/Trade";
import { League } from "./components/League";
import { ModelHealth } from "./components/ModelHealth";
import { BreakoutTrack, HealthSummary, SimilarTrack } from "./components/NewModelHealth";
import { Breakouts } from "./components/Breakouts";
import { Roster } from "./components/Roster";
import { Welcome } from "./components/Welcome";
import { modelStatus } from "./modelStatus";
import { MY_BUILD, replacement, type ZScores } from "./zfit";
import { CATS, type Cat } from "./types";

const catsKey = (team: number) => `fbb.cats.${team}`;
function storedCats(team: number): Cat[] | null {
  try {
    const v = JSON.parse(localStorage.getItem(catsKey(team)) ?? "null");
    return Array.isArray(v) && v.length && v.every((c) => (CATS as string[]).includes(c)) ? (v as Cat[]) : null;
  } catch {
    return null;
  }
}

const SIMS = { fast: 4000, accurate: 15000 } as const;
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const isAbort = (e: unknown) => e instanceof Error && e.name === "AbortError";

const TEAM_KEY = "fbb.team";
const storedTeam = () => {
  try {
    const v = Number(localStorage.getItem(TEAM_KEY));
    return Number.isInteger(v) && v > 0 ? v : null;
  } catch {
    return null;
  }
};
const storeTeam = (t: number) => {
  try {
    localStorage.setItem(TEAM_KEY, String(t));
  } catch {
    /* private window: the URL still carries it */
  }
};

function daysFrom(rows: ScheduleRow[]): Day[] {
  const m = new Map<string, Day>();
  for (const r of rows) {
    const d = m.get(r.game_date) ?? { date: r.game_date, sp: r.scoring_period, mp: r.matchup_period, nbaGames: r.nba_games, mine: 0 };
    const out = r.injury_status === "OUT" || r.lineup_slot === "IR" || r.injury_status === "SUSPENSION";
    if (r.opponent && !out) d.mine += 1;
    m.set(r.game_date, d);
  }
  return [...m.values()].sort((a, b) => a.date.localeCompare(b.date));
}

// The pages, in tab order. Model health always stays last: add new tabs before it.
const TABS: [View, string][] = [
  ["welcome", "Welcome"], ["start", "Start/sit"], ["roster", "Roster"], ["map", "Player map"], ["trade", "Trade"], ["league", "League"], ["breakouts", "Breakouts"],
  ["model", "Model health"],
];

export default function App() {
  // which page: start/sit (default) or ?view= one of TABS
  const [view, setView] = useState<View>(viewFromUrl);
  useEffect(() => setViewInUrl(view), [view]);
  useEffect(() => {        // on a phone the tab bar scrolls: keep the open page's tab in sight
    document.querySelector(".tabs .on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [view]);
  const [mapData, setMapData] = useState<PlayerMapResponse | null>(null);
  const [mapError, setMapError] = useState<string | null>(null);
  // the trade page (?view=trade&partner=7&give=..&get=..&drop=.., ESPN ids): values load once, the trade lives in the URL
  const [tradeData, setTradeData] = useState<TradeValuesResponse | null>(null);
  const [tradeError, setTradeError] = useState<string | null>(null);
  const [trade, setTrade] = useState<TradeState>(tradeFromUrl);
  useEffect(() => setTradeInUrl(view === "trade" ? trade : null), [view, trade]);
  // the league page (?view=league): one league-wide payload, loaded the first time the tab opens
  const [leagueData, setLeagueData] = useState<LeagueResponse | null>(null);
  const [leagueError, setLeagueError] = useState<string | null>(null);
  // the model health page (?view=model): one league-wide payload, loaded the first time the tab opens
  const [healthData, setHealthData] = useState<ModelHealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [teams, setTeams] = useState<TeamsResponse | null>(null);
  const [team, setTeam] = useState<number | null>(null);
  const [schedule, setSchedule] = useState<ScheduleRow[] | null>(null);
  const [form, setForm] = useState<FormRow[] | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  const [date, setDate] = useState<string | null>(null);
  const [mode, setMode] = useState<keyof typeof SIMS>("fast");
  const [pending, setPending] = useState<Record<string, number>>({});
  const [applied, setApplied] = useState<Record<string, number>>({});

  const [lineup, setLineup] = useState<LineupResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const abortRef = useRef<AbortController | null>(null);

  const [waivers, setWaivers] = useState<Record<string, WaiverResponse>>({});
  const [wLoading, setWLoading] = useState(false);
  const [wError, setWError] = useState<string | null>(null);

  // breakout alerts: league-wide; the list on its own tab, its track record on Model health
  const [breakouts, setBreakouts] = useState<BreakoutResponse | null>(null);
  const [breakoutError, setBreakoutError] = useState<string | null>(null);

  // roster report: one payload per team, kept by team so switching back doesn't reload
  const [rosters, setRosters] = useState<Record<number, RosterResponse>>({});
  const [rosterError, setRosterError] = useState<{ team: number; text: string } | null>(null);
  const roster = team != null ? rosters[team] : undefined;
  const rosterFailed = rosterError && rosterError.team === team ? rosterError.text : null;

  // team fit: the z-score model (loaded once) and the categories this team builds for
  const [zscores, setZscores] = useState<ZScores | null>(null);
  const [zError, setZError] = useState<string | null>(null);
  const [cats, setCats] = useState<Cat[]>(MY_BUILD);
  const [focus, setFocus] = useState<{ name: string; seq: number } | undefined>(undefined);
  useEffect(() => {
    getJSON<ZScores>("/api/zscores").then(setZscores).catch((e) => { setZscores(null); setZError(errText(e)); });
  }, []);
  useEffect(() => {
    if (team == null || !teams) return;
    setCats(storedCats(team) ?? (team === teams.default ? MY_BUILD : CATS));
  }, [team, teams]);
  const pickCats = (c: Cat[]) => {
    setCats(c);
    try {
      if (team != null) localStorage.setItem(catsKey(team), JSON.stringify(c));
    } catch {
      /* not saved; still applies this session */
    }
  };
  const repl = useMemo(() => (zscores ? replacement(zscores, cats) : NaN), [zscores, cats]);
  const fitConfig = useMemo(() => (zscores ? { z: zscores, cats, repl } : undefined), [zscores, cats, repl]);

  // the league's teams; start on the team in the URL, else the last one picked here, else the default.
  // A 401 here means the static site needs the shared password (no saved key, or it changed).
  const [needLogin, setNeedLogin] = useState(false);
  const [staticMeta, setStaticMeta] = useState<StaticMeta | null>(null);
  useEffect(() => {
    getJSON<TeamsResponse>("/api/teams")
      .then((t) => {
        if (STATIC) getJSON<StaticMeta>("/api/meta").then(setStaticMeta).catch(() => undefined);
        setTeams(t);
        const ids = new Set(t.teams.map((x) => x.team_id));
        const first = [teamFromUrl(), storedTeam(), t.default].find((x): x is number => x != null && ids.has(x));
        setTeam(first ?? t.default);
      })
      .catch((e) => (e instanceof ApiError && e.status === 401 ? setNeedLogin(true) : setBootError(errText(e))));
  }, []);

  // count the visit (static site only): the open tab, once the password screen is passed. Phones keep a page open
  // for days, so coming back to it counts too. "rosterstay": Roster stayed open and in sight for 10 seconds.
  // version: which Start/sit this browser gets today (visits.ts), set together with the log so the two always agree.
  const loggedIn = teams != null;
  const [version, setVersion] = useState<Version>("none");
  useEffect(() => {
    if (!loggedIn) return;
    let stay: ReturnType<typeof setTimeout> | undefined;
    const log = () => {
      clearTimeout(stay);
      if (document.visibilityState !== "visible") return;
      setVersion(visits.version());
      void visits.log(view);
      if (view === "roster") stay = setTimeout(() => void visits.log("rosterstay"), 10_000);
    };
    log();
    document.addEventListener("visibilitychange", log);
    // a page left open past midnight moves to the new day's version (without logging: an idle screen isn't a visit)
    const midnight = setInterval(() => setVersion(visits.version()), 30_000);
    return () => {
      clearTimeout(stay);
      clearInterval(midnight);
      document.removeEventListener("visibilitychange", log);
    };
  }, [view, loggedIn]);

  const pickTeam = (t: number) => {
    if (t === team) return;
    setTeam(t);
    setTrade((tr) => ({ partner: tr.partner === t ? null : tr.partner, give: [], get: [], drop: [] }));   // "you give" was the old team's
    setLineup(null);          // never show one team's lineup under another team's name
    setPending({});
    setApplied({});
    setWError(null);
  };
  useEffect(() => {
    if (team == null) return;
    setTeamInUrl(team);
    storeTeam(team);
  }, [team]);

  // Only the latest load may land: the live API queues these behind a running simulation, so after a team
  // switch the old team's schedule and form could otherwise arrive last and show under the new team.
  const baseReq = useRef(0);
  const loadBase = useCallback(() => {
    if (team == null) return;
    const req = ++baseReq.current;
    setBootError(null);
    setSchedule(null);
    setForm(null);
    Promise.all([getJSON<ScheduleRow[]>(scheduleUrl(team)), getJSON<FormRow[]>(formUrl(team))])
      .then(([s, f]) => {
        if (req !== baseReq.current) return;
        setSchedule(s);
        setForm(f);
        setDate((d) => (d && s.some((r) => r.game_date === d) ? d : s[0]?.game_date ?? null));
      })
      .catch((e) => {
        if (req === baseReq.current) setBootError(errText(e));
      });
  }, [team]);
  useEffect(loadBase, [loadBase]);

  const days = useMemo(() => (schedule ? daysFrom(schedule) : []), [schedule]);
  const day = days.find((d) => d.date === date);
  const week = day?.mp ?? days[0]?.mp ?? 0;

  // simulate the selected day; a new selection cancels the request in flight
  useEffect(() => {
    if (view !== "start") {       // no simulating behind the player map; switching back re-asks (API-cached)
      setLoading(false);
      return;
    }
    if (!date || team == null) return;
    abortRef.current?.abort();
    const ctl = new AbortController();
    abortRef.current = ctl;
    setLoading(true);
    setError(null);
    const t0 = Date.now();
    setElapsed(0);
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 1000);
    getJSON<LineupResponse>(lineupUrl(team, date, SIMS[mode], applied), ctl.signal)
      .then((d) => {
        setLineup(d);
        setLoading(false);
      })
      .catch((e) => {
        if (isAbort(e)) return;
        setLineup(null);
        setError(e instanceof ApiError && e.status === 409 ? `Nothing to decide: ${e.message}.` : errText(e));
        setLoading(false);
      })
      .finally(() => clearInterval(timer));
    return () => {
      clearInterval(timer);
      ctl.abort();
    };
  }, [team, date, mode, applied, view]);

  // the player map: league-wide, loaded the first time the tab opens
  const loadMap = useCallback(() => {
    if (team == null) return;
    setMapError(null);
    getJSON<PlayerMapResponse>(playerMapUrl(team)).then(setMapData).catch((e) => setMapError(errText(e)));
  }, [team]);
  useEffect(() => {
    if (view === "map" && !mapData && !mapError) loadMap();
  }, [view, mapData, mapError, loadMap]);

  // trade values: league-wide, loaded the first time the Trade tab opens
  const loadTrade = useCallback(() => {
    if (team == null) return;
    setTradeError(null);
    getJSON<TradeValuesResponse>(tradeValuesUrl(team)).then(setTradeData).catch((e) => setTradeError(errText(e)));
  }, [team]);
  useEffect(() => {
    if (view === "trade" && !tradeData && !tradeError) loadTrade();
  }, [view, tradeData, tradeError, loadTrade]);

  const loadLeague = useCallback(() => {
    if (team == null) return;
    setLeagueError(null);
    getJSON<LeagueResponse>(leagueUrl(team)).then(setLeagueData).catch((e) => setLeagueError(errText(e)));
  }, [team]);
  useEffect(() => {
    if (view === "league" && !leagueData && !leagueError) loadLeague();
  }, [view, leagueData, leagueError, loadLeague]);

  const loadHealth = useCallback(() => {
    if (team == null) return;
    setHealthError(null);
    getJSON<ModelHealthResponse>(modelHealthUrl(team)).then(setHealthData).catch((e) => setHealthError(errText(e)));
  }, [team]);
  useEffect(() => {
    if ((view === "model" || view === "welcome") && !healthData && !healthError) loadHealth();
  }, [view, healthData, healthError, loadHealth]);

  useEffect(() => {
    if ((view !== "breakouts" && view !== "model" && view !== "welcome") || team == null || breakouts || breakoutError) return;
    getJSON<BreakoutResponse>(breakoutsUrl(team)).then(setBreakouts).catch((e) => setBreakoutError(errText(e)));
  }, [view, team, breakouts, breakoutError]);

  useEffect(() => {
    if (view !== "roster" || team == null || roster || rosterFailed) return;
    let live = true;            // a slow answer for the team before a switch still lands under its own key
    getJSON<RosterResponse>(rosterUrl(team)).then((r) => setRosters((all) => ({ ...all, [team]: r })))
      .catch((e) => live && setRosterError({ team, text: errText(e) }));
    return () => { live = false; };
  }, [view, team, roster, rosterFailed]);

  // keyed by the what-ifs too: pickups found before a new what-if was applied don't show as current
  const wKey = `${team}:${week}:${JSON.stringify(applied)}`;
  const loadWaivers = () => {
    if (team == null) return;
    const key = wKey;
    setWLoading(true);
    setWError(null);
    getJSON<WaiverResponse>(waiversUrl(team, week, applied))
      .then((w) => setWaivers((all) => ({ ...all, [key]: w })))
      .catch((e) => setWError(errText(e)))
      .finally(() => setWLoading(false));
  };

  const refresh = async () => {
    await postApi("/api/refresh-cache").catch(() => undefined);
    setWaivers({});
    setBreakouts(null);
    setBreakoutError(null);
    setRosters({});
    setRosterError(null);
    loadBase();
    setMapData(null);
    setMapError(null);
    setTradeData(null);
    setTradeError(null);
    setLeagueData(null);
    setLeagueError(null);
    setHealthData(null);
    setHealthError(null);
    setApplied((a) => ({ ...a }));          // re-runs the simulation
  };

  const onAvail = (name: string, p: number | null) =>
    setPending((cur) => {
      const next = { ...cur };
      if (p == null) delete next[name];
      else next[name] = p;
      return next;
    });

  const weeks = [...new Set(days.map((d) => d.mp))];
  const m = lineup?.matchup;
  const modelStates = modelStatus(healthData, healthError, breakouts, breakoutError);

  if (needLogin) return <Login onDone={() => window.location.reload()} />;

  return (
    <div className="page">
      <nav className="tabs" aria-label="Pages">
        {TABS.map(([k, label]) => (
          <button key={k} className={k === view ? "on" : ""} aria-current={k === view ? "page" : undefined} onClick={() => setView(k)}>
            {label}
          </button>
        ))}
      </nav>
      <header className="top">
        <div>
          <h1>{TABS.find(([k]) => k === view)![1]}</h1>
          {teams && team != null && (
            <label className="team-pick">
              <span className="muted small">Team</span>
              <select value={team} onChange={(e) => pickTeam(Number(e.target.value))} aria-label="Fantasy team to plan for">
                {teams.teams.map((t) => (
                  <option key={t.team_id} value={t.team_id}>
                    {t.team_name} ({t.wins}-{t.losses}{t.ties ? `-${t.ties}` : ""})
                  </option>
                ))}
              </select>
            </label>
          )}
          <p className="muted">
            {view === "welcome" ? (
              "What this site does, the models behind it, and how we know they work"
            ) : view === "roster" ? (
              "Who to keep, watch, swap or stream, judged on your next three matchups"
            ) : view === "map" ? (
              "Every player this season: 9-cat value against value in your build"
            ) : view === "trade" ? (
              "What a trade does to your categories, your dynasty value, and whether they'd take it"
            ) : view === "league" ? (
              "State of the league: this week's matchups, standings and luck, all-time records, head-to-head"
            ) : view === "breakouts" ? (
              "Free agents whose role may grow over the next 4 weeks, and how they'd fit your build"
            ) : view === "model" ? (
              "Is each model still doing its job? Checked against finished games"
            ) : m ? (
              <>
                {m.me} vs <strong>{m.opp}</strong> · week {m.period}, {dayLabel(m.first_day)} – {dayLabel(m.last_day)}
                {m.score && ` · ${m.score.w}-${m.score.l}-${m.score.t} so far`}
              </>
            ) : (
              "9-category head-to-head: who to start to win the week"
            )}
          </p>
        </div>
        <div className="top-actions">
          {view !== "start" ? null : STATIC ? (
            <span className="muted small" title="The site is re-computed a few times a day">
              {staticMeta ? <>Updated {fmtUpdated(staticMeta.generated_at)}</> : null}
              {staticMeta && (staticMeta.refresh === "failure" || staticMeta.refresh === "cancelled") && (
                <strong className="warn-text" title="This build ran on the data from the last refresh that worked">
                  {" "}· data refresh failed, numbers may be stale
                </strong>
              )}
            </span>
          ) : (
            <div className="seg" aria-label="Simulation size">
              {(Object.keys(SIMS) as (keyof typeof SIMS)[]).map((k) => (
                <button key={k} className={k === mode ? "on" : ""} onClick={() => setMode(k)} disabled={loading}
                  title={`${SIMS[k].toLocaleString()} simulated weeks`}>
                  {k === "fast" ? "Fast" : "Accurate"}
                </button>
              ))}
            </div>
          )}
          <button className="btn" onClick={STATIC ? () => window.location.reload() : refresh} disabled={loading}
            title={STATIC ? "Load the latest published update" : "Forget cached results and read ESPN again"}>
            ↻ Refresh
          </button>
        </div>
      </header>

      {bootError && <div className="card error">{bootError}</div>}

      {view === "welcome" && (
        <main className="grid">
          <Welcome onGo={(v) => { setView(v); window.scrollTo(0, 0); }}
            states={{
              projections: healthData && modelStates.projections, similar: healthData && modelStates.similar,
              breakouts: breakouts && modelStates.breakouts,
            }}
            failed={{ projections: healthError != null, similar: healthError != null, breakouts: breakoutError != null }} />
        </main>
      )}

      {view === "map" && (
        <main className="grid">
          {(mapError || zError) && (
            <section className="card span-2 error">
              {mapError ?? `Couldn't load the z-scores: ${zError}`}
              {mapError && <> <button type="button" onClick={loadMap}>Try again</button></>}
            </section>
          )}
          {!mapError && !zError && (!mapData || !zscores || !teams || team == null) && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Loading every player's season…</strong>
            </section>
          )}
          {mapData && zscores && teams && team != null && (
            <PlayerMap data={mapData} z={zscores} cats={cats} onCats={pickCats} team={team} teams={teams.teams} />
          )}
        </main>
      )}

      {view === "trade" && (
        <main className="grid">
          {tradeError && (
            <section className="card span-2 error">
              Couldn't load the trade values: {tradeError} <button type="button" onClick={loadTrade}>Try again</button>
            </section>
          )}
          {!tradeError && (!tradeData || !teams || team == null) && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Loading every player's value…</strong>
              {!STATIC && <span className="muted small">(about 20 seconds the first time)</span>}
            </section>
          )}
          {tradeData && teams && team != null && (
            <Trade tv={tradeData} team={team} teams={teams.teams} cats={cats} onCats={pickCats} trade={trade} onTrade={setTrade} live={!STATIC} />
          )}
        </main>
      )}

      {view === "league" && (
        <main className="grid">
          {leagueError && (
            <section className="card span-2 error">
              Couldn't load the league: {leagueError} <button type="button" onClick={loadLeague}>Try again</button>
            </section>
          )}
          {!leagueError && (!leagueData || team == null) && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Loading the league…</strong>
              {!STATIC && <span className="muted small">(a few seconds the first time)</span>}
            </section>
          )}
          {leagueData && team != null && <League data={leagueData} team={team} />}
        </main>
      )}

      {view === "roster" && (
        <main className="grid">
          {rosterFailed && (
            <section className="card span-2 error">
              Couldn't load the roster report: {rosterFailed} <button type="button" onClick={() => setRosterError(null)}>Try again</button>
            </section>
          )}
          {!rosterFailed && !roster && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Judging the roster…</strong>
              {!STATIC && <span className="muted small">(about 20 seconds the first time)</span>}
            </section>
          )}
          {roster && team != null && (
            <Roster key={team} data={roster} names={new Map(teams?.teams.map((t) => [t.team_id, t.team_name]))}
              onTrade={(partner, give, get) => { setTrade({ partner, give: [give], get: [get], drop: [] }); setView("trade"); }} />
          )}
        </main>
      )}

      {view === "breakouts" && (
        <main className="grid">
          {breakoutError && (
            <section className="card span-2 error">
              Couldn't load the breakout alerts: {breakoutError} <button type="button" onClick={() => setBreakoutError(null)}>Try again</button>
            </section>
          )}
          {!breakoutError && !breakouts && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Loading the breakout alerts…</strong>
            </section>
          )}
          {breakouts && <Breakouts data={breakouts} cats={cats} onCats={pickCats} />}
        </main>
      )}

      {view === "model" && (
        <main className="grid">
          <HealthSummary health={healthData} healthError={healthError} breakouts={breakouts} breakoutError={breakoutError} />
          {healthError && (
            <section className="card span-2 error">
              Couldn't load model health: {healthError} <button type="button" onClick={loadHealth}>Try again</button>
            </section>
          )}
          {!healthError && !healthData && (
            <section className="card span-2 loading" aria-live="polite">
              <div className="spinner" aria-hidden />
              <strong>Scoring the served projections…</strong>
            </section>
          )}
          {healthData && (
            <>
              <h2 className="span-2 mh-group">Projections</h2>
              <ModelHealth data={healthData} />
              <h2 className="span-2 mh-group">Breakouts and similar players</h2>
            </>
          )}
          <BreakoutTrack data={breakouts} error={breakoutError} />
          {healthData && <SimilarTrack data={healthData.similar} />}
        </main>
      )}

      {view === "start" && version === "B" && (
        <button type="button" className="teaser" onClick={() => { setView("roster"); window.scrollTo(0, 0); }}>
          <span className="teaser-text">
            <strong>Roster check</strong>
            <span>Who to keep, watch, swap or stream over your next three matchups</span>
          </span>
          <span className="teaser-go">See my report →</span>
        </button>
      )}

      {view === "start" && days.length > 0 && (
        <nav className="days" aria-label="Game days">
          {weeks.map((w) => (
            <div key={w} className="days-week">
              <div className="days-week-label">Week {w}</div>
              <div className="days-row">
                {days.filter((d) => d.mp === w).map((d) => (
                  <button key={d.date} onClick={() => setDate(d.date)} aria-pressed={d.date === date}
                    className={`day-chip ${d.date === date ? "on" : ""} ${staticMeta && !staticMeta.days.includes(d.date) ? "no-sim" : ""}`}
                    title={staticMeta && !staticMeta.days.includes(d.date) ? "Start/sit not pre-computed this far ahead" : undefined}>
                    <span className="day-chip-top">{weekday(d.date)} <span className="muted">{monthDay(d.date)}</span></span>
                    <span className="day-chip-n"><strong>{d.mine}</strong> yours</span>
                    <span className="day-chip-g muted">{d.nbaGames} NBA games</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </nav>
      )}

      {view === "start" && <main className="grid">
        {loading && (
          <section className="card span-2 loading" aria-live="polite">
            <div className="spinner" aria-hidden />
            <div>
              <strong>{STATIC ? "Loading" : "Simulating"} {date && dayLabel(date)}…</strong>
              {!STATIC && (
                <div className="muted small">
                  {SIMS[mode].toLocaleString()} weeks, every legal lineup · {elapsed}s
                  {mode === "accurate" ? " (about a minute)" : " (about 30 seconds)"}
                </div>
              )}
            </div>
          </section>
        )}
        {error && !loading && <section className="card span-2 error">{error}</section>}

        {lineup && (
          <div className={`span-2 grid-inner ${loading ? "stale" : ""}`}>
            <LineupCard data={lineup} />
            <CategoryOdds data={lineup} />
            <div className="span-2">
              <PlayersTable data={lineup} pending={pending} applied={applied} onChange={onAvail} live={!STATIC}
                onApply={() => setApplied({ ...pending })} onReset={() => { setPending({}); setApplied({}); }} busy={loading} />
            </div>
            <ImpactChart data={lineup} />
            <Compared data={lineup} />
          </div>
        )}

        {form && form.length > 0 && zscores && teams && team != null && (
          <TeamFit rows={form} z={zscores} cats={cats} onCats={pickCats} repl={repl} isMyTeam={team === teams.default}
            onFocus={(name) => setFocus((f) => ({ name, seq: (f?.seq ?? 0) + 1 }))} />
        )}

        {form && form.length > 0 && <RecentForm rows={form} fit={fitConfig} focus={focus} />}

        {schedule && date && (
          <div className="span-2">
            <ScheduleGrid rows={schedule} days={days} week={week} selected={date} onSelect={setDate} />
          </div>
        )}

        {week > 0 && (
          <div className="span-2">
            <Waivers week={week} data={waivers[wKey] ?? null} loading={wLoading} error={wError} onLoad={loadWaivers}
              precomputed={STATIC} />
          </div>
        )}
      </main>}

      <footer className="muted small foot">
        {STATIC
          ? `Pre-computed a few times a day from ESPN and the league database${staticMeta ? ` (${staticMeta.sims.toLocaleString()} simulated weeks per day)` : ""}; changes nothing.`
          : "Reads ESPN live and the league database; changes nothing."}
        {view === "start" && <> Model: {lineup?.proj_source?.used === "model"
          ? `each player's line comes from the projection model (v${lineup.proj_source.version}; the blend for players it doesn't cover)`
          : "each player's line blends this season, the last 15 days and ESPN's projection"}; both teams' weeks are simulated
        with the opponent starting their best lineup daily.</>}
      </footer>
    </div>
  );
}
