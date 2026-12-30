// Trade analyzer (?view=trade): pick a partner, players to give and get, a drop if you take back more players
// than you send, and see the verdict at once. The math is trade_eval.py's value model done in the browser on
// /api/trade-values (trade.ts), so it works on the static site too. The rest-of-season league simulation
// (POST /api/trade-sim) needs the live app and runs only when its button is clicked.
import { useEffect, useMemo, useRef, useState } from "react";
import type { Cat, Team, TradePlayer, TradeSimResponse, TradeSimTeam, TradeValuesResponse } from "../types";
import { CATS } from "../types";
import { ApiError, postJSON, type TradeState } from "../api";
import { pct } from "../format";
import { toggleCat } from "../zfit";
import {
  acceptance, bestFreeAgents, byDropCost, fitVec, lineupValue, replacementFor, rosterMoves, sumRating, sumVec, varByYear, varTotal,
} from "../trade";
import { Headshot } from "./Headshot";
import { SimilarPlayers } from "./SimilarPlayers";
import { StatusPill } from "./StatusPill";

const signed = (v: number, d = 2) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`;
const tone = (v: number, eps = 0.005) => (v > eps ? "delta-up" : v < -eps ? "delta-down" : "");
const HORIZONS = [1, 3, 5] as const;
const SIMS = 300;

interface Ctx {
  cats: Cat[];
  replB: number;
}

/** One player in the trade: face, who he is, and his value now / talent / 5 years in your build. */
function PlayerCard({ p, ctx, onRemove, label }: { p: TradePlayer; ctx: Ctx; onRemove?: () => void; label?: string }) {
  const var5 = varTotal(p, ctx.cats, ctx.replB, 5);
  return (
    <li className="trade-card">
      <Headshot key={p.espn_player_id} nbaId={p.nba_player_id} espnId={p.espn_player_id} name={p.player_name} small />
      <div className="trade-card-body">
        <div className="trade-card-name">
          {p.player_name} <StatusPill s={p.injury_status} /> {label && <span className="muted small">{label}</span>}
        </div>
        <div className="muted small">
          {p.nba_team ?? "–"} · {p.positions.join(", ") || "–"} · {p.age != null ? `age ${p.age}` : "age ?"} · {p.gp} GP
          {p.espn_rating != null && <> · ESPN rater {p.espn_rating.toFixed(2)}</>}
        </div>
        <div className="small">
          build now <strong>{p.now ? signed(fitVec(p.now, ctx.cats), 1) : "–"}</strong>
          {" · "}talent <strong>{p.talent ? signed(fitVec(p.talent, ctx.cats), 1) : "–"}</strong>
          {" · "}5-yr value <strong>{p.dynasty ? var5.toFixed(1) : "–"}</strong>
        </div>
      </div>
      {onRemove && (
        <button type="button" className="btn ghost small-btn" onClick={onRemove} aria-label={`Remove ${p.player_name}`}>✕</button>
      )}
    </li>
  );
}

/** A roster with a search box: click a player to add him to (or remove him from) one side of the trade. */
function RosterPicker({ title, roster, chosen, ctx, onToggle, disabled }: {
  title: string; roster: TradePlayer[]; chosen: Set<number>; ctx: Ctx; onToggle: (id: number) => void; disabled?: Set<number>;
}) {
  const [q, setQ] = useState("");
  const shown = roster.filter((p) => p.player_name.toLowerCase().includes(q.trim().toLowerCase()));
  return (
    <div className="trade-picker">
      <input type="search" className="trade-search" placeholder={`Search ${title}…`} value={q} onChange={(e) => setQ(e.target.value)}
        aria-label={`Search ${title}`} />
      <ul className="trade-roster">
        {shown.map((p) => {
          const on = chosen.has(p.espn_player_id);
          const off = disabled?.has(p.espn_player_id);
          return (
            <li key={p.espn_player_id}>
              <button type="button" className={`trade-pick ${on ? "on" : ""}`} aria-pressed={on} disabled={off}
                onClick={() => onToggle(p.espn_player_id)} title={off ? "Already chosen as a drop" : undefined}>
                <span className="trade-pick-mark">{on ? "✓" : "+"}</span>
                <span className="trade-pick-name">{p.player_name} <StatusPill s={p.injury_status} /></span>
                <span className="muted small">{p.positions.join("/")}</span>
                <span className="num small">{p.talent ? signed(fitVec(p.talent, ctx.cats), 1) : "–"}</span>
              </button>
            </li>
          );
        })}
        {!shown.length && <li className="muted small">No one matches.</li>}
      </ul>
    </div>
  );
}

function SimTable({ data, mode, myName, partnerName }: { data: TradeSimResponse; mode: "talent" | "form"; myName: string; partnerName: string }) {
  const r = data.modes[mode];
  if (!r) return null;
  const rows: [string, (t: TradeSimTeam) => number, (v: number) => string, (v: number) => string][] = [
    ["P(playoffs)", (t) => t.p_playoffs, (v) => pct(v, 1), (v) => `${signed(100 * v, 1)} pts`],
    ["P(title)", (t) => t.p_title, (v) => pct(v, 1), (v) => `${signed(100 * v, 1)} pts`],
    ["Final wins", (t) => t.final_wins, (v) => v.toFixed(1), (v) => signed(v, 1)],
    ["Cat wins / week", (t) => t.exp_cats_won, (v) => v.toFixed(2), (v) => signed(v, 2)],
  ];
  return (
    <div className="table-scroll">
      <table className="table compact">
        <caption className="small"><strong>{mode === "talent" ? "Projected talent" : "This season's form only"}</strong></caption>
        <thead>
          <tr>
            <th scope="col" />
            <th scope="col" className="num">{myName}: as is</th><th scope="col" className="num">trade</th><th scope="col" className="num">change</th>
            <th scope="col" className="num">{partnerName}: as is</th><th scope="col" className="num">trade</th><th scope="col" className="num">change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, get, f, fd]) => {
            const [a, b, c, d] = [get(r.as_is.me), get(r.trade.me), get(r.as_is.partner), get(r.trade.partner)];
            return (
              <tr key={label}>
                <th scope="row">{label}</th>
                <td className="num">{f(a)}</td><td className="num">{f(b)}</td><td className={`num ${tone(b - a)}`}>{fd(b - a)}</td>
                <td className="num">{f(c)}</td><td className="num">{f(d)}</td><td className={`num ${tone(d - c)}`}>{fd(d - c)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <table className="table compact">
        <caption className="small">Your weekly chance to win each category (vs your real remaining opponents)</caption>
        <thead><tr><th scope="col" />{CATS.map((c) => <th key={c} scope="col" className="num">{c}</th>)}</tr></thead>
        <tbody>
          <tr><th scope="row">As is</th>{CATS.map((c) => <td key={c} className="num">{pct(r.as_is.me.cats[c])}</td>)}</tr>
          <tr><th scope="row">Trade</th>{CATS.map((c) => <td key={c} className="num">{pct(r.trade.me.cats[c])}</td>)}</tr>
          <tr><th scope="row">Change</th>{CATS.map((c) => {
            const d = r.trade.me.cats[c] - r.as_is.me.cats[c];
            return <td key={c} className={`num ${tone(d)}`}>{signed(100 * d, 1)}</td>;
          })}</tr>
        </tbody>
      </table>
      <p className="muted small">
        {[r.dropped.me.length ? `you drop ${r.dropped.me.join(", ")}` : "", r.added.me.length ? `you add ${r.added.me.join(", ")}` : "",
          r.dropped.partner.length ? `${partnerName} drops ${r.dropped.partner.join(", ")}` : "",
          r.added.partner.length ? `${partnerName} adds ${r.added.partner.join(", ")}` : ""].filter(Boolean).join(" · ")}
        {r.left_out.length > 0 && <> Left out of the simulation: {r.left_out.join("; ")}.</>}
      </p>
    </div>
  );
}

interface Props {
  tv: TradeValuesResponse;
  team: number;
  teams: Team[];
  cats: Cat[];
  onCats: (c: Cat[]) => void;
  trade: TradeState;
  onTrade: (t: TradeState) => void;
  live: boolean;            // the live API (not the static site): the simulation is available
}

export function Trade({ tv, team, teams, cats, onCats, trade, onTrade, live }: Props) {
  const names = useMemo(() => new Map(teams.map((t) => [t.team_id, t.team_name.trim()])), [teams]);
  const myName = names.get(team) ?? `Team ${team}`;
  // a ?partner= that is your own team or not in the league is ignored (and cleared from the URL)
  const partner = trade.partner != null && trade.partner !== team && names.has(trade.partner) ? trade.partner : null;
  useEffect(() => {
    if (trade.partner != null && partner == null) onTrade({ ...trade, partner: null, get: [] });
  }, [trade.partner, partner]);
  const partnerName = partner != null ? names.get(partner) ?? `Team ${partner}` : "";
  const byId = useMemo(() => new Map(tv.players.map((p) => [p.espn_player_id, p])), [tv]);
  const replB = useMemo(() => replacementFor(tv, cats), [tv, cats]);
  const repl9 = useMemo(() => replacementFor(tv, CATS), [tv]);
  const ctx = { cats, replB };
  const byValue = (a: TradePlayer, b: TradePlayer) => fitVec(b.talent, cats) - fitVec(a.talent, cats);
  const mine = useMemo(() => tv.players.filter((p) => p.fantasy_team_id === team).sort(byValue), [tv, team, cats]);
  const theirs = useMemo(() => tv.players.filter((p) => partner != null && p.fantasy_team_id === partner).sort(byValue),
    [tv, partner, cats]);

  const pick = (ids: number[], roster: TradePlayer[]) => ids.map((i) => byId.get(i)).filter((p): p is TradePlayer => !!p && roster.includes(p));
  const give = pick(trade.give, mine);
  const get = pick(trade.get, theirs);
  const drop = pick(trade.drop, mine).filter((p) => !give.includes(p));
  // roster spots, counted on the real rosters (injured players who can't be simulated still fill one),
  // the same rule as the simulation (trade_values.roster_moves)
  const limit = tv.roster_limit ?? 18;
  const needDrops = rosterMoves(mine.length, give.length, get.length, limit).drops;
  const openSpots = rosterMoves(mine.length, give.length + Math.min(drop.length, needDrops), get.length, limit).pickups;
  const afterSize = mine.length - give.length + get.length;
  const remaining = mine.filter((p) => !give.includes(p));
  const suggestions = byDropCost(remaining.filter((p) => !drop.includes(p)), cats);
  const fas = useMemo(() => bestFreeAgents(tv), [tv]);
  const pickups = fas.slice(0, openSpots);
  const ready = give.length > 0 && get.length > 0;
  const complete = ready && drop.length === needDrops;
  const closes = tv.trade_deadline ? new Date(tv.trade_deadline) : null;

  const set = (patch: Partial<TradeState>) => onTrade({ ...trade, ...patch });
  const toggle = (key: "give" | "get" | "drop", id: number) =>
    set({ [key]: trade[key].includes(id) ? trade[key].filter((x) => x !== id) : [...trade[key], id] });
  // keep only as many drops as needed
  useEffect(() => {
    if (trade.drop.length > needDrops || drop.length !== trade.drop.length) set({ drop: drop.slice(0, needDrops).map((p) => p.espn_player_id) });
  }, [needDrops, drop.length, trade.drop.length]);

  // category impact on your team: what comes in (players received, free-agent pickups) minus what goes out
  const inPs = [...get, ...pickups];
  const outPs = [...give, ...drop];
  const delta = (key: "now" | "talent") => { const a = sumVec(inPs, key), b = sumVec(outPs, key); return a.map((v, i) => v - b[i]); };
  const dNow = delta("now");
  const dTal = delta("talent");
  const noNow = [...inPs, ...outPs].filter((p) => !p.now);
  const noTal = [...inPs, ...outPs].filter((p) => !p.talent);

  // dynasty, as trade_eval prints it: the players in the trade only
  const [disc, setDisc] = useState<1 | 0.85>(1);
  const [dynCats, setDynCats] = useState<"build" | "9">("build");
  const sideVar = (ps: TradePlayer[], c: Cat[], r: number, h: number) => ps.reduce((t, p) => t + varTotal(p, c, r, h, disc), 0);

  // the partner's side (trade_market.ipynb acceptance model)
  const [sim, setSim] = useState<TradeSimResponse | null>(null);
  const simForPartner = sim && sim.partner === partner
    ? {
        asIs: Object.fromEntries(Object.entries(sim.modes).map(([k, m]) => [k, m!.as_is.partner.p_playoffs])),
        change: Object.fromEntries(Object.entries(sim.modes).map(([k, m]) => [k, m!.trade.partner.p_playoffs - m!.as_is.partner.p_playoffs])),
      }
    : null;
  const acc = ready ? acceptance(give, get, tv, simForPartner) : null;
  const theirNow = fitVec(sumVec(give, "now"), CATS) - fitVec(sumVec(get, "now"), CATS);
  const partnerOver = rosterMoves(theirs.length, get.length, give.length, limit).drops;

  // rest-of-season simulation: only on click; a changed trade clears the result
  const sig = JSON.stringify([team, partner, give.map((p) => p.espn_player_id).sort(), get.map((p) => p.espn_player_id).sort(),
    drop.map((p) => p.espn_player_id).sort(), cats]);
  const [simMode, setSimMode] = useState<"talent" | "both">("talent");
  const [simBusy, setSimBusy] = useState(false);
  const [simErr, setSimErr] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const ctl = useRef<AbortController | null>(null);
  useEffect(() => {
    ctl.current?.abort();
    setSim(null);
    setSimErr(null);
    setSimBusy(false);
  }, [sig]);
  useEffect(() => () => ctl.current?.abort(), []);
  const runSim = () => {
    ctl.current?.abort();
    const c = new AbortController();
    ctl.current = c;
    setSimBusy(true);
    setSimErr(null);
    const t0 = Date.now();
    setElapsed(0);
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 1000);
    postJSON<TradeSimResponse>("/api/trade-sim", {
      team, partner, give: give.map((p) => p.espn_player_id), get: get.map((p) => p.espn_player_id),
      drop: drop.map((p) => p.espn_player_id), cats, sims: SIMS, modes: simMode === "both" ? ["talent", "form"] : ["talent"],
    }, c.signal)
      .then((d) => setSim(d))
      .catch((e) => { if ((e as Error).name !== "AbortError") setSimErr(e instanceof ApiError ? e.message : String(e)); })
      .finally(() => { clearInterval(timer); if (ctl.current === c) setSimBusy(false); });
  };

  // "Try this trade" on a lookalike: he takes the place of the player he resembles if that one is in the trade
  const tryPlayer = (subject: TradePlayer, p: TradePlayer) => {
    const kept = p.fantasy_team_id === partner ? trade.get.filter((i) => i !== subject.espn_player_id && i !== p.espn_player_id) : [];
    set({ partner: p.fantasy_team_id, get: [...kept, p.espn_player_id] });
    document.getElementById("trade-h")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const others = teams.filter((t) => t.team_id !== team);
  const giveSet = new Set(give.map((p) => p.espn_player_id));
  const getSet = new Set(get.map((p) => p.espn_player_id));
  const dropSet = new Set(drop.map((p) => p.espn_player_id));

  return (
    <>
      <section className="card span-2" aria-labelledby="trade-h">
        <div className="card-head">
          <h2 id="trade-h">Build a trade</h2>
          <span className="muted">
            values from trade_eval's model · games through {tv.games_through ?? "–"}
            {tv.roster_as_of && <> · rosters as of {new Date(tv.roster_as_of).toLocaleString(undefined, { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" })}</>}
          </span>
        </div>
        {closes && (
          <p className="muted small">
            {closes.getTime() > Date.now() ? "Trades close" : "Trades are closed until the summer. The deadline was"}{" "}
            {closes.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" })}.
          </p>
        )}
        <div className="map-controls">
          <label className="team-pick trade-partner">
            <span className="muted small">Trade with</span>
            <select value={partner ?? ""} aria-label="Trade partner"
              onChange={(e) => onTrade({ partner: e.target.value ? Number(e.target.value) : null, give: trade.give, get: [], drop: trade.drop })}>
              <option value="">Pick a team…</option>
              {others.map((t) => <option key={t.team_id} value={t.team_id}>{t.team_name} ({t.wins}-{t.losses}{t.ties ? `-${t.ties}` : ""})</option>)}
            </select>
          </label>
          {(trade.give.length > 0 || trade.get.length > 0) && (
            <button type="button" className="btn small-btn" onClick={() => onTrade({ partner, give: [], get: [], drop: [] })}>Clear</button>
          )}
        </div>
        <div className="chips map-cats" role="group" aria-label="Categories you build for (shared with Team fit and the Player map)">
          <span className="muted small">Build:</span>
          {CATS.map((c) => (
            <button key={c} className={`chip ${cats.includes(c) ? "on" : ""}`} aria-pressed={cats.includes(c)}
              onClick={() => { const n = toggleCat(cats, c); if (n !== cats) onCats(n); }}>
              {cats.includes(c) ? "✓ " : ""}{c}
            </button>
          ))}
        </div>

        <div className="trade-sides">
          <div>
            <h3 className="trade-side-h">You give <span className="muted small">({myName})</span></h3>
            <ul className="trade-cards">
              {give.map((p) => <PlayerCard key={p.espn_player_id} p={p} ctx={ctx} onRemove={() => toggle("give", p.espn_player_id)} />)}
              {!give.length && <li className="muted small">Pick players from your roster below.</li>}
            </ul>
            <RosterPicker title="your roster" roster={mine} chosen={giveSet} ctx={ctx} onToggle={(id) => toggle("give", id)} disabled={dropSet} />
          </div>
          <div>
            <h3 className="trade-side-h">You get {partnerName && <span className="muted small">({partnerName})</span>}</h3>
            {partner == null ? (
              <p className="muted small">Pick a team to trade with.</p>
            ) : (
              <>
                <ul className="trade-cards">
                  {get.map((p) => <PlayerCard key={p.espn_player_id} p={p} ctx={ctx} onRemove={() => toggle("get", p.espn_player_id)} />)}
                  {!get.length && <li className="muted small">Pick players from their roster below.</li>}
                </ul>
                <RosterPicker title={`${partnerName}'s roster`} roster={theirs} chosen={getSet} ctx={ctx} onToggle={(id) => toggle("get", id)} />
              </>
            )}
          </div>
        </div>
        <p className="muted small">Roster lists are sorted by talent value in your build (the number on the right).</p>

        {ready && needDrops > 0 && (
          <div className={`trade-roster-note ${drop.length < needDrops ? "need" : ""}`} role="status">
            <strong>This puts {myName} at {afterSize} players for {limit} roster spots: pick {needDrops > 1 ? `${needDrops} drops` : "a drop"}.</strong>
            <div className="trade-drop-row">
              {drop.map((p) => (
                <button key={p.espn_player_id} type="button" className="chip on" onClick={() => toggle("drop", p.espn_player_id)}
                  aria-label={`Undo dropping ${p.player_name}`}>✕ drop {p.player_name}</button>
              ))}
              {drop.length < needDrops && (
                <>
                  {suggestions[0] && !suggestions[0].franchise && (
                    <button type="button" className="btn small-btn primary" onClick={() => toggle("drop", suggestions[0].espn_player_id)}>
                      Drop {suggestions[0].player_name} (least value now and later, lineup value {signed(lineupValue(suggestions[0], cats), 1)})
                    </button>
                  )}
                  <select className="map-team" value="" aria-label="Pick a player to drop"
                    onChange={(e) => e.target.value && toggle("drop", Number(e.target.value))}>
                    <option value="">or pick…</option>
                    {suggestions.map((p) => (
                      <option key={p.espn_player_id} value={p.espn_player_id}>
                        {p.player_name} ({p.talent ? signed(lineupValue(p, cats), 1) : "no projection"}{p.franchise ? ", franchise: trade, don't drop" : ""})
                      </option>
                    ))}
                  </select>
                </>
              )}
            </div>
          </div>
        )}
        {ready && openSpots > 0 && (
          <div className="trade-roster-note" role="status">
            You end up with {openSpots} fewer player{openSpots > 1 ? "s" : ""} than you have now, leaving {openSpots > 1 ? `${openSpots} open spots` : "an open spot"}.
            {pickups.length > 0 && <> trade_eval fills it with the best free agent by 9-cat talent: <strong>{pickups.map((p) => p.player_name).join(", ")}</strong> (counted below).</>}
          </div>
        )}
        {ready && partnerOver > 0 && (
          <p className="muted small">{partnerName} would be over {limit} roster spots, so they'd have to drop {partnerOver > 1 ? `${partnerOver} players` : "someone"} (the simulation drops whoever is worth least now and later, never a franchise player).</p>
        )}
      </section>

      <SimilarPlayers key={team} tv={tv} team={team} names={names} onTry={tryPlayer}
        start={get[0]?.espn_player_id ?? give[0]?.espn_player_id ?? null} />

      {!ready && partner != null && (
        <section className="card span-2 muted">Add at least one player on each side to see the verdict.</section>
      )}

      {ready && (
        <>
          <section className="card" aria-labelledby="trade-cats-h">
            <div className="card-head">
              <h2 id="trade-cats-h">Category impact for {myName}</h2>
              <span className="muted">per-game z, players in minus players out{!complete && " · pick the drop first"}</span>
            </div>
            <table className="table compact">
              <thead>
                <tr><th scope="col">Category</th><th scope="col" className="num">This season</th><th scope="col" className="num">Talent</th></tr>
              </thead>
              <tbody>
                {CATS.map((c, i) => (
                  <tr key={c} className={cats.includes(c) ? "trade-build-row" : ""}>
                    <th scope="row">{cats.includes(c) ? <strong>{c}</strong> : c}{c === "TO" && <span className="muted small"> (fewer = +)</span>}</th>
                    <td className={`num ${tone(dNow[i])}`}>{signed(dNow[i])}</td>
                    <td className={`num ${tone(dTal[i])}`}>{signed(dTal[i])}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr>
                  <th scope="row">Build ({cats.join(" ")})</th>
                  <td className={`num ${tone(fitVec(dNow, cats))}`}><strong>{signed(fitVec(dNow, cats))}</strong></td>
                  <td className={`num ${tone(fitVec(dTal, cats))}`}><strong>{signed(fitVec(dTal, cats))}</strong></td>
                </tr>
                <tr>
                  <th scope="row">All 9</th>
                  <td className={`num ${tone(fitVec(dNow, CATS))}`}>{signed(fitVec(dNow, CATS))}</td>
                  <td className={`num ${tone(fitVec(dTal, CATS))}`}>{signed(fitVec(dTal, CATS))}</td>
                </tr>
              </tfoot>
            </table>
            <p className="muted small fit-note">
              In: {inPs.map((p) => p.player_name).join(", ")}. Out: {outPs.map((p) => p.player_name).join(", ")}.
              {" "}Sums of per-game z-scores vs this season's top {tv.pool_size}: what each player adds when he plays, not
              how often he plays. <em>Talent</em> blends this season with the last two (recent games count more, older seasons
              aged to now), trade_eval's rest-of-season projection.
              {noNow.length > 0 && <> No this-season value (under 5 games), counted as 0: {noNow.map((p) => p.player_name).join(", ")}.</>}
              {noTal.length > 0 && <> No talent projection (no recent games), counted as 0: {noTal.map((p) => p.player_name).join(", ")}.</>}
            </p>
          </section>

          <section className="card" aria-labelledby="trade-partner-h">
            <div className="card-head">
              <h2 id="trade-partner-h">{partnerName}'s view</h2>
              <span className="muted">would they likely accept?</span>
            </div>
            {acc && (
              <>
                <div className={`trade-verdict ${acc.likely ? "yes" : "no"}`}>
                  {acc.likely ? "Likely to accept" : "Unlikely to accept"}
                </div>
                <ul className="trade-reasons">
                  {acc.reasons.map((r) => (
                    <li key={r.text} className={r.ok ? "delta-up" : "delta-down"}>{r.ok ? "✓" : "✕"} {r.text}</li>
                  ))}
                </ul>
                <table className="table compact">
                  <tbody>
                    <tr><th scope="row">9-cat value, rest of season (talent)</th><td className={`num ${tone(acc.now)}`}>{signed(acc.now)}</td></tr>
                    <tr><th scope="row">9-cat value, this season so far</th><td className={`num ${tone(theirNow)}`}>{signed(theirNow)}</td></tr>
                    <tr><th scope="row">5-year 9-cat value (0.85 discount)</th><td className={`num ${tone(acc.dyn)}`}>{signed(acc.dyn)}</td></tr>
                    <tr><th scope="row">ESPN player rater ({sumRating(give).toFixed(1)} in, {sumRating(get).toFixed(1)} out)</th><td className={`num ${tone(acc.espn)}`}>{signed(acc.espn)}</td></tr>
                  </tbody>
                </table>
                <p className="muted small fit-note">
                  From the trade-market notebook: a <strong>seller</strong> (playoff odds under 10%) takes a deal that gains
                  5-year value and doesn't look worse on ESPN's rater; a <strong>buyer or bubble team</strong> also wants
                  rest-of-season value, accepts at most 1.0 of 5-year loss, and won't give up more than 2 points of playoff odds.{" "}
                  {acc.roleKnown ? (
                    <>The simulation puts {partnerName} at {pct(simForPartner!.asIs.talent, 0)} (talent) and {pct(simForPartner!.asIs.form, 0)} (form)
                      playoff odds as is: a {acc.role === "seller" ? "seller (under 10% in both)" : "buyer/bubble team"}.</>
                  ) : simForPartner?.asIs.talent != null ? (
                    <>The talent projection puts {partnerName} at {pct(simForPartner.asIs.talent, 0)} playoff odds as is, but the notebook calls a
                      team a seller only when it's under 10% in both projections, so seller vs buyer is unconfirmed (simulate with
                      "Talent + this season's form" to settle it); the buyer/bubble rule is used.</>
                  ) : (
                    <>Seller or buyer depends on simulated playoff odds in both projections{live ? ", so run the simulation below with both to know" : ", which this site can't run"}; until then the buyer/bubble rule is used.</>
                  )}
                  {" "}They value players on all 9 categories.
                </p>
              </>
            )}
          </section>

          <section className="card span-2" aria-labelledby="trade-dyn-h">
            <div className="card-head">
              <h2 id="trade-dyn-h">Dynasty: value above replacement</h2>
              <span className="muted">talent aged {tv.years[0]}-{tv.years[tv.years.length - 1]} × expected share of games</span>
            </div>
            <p className="muted small">Draft picks aren't counted: if the deal includes any, weigh them on top of these numbers.</p>
            <div className="map-controls">
              <div className="seg small-seg" role="group" aria-label="Discount">
                {([1, 0.85] as const).map((d) => (
                  <button key={d} className={disc === d ? "on" : ""} aria-pressed={disc === d} onClick={() => setDisc(d)}>
                    {d === 1 ? "No discount" : "0.85 per year"}
                  </button>
                ))}
              </div>
              <div className="seg small-seg" role="group" aria-label="Categories for the per-player table">
                {([["build", "Build"], ["9", "All 9"]] as const).map(([k, label]) => (
                  <button key={k} className={dynCats === k ? "on" : ""} aria-pressed={dynCats === k} onClick={() => setDynCats(k)}>{label}</button>
                ))}
              </div>
            </div>
            <div className="table-scroll">
              <table className="table compact">
                <thead>
                  <tr>
                    <th scope="col" />
                    {HORIZONS.map((h) => <th key={`9${h}`} scope="col" className="num">9-cat {h} yr</th>)}
                    {HORIZONS.map((h) => <th key={`b${h}`} scope="col" className="num">Build {h} yr</th>)}
                  </tr>
                </thead>
                <tbody>
                  {([["You get", get], ["You give", give]] as const).map(([label, ps]) => (
                    <tr key={label}>
                      <th scope="row">{label}</th>
                      {HORIZONS.map((h) => <td key={`9${h}`} className="num">{sideVar(ps, CATS, repl9, h).toFixed(2)}</td>)}
                      {HORIZONS.map((h) => <td key={`b${h}`} className="num">{sideVar(ps, cats, replB, h).toFixed(2)}</td>)}
                    </tr>
                  ))}
                  <tr className="trade-net">
                    <th scope="row">Net</th>
                    {HORIZONS.map((h) => { const v = sideVar(get, CATS, repl9, h) - sideVar(give, CATS, repl9, h); return <td key={`9${h}`} className={`num ${tone(v)}`}><strong>{signed(v)}</strong></td>; })}
                    {HORIZONS.map((h) => { const v = sideVar(get, cats, replB, h) - sideVar(give, cats, replB, h); return <td key={`b${h}`} className={`num ${tone(v)}`}><strong>{signed(v)}</strong></td>; })}
                  </tr>
                </tbody>
              </table>
              <table className="table compact">
                <caption className="small">Per player, {dynCats === "build" ? `your build (${cats.join(" ")})` : "all 9 categories"}: value above replacement by season (age)</caption>
                <thead>
                  <tr>
                    <th scope="col" />
                    {tv.years.map((y) => <th key={y} scope="col" className="num">{y}</th>)}
                    <th scope="col" className="num">games share</th>
                  </tr>
                </thead>
                <tbody>
                  {[...get.map((p) => ["get", p] as const), ...give.map((p) => ["give", p] as const)].map(([side, p]) => {
                    const v = varByYear(p, dynCats === "build" ? cats : CATS, dynCats === "build" ? replB : repl9);
                    return (
                      <tr key={p.espn_player_id}>
                        <th scope="row"><span className="muted small">{side}</span> {p.player_name}</th>
                        {tv.years.map((y, k) => (
                          <td key={y} className="num">{p.dynasty ? <>{v[k].toFixed(2)} <span className="muted small">({p.dynasty[k].age})</span></> : "–"}</td>
                        ))}
                        <td className="num">{p.games_share != null ? pct(p.games_share) : "–"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="muted small fit-note">
              As trade_eval prints it: each player's talent moved along this league's aging curve, value above replacement
              (players ranked {tv.pool_size + 1}-{tv.pool_size + 24} this season: {repl9.toFixed(2)} on 9 categories, {replB.toFixed(2)} in
              your build) times his expected share of games (his last three seasons blended with the norm for his age).
              Only the players in the trade count{drop.length ? `; the drop (${drop.map((p) => p.player_name).join(", ")}) is not included` : ""}.
              Old players' later years are optimistic (few players that age in the data), and five years cuts off a young player's prime.
            </p>
          </section>

          <section className="card span-2" aria-labelledby="trade-sim-h">
            <div className="card-head">
              <h2 id="trade-sim-h">Rest of season</h2>
              <span className="muted">whole-league simulation: as is vs this trade</span>
            </div>
            {!live ? (
              <p className="muted small">The rest-of-season simulation needs the live app; this site shows the instant values only.</p>
            ) : (
              <>
                <div className="map-controls">
                  <div className="seg small-seg" role="group" aria-label="Projections">
                    {([["talent", "Projected talent"], ["both", "Talent + this season's form"]] as const).map(([k, label]) => (
                      <button key={k} className={simMode === k ? "on" : ""} aria-pressed={simMode === k} onClick={() => setSimMode(k)} disabled={simBusy}>{label}</button>
                    ))}
                  </div>
                  <button type="button" className="btn primary" onClick={runSim} disabled={simBusy || !complete}
                    title={!complete ? "Pick the drop first" : undefined}>
                    {simBusy ? `Simulating… ${elapsed}s` : "Simulate rest of season"}
                  </button>
                  <span className="muted small">{SIMS} seasons{simMode === "both" ? " per projection" : ""}: about {simMode === "both" ? "a minute" : "30 seconds"} the first time, faster after</span>
                </div>
                {simErr && <p className="error">{simErr}</p>}
                {sim && (
                  <>
                    {(["talent", "form"] as const).map((m) => <SimTable key={m} data={sim} mode={m} myName={myName} partnerName={partnerName} />)}
                    <p className="muted small">
                      {sim.sims} simulated seasons, weeks {sim.weeks[0]}-{sim.weeks[1]} + playoffs, in {sim.seconds.toFixed(0)}s. Every team starts its best
                      legal lineup daily ({myName} by your build categories, everyone else by all 9); teams the trade doesn't touch get the
                      same simulated weeks in both columns, so the change is more precise than either number (one P(playoffs) alone
                      is good to about ±{(100 * 1.96 * Math.sqrt(0.25 / sim.sims)).toFixed(0)} points at {sim.sims} seasons).
                      {sim.note && <> {sim.note}.</>}
                    </p>
                  </>
                )}
              </>
            )}
          </section>
        </>
      )}
    </>
  );
}
