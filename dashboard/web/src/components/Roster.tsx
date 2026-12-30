// The Roster tab: every player's value over five windows, a tag, and what replacing him would do to the next matchups.
// All of it is worked out in analysis/roster_report.py; this only shows it.
import { Fragment, useState } from "react";
import type { Cat, RosterPlayer, RosterResponse, RosterTag, RosterWindow } from "../types";
import { CATS } from "../types";
import { dayLabel, monthDay, pct, signed } from "../format";
import { Headshot } from "./Headshot";
import { StatusPill } from "./StatusPill";

const TAG_PILL: Record<RosterTag, string> = {
  Swap: "pill-critical", Stream: "pill-warning", Hold: "pill-good", Watch: "pill-info", Keep: "pill-good", Injured: "pill-quiet",
};
const WINDOWS: [keyof RosterPlayer["windows"], string, string][] = [
  ["last10", "Last 10", "His last 10 games played"],
  ["season", "Season", "This season"],
  ["last_season", "Last season", "Last season"],
  ["career", "Career", "Every season since 2018-19, this one included, weighted by games"],
  ["proj", "Projected", "The projection model's average over his games in the next three weeks"],
];
const SHOWN_EFFECT = 0.02;       // category changes under 2 points of win chance aren't listed

interface Props {
  data: RosterResponse;
  names: Map<number, string>;
  onTrade: (partner: number, give: number, get: number) => void;
}

/** Players the page says not to drop for a free agent: his replacements are shown for comparison, not as advice. */
const protectedFromDrop = (p: RosterPlayer) => (p.franchise && p.why !== "to_ir") || p.why === "dynasty";

/** The four categories a move changes most, as changes in the chance to win them. */
function Effects({ cats }: { cats: Record<Cat, number> }) {
  const xs = CATS.map((c) => [c, cats[c]] as const).filter(([, v]) => Math.abs(v) >= SHOWN_EFFECT).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4);
  if (!xs.length) return <span className="muted">no category moves by 2 points</span>;
  return (
    <>
      {xs.map(([c, v], i) => (
        <span key={c} className="nowrap">{i > 0 && " · "}<span className={v > 0 ? "delta-up" : "delta-down"}>{c} {signed(100 * v, 0)}%</span></span>
      ))}
    </>
  );
}

export function Roster({ data, names, onTrade }: Props) {
  const [open, setOpen] = useState<number | null>(null);
  const who = (id: number | null) => (id == null ? undefined : data.people[id]);
  const name = (id: number | null) => who(id)?.player_name ?? "the open roster spot";
  const S = data.settings;
  const canTrade = !data.trade_deadline || Date.now() < Date.parse(data.trade_deadline);
  if (!data.players.length) {
    return (
      <section className="card span-2">
        <h2>Roster report</h2>
        <p>Needs the model's projections, which aren't available right now{data.note ? `: ${data.note}` : ""}.</p>
      </section>
    );
  }

  const cell = (p: RosterPlayer, k: keyof RosterPlayer["windows"]) => {
    const w: RosterWindow | null = p.windows[k];
    if (!w) return <td key={k} className="num muted">–</td>;
    const arrow = k === "last10" && p.trend != null && Math.abs(p.trend) >= S.slump ? (p.trend > 0 ? " ▲" : " ▼") : "";
    const title = CATS.map((c, i) => `${c} ${signed(w.z[i])}`).join(", ")
      + (w.gp != null ? ` (${w.gp} games${k === "last10" && p.l10_from ? ` since ${monthDay(p.l10_from)}` : ""}${w.since ? `, since ${w.since - 1}-${String(w.since).slice(2)}` : ""})` : "");
    return (
      <td key={k} className="num" title={title}>
        {k === "proj" ? <strong>{signed(w.z9)}</strong> : signed(w.z9)}
        {arrow && <span className={p.trend! > 0 ? "delta-up" : "delta-down"} aria-label={p.trend! > 0 ? "trending up" : "trending down"}>{arrow}</span>}
      </td>
    );
  };

  const move = data.moves.find.bind(data.moves);
  const franchiseBecause = (p: RosterPlayer) => (p.long_term_rank != null && p.long_term_rank <= S.franchise_rank
    ? `#${p.long_term_rank} in value over five seasons` : `on a roster in ${Math.round(p.owned ?? 0)}% of ESPN leagues`);
  const reason = (p: RosterPlayer) => {
    const m = move((x) => x.drop === p.id);
    const trend = p.trend == null ? "" : `his last 10 are ${Math.abs(p.trend).toFixed(1)} ${p.trend < 0 ? "below" : "above"} his season`;
    switch (p.why) {
      case "swap": return <>{name(m?.add ?? null)} in his place adds about {signed(m?.gain, 2)} categories a matchup, counting the moves listed before it.</>;
      case "stream": return <>No single swap for him is worth making, but rotating free agents through his spot adds about {signed(data.stream?.gain, 2)} categories a matchup.</>;
      case "replaceable": return <>Even after the moves above, a free agent would do a little better in his spot. Not enough to act on yet.</>;
      case "slump": return <>A slump: {trend}. The projections already allow for that, and no free agent clearly improves on him.</>;
      case "dynasty": return (
        <>{name(p.best?.id ?? null)} would add about {signed(p.best?.gain, 2)} categories a matchup right now, but that doesn't make up for the long-term value you'd
          give up{p.prospect && ": he's a prospect, and his numbers so far don't show what he could become"}. Hold him{canTrade ? ", or trade him if you want the spot" : ". If you want the spot, trade him when trades reopen this summer"}.</>
      );
      case "slump_franchise": return <>A slump: {trend}. He's still a franchise player ({franchiseBecause(p)}), so ride it out{canTrade ? ", or trade him for value" : ". Trades reopen this summer"}.</>;
      case "franchise": return <>A franchise player: {franchiseBecause(p)}. Not someone to drop or stream over a slow month. If you want the spot, trade him{!canTrade && " when trades reopen this summer"}.</>;
      case "ir": return <>On IR, so he doesn't use a roster spot.</>;
      case "ir_over": return <>He's no longer listed as out, so ESPN blocks every add until you move him off IR. That takes a roster spot.</>;
      case "to_ir": return <>He's out and you have an open IR slot. Move him there and you can add someone without dropping anyone. He'll need a roster spot again when he's back.</>;
      case "no_matchup": return <>No matchup to compare him on right now.</>;
      default: return <>With the moves above made, no free agent clearly improves on him.{p.piece && " He has value beyond this season, so he could be a trade piece later."}</>;
    }
  };

  const person = (id: number, sub?: string) => {
    const x = who(id)!;
    return (
      <div className="sim-who">
        <Headshot key={id} nbaId={x.nba_player_id} espnId={id} name={x.player_name} small />
        <div>
          <div>{x.player_name} <StatusPill s={x.injury_status} />{x.roster_status === "WAIVERS" && <> <span className="pill pill-quiet">On waivers</span></>}</div>
          <div className="muted small">{sub ?? `${x.nba_team ?? "–"} · ${x.positions?.replace(/,/g, "/") || "–"}`}</div>
        </div>
      </div>
    );
  };

  const detail = (p: RosterPlayer) => (
    <div className="ros-detail">
      <p>{reason(p)}</p>
      <div className="ros-cols">
        <div>
          <h4>Best free agents for his spot <span className="muted">(as your roster is now)</span></h4>
          {protectedFromDrop(p) && p.options.length > 0 && <p className="muted small">For comparison only: he's worth more in a trade than as a drop.</p>}
          {!p.options.length && <p className="muted small">Not checked: he doesn't use a roster spot.</p>}
          {p.options.map((x) => (
            <div key={x.id} className="ros-alt">
              {person(x.id)}
              <div className="small"><strong className={x.gain > 0 ? "delta-up" : "delta-down"}>{signed(x.gain, 2)}</strong> categories a matchup<br /><Effects cats={x.cats} /></div>
            </div>
          ))}
        </div>
        <div>
          <h4>Similar free agents</h4>
          {!p.similar_free.length && <p className="muted small">Nobody close enough in style.</p>}
          {p.similar_free.map((x) => (
            <div key={x.id} className="ros-alt">
              {person(x.id)}
              <div className="small">{x.match.toFixed(2)} match{x.gain != null && <><br /><span className={x.gain > 0 ? "delta-up" : "delta-down"}>{signed(x.gain, 2)}</span> categories a matchup</>}</div>
            </div>
          ))}
        </div>
        <div>
          <h4>{canTrade ? "Similar players to trade for" : "Similar players on other teams"}</h4>
          {!p.similar_owned.length && <p className="muted small">Nobody close enough in style.</p>}
          {p.similar_owned.map((x) => {
            const o = who(x.id)!;
            return (
              <div key={x.id} className="ros-alt">
                {person(x.id, `${names.get(o.fantasy_team_id!) ?? "Another team"} · projected ${signed(o.value)}`)}
                <div className="small">{x.match.toFixed(2)} match{canTrade && <><br />
                  <button type="button" className="btn small-btn" onClick={() => onTrade(o.fantasy_team_id!, p.id, x.id)}>Try this trade</button></>}</div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );

  const listed = (ps: RosterPlayer[]) => ps.map((p) => name(p.id)).join(" and ");
  const blocking = data.players.filter((p) => p.why === "ir_over");
  const canGoToIr = data.players.filter((p) => p.why === "to_ir" && !data.moves.some((m) => m.drop === p.id) && data.stream?.drop !== p.id);
  const last = data.matchups[data.matchups.length - 1];
  const T = data.tested;
  return (
    <>
      <section className="card span-2" aria-labelledby="ros-moves">
        <div className="card-head">
          <h2 id="ros-moves">Moves to make</h2>
          {last && <span className="muted">judged on your next {data.matchups.length === 1 ? "matchup" : `${data.matchups.length} matchups`}, through {dayLabel(last.last_day)}</span>}
        </div>
        <p className="ros-dynasty">
          <strong>Judged for a dynasty league.</strong> Franchise players are never suggested as drops or streaming spots: the top {S.franchise_rank} by
          five-year value, and anyone at least {S.franchise_owned}% of ESPN leagues roster. Trade pieces, who have value beyond this season, are never
          streamed and only go in a swap that makes up for it.
        </p>
        {blocking.length > 0 && (
          <p><strong>First, move {listed(blocking)} off IR.</strong> No longer listed as out, so ESPN blocks every add until then. That takes {blocking.length > 1 ? "roster spots" : "a roster spot"}.</p>
        )}
        {canGoToIr.length > 0 && <p>You have an open IR slot, and {listed(canGoToIr)} {canGoToIr.length > 1 ? "are" : "is"} out: moving {canGoToIr.length > 1 ? "them" : "him"} there frees a roster spot without a drop.</p>}
        {!data.matchups.length && <p>No matchup to plan for right now (a bye, or the season is over for this team).</p>}
        {data.matchups.length > 0 && !data.moves.length && !data.stream && <p>None. No free agent improves your roster enough to be worth what you'd give up.</p>}
        {(data.moves.length > 0 || data.stream) && (
          <ol className="ros-moves">
            {data.moves.map((m) => (
              <li key={m.add}>
                <span className="muted">{dayLabel(m.date)}: </span>{m.drop == null ? "Fill the open roster spot with " : m.ir ? <>Move <strong>{name(m.drop)}</strong> (out) to your open IR slot, add </> : <>Drop <strong>{name(m.drop)}</strong>, add </>}<strong>{name(m.add)}</strong>
                {" "}<span className="delta-up">{signed(m.gain, 2)}</span> <span className="muted">categories a matchup{m.ir ? ", and nobody is dropped" : m.drop != null && (
                  m.future <= -0.05 ? `, giving up ${Math.abs(m.future).toFixed(1)} of future value`
                  : m.future >= 0.05 ? `, and ${signed(m.future)} future value` : ", for about the same future value")}</span>
              </li>
            ))}
            {data.stream && (
              <li>
                {data.stream.picks[0] && <span className="muted">From {dayLabel(data.stream.picks[0].date)}: </span>}Stream <strong>{name(data.stream.drop)}</strong>{data.stream.drop != null && "'s spot"}{data.stream.ir && " (move him to your open IR slot)"} <span className="delta-up">{signed(data.stream.gain, 2)}</span>{" "}
                <span className="muted">categories a matchup, for about {data.stream.adds} adds{data.stream.future <= -0.05 && `, giving up ${Math.abs(data.stream.future).toFixed(1)} of future value`}. First picks: </span>
                {data.stream.picks.filter((x, i, a) => i === 0 || a[i - 1].id !== x.id).slice(0, 3).map((x, i) => <span key={x.date}>{i > 0 && ", "}{name(x.id)} ({monthDay(x.date)})</span>)}
              </li>
            )}
          </ol>
        )}
        {data.odds && (
          <div className="table-scroll">
            <table className="table compact">
              <caption className="muted small">Your average chance to win each category</caption>
              <thead><tr><th scope="col" />{CATS.map((c) => <th key={c} scope="col" className="num">{c}</th>)}<th scope="col" className="num">Categories won</th></tr></thead>
              <tbody>
                <tr><th scope="row">As is</th>{CATS.map((c) => <td key={c} className="num">{pct(data.odds!.now[c])}</td>)}<td className="num"><strong>{data.odds.cats.toFixed(1)}</strong> of 9</td></tr>
                {data.moves.length > 0 && (
                  <tr>
                    <th scope="row">After swaps</th>
                    {CATS.map((c) => {
                      const d = data.odds!.after[c] - data.odds!.now[c];
                      return <td key={c} className={`num ${Math.abs(d) < SHOWN_EFFECT ? "" : d > 0 ? "delta-up" : "delta-down"}`}>{pct(data.odds!.after[c])}</td>;
                    })}
                    <td className="num"><strong>{data.odds.cats_after.toFixed(1)}</strong> of 9</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
        {T && <p className="muted small">{T.note}</p>}
      </section>

      <section className="card span-2" aria-labelledby="ros-h">
        <div className="card-head">
          <h2 id="ros-h">Your roster</h2>
          <span className="muted">select a player for the reason, pickups and lookalikes</span>
        </div>
        <div className="table-scroll">
          <table className="table compact ros-table">
            <thead>
              <tr>
                <th scope="col">Player</th><th scope="col">Tag</th>
                <th scope="col" className="num" title={`Rank by value over five seasons, this one included, among all rostered players and free agents who have played. The top ${S.franchise_rank} are franchise players, and so is anyone nearly every league rosters`}>Dynasty</th>
                {WINDOWS.map(([k, label, t]) => <th key={k} scope="col" className="num" title={t}>{label}</th>)}
                <th scope="col" className="num" title="Days he'd be in your best lineup, of his games in these matchups">Starts</th>
                <th scope="col" title="His replacement in the moves above, or the best free agent left once they are made">Best replacement</th>
              </tr>
            </thead>
            <tbody>
              {data.players.map((p) => {
                const on = open === p.id, x = who(p.id)!, best = p.best;
                return (
                  <Fragment key={p.id}>
                    <tr className={on ? "sim-subject" : ""}>
                      <th scope="row">
                        <button type="button" className="ros-open" aria-expanded={on} aria-controls={`ros-${p.id}`} onClick={() => setOpen(on ? null : p.id)}>
                          <span className="ros-caret" aria-hidden>{on ? "▾" : "▸"}</span>
                          <Headshot nbaId={x.nba_player_id} espnId={p.id} name={x.player_name} small />
                          <span>
                            <span>{x.player_name} <StatusPill s={x.injury_status} /></span>
                            <span className="muted small ros-sub">{x.nba_team ?? "–"} · {x.positions?.replace(/,/g, "/") || "–"} · {p.slot}</span>
                          </span>
                        </button>
                      </th>
                      <td><span className={`pill ${TAG_PILL[p.tag]}`}>{p.tag}</span></td>
                      <td className="num nowrap" title={`Future value ${p.future.toFixed(1)}: value above a free agent over the four seasons after this one${p.prospect ? ", with a minimum for prospects" : ""}`}>
                        {p.long_term_rank == null ? <span className="muted">–</span> : p.franchise ? <strong>#{p.long_term_rank}</strong> : `#${p.long_term_rank}`}
                        {(p.franchise || p.prospect || p.piece) && <span className="muted small ros-sub">{p.franchise ? "franchise" : p.prospect ? "prospect" : "trade piece"}</span>}
                      </td>
                      {WINDOWS.map(([k]) => cell(p, k))}
                      <td className="num nowrap">{p.tag === "Injured" ? "–" : `${p.starts} of ${p.games}`}</td>
                      <td className="small nowrap">{best ? <>{name(best.id)} <span className={protectedFromDrop(p) ? "muted" : best.gain > 0 ? "delta-up" : "delta-down"}>{signed(best.gain, 2)}</span></> : "–"}</td>
                    </tr>
                    {on && <tr id={`ros-${p.id}`}><td colSpan={10}>{detail(p)}</td></tr>}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          <strong>Scores</strong> add up nine category z-scores per game he plays: 0 is the average of the 156 best players, about −3 is
          freely available. Hover one for the categories. ▲▼: last 10 at least {S.slump} above or below his season. Moves come
          from the projections, which already allow for a hot or cold streak.
        </p>
        <p className="muted small">
          <strong>Dynasty</strong>: rank by value above a free agent over five seasons, aged forward. A move must gain {S.swap.toFixed(2)} categories a matchup, plus{" "}
          {(data.price ?? 0).toFixed(2)} for each point of value after this season it gives up. That price rises over the last ten matchups, when there's less time to earn it back.
          It allows for getting a dropped player back: in this league, about 4 in 10 aren't claimed by another team within four weeks. The average aging curve misses upside, so players{" "}
          {S.prospect_age} or younger, or with too few games to judge, count as prospects with a minimum value. A free agent's later value is capped, because past ones with a high
          number did no better than the rest. <strong>Trade piece</strong>: at least {S.trade_piece.toFixed(1)} points of value after this season.
        </p>
        <p className="muted small">
          <strong>Swap</strong>: part of the moves above. <strong>Stream</strong>: use his spot for a new free agent most days.{" "}
          <strong>Hold</strong>: a free agent helps now, but he's worth more than that later, so keep him or trade him{!canTrade && " this summer"}.{" "}
          <strong>Watch</strong>: slumping, or a free agent is slightly better. <strong>Keep</strong>: no better option, or he's a franchise player. Everything is as of the last data refresh{data.as_of ? ` (${monthDay(data.as_of.slice(0, 10))})` : ""}, so check ESPN for late injuries and
          whether a free agent is still there. The league allows one add a day, so moves are dated. Players on waivers aren't suggested.
        </p>
      </section>
    </>
  );
}
