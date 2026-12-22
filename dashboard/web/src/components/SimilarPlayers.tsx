// Similar players (Trade page): pick a player, see who gives you the same category shape, and put a cheaper one in
// the trade. The matches come with /api/trade-values (`similar`, analysis/similar_players.py), so this works on the
// static site too.
import { useMemo, useState } from "react";
import type { TradePlayer, TradeValuesResponse } from "../types";
import { CATS } from "../types";
import { Headshot } from "./Headshot";
import { StatusPill } from "./StatusPill";

const SHOWN = 8;
const CHEAPER = 25;            // "cheaper": at least this many places lower by projected value
const UNDRAFTED_ADP = 139;     // ESPN parks undrafted players at about 140
const BAR_MAX = 3;             // z where a bar is full

/** One category's z as a bar from the middle line: blue right = helps, red left = hurts. */
function ZCell({ z, name, cat }: { z: number; name: string; cat: string }) {
  const w = Math.min(Math.abs(z) / BAR_MAX, 1) * 50;
  return (
    <td className="num sim-cell" title={`${name} ${cat}: z ${z.toFixed(2)}`}>
      {z >= 0 ? "+" : "−"}{Math.abs(z).toFixed(1)}
      <span className="sim-track" aria-hidden="true">
        <span className={z >= 0 ? "sim-pos" : "sim-neg"} style={{ width: `${w}%`, [z >= 0 ? "left" : "right"]: "50%" }} />
      </span>
    </td>
  );
}

interface Props {
  tv: TradeValuesResponse;
  team: number;
  names: Map<number, string>;
  /** A player in the trade to start from, until one is picked here. */
  start: number | null;
  onTry: (subject: TradePlayer, p: TradePlayer) => void;
}

export function SimilarPlayers({ tv, team, names, start, onTry }: Props) {
  const S = tv.similar;
  const byId = useMemo(() => new Map(tv.players.map((p) => [p.espn_player_id, p])), [tv]);
  const options = useMemo(
    () => tv.players.filter((p) => S?.players[p.espn_player_id])
      .sort((a, b) => S!.players[a.espn_player_id].rank - S!.players[b.espn_player_id].rank),
    [tv, S],
  );
  const [picked, setPicked] = useState<number | null>(null);
  const [cheaper, setCheaper] = useState(true);
  const id = picked ?? start;
  const subject = id != null ? byId.get(id) : undefined;
  const prof = id != null ? S?.players[id] : undefined;

  const all = (prof?.like ?? []).flatMap(([pid, match]) => {
    const p = byId.get(pid);
    const s = S?.players[pid];
    return p && s ? [{ p, s, match }] : [];
  });
  const rows = all.filter((r) => !cheaper || r.s.rank >= prof!.rank + CHEAPER).slice(0, SHOWN);
  const nearest = prof?.nearest ? byId.get(prof.nearest[0]) : undefined;
  const owner = (p: TradePlayer) => (p.fantasy_team_id == null ? "Free agent" : p.fantasy_team_id === team ? "Your team" : names.get(p.fantasy_team_id) ?? `Team ${p.fantasy_team_id}`);
  const adp = (p: TradePlayer) => (p.adp == null || p.adp >= UNDRAFTED_ADP ? "–" : p.adp.toFixed(0));

  const row = (p: TradePlayer, s: { rank: number; z: number[] }, match: number | null) => (
    <tr key={p.espn_player_id} className={match == null ? "sim-subject" : ""}>
      <th scope="row">
        <div className="sim-who">
          <Headshot key={p.espn_player_id} nbaId={p.nba_player_id} espnId={p.espn_player_id} name={p.player_name} small />
          <div>
            <div>{p.player_name} <StatusPill s={p.injury_status} /></div>
            <div className="muted small">{p.positions.join("/") || "–"} · {owner(p)}</div>
          </div>
        </div>
      </th>
      <td className="num">{match == null ? "" : <strong>{match.toFixed(2)}</strong>}</td>
      <td className="num">{s.rank}</td>
      <td className="num">{adp(p)}</td>
      {CATS.map((c) => <ZCell key={c} z={s.z[tv.cats.indexOf(c)]} name={p.player_name} cat={c} />)}
      <td>
        {match != null && subject && p.fantasy_team_id != null && p.fantasy_team_id !== team && (
          <button type="button" className="btn small-btn" onClick={() => { setPicked(subject.espn_player_id); onTry(subject, p); }}>Try this trade</button>
        )}
      </td>
    </tr>
  );

  return (
    <section className="card span-2" aria-labelledby="similar-h">
      <div className="card-head">
        <h2 id="similar-h">Similar players</h2>
        <span className="muted">same strengths and weaknesses, often at a lower price</span>
      </div>
      {!options.length ? (
        <p className="muted small">Needs the model's projections, which aren't available right now{S?.note ? `: ${S.note}` : ""}.</p>
      ) : (
        <>
          <div className="map-controls">
            <label className="team-pick">
              <span className="muted small">Players like</span>
              <select value={subject && prof ? subject.espn_player_id : ""} aria-label="Find players similar to"
                onChange={(e) => setPicked(e.target.value ? Number(e.target.value) : null)}>
                <option value="">Pick a player…</option>
                {options.map((p) => <option key={p.espn_player_id} value={p.espn_player_id}>{p.player_name} (#{S!.players[p.espn_player_id].rank}, {owner(p)})</option>)}
              </select>
            </label>
            <div className="seg small-seg" role="group" aria-label="Which matches to show">
              {([[true, "Cheaper only"], [false, "Any value"]] as const).map(([k, label]) => (
                <button key={label} type="button" className={cheaper === k ? "on" : ""} aria-pressed={cheaper === k} onClick={() => setCheaper(k)}>{label}</button>
              ))}
            </div>
          </div>
          {!subject && <p className="muted small">Pick a player you want but can't get, or add one to the trade above.</p>}
          {subject && !prof && <p className="muted small">{subject.player_name} has no projection to compare (out long term, or under 15 projected minutes).</p>}
          {subject && prof && (
            <>
              <div className="table-scroll">
                <table className="table compact">
                  <thead>
                    <tr>
                      <th scope="col">Player</th><th scope="col" className="num">Match</th><th scope="col" className="num">Rank</th><th scope="col" className="num">ADP</th>
                      {CATS.map((c) => <th key={c} scope="col" className="num">{c}</th>)}
                      <th scope="col" aria-label="Action" />
                    </tr>
                  </thead>
                  <tbody>
                    {row(subject, prof, null)}
                    {rows.map((r) => row(r.p, r.s, r.match))}
                  </tbody>
                </table>
              </div>
              {!rows.length && (
                <p role="status">
                  {all.length
                    ? <>No close match {CHEAPER}+ places cheaper. "Any value" shows {all.length}.</>
                    : <>No close match for {subject.player_name}.{nearest && <> The nearest is {nearest.player_name} at {prof.nearest![1].toFixed(2)}; under {S!.min_match} the shapes differ too much to call them alike.</>}</>}
                </p>
              )}
              <p className="muted small">
                <strong>Match</strong> compares the shape of the nine category z-scores, not their size: 1.00 is the same strengths
                and weaknesses. <strong>Rank</strong> is projected 9-category value per game he plays; "cheaper" means {CHEAPER}+ places lower.
                A cheaper lookalike is worth less overall, so ask for something more with him. TO: + means fewer.
              </p>
            </>
          )}
        </>
      )}
    </section>
  );
}
