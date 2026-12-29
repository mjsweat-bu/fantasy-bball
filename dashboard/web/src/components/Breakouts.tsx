// The Breakouts tab: free agents whose role may grow, how well each would fit your build and what he's worth beyond this
// season, then the best long-term free agents, whatever their next month looks like.
import { useMemo, useState } from "react";
import type { BreakoutResponse, Cat, LongTerm } from "../types";
import { CATS } from "../types";
import { monthDay, pct } from "../format";
import { fitVec } from "../trade";
import { replacementLevel, toggleCat } from "../zfit";
import { Headshot } from "./Headshot";
import { StatusPill } from "./StatusPill";

const z = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

interface Props {
  data: BreakoutResponse;
  cats: Cat[];
  onCats: (c: Cat[]) => void;
}

export function Breakouts({ data, cats, onCats }: Props) {
  const [sort, setSort] = useState<"chance" | "fit" | "long">("chance");
  const F = data.fit;
  const L = data.long_term;
  // Fit: his projected value in the build categories above a replacement-level player's (as on the Trade page)
  const repl = useMemo(() => (F ? replacementLevel(F.pool.map((v) => fitVec(v, cats)), F.pool_size) : 0), [F, cats]);
  const rows = data.players.map((p) => {
    const v = F?.players[p.espn_player_id];
    return { p, fit: v ? fitVec(v, cats) - repl : null, // nearly every low-usage player is "good" at TO, so it's only listed when it's in the build
      helps: v ? CATS.filter((c, i) => v[i] > 0 && (c !== "TO" || cats.includes("TO"))) : [] };
  });
  if (sort === "fit") rows.sort((a, b) => (b.fit ?? -Infinity) - (a.fit ?? -Infinity));
  const rank = (id: number) => L?.players[id]?.rank ?? Infinity;
  if (sort === "long") rows.sort((a, b) => (rank(a.p.espn_player_id) === rank(b.p.espn_player_id) ? 0 : rank(a.p.espn_player_id) - rank(b.p.espn_player_id)));
  const longTerm = (x: LongTerm | undefined) => (!x ? "–" : (
    <>
      {x.rank == null ? <span className="muted">none</span> : L && x.rank <= L.staple_rank ? <strong>#{x.rank}</strong> : `#${x.rank}`}
      {x.age != null && <div className="muted small">age {x.age}</div>}
    </>
  ));

  return (
    <>
    <section className="card span-2" aria-labelledby="breakout-h">
      <div className="card-head">
        <h2 id="breakout-h">Breakout watch</h2>
        <span className="muted">free agents{data.as_of && <> · as of {monthDay(data.as_of)}</>}</span>
      </div>
      {data.note && <p>No list right now: {data.note}.</p>}
      {!data.note && !rows.length && <p>No free agent to list.</p>}
      {rows.length > 0 && (
        <>
          <div className="map-controls">
            <div className="seg small-seg" role="group" aria-label="Sort by">
              {([["chance", "Best chance"], ["fit", "Best fit"], ["long", "Long-term value"]] as const).map(([k, label]) => (
                <button key={k} type="button" className={sort === k ? "on" : ""} aria-pressed={sort === k} disabled={(k === "fit" && !F) || (k === "long" && !L)}
                  onClick={() => setSort(k)}>{label}</button>
              ))}
            </div>
          </div>
          <div className="chips map-cats" role="group" aria-label="Categories you build for (shared with Team fit, the Player map and Trade)">
            <span className="muted small">Build:</span>
            {CATS.map((c) => (
              <button key={c} type="button" className={`chip ${cats.includes(c) ? "on" : ""}`} aria-pressed={cats.includes(c)}
                onClick={() => { const n = toggleCat(cats, c); if (n !== cats) onCats(n); }}>
                {cats.includes(c) ? "✓ " : ""}{c}
              </button>
            ))}
          </div>
          <div className="table-scroll">
            <table className="table compact">
              <thead>
                <tr>
                  <th scope="col">Player</th>
                  <th scope="col" className="num">Chance</th>
                  <th scope="col" className="num" title="Rank by value over five seasons among all players, and his age">Long term</th>
                  <th scope="col" className="num">Fit</th>
                  <th scope="col">Helps with</th>
                  <th scope="col" className="num">Minutes: season → last 5</th>
                  <th scope="col" className="num">Value: season → last 5</th>
                  <th scope="col">Teammates out</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(({ p, fit, helps }) => (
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
                    <td className="num nowrap">{longTerm(L?.players[p.espn_player_id])}</td>
                    <td className={`num ${fit == null ? "muted" : fit > 0 ? "delta-up" : "delta-down"}`}>{fit == null ? "–" : z(fit)}</td>
                    <td className="small">
                      {helps.length ? helps.map((c, i) => (
                        <span key={c}>{i > 0 && ", "}{cats.includes(c) ? <strong>{c}</strong> : <span className="muted">{c}</span>}</span>
                      )) : "–"}
                    </td>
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
            average and is worth a roster spot in nine categories. It doesn't depend on your build. Most won't: in three past seasons{" "}
            {pct(data.tested.grew)} of each week's top {data.top} did, against {pct(data.tested.last5)} for the best last-5 lines (which did
            better in one of the three) and {pct(data.tested.random)} for a random free agent.
          </p>
          <p className="muted small">
            <strong>Long term</strong> is his rank by value over five seasons, the same number as on Roster. It isn't part of the chance: young players
            on past lists didn't break out more often.{data.tested.lasting && <> But they stayed useful longer. Two seasons later,{" "}
            {data.tested.lasting.map((g, i, a) => <span key={g.ages}>{i > 0 && (i === a.length - 1 ? " and " : ", ")}{pct(g.share)} of those {g.ages}</span>)} were among the
            156 best players.</>} So between similar chances, take the younger player, and check Roster for who you can spare: most of these
            players won't break out, so none of them is worth a staple.
          </p>
          <p className="muted small">
            <strong>Fit</strong> is his projected per-game value in your build categories, above (+) or below (−) a replacement-level
            player. {F ? "The projection can lag behind a role that is changing, and fit hasn't been tested, so use it to choose between similar chances."
              : "It needs the model's projections, which aren't available right now."}{" "}
            <strong>Helps with</strong>: categories where he's projected above the average rostered player; your build in bold, TO only if you build for it. Teammates out
            are context, not part of the chance.
          </p>
        </>
      )}
    </section>
    {L && L.stash.length > 0 && (
      <section className="card span-2" aria-labelledby="stash-h">
        <div className="card-head">
          <h2 id="stash-h">Long-term pickups</h2>
          <span className="muted">free agents with the most value over five seasons</span>
        </div>
        <div className="table-scroll">
          <table className="table compact">
            <thead>
              <tr>
                <th scope="col">Player</th>
                <th scope="col" className="num">Age</th>
                <th scope="col" className="num" title="By value above a free agent over five seasons, among all players">Five-year rank</th>
                <th scope="col" className="num" title="Value above a free agent over the four seasons after this one">Value after this season</th>
              </tr>
            </thead>
            <tbody>
              {L.stash.map((p) => (
                <tr key={p.espn_player_id}>
                  <th scope="row">
                    <div className="sim-who">
                      <Headshot nbaId={p.nba_player_id} espnId={p.espn_player_id} name={p.player_name} small />
                      <div>
                        <div>{p.player_name} <StatusPill s={p.injury_status} /></div>
                        <div className="muted small">{p.nba_team} · {p.positions?.replace(/,/g, "/") || "–"}</div>
                      </div>
                    </div>
                  </th>
                  <td className="num">{p.age ?? "–"}</td>
                  <td className="num">{p.rank != null && p.rank <= L.staple_rank ? <strong>#{p.rank}</strong> : `#${p.rank}`}</td>
                  <td className="num">{p.future.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          For an open spot or a rebuild: they may not help you this month. A rank in bold is inside the top {L.staple_rank}, where Roster stops suggesting
          a player as a drop. The value ages today's production along an average curve, so a hot start or a small sample can put a player too high.
        </p>
      </section>
    )}
    </>
  );
}
