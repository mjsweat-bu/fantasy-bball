import type { Cat, LineupPlayer, LineupResponse } from "../types";
import { catShifts, type CatShift } from "../catShift";
import { STATUS_SHORT, dayLabel, pct, projLabel, pts, tipTime } from "../format";

function Tag({ kind }: { kind: "lock" | "tossup" }) {
  return kind === "lock" ? (
    <span className="tag tag-lock" title="Starts in every lineup that's statistically tied with the best">
      ● Lock
    </span>
  ) : (
    <span className="tag tag-toss" title="Starts in some of the tied lineups: a coin flip, use your judgment">
      ◐ Toss-up
    </span>
  );
}

/** Category names in green (helped) or red (hurt), each with its change in P(win category). */
function Shifts({ gains, costs }: { gains: CatShift[]; costs: CatShift[] }) {
  if (!gains.length && !costs.length) return <span className="muted">no category moves 1+ pt</span>;
  const one = (x: CatShift, up: boolean) => (
    <span key={x.cat} className={up ? "shift-up" : "shift-down"} title={`${x.cat}: ${pts(x.d)} pts chance to win it`}>
      {x.cat} <span className="shift-d">{pts(x.d, 0)}</span>
    </span>
  );
  return (
    <span className="shifts">
      {gains.map((x) => one(x, true))}
      {costs.map((x) => one(x, false))}
    </span>
  );
}

/** Why a starter starts: the best lineup with him vs. the best one without him (same simulated draws). */
function WhyStart({ p }: { p: LineupPlayer }) {
  if (!p.cats_with || !p.cats_without) return null;
  const alt = p.if_out.length ? p.if_out.join(", ") : "an empty slot";
  return (
    <span className="slot-why">
      <span className="muted">Instead of {alt}: </span>
      <strong>{pts(p.p_win_with - p.p_win_without)}</strong>
      <span className="muted"> pts to win the week · </span>
      <Shifts {...catShifts(p.cats_with, p.cats_without, 0.01)} />
    </span>
  );
}

/** Why a bench player sits: the best lineup that starts him vs. the recommended one. */
function WhySit({ p }: { p: LineupPlayer }) {
  if (!p.cats_with || !p.cats_without) return null;
  const over = p.would_bench?.length ? ` instead of ${p.would_bench.join(", ")}` : "";
  return (
    <>
      <span className="muted"> · starting him{over}: </span>
      <strong>{pts(p.p_win_with - p.p_win_without)}</strong>
      <span className="muted"> pts · </span>
      <Shifts {...catShifts(p.cats_with, p.cats_without, 0.01)} />
    </>
  );
}

export function StatusPill({ status }: { status: string | null }) {
  const s = STATUS_SHORT[status ?? "ACTIVE"] ?? status;
  if (!s) return null;
  const sev = s === "OUT" || s === "IR" || s === "SUSP" ? "critical" : "warning";
  return (
    <span className={`pill pill-${sev}`} title={status ?? ""}>
      {sev === "critical" ? "✕" : "!"} {s}
    </span>
  );
}

export function LineupCard({ data }: { data: LineupResponse }) {
  const byName = Object.fromEntries(data.players.map((p) => [p.name, p]));
  const bench = data.players.filter((p) => !p.start);
  const gain = data.current_p_win == null ? null : data.recommended.p_win - data.current_p_win;
  const openSlots = 7 - data.recommended.lineup.length;

  // what this lineup plays for: per-category odds vs. the ESPN lineup, or vs. starting nobody when they match
  const rec = Object.fromEntries(data.categories.map((c) => [c.cat, c.p_win])) as Record<Cat, number>;
  const espn = data.compared.find((c) => c.label === "as currently set on ESPN");
  const nobody = data.compared.find((c) => c.label === "start nobody");
  const differs = espn != null && Math.abs(espn.diff) >= 0.005;
  const base = differs ? espn : nobody;
  const shift = base ? catShifts(rec, base.per_cat) : null;

  return (
    <section className="card lineup-card" aria-labelledby="lineup-h">
      <div className="card-head">
        <h2 id="lineup-h">Start on {dayLabel(data.date)}</h2>
        <span className="muted">
          {data.sims.toLocaleString()} simulated weeks · {tipTime(data.generated_at)}
        </span>
      </div>
      {data.proj_source && (
        <p
          className="small muted"
          title={
            data.blend_players?.length
              ? `${data.proj_source.note}. No model line, blend used for: ${data.blend_players.join(", ")}`
              : data.proj_source.note
          }
        >
          {projLabel(data.proj_source)}
        </p>
      )}

      <div className="hero">
        <div>
          <div className="hero-label">Chance to win week {data.matchup.period}</div>
          <div className="hero-value">{pct(data.recommended.p_win)}</div>
          <div className="muted">
            {data.recommended.exp_cats.toFixed(1)} of 9 categories expected
          </div>
        </div>
        {gain != null && (
          <div className="hero-side">
            {Math.abs(gain) < 0.005 ? (
              <span>Your ESPN lineup for this day is already the best one.</span>
            ) : (
              <span>
                <strong>{pts(gain)} pts</strong> vs. your lineup as set on ESPN ({pct(data.current_p_win)})
              </span>
            )}
          </div>
        )}
      </div>

      {(data.moves.start.length > 0 || data.moves.bench.length > 0) && (
        <div className="moves" role="note">
          <strong>Moves on ESPN</strong>
          {data.moves.start.length > 0 && (
            <div>
              <span className="move-in">▲ Start</span> {data.moves.start.join(", ")}
            </div>
          )}
          {data.moves.bench.length > 0 && (
            <div>
              <span className="move-out">▼ Bench</span> {data.moves.bench.join(", ")}
            </div>
          )}
        </div>
      )}

      {shift && (
        <p className="playing-for small">
          <strong>Playing for</strong>{" "}
          <span className="muted">({differs ? "vs. your ESPN lineup" : "what today's starters add"}): </span>
          {shift.gains.length || shift.costs.length ? (
            <Shifts {...shift} />
          ) : (
            <span className="muted">no category moves 2+ pts: today's games barely change the week</span>
          )}
        </p>
      )}

      <ol className="slots">
        {data.recommended.lineup.map(({ slot, name }, i) => {
          const p = byName[name];
          return (
            <li key={`${slot}-${i}`} className="slot-row">
              <span className="slot">{slot}</span>
              <span className="slot-name">
                {name} <StatusPill status={p?.status ?? null} />
              </span>
              <span className="muted slot-game">
                {p && `${tipTime(p.game.tip)} ${p.game.home ? "vs" : "@"} ${p.game.opp}`}
              </span>
              <span className="slot-tag">{p && <Tag kind={p.lock ? "lock" : "tossup"} />}</span>
              {p && <WhyStart p={p} />}
            </li>
          );
        })}
        {Array.from({ length: openSlots }, (_, i) => (
          <li key={`open-${i}`} className="slot-row slot-open">
            <span className="slot">—</span>
            <span className="muted">Open slot: nobody left with a game who fits</span>
          </li>
        ))}
      </ol>

      {bench.length > 0 && (
        <div className="bench small">
          <span className="muted">Bench (has a game):</span>
          <ul className="bench-list">
            {bench.map((p) => (
              <li key={p.name}>
                {p.name}
                {p.tossup && <span className="muted"> (toss-up)</span>}
                <WhySit p={p} />
              </li>
            ))}
          </ul>
        </div>
      )}
      {data.not_counted.length > 0 && (
        <p className="muted small">Not counted (OUT / IR): {data.not_counted.join(", ")}</p>
      )}
      {data.no_game.length > 0 && <p className="muted small">No game: {data.no_game.join(", ")}</p>}
      {data.unknown_avail.length > 0 && (
        <p className="small warn-text">Not on either roster (what-if ignored): {data.unknown_avail.join(", ")}</p>
      )}
    </section>
  );
}
