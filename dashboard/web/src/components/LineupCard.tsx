import type { LineupResponse } from "../types";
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
        <p className="bench">
          <span className="muted">Bench (has a game): </span>
          {bench.map((p, i) => (
            <span key={p.name}>
              {i > 0 && ", "}
              {p.name}
              {p.tossup && <span className="muted"> (toss-up)</span>}
            </span>
          ))}
        </p>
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
