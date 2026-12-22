import type { LineupResponse } from "../types";
import { CATS } from "../types";
import { catValue, tipTime } from "../format";
import { StatusPill } from "./LineupCard";

const CHOICES = [0, 0.2, 0.5, 0.65, 0.9, 1];   // fbb.league.PLAY_PROB's levels

interface Props {
  data: LineupResponse;
  pending: Record<string, number>;           // what-if edits not yet simulated
  applied: Record<string, number>;           // what-ifs in the current result
  onChange: (name: string, p: number | null) => void;
  onApply: () => void;
  onReset: () => void;
  busy: boolean;
  live?: boolean;                            // false on the static site: no re-runs, so no what-ifs
}

/** Everyone with a game that day: projection, recommendation, and a what-if chance of playing. */
export function PlayersTable({ data, pending, applied, onChange, onApply, onReset, busy, live = true }: Props) {
  const players = [...data.players].sort(
    (a, b) => Number(!!b.start) - Number(!!a.start) || b.z9 - a.z9,
  );
  const dirty = JSON.stringify(pending) !== JSON.stringify(applied);
  const nEdits = Object.keys(pending).length;

  return (
    <section className="card" aria-labelledby="players-h">
      <div className="card-head">
        <h2 id="players-h">Players with a game</h2>
        <span className="muted">
          projected per game · {data.proj_source?.used === "model"
            ? `model v${data.proj_source.version}`
            : "season, last 15 days and ESPN projection blended"}
        </span>
      </div>
      {!live ? (
        <p className="small muted">
          "Plays" is the chance he plays each game, from ESPN's injury tag at the last update. Recheck day-to-day players before
          tip-off; what-if re-runs need the live app.
        </p>
      ) : (
      <div className="whatif">
        <span className="small">
          <strong>What if?</strong> Change a player's chance of playing (news newer than ESPN's injury tag), then re-run.
        </span>
        <span className="whatif-actions">
          {nEdits > 0 && (
            <button className="btn ghost" onClick={onReset} disabled={busy}>
              Reset
            </button>
          )}
          <button className="btn primary" onClick={onApply} disabled={!dirty || busy}>
            {busy ? "Simulating…" : dirty ? `Re-run with ${nEdits} change${nEdits === 1 ? "" : "s"}` : "Re-run"}
          </button>
        </span>
      </div>
      )}
      <div className="table-scroll">
        <table className="table players">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col">Game</th>
              <th scope="col">ESPN</th>
              <th scope="col">Rec.</th>
              <th scope="col">Plays</th>
              {CATS.map((c) => (
                <th key={c} scope="col" className="num">{c}</th>
              ))}
              <th scope="col" className="num" title="9-category value vs the top 156 rostered players">z9</th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => {
              const value = pending[p.name] ?? p.p_play;
              const edited = p.name in pending;
              return (
                <tr key={p.name} className={p.start ? "is-start" : ""}>
                  <th scope="row">
                    <span className="pname">{p.name}</span> <StatusPill status={p.status} />
                    <div className="muted small">{p.pos.join("/")}</div>
                  </th>
                  <td className="nowrap">
                    {p.game.home ? "vs" : "@"} {p.game.opp}
                    <div className="muted small">{tipTime(p.game.tip)}</div>
                  </td>
                  <td>{p.now}</td>
                  <td className="nowrap">
                    {p.start ? <strong>{p.start}</strong> : <span className="muted">bench</span>}
                    {p.tossup && <div className="small tag-toss-text">toss-up</div>}
                  </td>
                  <td>
                    {!live ? <span className="num">{Math.round(p.p_play * 100)}%</span> : (
                    <select
                      aria-label={`Chance ${p.name} plays`}
                      className={edited ? "edited" : ""}
                      value={String(value)}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        onChange(p.name, Math.abs(v - p.p_play) < 1e-9 && !(p.name in applied) ? null : v);
                      }}
                    >
                      {[...new Set([...CHOICES, p.p_play, value])].sort((a, b) => a - b).map((c) => (
                        <option key={c} value={String(c)}>
                          {Math.round(c * 100)}%
                        </option>
                      ))}
                    </select>
                    )}
                  </td>
                  {CATS.map((c) => (
                    <td key={c} className="num">
                      {catValue(c, p.line[c])}
                    </td>
                  ))}
                  <td className="num">{p.z9.toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
