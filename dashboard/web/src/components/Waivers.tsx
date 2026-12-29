import type { WaiverResponse } from "../types";
import { pct, pts } from "../format";

interface Props {
  week: number;
  data: WaiverResponse | null;
  loading: boolean;
  error: string | null;
  onLoad: () => void;
  precomputed?: boolean;                     // static site: the search already ran at the last update
}

export function Waivers({ week, data, loading, error, onLoad, precomputed = false }: Props) {
  return (
    <section className="card" aria-labelledby="waivers-h">
      <div className="card-head">
        <h2 id="waivers-h">Waiver wire · week {week}</h2>
        {!(precomputed && data) && (
          <button className="btn" onClick={onLoad} disabled={loading}>
            {loading ? (precomputed ? "Loading…" : "Searching free agents…") : data ? "Search again" : precomputed ? "Show pickups" : "Find pickups"}
          </button>
        )}
      </div>
      {!data && !loading && !error && (
        <p className="muted small">
          Tries the most promising free agents in place of your most replaceable players (never a staple) on every day an add could happen,
          and ranks the swaps by how much they raise P(win week).{" "}
          {precomputed ? "Searched at the last update; free agents may have been claimed since." : "Takes about 20 seconds."}
        </p>
      )}
      {error && <p className="error">{error}</p>}
      {data?.reason && <p className="muted">{data.reason}</p>}
      {data && !data.reason && data.pickups.length === 0 && (
        <p className="muted">No pickup helps enough this week to be worth the player you'd drop.</p>
      )}
      {data && data.pickups.length > 0 && (
        <>
          <div className="table-scroll">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Add</th>
                  <th scope="col">Drop</th>
                  <th scope="col">When</th>
                  <th scope="col" className="num">P(win week)</th>
                  <th scope="col" className="num">Games</th>
                  <th scope="col">Helps</th>
                </tr>
              </thead>
              <tbody>
                {data.pickups.map((x) => (
                  <tr key={`${x.add}|${x.drop}`}>
                    <th scope="row">
                      {x.add} <span className="muted small">{x.add_team}{x.add_tag ? ` · ${x.add_tag}` : ""}</span>
                    </th>
                    <td>
                      {x.drop}
                      {x.drop_games_lost > 0 && (
                        <div className="muted small">loses {x.drop_games_lost} game{x.drop_games_lost === 1 ? "" : "s"}</div>
                      )}
                      {x.future != null && Math.abs(x.future) >= 0.05 && (
                        <div className="muted small">{x.future < 0 ? `gives up ${Math.abs(x.future).toFixed(1)} of future value` : `+${x.future.toFixed(1)} future value`}</div>
                      )}
                    </td>
                    <td className="nowrap">
                      {x.when}
                      {x.by && <div className="muted small">or by {x.by}</div>}
                    </td>
                    <td className="num nowrap">
                      {pct(x.win)} <span className="delta-up">({pts(x.d_win, 0)})</span>
                    </td>
                    <td className="num">{x.games_left}</td>
                    <td className="small">{x.helps.join(", ") || "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            As the roster stands: {pct(data.roster_win)}. {data.acq_note} Staples are never offered as drops,
            and dropping someone with value beyond this season has to win you more this week. Roster shows both for your whole team.
          </p>
        </>
      )}
    </section>
  );
}
