import type { LineupResponse } from "../types";
import { catValue, pct } from "../format";

function verdict(p: number) {
  if (p >= 0.75) return { icon: "▲", text: "Likely win", cls: "v-win" };
  if (p <= 0.25) return { icon: "▼", text: "Likely loss", cls: "v-loss" };
  return { icon: "◆", text: "Swing", cls: "v-swing" };
}

/** P(win category) as horizontal bars with the 50% line; every value is labeled, so no tooltip gating. */
export function CategoryOdds({ data }: { data: LineupResponse }) {
  const swing = data.categories.filter((c) => c.p_win > 0.25 && c.p_win < 0.75).map((c) => c.cat);
  return (
    <section className="card" aria-labelledby="cats-h">
      <div className="card-head">
        <h2 id="cats-h">Category odds</h2>
        <span className="muted">projected week totals, recommended lineup</span>
      </div>
      <p className="small">
        {swing.length ? (
          <>
            <strong>{swing.join(", ")}</strong> decide{swing.length === 1 ? "s" : ""} this week. Play for those; ignore
            the decided ones.
          </>
        ) : (
          "Every category is close to decided: lineup choices barely move this week."
        )}
      </p>
      <table className="cat-table">
        <thead>
          <tr>
            <th scope="col">Cat</th>
            <th scope="col" className="num">You</th>
            <th scope="col" className="num">Opp</th>
            <th scope="col" className="bar-col">P(win)</th>
            <th scope="col">Outlook</th>
          </tr>
        </thead>
        <tbody>
          {data.categories.map((c) => {
            const v = verdict(c.p_win);
            return (
              <tr key={c.cat} title={`${c.cat}: you ${catValue(c.cat, c.me, true)}, opponent ${catValue(c.cat, c.opp, true)}, ${pct(c.p_win, 1)} to win`}>
                <th scope="row">{c.cat}</th>
                <td className="num">{catValue(c.cat, c.me, true)}</td>
                <td className="num muted">{catValue(c.cat, c.opp, true)}</td>
                <td className="bar-col">
                  <div className="hbar" role="img" aria-label={`${pct(c.p_win)} chance to win ${c.cat}`}>
                    <div className="hbar-fill" style={{ width: `${Math.max(c.p_win * 100, 0.5)}%` }} />
                    <div className="hbar-mid" />
                  </div>
                  <span className="hbar-label">{pct(c.p_win)}</span>
                </td>
                <td className={`verdict ${v.cls}`} title={v.text}>
                  <span aria-hidden>{v.icon}</span> <span className="v-text">{v.text}</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {data.matchup.score && (
        <p className="muted small">
          Score so far this week: {data.matchup.score.w}-{data.matchup.score.l}-{data.matchup.score.t} (categories)
        </p>
      )}
    </section>
  );
}
