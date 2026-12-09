import type { LineupResponse } from "../types";
import { pct, pts } from "../format";

const LABELS: Record<string, string> = {
  RECOMMENDED: "Recommended",
  "best 9-cat (z9) lineup": "Best on paper (9-cat value)",
  "as currently set on ESPN": "As set on ESPN now",
  "start nobody": "Start nobody",
};

export function Compared({ data }: { data: LineupResponse }) {
  return (
    <section className="card" aria-labelledby="cmp-h">
      <div className="card-head">
        <h2 id="cmp-h">Lineups compared</h2>
        <span className="muted">same simulated weeks, ±1 standard error</span>
      </div>
      <div className="table-scroll">
          <table className="table">
        <thead>
          <tr>
            <th scope="col">Lineup</th>
            <th scope="col" className="num">Starters</th>
            <th scope="col" className="num">P(win week)</th>
            <th scope="col" className="num">vs rec.</th>
            <th scope="col" className="num">Exp. cats</th>
          </tr>
        </thead>
        <tbody>
          {data.compared.map((c) => (
            <tr key={c.label} title={c.names.join(", ") || "nobody"}>
              <th scope="row">{LABELS[c.label] ?? c.label}</th>
              <td className="num">{c.starters}</td>
              <td className="num">{pct(c.p_win, 1)}</td>
              <td className="num">{c.label === "RECOMMENDED" ? "" : `${pts(c.diff)} ± ${(100 * c.se).toFixed(1)}`}</td>
              <td className="num">{c.exp_cats.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
          </div>
    </section>
  );
}
