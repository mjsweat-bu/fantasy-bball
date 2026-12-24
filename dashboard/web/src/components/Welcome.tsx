// Welcome (?view=welcome): what the models do, where they're used and how they're checked, in plain language.
// Written for people who don't know statistics: no metric names here, those live on Model health.
import type { View } from "../api";
import { PILL, type ModelKey, type ModelState } from "../modelStatus";
import { visits } from "../visits";

interface ModelCard {
  key: ModelKey;
  name: string;
  question: string;
  does: string;
  uses: string;
  proof: [string, string];              // the number, what it means
  limit: string;
  go: [View, string][];
}

const MODELS: ModelCard[] = [
  {
    key: "projections",
    name: "Player projections",
    question: "What will each player do in his next games?",
    does: "Estimates whether a player will play, for how many minutes, and his points, rebounds and other stats.",
    uses: "Start/sit plays out your week thousands of times with these numbers and suggests the lineup that wins most often. Its pickup ideas use them too. Roster uses them to tag each of your players keep, watch, swap or stream.",
    proof: ["5% less error", "than the averages-based formula it replaced, tested on a full season it had never seen."],
    limit: "It can't foresee a surprise injury or a coach's decision.",
    go: [["start", "Open Start/sit"], ["roster", "Open Roster"]],
  },
  {
    key: "breakouts",
    name: "Breakout alerts",
    question: "Which free agents may be about to get a bigger role?",
    does: "Compares a player's last five games with the rest of his season to spot minutes and production on the rise.",
    uses: "Breakouts lists the 10 best candidates for the next four weeks, so you can pick one up early.",
    proof: ["About 1 in 6", "players listed broke out in past seasons. Just picking the hottest players: about 1 in 8. Picking at random: about 1 in 27."],
    limit: "Most names on the list won't break out. Treat it as a list to watch.",
    go: [["breakouts", "Open Breakouts"]],
  },
  {
    key: "similar",
    name: "Similar players",
    question: "Who gives me the same strengths as a star, for less?",
    does: "Matches players with the same mix of strengths and weaknesses, even if one is a much bigger name.",
    uses: "Trade shows cheaper lookalikes for a player you want but can't afford. Roster shows lookalikes for each of your own players.",
    proof: ["54 for 54", "weekly checks on past seasons where, on average, its picks resembled the star more than others at his position did."],
    limit: "Similar style, not equal value: a lookalike usually produces less.",
    go: [["trade", "Open Trade"]],
  },
];

const STEPS: [string, string][] = [
  ["Predict", "Each model makes its call using only what was known before the games."],
  ["Compare", "Once the games are over, we check the call against what really happened."],
  ["Flag", "If a model keeps falling short, a “Check” warning goes up here and on Model health."],
];

const CHECKS: { name: string; test: string; when: string; flag: string }[] = [
  { name: "Player projections", test: "Is it still closer to the real results than the old formula?", when: "Every fantasy week",
    flag: "It loses to the old formula two full weeks in a row" },
  { name: "Breakout alerts", test: "Did as many listed players break out as the model expected?", when: "One list a week, four weeks later",
    flag: "Fewer than half the expected breakouts, once 8 lists are graded" },
  { name: "Similar players", test: "Did the lookalikes still resemble the star in their next games?", when: "One check a week, four weeks later",
    flag: "Two checks in a row, the match is weaker than in any past season or no better than picking by position" },
];

const MEANING: [keyof typeof PILL, string][] = [
  ["ok", "Doing its job in recent games."],
  ["early", "Not enough finished games to judge yet. Normal for a new model."],
  ["check", "Falling short. Lean on it less until it's been reviewed."],
  ["none", "No results to check right now."],
];

/** What the visit counter records. */
function VisitNote() {
  return (
    <section className="card span-2" aria-labelledby="wel-visits">
      <div className="card-head"><h2 id="wel-visits">This site counts visits</h2></div>
      <p>
        To see which pages are useful, the site records which tabs are opened each day, and whether one was read for 10 seconds or more,
        under a random ID saved in your browser. It doesn't record your name, your team or what you tap. Only the site's owner looks at the counts.
      </p>
      <p>Sometimes the site compares two versions of a page to see which works better, so it may look a little different from one day to the next.
        It then also records which version you saw.</p>
      {visits.isOff() && <p className="muted small">This browser isn't being counted.</p>}
    </section>
  );
}

/** states: null while the live checks load; failed: they couldn't be loaded. */
export function Welcome({ states, failed, onGo }: {
  states: Record<ModelKey, ModelState | null>; failed: Record<ModelKey, boolean>; onGo: (v: View) => void;
}) {
  const pill = (k: ModelKey) => {
    const s = states[k];
    if (!s) return <span className="pill pill-quiet">{failed[k] ? "Status unavailable" : "Checking…"}</span>;
    return <span className={`pill ${PILL[s.status][1]}`}>{PILL[s.status][0]}</span>;
  };
  return (
    <>
      <section className="card span-2 wel-intro">
        <h2>Better decisions for your weekly matchup</h2>
        <p>
          Three models study NBA games and turn them into advice: who to start, who to pick up and who to trade for.
          A model is a computer program that finds patterns in past games and uses them to make an educated guess about the next ones.
        </p>
        <p><strong>You stay in charge.</strong> The site only gives advice. It never changes your lineup or makes a move for you.</p>
      </section>

      <div className="span-2 wel-models">
        {MODELS.map((m) => (
          <section key={m.key} className="card wel-model" aria-labelledby={`wel-${m.key}`}>
            <div className="wel-model-head"><h2 id={`wel-${m.key}`}>{m.name}</h2>{pill(m.key)}</div>
            <p className="wel-q">{m.question}</p>
            <dl>
              <dt>What it does</dt><dd>{m.does}</dd>
              <dt>How you use it</dt><dd>{m.uses}</dd>
              <dt>How well it tested</dt><dd><strong className="wel-proof">{m.proof[0]}</strong>{m.proof[1]}</dd>
              <dt>Keep in mind</dt><dd>{m.limit}</dd>
            </dl>
            <div className="wel-go">{m.go.map(([v, label]) => <button key={v} type="button" className="btn" onClick={() => onGo(v)}>{label}</button>)}</div>
          </section>
        ))}
      </div>

      <section className="card span-2" aria-labelledby="wel-mon">
        <div className="card-head"><h2 id="wel-mon">How we check the models</h2></div>
        <ol className="wel-steps">
          {STEPS.map(([t, d]) => <li key={t}><strong>{t}</strong><span>{d}</span></li>)}
        </ol>
        <div className="table-scroll">
          <table className="table compact wel-checks">
            <thead><tr><th scope="col">Model</th><th scope="col">What we ask</th><th scope="col">How often</th><th scope="col">What raises a warning</th></tr></thead>
            <tbody>
              {CHECKS.map((c) => (
                <tr key={c.name}><th scope="row">{c.name}</th><td data-label="We ask">{c.test}</td><td data-label="How often">{c.when}</td><td data-label="Warning if">{c.flag}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>A warning doesn't change anything by itself. It tells the site's owner to look into the model and decide whether to update it.</p>
        <button type="button" className="btn" onClick={() => onGo("model")}>See the full results</button>
      </section>

      <section className="card" aria-labelledby="wel-key">
        <div className="card-head"><h2 id="wel-key">What the status labels mean</h2></div>
        <ul className="wel-key">
          {MEANING.map(([k, d]) => <li key={k}><span className={`pill ${PILL[k][1]}`}>{PILL[k][0]}</span><span>{d}</span></li>)}
        </ul>
      </section>

      <section className="card" aria-labelledby="wel-know">
        <div className="card-head"><h2 id="wel-know">Good to know</h2></div>
        <ul className="wel-know">
          <li><strong>A chance is not a promise.</strong> A 70% chance to win still loses 3 times in 10.</li>
          <li><strong>News moves fast.</strong> Data is refreshed up to three times a day, so check for late injury news before tip-off.</li>
          <li><strong>There's a backup.</strong> If fresh projections are missing, Start/sit switches to a simpler formula based on averages.</li>
          <li><strong>Not everything is graded.</strong> Trade values and the “likely to accept?” read are estimates we don't check week by week.</li>
        </ul>
      </section>
      {visits.enabled && <VisitNote />}
    </>
  );
}
