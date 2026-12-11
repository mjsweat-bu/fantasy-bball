import { useMemo } from "react";
import type { LeagueResponse } from "../types";
import { seasonLabel, signed, wlt } from "../format";
import { managerMap, managerOfTeam, pairRecord } from "../league";
import { LeagueWeek } from "./LeagueWeek";
import { LeagueLuck, LeagueStandings } from "./LeagueStandings";
import { LeagueStrength } from "./LeagueStrength";
import { LeagueAllTime } from "./LeagueAllTime";
import { LeagueFinishes } from "./LeagueFinishes";
import { LeagueH2H } from "./LeagueH2H";
import { LeagueRecords } from "./LeagueRecords";
import { LeagueActivity, LeagueBench } from "./LeagueActivity";

const SECTIONS: [string, string][] = [
  ["lg-week", "This week"], ["lg-standings", "Standings"], ["lg-strength", "Categories"], ["lg-alltime", "All-time"],
  ["lg-h2h", "Head-to-head"], ["lg-records", "Records"], ["lg-activity", "Activity"],
];

/** A few one-line storylines from the payload, for a quick skim. */
function Headlines({ data, me }: { data: LeagueResponse; me: number | null }) {
  const mgrs = managerMap(data);
  const name = (id: number | null | undefined) => (id != null ? mgrs.get(id)?.team_name : undefined) ?? "?";
  const lines: { text: string; mine?: boolean }[] = [];
  const st = data.standings;
  const streaks = st.filter((r) => r.streak?.startsWith("W")).sort((a, b) => Number(b.streak!.slice(1)) - Number(a.streak!.slice(1)));
  if (streaks[0] && Number(streaks[0].streak!.slice(1)) >= 3) lines.push({ text: `Hottest: ${streaks[0].team_name}, ${streaks[0].streak!.slice(1)} straight wins`, mine: streaks[0].manager === me });
  const cold = st.filter((r) => r.streak?.startsWith("L")).sort((a, b) => Number(b.streak!.slice(1)) - Number(a.streak!.slice(1)));
  if (cold[0] && Number(cold[0].streak!.slice(1)) >= 3) lines.push({ text: `Coldest: ${cold[0].team_name}, ${cold[0].streak!.slice(1)} straight losses`, mine: cold[0].manager === me });
  const lucky = st.filter((r) => r.luck != null).sort((a, b) => b.luck! - a.luck!);
  if (lucky.length > 1) {
    const [hi, lo] = [lucky[0], lucky[lucky.length - 1]];
    if (hi.luck! >= 0.75) lines.push({ text: `Luckiest: ${hi.team_name} (${signed(hi.luck)} wins vs all-play)`, mine: hi.manager === me });
    if (lo.luck! <= -0.75) lines.push({ text: `Unluckiest: ${lo.team_name} (${signed(lo.luck)})`, mine: lo.manager === me });
  }
  const close = data.this_week.matchups
    .filter((m) => m.score.home != null && m.score.away != null && m.home.cats)
    .sort((a, b) => Math.abs(a.score.home! - a.score.away!) - Math.abs(b.score.home! - b.score.away!))[0];
  if (close) lines.push({ text: `Closest this week: ${close.home.team_name} ${close.score.home}-${close.score.away} ${close.away.team_name}` });
  const mine = data.this_week.matchups.find((m) => m.home.manager === me || m.away.manager === me);
  if (mine && me != null) {
    const opp = mine.home.manager === me ? mine.away.manager : mine.home.manager;
    const h = opp != null ? pairRecord(data.h2h, me, opp) : null;
    lines.push({ text: h ? `You vs ${name(opp)} all-time: ${wlt(h.w, h.l, h.t)}` : `First ever meeting with ${name(opp)}`, mine: true });
  }
  const champ = data.all_time.filter((r) => r.titles > 0).sort((a, b) => b.titles - a.titles)[0];
  if (champ && champ.titles > 1) lines.push({ text: `Most titles: ${name(champ.manager)} (${champ.titles})`, mine: champ.manager === me });
  if (!lines.length) return null;
  return (
    <ul className="lg-headlines" aria-label="Headlines">
      {lines.map((l, i) => <li key={i} className={l.mine ? "is-me" : ""}>{l.text}</li>)}
    </ul>
  );
}

/** The League page: this week, this season, all-time, head-to-head, records, activity. */
export function League({ data, team }: { data: LeagueResponse; team: number }) {
  const mgrs = useMemo(() => managerMap(data), [data]);
  const me = managerOfTeam(data, team);
  const go = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  return (
    <>
      <nav className="lg-jump span-2" aria-label="League sections">
        {SECTIONS.map(([id, label]) => <button key={id} type="button" className="chip" onClick={() => go(id)}>{label}</button>)}
      </nav>
      <div className="span-2"><Headlines data={data} me={me} /></div>
      <LeagueWeek data={data} mgrs={mgrs} me={me} />
      <LeagueStandings data={data} mgrs={mgrs} me={me} />
      <LeagueLuck data={data} me={me} />
      <LeagueStrength data={data} mgrs={mgrs} me={me} />
      <LeagueAllTime data={data} mgrs={mgrs} me={me} />
      <LeagueFinishes data={data} mgrs={mgrs} me={me} />
      <LeagueH2H key={me ?? 0} data={data} mgrs={mgrs} me={me} />
      <LeagueRecords data={data} mgrs={mgrs} me={me} />
      <LeagueActivity data={data} mgrs={mgrs} me={me} />
      <LeagueBench data={data} mgrs={mgrs} me={me} />
      <p className="span-2 muted small">
        {seasonLabel(data.season)}, week {data.week ?? "–"}. Managers, not teams, carry records across seasons: team names and
        ids change, so every season's team is matched to its primary owner.
      </p>
    </>
  );
}
