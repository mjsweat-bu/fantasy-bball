import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { LeagueResponse } from "../types";
import { seasonLabel } from "../format";
import type { Mgrs } from "../league";

type Row = { season: number } & Record<string, number | null>;

function FinishTip({ active, payload, label, data, mgrs }: {
  active?: boolean; payload?: { payload: Row }[]; label?: number; data: LeagueResponse; mgrs: Mgrs;
}) {
  if (!active || !payload?.length || label == null) return null;
  const s = data.seasons.find((x) => x.season === label);
  const list = data.finishes.filter((f) => f.season === label && f.rank != null).sort((a, b) => a.rank! - b.rank!);
  const prov = list.some((f) => f.provisional);
  return (
    <div className="tip">
      <div className="tip-head">{seasonLabel(label)} {prov ? "standings now (seed)" : "final"}{s?.format === "points" ? " · points" : ""}</div>
      {list.map((f) => (
        <div key={f.manager} className="tip-row small"><span className="num lg-tip-rank">{f.rank}.</span> {mgrs.get(f.manager)?.team_name}</div>
      ))}
    </div>
  );
}

/** Final rank per manager per season (this season: the current seed). */
export function LeagueFinishes({ data, mgrs, me }: { data: LeagueResponse; mgrs: Mgrs; me: number | null }) {
  const [focus, setFocus] = useState<number | null>(null);
  const seasons = data.seasons.map((s) => s.season);
  const rows = useMemo<Row[]>(() => seasons.map((season) => {
    const r: Row = { season } as Row;
    for (const f of data.finishes) if (f.season === season) r[`m${f.manager}`] = f.rank;
    return r;
  }), [data.finishes, seasons]);
  const maxRank = Math.max(...data.seasons.map((s) => s.teams ?? 12));
  const ids = data.managers.map((m) => m.id);
  const unplayed = data.seasons.filter((s) => s.finished && !s.playoffs_played).map((s) => seasonLabel(s.season));
  const lineFor = (id: number) => {
    const isMe = id === me, isFocus = id === focus;
    return {
      stroke: isFocus ? "var(--series-1)" : isMe ? "var(--series-2)" : "var(--dot-other)",
      strokeWidth: isFocus || isMe ? 3 : 1.25,
      strokeOpacity: focus != null && !isFocus && !isMe ? 0.45 : 1,
    };
  };
  // draw the highlighted lines last so they sit on top
  const order = [...ids].sort((a, b) => (a === focus ? 1 : 0) + (a === me ? 0.5 : 0) - ((b === focus ? 1 : 0) + (b === me ? 0.5 : 0)));
  return (
    <section className="card span-2" id="lg-finishes" aria-labelledby="lg-finishes-h">
      <div className="card-head">
        <h2 id="lg-finishes-h">Finish by season</h2>
        <span className="muted">1 = champion · {seasonLabel(data.season)}: current seed</span>
      </div>
      <div className="chips lg-chips" role="group" aria-label="Highlight a manager">
        {data.managers.filter((m) => m.id !== me).map((m) => (
          <button key={m.id} type="button" className={`chip ${focus === m.id ? "on" : ""}`} aria-pressed={focus === m.id}
            onClick={() => setFocus(focus === m.id ? null : m.id)} title={m.name}>
            {m.team_name}{!m.active && " (former)"}
          </button>
        ))}
      </div>
      <div className="chart-box">
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={rows} margin={{ top: 12, right: 16, bottom: 4, left: -16 }}>
            <CartesianGrid vertical={false} className="grid" />
            <XAxis dataKey="season" tickFormatter={(s: number) => `’${String(s - 1).slice(2)}-${String(s).slice(2)}`}
              tick={{ className: "tick" }} axisLine={{ className: "axis" }} tickLine={false} />
            <YAxis reversed domain={[1, maxRank]} ticks={Array.from({ length: maxRank }, (_, i) => i + 1)} interval={0}
              allowDecimals={false} tick={{ className: "tick" }} axisLine={false} tickLine={false} width={40} />
            <Tooltip content={<FinishTip data={data} mgrs={mgrs} />} cursor={{ className: "cursor" }} isAnimationActive={false} />
            {order.map((id) => {
              const st = lineFor(id);
              return (
                <Line key={id} type="linear" dataKey={`m${id}`} name={mgrs.get(id)?.team_name} connectNulls={false}
                  isAnimationActive={false} {...st} dot={{ r: id === me || id === focus ? 3.5 : 2, fill: st.stroke, strokeWidth: 0 }}
                  activeDot={false} onClick={() => setFocus(id === me ? null : id)} />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="muted small">
        <span className="sw" style={{ background: "var(--series-2)" }} />your team
        {" "}<span className="sw" style={{ background: "var(--series-1)" }} />highlighted
        {" "}· pick a team above to follow it. {seasons[0] && data.seasons[0].teams !== maxRank && `${seasonLabel(seasons[0])} had ${data.seasons[0].teams} teams. `}
        {unplayed.length > 0 && `${unplayed.join(", ")}: no playoffs were played, so the final ranks just follow the seeds.`}
      </p>
    </section>
  );
}
