/** Tiny trend line. refValue (optional) draws a hairline at that value, e.g. replacement level. */
export function Sparkline({ values, refValue, width = 80 }: { values: (number | null)[]; refValue?: number; width?: number }) {
  const pts = values.map((v, i) => [i, v] as const).filter((p): p is readonly [number, number] => p[1] != null);
  if (pts.length < 2) return <svg className="spark" width={width} height={22} aria-hidden />;
  const ys = pts.map((p) => p[1]).concat(refValue != null && Number.isFinite(refValue) ? [refValue] : []);
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const W = width, H = 22, n = values.length - 1 || 1;
  const y = (v: number) => H - 3 - ((v - lo) / span) * (H - 6);
  const xy = pts.map(([i, v]) => [(i / n) * (W - 4) + 2, y(v)]);
  const last = xy[xy.length - 1];
  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden>
      {refValue != null && Number.isFinite(refValue) && (
        <line x1={0} x2={W} y1={y(refValue)} y2={y(refValue)} className="spark-ref" strokeWidth={1} />
      )}
      <polyline points={xy.map((p) => p.join(",")).join(" ")} fill="none" strokeWidth={1.5} className="spark-line" />
      <circle cx={last[0]} cy={last[1]} r={2.5} className="spark-dot" />
    </svg>
  );
}
