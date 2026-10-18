// Small SVG chart primitives shared by the tensor explorer, experiment lab, comparison and benchmarks.
// Colours come from CSS tokens (--series-N, --chart-*), so light and dark themes are both selected.
import { type MouseEvent, type ReactNode, useEffect, useRef, useState } from "react";

export const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

export const fmtNum = (v: number, digits = 4) => {
  if (!Number.isFinite(v)) return Number.isNaN(v) ? "NaN" : v > 0 ? "∞" : "−∞";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
};

function useTip() {
  const ref = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null);
  const show = (e: MouseEvent, body: ReactNode) => {
    const r = ref.current!.getBoundingClientRect();
    setTip({ x: e.clientX - r.left, y: e.clientY - r.top, body });
  };
  const el = tip && (
    <div className="chart-tip" style={{ left: tip.x, top: tip.y }} role="status">
      {tip.body}
    </div>
  );
  return { ref, show, hide: () => setTip(null), el };
}

/**
 * Axis labels as HTML under a stretched (preserveAspectRatio="none") SVG, so text is never distorted.
 * Each item is [horizontal position 0..1, text]; the first is left-aligned, the last right-aligned.
 */
function Ticks({ items }: { items: [number, string][] }) {
  return (
    <div className="chart-ticks" aria-hidden>
      {items.map(([x, text], i) => (
        <span key={i} style={{ left: `${x * 100}%`, transform: i === 0 ? "none" : i === items.length - 1 ? "translateX(-100%)" : "translateX(-50%)" }}>
          {text}
        </span>
      ))}
    </div>
  );
}

export function Legend({ items }: { items: { name: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="chart-legend">
      {items.map((i) => (
        <span key={i.name}>
          <i style={{ background: i.dashed ? "none" : i.color, borderTop: i.dashed ? `2px dashed ${i.color}` : undefined, height: i.dashed ? 0 : undefined }} />
          {i.name}
        </span>
      ))}
    </div>
  );
}

/** Histogram of one distribution, with an optional second distribution drawn as an outline over the same bins. */
export function Histogram({
  counts,
  lo,
  hi,
  overlay,
  height = 150,
  label,
  log = false,
}: {
  counts: number[];
  lo: number;
  hi: number;
  overlay?: { counts: number[]; name: string };
  height?: number;
  label: string;
  log?: boolean;
}) {
  const t = useTip();
  const W = 600;
  const H = height;
  const pad = { l: 8, r: 8, t: 6, b: 22 };
  const f = (c: number) => (log ? Math.log10(1 + c) : c);
  const max = Math.max(1, ...counts.map(f), ...(overlay?.counts.map(f) ?? []));
  const n = counts.length;
  const bw = (W - pad.l - pad.r) / n;
  const y = (c: number) => H - pad.b - (f(c) / max) * (H - pad.t - pad.b);
  const step = (hi - lo) / n;
  const zeroX = lo < 0 && hi > 0 ? pad.l + ((0 - lo) / (hi - lo)) * (W - pad.l - pad.r) : null;
  const outline = overlay
    ? overlay.counts.map((c, i) => `${i === 0 ? "M" : "L"}${pad.l + i * bw},${y(c)}H${pad.l + (i + 1) * bw}`).join("")
    : "";
  return (
    <div className="chart" ref={t.ref}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} preserveAspectRatio="none" style={{ height }}>
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} className="chart-axis" />
        {zeroX !== null && <line x1={zeroX} x2={zeroX} y1={pad.t} y2={H - pad.b} className="chart-grid" />}
        {counts.map((c, i) => (
          <rect
            key={i}
            x={pad.l + i * bw + 0.5}
            width={Math.max(0.5, bw - 1)}
            y={y(c)}
            height={H - pad.b - y(c)}
            fill="var(--series-1)"
            opacity={overlay ? 0.45 : 1}
          />
        ))}
        {overlay && <path d={outline} fill="none" stroke="var(--series-2)" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        {counts.map((c, i) => (
          <rect
            key={`h${i}`}
            x={pad.l + i * bw}
            width={bw}
            y={pad.t}
            height={H - pad.t - pad.b}
            fill="transparent"
            onMouseMove={(e) =>
              t.show(
                e,
                <>
                  <b>
                    [{fmtNum(lo + i * step)}, {fmtNum(lo + (i + 1) * step)})
                  </b>
                  <br />
                  {c.toLocaleString()} values
                  {overlay && (
                    <>
                      <br />
                      {overlay.name}: {overlay.counts[i].toLocaleString()}
                    </>
                  )}
                </>,
              )
            }
            onMouseLeave={t.hide}
          />
        ))}
      </svg>
      <Ticks items={[[pad.l / W, fmtNum(lo)], ...(zeroX !== null ? [[zeroX / W, "0"] as [number, string]] : []), [1 - pad.r / W, fmtNum(hi)]]} />
      {t.el}
    </div>
  );
}

/** One series over an index (row norms, channel profiles). Hover shows a crosshair and the value. */
export function LineChart({
  values,
  label,
  xName,
  yName,
  height = 120,
  offset = 0,
}: {
  values: ArrayLike<number>;
  label: string;
  xName: string;
  yName: string;
  height?: number;
  offset?: number;
}) {
  const t = useTip();
  const [hx, setHx] = useState<number | null>(null);
  const W = 600;
  const H = height;
  const pad = { l: 8, r: 8, t: 8, b: 20 };
  const n = values.length;
  let max = 0;
  let min = 0;
  for (let i = 0; i < n; i++) if (Number.isFinite(values[i])) (max = Math.max(max, values[i])), (min = Math.min(min, values[i]));
  const span = max - min || 1;
  // Draw at most ~2 points per horizontal unit, keeping the extremes of each bucket so spikes stay visible.
  const buckets = Math.min(n, 1200);
  let d = "";
  for (let b = 0; b < buckets; b++) {
    const s = Math.floor((b * n) / buckets);
    const e = Math.max(s + 1, Math.floor(((b + 1) * n) / buckets));
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = s; i < e; i++) (lo = Math.min(lo, values[i])), (hi = Math.max(hi, values[i]));
    const x = pad.l + (n > 1 ? (s / (n - 1)) * (W - pad.l - pad.r) : 0);
    const yy = (v: number) => H - pad.b - ((v - min) / span) * (H - pad.t - pad.b);
    d += `${b === 0 ? "M" : "L"}${x},${yy(hi)}L${x},${yy(lo)}`;
  }
  const onMove = (e: MouseEvent<SVGRectElement>) => {
    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - r.left) / r.width) * (n - 1))));
    setHx(pad.l + (n > 1 ? (i / (n - 1)) * (W - pad.l - pad.r) : 0));
    t.show(
      e,
      <>
        <b>
          {xName} {(i + offset).toLocaleString()}
        </b>
        <br />
        {yName}: {fmtNum(values[i])}
      </>,
    );
  };
  return (
    <div className="chart" ref={t.ref}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} preserveAspectRatio="none" style={{ height }}>
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} className="chart-axis" />
        <path d={d} fill="none" stroke="var(--series-1)" strokeWidth={2} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
        {hx !== null && <line x1={hx} x2={hx} y1={pad.t} y2={H - pad.b} className="chart-crosshair" />}
        <rect x={0} y={0} width={W} height={H} fill="transparent" onMouseMove={onMove} onMouseLeave={() => (setHx(null), t.hide())} />
      </svg>
      <span className="chart-note">max {fmtNum(max)}</span>
      <Ticks items={[[pad.l / W, offset.toLocaleString()], [1 - pad.r / W, (n - 1 + offset).toLocaleString()]]} />
      {t.el}
    </div>
  );
}

export interface BarSeries {
  name: string;
  values: (number | null)[];
  /** Optional ± error (e.g. standard deviation) drawn as a whisker. */
  errors?: (number | null)[];
}

/** Horizontal grouped bars: one row per category, one bar per series. Missing values are labelled, not drawn. */
export function BarChart({ categories, series, format, label, missing = "no data" }: { categories: string[]; series: BarSeries[]; format: (v: number) => string; label: string; missing?: string }) {
  const t = useTip();
  const barH = 14;
  const gap = 2;
  const groupGap = 12;
  // Drawn at the container's real width (1 SVG unit = 1 CSS pixel) so text keeps its size at any width.
  const [W, setW] = useState(640);
  useEffect(() => {
    const el = t.ref.current!;
    const ro = new ResizeObserver(() => setW(Math.max(280, Math.floor(el.clientWidth))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [t.ref]);
  const labelW = Math.min(340, Math.round(W * 0.36));
  const maxChars = Math.floor((labelW - 12) / 6.6);
  const plotW = W - labelW - 90;
  const max = Math.max(1e-12, ...series.flatMap((s) => s.values.map((v, i) => (v ?? 0) + (s.errors?.[i] ?? 0))));
  const groupH = series.length * (barH + gap) - gap;
  const H = categories.length * (groupH + groupGap);
  return (
    <div className="chart" ref={t.ref}>
      {series.length > 1 && <Legend items={series.map((s, i) => ({ name: s.name, color: SERIES[i % SERIES.length] }))} />}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ height: H }}>
        {categories.map((c, ci) => {
          const gy = ci * (groupH + groupGap);
          return (
            <g key={c}>
              <text x={labelW - 8} y={gy + groupH / 2 + 4} className="chart-label" textAnchor="end">
                <title>{c}</title>
                {c.length > maxChars ? `${c.slice(0, maxChars - 1)}…` : c}
              </text>
              <line x1={labelW} x2={labelW} y1={gy - 2} y2={gy + groupH + 2} className="chart-axis" />
              {series.map((s, si) => {
                const v = s.values[ci];
                const y = gy + si * (barH + gap);
                const err = s.errors?.[ci] ?? null;
                if (v === null || v === undefined)
                  return (
                    <text key={si} x={labelW + 6} y={y + barH - 3} className="chart-tick">
                      {missing}
                    </text>
                  );
                const w = Math.max(4, (v / max) * plotW); // at least the rounded data-end
                return (
                  <g
                    key={si}
                    onMouseMove={(e) =>
                      t.show(
                        e,
                        <>
                          <b>{c}</b>
                          <br />
                          {series.length > 1 ? `${s.name}: ` : ""}
                          {format(v)}
                          {err ? ` ± ${format(err)}` : ""}
                        </>,
                      )
                    }
                    onMouseLeave={t.hide}
                  >
                    <rect x={labelW} y={y - 1} width={plotW + 70} height={barH + 2} fill="transparent" />
                    <path d={`M${labelW},${y}h${w - 4}a4,4 0 0 1 4,4v${barH - 8}a4,4 0 0 1 -4,4h${-(w - 4)}z`} fill={SERIES[si % SERIES.length]} />
                    {err !== null && err > 0 && (
                      <g className="chart-whisker">
                        <line x1={labelW + ((v - err) / max) * plotW} x2={labelW + ((v + err) / max) * plotW} y1={y + barH / 2} y2={y + barH / 2} />
                        <line x1={labelW + ((v + err) / max) * plotW} x2={labelW + ((v + err) / max) * plotW} y1={y + 3} y2={y + barH - 3} />
                      </g>
                    )}
                    <text x={labelW + w + (err ? (err / max) * plotW : 0) + 6} y={y + barH - 3} className="chart-value">
                      {format(v)}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
      {t.el}
    </div>
  );
}
