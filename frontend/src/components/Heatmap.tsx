import { type KeyboardEvent, type PointerEvent, useCallback, useEffect, useRef, useState } from "react";
import { cssVar } from "../prefs";
import { fmtNum } from "./charts";

interface View {
  x0: number; // first visible column (fractional)
  y0: number; // first visible row
  sx: number; // columns per CSS pixel
  sy: number; // rows per CSS pixel
}

function rgb(hex: string, fallback: [number, number, number]): [number, number, number] {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  return [n >> 16, (n >> 8) & 255, n & 255];
}

/**
 * Diverging heatmap of a rows × cols window of real values: blue = negative, red = positive, grey = zero.
 * When a pixel covers several values it shows the one with the largest magnitude (so outliers stay visible);
 * zoom in until each value has its own pixel to see every element.
 */
export default function Heatmap({
  values,
  rows,
  cols,
  rowOffset = 0,
  clip,
  label,
  height = 360,
}: {
  values: Float32Array;
  rows: number;
  cols: number;
  rowOffset?: number;
  /** |value| mapped to full colour; larger magnitudes saturate. */
  clip: number;
  label: string;
  height?: number;
}) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 600, h: height });
  const fit = useCallback((): View => ({ x0: 0, y0: 0, sx: cols / size.w, sy: rows / size.h }), [cols, rows, size]);
  const [view, setView] = useState<View>(fit);
  const [hover, setHover] = useState<{ r: number; c: number; v: number; x: number; y: number } | null>(null);
  const drag = useRef<{ x: number; y: number; v: View } | null>(null);

  useEffect(() => {
    const el = host.current!;
    const ro = new ResizeObserver(() => setSize({ w: Math.max(80, Math.floor(el.clientWidth)), h: height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, [height]);
  useEffect(() => setView(fit()), [fit, values]);

  // Clamp so the matrix never leaves the viewport entirely, and never zoom in past 40 px per value.
  const clamp = useCallback(
    (v: View): View => {
      const sx = Math.min(Math.max(v.sx, 1 / 40), Math.max(cols / size.w, 1 / 40));
      const sy = Math.min(Math.max(v.sy, 1 / 40), Math.max(rows / size.h, 1 / 40));
      return { sx, sy, x0: Math.min(Math.max(0, v.x0), Math.max(0, cols - size.w * sx)), y0: Math.min(Math.max(0, v.y0), Math.max(0, rows - size.h * sy)) };
    },
    [cols, rows, size],
  );

  useEffect(() => {
    const c = canvas.current!;
    const dpr = 1; // one image pixel per CSS pixel keeps aggregation honest and cheap
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(size.w, size.h);
    const neg = rgb(cssVar("--div-neg"), [28, 92, 171]);
    const pos = rgb(cssVar("--div-pos"), [196, 58, 58]);
    const mid = rgb(cssVar("--div-mid"), [240, 239, 236]);
    const bg = rgb(cssVar("--bg-elev"), [255, 255, 255]);
    const inv = clip > 0 ? 1 / clip : 0;
    const { x0, y0, sx, sy } = view;
    const MAX_SAMPLES = 8; // per axis, per pixel: bounded work even when a pixel spans thousands of values
    for (let py = 0; py < size.h; py++) {
      const ra = y0 + py * sy;
      const rStart = Math.floor(ra);
      const rEnd = Math.min(rows, Math.max(rStart + 1, Math.floor(ra + sy)));
      const rStep = Math.max(1, Math.ceil((rEnd - rStart) / MAX_SAMPLES));
      for (let px = 0; px < size.w; px++) {
        const o = (py * size.w + px) * 4;
        const ca = x0 + px * sx;
        const cStart = Math.floor(ca);
        const cEnd = Math.min(cols, Math.max(cStart + 1, Math.floor(ca + sx)));
        if (rStart >= rows || cStart >= cols) {
          img.data[o] = bg[0];
          img.data[o + 1] = bg[1];
          img.data[o + 2] = bg[2];
          img.data[o + 3] = 255;
          continue;
        }
        const cStep = Math.max(1, Math.ceil((cEnd - cStart) / MAX_SAMPLES));
        let best = 0;
        let nan = false;
        for (let r = rStart; r < rEnd; r += rStep)
          for (let cc = cStart; cc < cEnd; cc += cStep) {
            const v = values[r * cols + cc];
            if (Number.isNaN(v)) nan = true;
            else if (Math.abs(v) > Math.abs(best)) best = v;
          }
        let col: [number, number, number];
        if (nan && best === 0) col = [0, 0, 0];
        else {
          const t = Math.max(-1, Math.min(1, best * inv));
          const end = t < 0 ? neg : pos;
          const a = Math.abs(t);
          col = [mid[0] + (end[0] - mid[0]) * a, mid[1] + (end[1] - mid[1]) * a, mid[2] + (end[2] - mid[2]) * a];
        }
        img.data[o] = col[0];
        img.data[o + 1] = col[1];
        img.data[o + 2] = col[2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [values, rows, cols, view, size, clip]);

  const zoom = (f: number, cx = size.w / 2, cy = size.h / 2) =>
    setView((v) => {
      const dataX = v.x0 + cx * v.sx;
      const dataY = v.y0 + cy * v.sy;
      const sx = v.sx / f;
      const sy = v.sy / f;
      return clamp({ sx, sy, x0: dataX - cx * sx, y0: dataY - cy * sy });
    });
  const pan = (dx: number, dy: number) => setView((v) => clamp({ ...v, x0: v.x0 + dx * v.sx, y0: v.y0 + dy * v.sy }));

  const local = (e: { clientX: number; clientY: number }) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * size.w, y: ((e.clientY - r.top) / r.height) * size.h };
  };
  // Wheel zoom needs a non-passive listener (React's onWheel is passive, so preventDefault would be ignored).
  const zoomAt = useRef<(e: globalThis.WheelEvent) => void>(() => {});
  zoomAt.current = (e) => {
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    e.preventDefault();
    const p = local(e);
    zoom(e.deltaY < 0 ? 1.25 : 0.8, p.x, p.y);
  };
  useEffect(() => {
    const c = canvas.current!;
    const h = (e: globalThis.WheelEvent) => zoomAt.current(e);
    c.addEventListener("wheel", h, { passive: false });
    return () => c.removeEventListener("wheel", h);
  }, []);
  const onDown = (e: PointerEvent) => {
    (e.target as Element).setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, v: view };
  };
  const onMove = (e: PointerEvent) => {
    const p = local(e);
    if (drag.current) {
      const d = drag.current;
      setView(clamp({ ...d.v, x0: d.v.x0 - (e.clientX - d.x) * d.v.sx, y0: d.v.y0 - (e.clientY - d.y) * d.v.sy }));
      return;
    }
    const c = Math.floor(view.x0 + p.x * view.sx);
    const r = Math.floor(view.y0 + p.y * view.sy);
    if (r >= 0 && r < rows && c >= 0 && c < cols) setHover({ r, c, v: values[r * cols + c], x: p.x, y: p.y });
    else setHover(null);
  };
  const onKey = (e: KeyboardEvent) => {
    const k = e.key;
    if (k === "+" || k === "=") zoom(1.5);
    else if (k === "-" || k === "_") zoom(1 / 1.5);
    else if (k === "0") setView(fit());
    else if (k === "ArrowLeft") pan(-40, 0);
    else if (k === "ArrowRight") pan(40, 0);
    else if (k === "ArrowUp") pan(0, -40);
    else if (k === "ArrowDown") pan(0, 40);
    else return;
    e.preventDefault();
  };

  const visCols = Math.min(cols, size.w * view.sx);
  const visRows = Math.min(rows, size.h * view.sy);
  const perPixel = Math.max(1, view.sx) * Math.max(1, view.sy);
  return (
    <div className="col" style={{ gap: 6 }}>
      <div className="row small" style={{ gap: 6 }}>
        <button className="btn sm" onClick={() => zoom(1.5)} aria-label="Zoom in">
          +
        </button>
        <button className="btn sm" onClick={() => zoom(1 / 1.5)} aria-label="Zoom out">
          −
        </button>
        <button className="btn sm" onClick={() => setView(fit())}>
          Fit
        </button>
        <span className="faint mono">
          rows {(Math.floor(view.y0) + rowOffset).toLocaleString()}–{(Math.ceil(view.y0 + visRows) - 1 + rowOffset).toLocaleString()} · cols {Math.floor(view.x0).toLocaleString()}–
          {(Math.ceil(view.x0 + visCols) - 1).toLocaleString()}
          {perPixel > 1.01 ? ` · ≈${fmtNum(perPixel, 3)} values per pixel (largest |x| shown)` : " · one value per pixel or more"}
        </span>
      </div>
      <div
        ref={host}
        className="heatmap"
        tabIndex={0}
        role="img"
        aria-label={`${label}. Plus and minus zoom, arrow keys pan, 0 fits.`}
        onKeyDown={onKey}
        style={{ height }}
      >
        <canvas
          ref={canvas}
          style={{ width: "100%", height: "100%" }}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={() => (drag.current = null)}
          onPointerLeave={() => setHover(null)}
        />
        {hover && (
          <div className="chart-tip mono" style={{ left: hover.x, top: hover.y }}>
            [{(hover.r + rowOffset).toLocaleString()}, {hover.c.toLocaleString()}] = {fmtNum(hover.v, 6)}
          </div>
        )}
      </div>
      <div className="colorbar small faint mono">
        <span>−{fmtNum(clip)}</span>
        <i />
        <span>+{fmtNum(clip)}</span>
        <span className="spacer" />
        <span>drag to pan · wheel to zoom · values beyond ±{fmtNum(clip)} saturate</span>
      </div>
    </div>
  );
}
