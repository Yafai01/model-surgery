import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { logicalShape, shapeFlow } from "../engine/shapeflow";
import { componentColor, fmtBytes, fmtInt, shapeStr } from "../format";
import type { ScanResult, TensorRecord } from "../types";
import { Histogram, LineChart, fmtNum } from "./charts";
import { Callout, Prov, Spinner } from "./common";
import Heatmap from "./Heatmap";
import { WINDOW_SIZES, sourceLabel, useTensorValues } from "./useTensorValues";

/** Everything known about one tensor, plus its real values on request. */
export default function TensorInspector({ scan, tensor, onOpenLab }: { scan: ScanResult; tensor: TensorRecord; onOpenLab?: (name: string) => void }) {
  return (
    <div className="col" style={{ gap: 16 }}>
      <TensorSummary scan={scan} tensor={tensor} />
      <TensorValues scan={scan} tensor={tensor} onOpenLab={onOpenLab} />
    </div>
  );
}

/** Header facts and the operation/shape flow (no file access). */
export function TensorSummary({ scan, tensor }: { scan: ScanResult; tensor: TensorRecord }) {
  const flow = useMemo(() => shapeFlow(scan, tensor), [scan, tensor]);
  const L = logicalShape(tensor);
  const file = scan.files[tensor.file_index];
  const bpe = tensor.n_bytes !== null && tensor.n_elements ? (tensor.n_bytes * 8) / tensor.n_elements : null;
  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="row" style={{ gap: 10, alignItems: "baseline" }}>
        <span style={{ width: 10, height: 10, borderRadius: 3, background: componentColor(tensor.component), alignSelf: "center" }} />
        <h3 className="mono break" style={{ fontSize: 14 }}>
          {tensor.name}
        </h3>
        <span className="chip">{tensor.component}</span>
        {tensor.role && <span className="chip">{tensor.role}</span>}
        <Prov p="inferred" />
      </div>

      <dl className="kv-grid tensor-facts">
        <span>dtype</span>
        <b className="mono">
          {tensor.dtype} <Prov p="verified" />
        </b>
        <span>shape as stored</span>
        <b className="mono">
          {shapeStr(tensor.shape)} <span className="faint">({tensor.shape_order === "ggml" ? "GGML: ne0 first, contiguous" : "row-major: last dim contiguous"})</span>
        </b>
        <span>logical shape</span>
        <b className="mono">
          {shapeStr(L)} <span className="faint">{L.length >= 2 ? "[…, out, in]" : ""}</span>
        </b>
        <span>elements</span>
        <b>{fmtInt(tensor.n_elements)}</b>
        <span>stored size</span>
        <b>
          {fmtBytes(tensor.n_bytes)} {bpe !== null && <span className="faint">· {bpe.toFixed(bpe % 1 ? 3 : 0)} bits/element</span>}
        </b>
        <span>location</span>
        <b className="mono small break">
          {file?.path.split(/[\\/]/).pop()} @ {tensor.offset?.toLocaleString() ?? "—"}
        </b>
        {tensor.layer !== null && (
          <>
            <span>layer</span>
            <b>
              {tensor.stack}.{tensor.layer}
            </b>
          </>
        )}
      </dl>

      {flow ? (
        <div className="col" style={{ gap: 8 }}>
          <h4>
            Operation <Prov p={flow.provenance} />
          </h4>
          <div>{flow.op}</div>
          <div className="shape-flow" role="list">
            {flow.steps.map((s, i) => (
              <div key={i} className="shape-step" role="listitem">
                <span className="small faint">{s.label}</span>
                <span className="mono">{s.shape}</span>
              </div>
            ))}
          </div>
          {flow.checks.length > 0 && (
            <ul className="checks small">
              {flow.checks.map((c, i) => (
                <li key={i} className={c.ok ? "ok" : "bad"}>
                  <span aria-hidden>{c.ok ? "✓" : "✕"}</span> {c.text}
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <p className="small faint">No operation description for this tensor: its role could not be recognised from its name.</p>
      )}
    </div>
  );
}

function TensorValues({ scan, tensor, onOpenLab }: { scan: ScanResult; tensor: TensorRecord; onOpenLab?: (name: string) => void }) {
  const { codec, view, state, load, plan } = useTensorValues(scan, tensor);
  // Default: the whole tensor when it fits in the largest window, otherwise about a million values.
  const [maxEl, setMaxEl] = useState(() => WINDOW_SIZES.find((n) => n >= tensor.n_elements) ?? WINDOW_SIZES[2]);
  const [slice, setSlice] = useState(0);
  const [rowInSlice, setRowInSlice] = useState(0);
  const [clipMode, setClipMode] = useState<"p999" | "max">("p999");
  const [logHist, setLogHist] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    setSlice(0);
    setRowInSlice(0);
    setMaxEl(WINDOW_SIZES.find((n) => n >= tensor.n_elements) ?? WINDOW_SIZES[2]);
  }, [tensor]);

  if (!codec) return null;
  if (!codec.decodable) return <Callout kind="warn" title="Values not shown:">{codec.note}</Callout>;
  if (!view) return <Callout kind="warn">This tensor's layout cannot be split into rows of whole storage blocks, so its values are not shown.</Callout>;
  if (tensor.offset === null || tensor.n_bytes === null) return <Callout kind="warn">The scan has no byte range for this tensor.</Callout>;

  const startRow = slice * view.rowsPerSlice + Math.min(rowInSlice, view.rowsPerSlice - 1);
  const w = plan(startRow, maxEl)!;
  const bytes = w.rows * view.rowBytes;
  const whole = w.rows === view.totalRows;
  const loaded = state.status === "loaded" ? state : null;
  const clip = loaded ? (clipMode === "max" ? loaded.data.stats.absMax : Math.max(Math.abs(loaded.data.stats.p.p01), Math.abs(loaded.data.stats.p.p999))) || 1 : 1;

  return (
    <div className="col" style={{ gap: 12 }}>
      <h4>Values</h4>
      <div className="card inset col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 12 }}>
          {view.slices > 1 && (
            <label className="field inline">
              {view.outer.length === 1 ? (tensor.component === "experts" ? "expert" : "slice") : `slice (of ${view.outer.join(" × ")})`}
              <input type="number" className="narrow" min={0} max={view.slices - 1} value={slice} onChange={(e) => setSlice(Math.max(0, Math.min(view.slices - 1, Number(e.target.value) || 0)))} />
              <span className="faint">/ {view.slices - 1}</span>
            </label>
          )}
          {view.rowsPerSlice > 1 && (
            <label className="field inline">
              first row
              <input type="number" className="narrow" min={0} max={view.rowsPerSlice - 1} value={rowInSlice} onChange={(e) => setRowInSlice(Math.max(0, Math.min(view.rowsPerSlice - 1, Number(e.target.value) || 0)))} />
              <span className="faint">/ {(view.rowsPerSlice - 1).toLocaleString()}</span>
            </label>
          )}
          <label className="field inline">
            window
            <select value={maxEl} onChange={(e) => setMaxEl(Number(e.target.value))}>
              {WINDOW_SIZES.map((n) => (
                <option key={n} value={n}>
                  ≤ {fmtInt(n)} values
                </option>
              ))}
            </select>
          </label>
          <span className="spacer" />
          <button className="btn primary sm" onClick={() => load(w)} disabled={state.status === "loading"}>
            {state.status === "loading" ? <Spinner /> : null} Read {whole ? "all values" : `${fmtInt(w.rows)} row${w.rows === 1 ? "" : "s"}`} ({fmtBytes(bytes)})
          </button>
        </div>
        <div className="small faint">
          Reads {fmtBytes(bytes)} from {sourceLabel(scan)}: rows {fmtInt(w.row)}–{fmtInt(w.row + w.rows - 1)} of {fmtInt(view.totalRows)}
          {whole ? " (the whole tensor)" : ` (${((w.rows / view.totalRows) * 100).toPrecision(2)}% of the tensor)`}, each row {fmtInt(view.cols)} values. Decoding runs in a background worker.
          {codec.note && <> {codec.note}.</>}
        </div>
      </div>

      {state.status === "needs_files" && (
        <Callout kind="warn" title="Model file needed:">
          {state.message}.{" "}
          <button className="btn sm" onClick={() => fileInput.current?.click()}>
            Choose file…
          </button>
          <input
            ref={fileInput}
            type="file"
            hidden
            multiple
            onChange={async (e) => {
              const files = [...(e.target.files ?? [])];
              e.target.value = "";
              if (!files.length) return;
              const n = await api.attachFiles(scan, files);
              if (n) load(w);
            }}
          />
        </Callout>
      )}
      {state.status === "error" && (
        <Callout kind="bad" title="Could not read values:">
          {state.message}
        </Callout>
      )}

      {loaded && (
        <>
          <div className="row small dim">
            <span className="badge prov verified">read from file</span>
            rows {fmtInt(loaded.window.row)}–{fmtInt(loaded.window.row + loaded.window.rows - 1)} · {fmtBytes(loaded.bytes)} in {loaded.ms.toFixed(0)} ms
            {loaded.window.rows < view.totalRows && <span className="faint">· statistics describe this window only</span>}
            {onOpenLab && (
              <>
                <span className="spacer" />
                <button className="btn sm" onClick={() => onOpenLab(tensor.name)}>
                  Experiment on this tensor →
                </button>
              </>
            )}
          </div>
          <StatsGrid s={loaded.data.stats} />
          <div className="grid grid-2">
            <div className="col" style={{ gap: 4 }}>
              <div className="row small">
                <strong>Distribution</strong>
                <span className="spacer" />
                <label className="check small">
                  <input type="checkbox" checked={logHist} onChange={(e) => setLogHist(e.target.checked)} /> log counts
                </label>
              </div>
              <Histogram counts={loaded.data.stats.histogram.counts} lo={loaded.data.stats.histogram.lo} hi={loaded.data.stats.histogram.hi} log={logHist} label="Histogram of the loaded values" />
            </div>
            {loaded.window.rows > 1 ? (
              <div className="col" style={{ gap: 4 }}>
                <strong className="small">Mean |x| per column (input channel)</strong>
                <LineChart values={loaded.data.colAbsMean} label="Mean absolute value per column" xName="column" yName="mean |x|" />
              </div>
            ) : (
              <div className="col" style={{ gap: 4 }}>
                <strong className="small">Values by index</strong>
                <LineChart values={loaded.data.values} label="Values by index" xName="index" yName="value" />
              </div>
            )}
          </div>
          {loaded.window.rows > 1 && (
            <>
              <div className="row small">
                <strong>Heatmap</strong>
                <span className="faint">{fmtInt(loaded.window.rows)} rows × {fmtInt(view.cols)} columns</span>
                <span className="spacer" />
                <div className="seg" role="radiogroup" aria-label="Colour scale">
                  <button role="radio" aria-checked={clipMode === "p999"} className={clipMode === "p999" ? "on" : ""} onClick={() => setClipMode("p999")}>
                    scale: 99.9th pct |x|
                  </button>
                  <button role="radio" aria-checked={clipMode === "max"} className={clipMode === "max" ? "on" : ""} onClick={() => setClipMode("max")}>
                    max |x|
                  </button>
                </div>
              </div>
              <Heatmap values={loaded.data.values} rows={loaded.window.rows} cols={view.cols} rowOffset={loaded.window.row % view.rowsPerSlice} clip={clip} label={`Heatmap of ${tensor.name}`} />
              <div className="col" style={{ gap: 4 }}>
                <strong className="small">L2 norm per row (output channel)</strong>
                <LineChart values={loaded.data.rowNorm} label="L2 norm per row" xName="row" yName="‖row‖₂" offset={loaded.window.row % view.rowsPerSlice} />
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}

function StatsGrid({ s }: { s: import("../engine/tensordata").TensorStats }) {
  const cells: [string, string, string?][] = [
    ["mean", fmtNum(s.mean)],
    ["std", fmtNum(s.std)],
    ["min", fmtNum(s.min)],
    ["max", fmtNum(s.max)],
    ["mean |x|", fmtNum(s.absMean)],
    ["RMS", fmtNum(s.rms)],
    ["median", fmtNum(s.p.p50), s.sampled ? "from a strided sample" : undefined],
    ["1st–99th pct", `${fmtNum(s.p.p1, 3)} … ${fmtNum(s.p.p99, 3)}`],
    ["excess kurtosis", fmtNum(s.kurtosis, 3), "0 for a Gaussian; large values mean heavy tails / outliers"],
    ["exact zeros", `${((s.zeros / Math.max(1, s.finite)) * 100).toPrecision(3)}%`],
    ["NaN / Inf", `${s.nan} / ${s.inf}`],
    ["values", fmtInt(s.count)],
  ];
  return (
    <div className="stats-grid">
      {cells.map(([k, v, title]) => (
        <div key={k} title={title}>
          <span>{k}</span>
          <b className="mono">{v}</b>
        </div>
      ))}
    </div>
  );
}
