import { useEffect, useMemo, useState } from "react";
import { type ExperimentMetrics, type ExperimentOp, describeOp } from "../engine/experiments";
import { GGML_BY_NAME } from "../engine/ggml";
import { codecFor, matrixView } from "../engine/tensordata";
import { type ExperimentWorkResult, work } from "../engine/tensorwork";
import { fmtBytes, fmtInt, fmtTime } from "../format";
import type { ScanResult, TensorRecord } from "../types";
import { BarChart, Histogram, fmtNum } from "./charts";
import { Callout, Spinner } from "./common";
import Heatmap from "./Heatmap";
import { sourceLabel, useTensorValues } from "./useTensorValues";

interface RunRecord {
  id: string;
  at: string;
  model: string;
  scanId: string;
  tensor: string;
  dtype: string;
  window: { row: number; rows: number; cols: number };
  op: ExperimentOp;
  description: string;
  metrics: ExperimentMetrics;
}

const KEY = "model-surgery:experiments";
const MAX_RUNS = 200;
const LAB_WINDOW = 262_144;

function loadRuns(): RunRecord[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}
function saveRuns(r: RunRecord[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(r.slice(0, MAX_RUNS)));
  } catch {
    /* history stays in memory for this session */
  }
}

const DEFAULT_QUANT: ExperimentOp = { kind: "quant", bits: 4, symmetric: true, granularity: "block", blockSize: 32 };
const DEFAULT_PRUNE: ExperimentOp = { kind: "prune", method: "magnitude", sparsity: 0.5, n: 2, m: 4 };

/** Matrices whose values can be decoded: the useful targets for quantization and pruning experiments. */
function candidates(scan: ScanResult): TensorRecord[] {
  return scan.tensors.filter((t) => t.shape.length >= 2 && codecFor(t).decodable && matrixView(t) && t.offset !== null);
}

export default function ExperimentLab({ scan, focus }: { scan: ScanResult; focus?: string | null }) {
  const list = useMemo(() => candidates(scan), [scan]);
  const initial = (focus && list.find((t) => t.name === focus)) || list.find((t) => t.role === "q" && t.layer === 0) || list.find((t) => t.layer !== null) || list[0] || null;
  const [name, setName] = useState<string | null>(initial?.name ?? null);
  const tensor = list.find((t) => t.name === name) ?? null;
  const { view, state, load, plan } = useTensorValues(scan, tensor);
  const [quant, setQuant] = useState<ExperimentOp>(DEFAULT_QUANT);
  const [prune, setPrune] = useState<ExperimentOp>(DEFAULT_PRUNE);
  const [kind, setKind] = useState<"quant" | "prune">("quant");
  const [result, setResult] = useState<(ExperimentWorkResult & { op: ExperimentOp }) | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunRecord[]>(loadRuns);

  useEffect(() => {
    if (focus && list.some((t) => t.name === focus)) setName(focus);
  }, [focus, list]);
  useEffect(() => {
    setResult(null);
    setError(null);
  }, [name]);
  useEffect(() => setResult(null), [state]);

  const op = kind === "quant" ? quant : prune;
  const loaded = state.status === "loaded" ? state : null;
  const w = plan(0, LAB_WINDOW);
  const sourceQuantized = !!tensor && !!GGML_BY_NAME.get(tensor.dtype)?.quantized;

  const reset = () => {
    setQuant(DEFAULT_QUANT);
    setPrune(DEFAULT_PRUNE);
    setKind("quant");
    setResult(null);
    setError(null);
  };

  const run = async () => {
    if (!loaded || !view || !tensor) return;
    setRunning(true);
    setError(null);
    try {
      const values = loaded.data.values; // structured-cloned into the worker: the loaded original is never modified
      const r = await work({ kind: "experiment", values, rows: loaded.window.rows, cols: view.cols, op });
      setResult({ ...r, op });
      const rec: RunRecord = {
        id: crypto.randomUUID?.() ?? String(Date.now()),
        at: new Date().toISOString(),
        model: scan.name,
        scanId: scan.id,
        tensor: tensor.name,
        dtype: tensor.dtype,
        window: { row: loaded.window.row, rows: loaded.window.rows, cols: view.cols },
        op,
        description: describeOp(op),
        metrics: r.metrics,
      };
      setRuns((prev) => {
        const next = [rec, ...prev].slice(0, MAX_RUNS);
        saveRuns(next);
        return next;
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const overlay = useMemo(() => {
    if (!result || !loaded) return null;
    const { lo, hi, counts } = loaded.data.stats.histogram;
    const c = new Array<number>(counts.length).fill(0);
    const span = hi - lo || 1;
    for (const v of result.recon) {
      const i = Math.floor(((v - lo) / span) * counts.length);
      if (i >= 0 && i <= counts.length) c[Math.min(counts.length - 1, i)]++;
    }
    return c;
  }, [result, loaded]);

  const forThis = runs.filter((r) => r.scanId === scan.id);

  if (!list.length)
    return (
      <div className="page">
        <h2>Experiment lab</h2>
        <Callout kind="warn">This model has no matrix tensors whose values can be decoded (formats such as IQ2/IQ3 lookup-grid quantization are not decoded), so there is nothing to experiment on.</Callout>
      </div>
    );

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Experiment lab</h2>
          <p>Simulate quantization and pruning on real weights read from this model, and measure the error they introduce.</p>
        </div>
        <button className="btn sm" onClick={reset}>
          Reset settings
        </button>
      </div>
      <div className="estimate-banner" role="note">
        <span aria-hidden>⚗</span>
        <span>
          <strong>Simulation.</strong> Operations run on an in-memory copy of a window of real values. The model file is opened read-only and never changed. These are plain
          round-to-nearest quantizers and magnitude pruning — not llama.cpp's k-quants, GPTQ or AWQ, which reduce error further with search and calibration data. Use the Quantize page
          (local app) to produce real quantized files.
        </span>
      </div>

      <div className="grid lab-grid">
        <div className="card col" style={{ gap: 14, alignSelf: "start" }}>
          <h3>1 · Source tensor</h3>
          <label className="field">
            Tensor
            <select value={name ?? ""} onChange={(e) => setName(e.target.value)}>
              {list.map((t) => (
                <option key={t.name} value={t.name}>
                  {t.name} · {t.dtype}
                </option>
              ))}
            </select>
          </label>
          {tensor && view && w && (
            <>
              <div className="small dim">
                Reads rows {fmtInt(w.row)}–{fmtInt(w.row + w.rows - 1)} ({fmtInt(w.rows * view.cols)} values, {fmtBytes(w.rows * view.rowBytes)}) from {sourceLabel(scan)}.
              </div>
              <button className="btn" onClick={() => load(w)} disabled={state.status === "loading"}>
                {state.status === "loading" && <Spinner />} {loaded ? "Reload values" : "Read values"}
              </button>
            </>
          )}
          {state.status === "error" && <Callout kind="bad">{state.message}</Callout>}
          {state.status === "needs_files" && <Callout kind="warn">{state.message}. Open the tensor in the Tensor explorer to re-attach the file.</Callout>}
          {loaded && (
            <div className="small">
              <span className="badge prov verified">read from file</span> {fmtInt(loaded.data.stats.count)} values · std {fmtNum(loaded.data.stats.std)} · max |x| {fmtNum(loaded.data.stats.absMax)}
            </div>
          )}
          {sourceQuantized && (
            <p className="small faint">
              This tensor is stored as {tensor!.dtype}. The baseline is its dequantized values, not the original training weights, so errors add on top of the existing quantization.
            </p>
          )}

          <h3>2 · Operation</h3>
          <div className="seg" role="radiogroup" aria-label="Operation">
            <button role="radio" aria-checked={kind === "quant"} className={kind === "quant" ? "on" : ""} onClick={() => setKind("quant")}>
              Quantize
            </button>
            <button role="radio" aria-checked={kind === "prune"} className={kind === "prune" ? "on" : ""} onClick={() => setKind("prune")}>
              Prune
            </button>
          </div>
          {kind === "quant" && quant.kind === "quant" && (
            <>
              <label className="field">
                Bits
                <select value={quant.bits} onChange={(e) => setQuant({ ...quant, bits: Number(e.target.value) as 8 })}>
                  {[8, 6, 5, 4, 3, 2].map((b) => (
                    <option key={b} value={b}>
                      INT{b}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                Scale granularity
                <select value={quant.granularity} onChange={(e) => setQuant({ ...quant, granularity: e.target.value as "block" })}>
                  <option value="block">per block (along each row)</option>
                  <option value="row">per row (output channel)</option>
                  <option value="tensor">per tensor (one scale)</option>
                </select>
              </label>
              {quant.granularity === "block" && (
                <label className="field">
                  Block size
                  <select value={quant.blockSize} onChange={(e) => setQuant({ ...quant, blockSize: Number(e.target.value) })}>
                    {[16, 32, 64, 128, 256].map((b) => (
                      <option key={b} value={b} disabled={!!view && view.cols % b !== 0}>
                        {b}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="check">
                <input type="checkbox" checked={quant.symmetric} onChange={(e) => setQuant({ ...quant, symmetric: e.target.checked })} />
                <span>Symmetric (scale only; asymmetric adds a zero point)</span>
              </label>
              <p className="small faint">
                q = round(x / s), s = {quant.symmetric ? `max|x| / ${2 ** (quant.bits - 1) - 1}` : `(max − min) / ${2 ** quant.bits - 1}`} per group; scales stored as FP16.
              </p>
            </>
          )}
          {kind === "prune" && prune.kind === "prune" && (
            <>
              <label className="field">
                Method
                <select value={prune.method} onChange={(e) => setPrune({ ...prune, method: e.target.value as "magnitude" })}>
                  <option value="magnitude">Unstructured: smallest |x| first</option>
                  <option value="n_m">Semi-structured N:M (keep N largest of every M)</option>
                  <option value="rows">Structured: remove rows with the smallest L2 norm</option>
                </select>
              </label>
              {prune.method === "n_m" ? (
                <label className="field">
                  Pattern
                  <select value={`${prune.n}:${prune.m}`} onChange={(e) => {
                    const [n, m] = e.target.value.split(":").map(Number);
                    setPrune({ ...prune, n, m });
                  }}>
                    <option value="2:4">2:4 (50%, NVIDIA sparse tensor cores)</option>
                    <option value="1:4">1:4 (75%)</option>
                    <option value="4:8">4:8 (50%)</option>
                  </select>
                </label>
              ) : (
                <label className="field">
                  Sparsity: <span className="mono">{Math.round(prune.sparsity * 100)}%</span>
                  <input type="range" min={0} max={0.95} step={0.05} value={prune.sparsity} onChange={(e) => setPrune({ ...prune, sparsity: Number(e.target.value) })} />
                </label>
              )}
            </>
          )}
          <button className="btn primary" onClick={run} disabled={!loaded || running}>
            {running && <Spinner />} Run experiment
          </button>
          {!loaded && <p className="small faint">Read the source values first.</p>}
          {error && <Callout kind="bad">{error}</Callout>}
        </div>

        <div className="col" style={{ gap: 18, minWidth: 0 }}>
          {!result && (
            <div className="card empty">
              <h3>No result yet</h3>
              <p className="dim">Read a tensor window, choose an operation and run it. Results appear here and are added to the history below.</p>
            </div>
          )}
          {result && loaded && view && (
            <>
              <div className="card">
                <div className="card-head">
                  <h3>{describeOp(result.op)}</h3>
                  <span className="badge warn">simulated</span>
                </div>
                <MetricGrid m={result.metrics} />
                <p className="small faint">
                  Output error uses {result.metrics.nProbe} seeded random N(0, 1) input vectors — a synthetic proxy for how much the layer's output changes, not a measurement with real
                  activations or a perplexity result.
                </p>
              </div>
              <div className="card">
                <div className="card-head">
                  <h3>Distribution before and after</h3>
                </div>
                <Histogram counts={loaded.data.stats.histogram.counts} lo={loaded.data.stats.histogram.lo} hi={loaded.data.stats.histogram.hi} overlay={overlay ? { counts: overlay, name: "after" } : undefined} log label="Histogram of original values with the result outlined" />
                <div className="chart-legend">
                  <span>
                    <i style={{ background: "var(--series-1)", opacity: 0.45 }} />
                    original (read from file)
                  </span>
                  <span>
                    <i style={{ background: "var(--series-2)" }} />
                    after {result.op.kind === "quant" ? "quantize → dequantize" : "pruning"}
                  </span>
                  <span className="faint">log counts</span>
                </div>
              </div>
              <div className="card">
                <div className="card-head">
                  <h3>Error map (result − original)</h3>
                  <span className="small faint">blue: value decreased · red: increased</span>
                </div>
                <Heatmap values={result.error} rows={loaded.window.rows} cols={view.cols} rowOffset={loaded.window.row} clip={Math.max(Math.abs(result.errorStats.p.p01), Math.abs(result.errorStats.p.p999)) || 1} label="Heatmap of the error introduced" height={260} />
              </div>
            </>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <h3>Experiment history</h3>
          <span className="small faint">stored in this browser · {runs.length} run(s) across all models</span>
          <span className="spacer" />
          <button className="btn sm danger" disabled={!runs.length} onClick={() => (setRuns([]), saveRuns([]))}>
            Clear history
          </button>
        </div>
        {forThis.length > 1 && (
          <BarChart
            label="Relative weight error per run"
            categories={forThis.slice(0, 12).map((r) => `${r.tensor.split(".").slice(-3).join(".")} · ${r.description}`)}
            series={[{ name: "relative error", values: forThis.slice(0, 12).map((r) => r.metrics.relError * 100) }]}
            format={(v) => `${v.toPrecision(3)}%`}
          />
        )}
        {runs.length ? (
          <div className="table-wrap" style={{ maxHeight: 360, marginTop: 12 }}>
            <table>
              <thead>
                <tr>
                  <th>When</th>
                  <th>Model · tensor</th>
                  <th>Operation</th>
                  <th className="num">Rel. error</th>
                  <th className="num">SNR</th>
                  <th className="num">Output err.</th>
                  <th className="num">Sparsity</th>
                  <th className="num">Bits/w</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.id}>
                    <td className="small nowrap">{fmtTime(r.at)}</td>
                    <td className="small break">
                      {r.model}
                      <div className="mono faint">
                        {r.tensor} ({r.dtype}) rows {r.window.row}–{r.window.row + r.window.rows - 1}
                      </div>
                    </td>
                    <td className="small">{r.description}</td>
                    <td className="num">{(r.metrics.relError * 100).toPrecision(3)}%</td>
                    <td className="num">{Number.isFinite(r.metrics.snrDb) ? `${r.metrics.snrDb.toFixed(1)} dB` : "∞"}</td>
                    <td className="num">{(r.metrics.outputRelError * 100).toPrecision(3)}%</td>
                    <td className="num">{(r.metrics.sparsity * 100).toFixed(1)}%</td>
                    <td className="num">{r.metrics.bitsPerWeight?.toFixed(2) ?? "—"}</td>
                    <td>
                      <button
                        className="btn ghost sm"
                        aria-label="Remove run"
                        onClick={() =>
                          setRuns((prev) => {
                            const next = prev.filter((x) => x.id !== r.id);
                            saveRuns(next);
                            return next;
                          })
                        }
                      >
                        ✕
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="dim small">No experiments yet.</p>
        )}
      </div>
    </div>
  );
}

function MetricGrid({ m }: { m: ExperimentMetrics }) {
  const cells: [string, string, string][] = [
    ["Relative error ‖W−Ŵ‖/‖W‖", `${(m.relError * 100).toPrecision(3)}%`, "Frobenius norm of the error relative to the original"],
    ["SNR", Number.isFinite(m.snrDb) ? `${m.snrDb.toFixed(1)} dB` : "∞", "10·log10(Σx² / Σe²)"],
    ["Cosine similarity", m.cosine.toFixed(5), "between original and result, flattened"],
    ["Output error (synthetic)", `${(m.outputRelError * 100).toPrecision(3)}%`, "‖(W−Ŵ)x‖ / ‖Wx‖ over random inputs"],
    ["Max |error|", fmtNum(m.maxAbsError), "largest single-element error"],
    ["Sparsity", `${(m.sparsity * 100).toFixed(1)}%`, "exact zeros after the operation"],
    ["Bits per weight", m.bitsPerWeight === null ? "—" : m.bitsPerWeight.toFixed(3), "including FP16 scale overhead"],
    ["RMSE", fmtNum(m.rmse), "root mean squared error"],
  ];
  return (
    <div className="stats-grid">
      {cells.map(([k, v, t]) => (
        <div key={k} title={t}>
          <span>{k}</span>
          <b className="mono">{v}</b>
        </div>
      ))}
    </div>
  );
}
