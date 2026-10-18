import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { loadBenchmarks } from "../engine/benchmarks";
import { fmtBytes, fmtCount, fmtValue } from "../format";
import type { MemoryEstimate, ScanResult, ScanSummary } from "../types";
import { BarChart, Legend, SERIES } from "./charts";
import { EstimateBanner, Prov, Spinner } from "./common";

const MAX = 4;
const PRECISIONS: [string, string][] = [
  ["current", "as stored"],
  ["fp16", "FP16"],
  ["q8_0", "INT8 (Q8_0)"],
  ["q4_k_m", "4-bit (Q4_K_M)"],
];
const ARCH_KEYS = ["architecture", "n_params", "n_layers", "hidden_size", "n_heads", "n_kv_heads", "head_dim", "ffn_size", "vocab_size", "context_length", "n_experts", "n_experts_used"];

interface Loaded {
  scan: ScanResult;
  est: MemoryEstimate;
}

/** Side-by-side charts for up to four scanned models: parameters, weight memory per precision, KV cache, layers. */
export default function CompareCharts({ history, current }: { history: ScanSummary[]; current: ScanResult | null }) {
  const [ids, setIds] = useState<string[]>(() => [...new Set([current?.id, ...history.map((h) => h.id)].filter((x): x is string => !!x))].slice(0, 2));
  const [ctx, setCtx] = useState(8192);
  const [data, setData] = useState<Loaded[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stale = false;
    if (!ids.length) return setData([]);
    setBusy(true);
    setError(null);
    Promise.all(
      ids.map(async (id) => {
        const scan = await api.getScan(id);
        const est = await api.memory(id, { weight_format: "current", context_length: ctx, batch_size: 1, kv_cache_type: "f16", flash_attention: true, n_ubatch: 512, device_id: null, custom_device: null });
        return { scan, est };
      }),
    )
      .then((d) => !stale && setData(d))
      .catch((e) => !stale && setError((e as Error).message))
      .finally(() => !stale && setBusy(false));
    return () => {
      stale = true;
    };
  }, [ids, ctx]);

  const toggle = (id: string) => setIds((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : cur.length < MAX ? [...cur, id] : cur));
  const names = data.map((d) => d.scan.name);
  const fact = (s: ScanResult, k: string) => s.hyperparameters.find((f) => f.key === k);
  const weight = (e: MemoryEstimate, id: string) => e.weights.find((w) => w.id === id)?.bytes ?? null;
  const kv = (e: MemoryEstimate) => e.inference.find((c) => c.key === "kv_cache")?.bytes ?? null;
  const benches = useMemo(loadBenchmarks, []);
  const benchFor = (s: ScanResult, kind: "pp" | "tg") => {
    const files = new Set(s.files.map((f) => f.path.split(/[\\/]/).pop()));
    const rs = benches.filter((b) => files.has(b.model) && (kind === "pp" ? b.n_prompt > 0 && b.n_gen === 0 : b.n_gen > 0 && b.n_prompt === 0));
    return rs.sort((a, b) => (b.test_time ?? "").localeCompare(a.test_time ?? ""))[0] ?? null;
  };
  const series = data.map((d) => d.scan.name);

  return (
    <div className="card">
      <div className="card-head">
        <h3>Side by side</h3>
        <span className="small faint">choose up to {MAX} scanned models</span>
        {busy && <Spinner />}
      </div>
      <div className="row" style={{ gap: 6 }} role="group" aria-label="Models to compare">
        {history.slice(0, 30).map((h) => (
          <button key={h.id} className={`chip toggle ${ids.includes(h.id) ? "on" : ""}`} aria-pressed={ids.includes(h.id)} onClick={() => toggle(h.id)} disabled={!ids.includes(h.id) && ids.length >= MAX}>
            {ids.includes(h.id) && <i style={{ background: SERIES[ids.indexOf(h.id)] }} />}
            {h.name} · {h.quant_label ?? h.kind}
          </button>
        ))}
      </div>
      {error && <p className="small" style={{ color: "var(--bad)" }}>{error}</p>}
      {data.length > 0 && (
        <div className="col" style={{ gap: 18, marginTop: 14 }}>
          <Legend items={names.map((n, i) => ({ name: n, color: SERIES[i] }))} />
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th />
                  {data.map((d, i) => (
                    <th key={d.scan.id}>
                      <i className="dot" style={{ background: SERIES[i] }} /> {d.scan.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Format · quantization</td>
                  {data.map((d) => (
                    <td key={d.scan.id} className="small">
                      {d.scan.format.name} · {d.scan.quantization.label ?? "—"}
                    </td>
                  ))}
                </tr>
                {ARCH_KEYS.map((k) => {
                  const vals = data.map((d) => fact(d.scan, k));
                  if (vals.every((v) => !v)) return null;
                  const differs = new Set(vals.map((v) => JSON.stringify(v?.value ?? null))).size > 1;
                  return (
                    <tr key={k} className={differs ? "diff" : ""}>
                      <td>{vals.find(Boolean)!.label}</td>
                      {vals.map((v, i) => (
                        <td key={i} className="mono small">
                          {v ? (k === "n_params" && typeof v.value === "number" ? fmtCount(v.value) : fmtValue(v.value)) : "—"} {v && <Prov p={v.provenance} />}
                        </td>
                      ))}
                    </tr>
                  );
                })}
                <tr>
                  <td>File size</td>
                  {data.map((d) => (
                    <td key={d.scan.id}>{fmtBytes(d.scan.total_size_bytes)}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>

          <div className="grid grid-2">
            <div className="col" style={{ gap: 6 }}>
              <strong>Parameters</strong>
              <BarChart
                label="Parameter count per model"
                categories={["parameters"]}
                series={data.map((d) => ({ name: d.scan.name, values: [(fact(d.scan, "n_params")?.value as number) ?? null] }))}
                format={(v) => fmtCount(v)}
              />
            </div>
            <div className="col" style={{ gap: 6 }}>
              <strong>KV cache at {ctx.toLocaleString()} tokens (F16)</strong>
              <BarChart label="KV cache estimate per model" categories={["KV cache"]} series={data.map((d) => ({ name: d.scan.name, values: [kv(d.est)] }))} format={(v) => fmtBytes(v)} />
              <label className="field inline small">
                context
                <select value={ctx} onChange={(e) => setCtx(Number(e.target.value))}>
                  {[2048, 4096, 8192, 32768, 131072].map((c) => (
                    <option key={c} value={c}>
                      {c.toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          <div className="col" style={{ gap: 6 }}>
            <strong>Weight memory by precision</strong>
            <EstimateBanner>
              “As stored” is the bytes in the file. Other precisions replay llama.cpp's per-tensor type choice over each model's real tensor list — estimates, not files.
            </EstimateBanner>
            <BarChart label="Weight memory per precision and model" categories={PRECISIONS.map((p) => p[1])} series={data.map((d) => ({ name: d.scan.name, values: PRECISIONS.map(([id]) => weight(d.est, id)) }))} format={(v) => fmtBytes(v)} />
          </div>

          <LayerProfiles data={data} />

          <div className="col" style={{ gap: 6 }}>
            <strong>Measured throughput</strong>
            {data.some((d) => benchFor(d.scan, "pp") || benchFor(d.scan, "tg")) ? (
              <BarChart
                label="Measured throughput from imported benchmarks"
                categories={["prompt processing", "token generation"]}
                series={data.map((d) => {
                  const pp = benchFor(d.scan, "pp");
                  const tg = benchFor(d.scan, "tg");
                  return { name: d.scan.name, values: [pp?.avg_ts ?? null, tg?.avg_ts ?? null], errors: [pp?.stddev_ts ?? null, tg?.stddev_ts ?? null] };
                })}
                format={(v) => `${v.toFixed(1)} t/s`}
                missing="no benchmark imported"
              />
            ) : (
              <p className="small dim">No measured results for these files. Import llama-bench output on the Benchmarks page; results are matched by model file name.</p>
            )}
          </div>
          <p className="small faint">{series.length < 2 ? "Select another model to compare." : "Colours follow the model, in selection order."}</p>
        </div>
      )}
    </div>
  );
}

/** Bytes per layer of each model's primary stack, as small multiples on a shared scale. */
function LayerProfiles({ data }: { data: Loaded[] }) {
  const stacks = data.map((d) => d.scan.architecture.stacks.find((s) => s.primary) ?? null);
  const max = Math.max(1, ...stacks.flatMap((s) => s?.layers.map((l) => l.n_bytes) ?? []));
  return (
    <div className="col" style={{ gap: 6 }}>
      <strong>Bytes per layer (as stored)</strong>
      <div className="layer-profiles">
        {data.map((d, i) => {
          const s = stacks[i];
          return (
            <div key={d.scan.id} className="col" style={{ gap: 4 }}>
              <span className="small">
                <i className="dot" style={{ background: SERIES[i] }} /> {d.scan.name} · {s ? `${s.n_layers} layers` : "no layer stack"}
              </span>
              {s && (
                <svg viewBox={`0 0 ${Math.max(s.layers.length, 1) * 6} 40`} preserveAspectRatio="none" style={{ width: "100%", height: 48 }} role="img" aria-label={`Bytes per layer for ${d.scan.name}`}>
                  {s.layers.map((l, j) => {
                    const h = (l.n_bytes / max) * 38;
                    return (
                      <rect key={l.index} x={j * 6 + 0.5} y={40 - h} width={5} height={h} fill={SERIES[i]}>
                        <title>
                          layer {l.index}: {fmtBytes(l.n_bytes)}
                        </title>
                      </rect>
                    );
                  })}
                </svg>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
