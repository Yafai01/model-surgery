import { useEffect, useMemo, useRef, useState } from "react";
import { BROWSER_EDITION, api } from "../api";
import { type BenchRecord, configLabel, fromMeasurement, loadBenchmarks, MAX_BENCH_FILE, parseBenchFile, saveBenchmarks } from "../engine/benchmarks";
import { download, fmtBytes, fmtCount, fmtTime } from "../format";
import type { Measurement, ScanResult } from "../types";
import { BarChart } from "./charts";
import { Callout, Empty } from "./common";

type Kind = "pp" | "tg" | "mixed";
const kindOf = (r: BenchRecord): Kind => (r.n_prompt > 0 && r.n_gen > 0 ? "mixed" : r.n_prompt > 0 ? "pp" : "tg");
const KIND_LABEL: Record<Kind, string> = { pp: "Prompt processing (prefill)", tg: "Token generation (decode)", mixed: "Prompt + generation" };

export default function BenchmarksPage({ scan, onError }: { scan: ScanResult | null; onError: (m: string) => void }) {
  const [records, setRecords] = useState<BenchRecord[]>(loadBenchmarks);
  const [session, setSession] = useState<Measurement[]>([]);
  const [modelFilter, setModelFilter] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [persisted, setPersisted] = useState(true);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (BROWSER_EDITION) return;
    api.runtimeMeasurements().then(setSession).catch(() => setSession([]));
  }, []);

  const commit = (next: BenchRecord[]) => {
    setRecords(next);
    setPersisted(saveBenchmarks(next));
  };

  const onFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    let added: BenchRecord[] = [];
    const problems: string[] = [];
    for (const f of [...files]) {
      if (f.size > MAX_BENCH_FILE) {
        problems.push(`${f.name}: larger than ${MAX_BENCH_FILE / 1048576} MiB`);
        continue;
      }
      try {
        added = added.concat(parseBenchFile(await f.text(), f.name));
      } catch (e) {
        problems.push(`${f.name}: ${(e as Error).message}`);
      }
    }
    if (added.length) commit([...added, ...records]);
    setNotice(added.length ? `Imported ${added.length} result(s).` : null);
    if (problems.length) onError(`Some files were not imported — ${problems.join("; ")}`);
  };

  const models = useMemo(() => [...new Set(records.map((r) => r.model))].sort(), [records]);
  const shown = records.filter((r) => !modelFilter || r.model === modelFilter);
  // Charts show the most recent result for each (model, configuration, test); the table keeps every run.
  const latest = useMemo(() => {
    const m = new Map<string, BenchRecord>();
    for (const r of shown) {
      const k = `${r.model}|${configLabel(r)}|${r.test}`;
      const cur = m.get(k);
      if (!cur || (r.test_time ?? r.imported_at) > (cur.test_time ?? cur.imported_at)) m.set(k, r);
    }
    return [...m.values()];
  }, [shown]);
  const matching = scan ? records.filter((r) => scan.files.some((f) => f.path.split(/[\\/]/).pop() === r.model)) : [];

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Benchmarks</h2>
          <p>Measured throughput and latency from llama.cpp. Results are imported from <code>llama-bench</code> output or recorded from local runs — none are generated here.</p>
        </div>
        <div className="row">
          <button className="btn primary sm" onClick={() => input.current?.click()}>
            Import llama-bench results…
          </button>
          <input ref={input} type="file" hidden multiple accept=".json,.jsonl,.csv,application/json,text/csv" onChange={(e) => (onFiles(e.target.files), (e.target.value = ""))} />
          <button className="btn sm" disabled={!records.length} onClick={() => download("model-surgery.benchmarks.json", JSON.stringify(records, null, 2), "application/json")}>
            Export
          </button>
        </div>
      </div>

      <Callout>
        Produce a file with{" "}
        <code>
          llama-bench -m model.gguf -p 512 -n 128 -r 5 -o json &gt; bench.json
        </code>{" "}
        (JSONL and CSV output also work). Every number shown comes from that file: <code>avg_ts</code> ± <code>stddev_ts</code> tokens per second over the repetitions, plus the hardware and
        settings llama-bench recorded. Records are stored in this browser only{!persisted && " (storage is unavailable, so they will be lost on reload)"}.
      </Callout>
      {notice && <Callout kind="ok">{notice}</Callout>}

      {!BROWSER_EDITION && (
        <div className="card">
          <div className="card-head">
            <h3>Runs measured this session</h3>
            <span className="small faint">llama.cpp timings from Inference-page generations</span>
          </div>
          {session.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Model</th>
                    <th className="num">Prompt tok/s</th>
                    <th className="num">Decode tok/s</th>
                    <th className="num">First token (wall)</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {session.map((m, i) => (
                    <tr key={i}>
                      <td className="small">{fmtTime(m.at)}</td>
                      <td>{m.model_name}</td>
                      <td className="num">{m.prompt_tokens_per_s?.toFixed(1) ?? "—"}</td>
                      <td className="num">{m.decode_tokens_per_s?.toFixed(1) ?? "—"}</td>
                      <td className="num">{m.wall_first_token_ms !== null ? `${m.wall_first_token_ms.toFixed(0)} ms` : "—"}</td>
                      <td>
                        <button className="btn sm" onClick={() => commit([...fromMeasurement(m), ...records])}>
                          Save to history
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="small dim">No generations yet. Runs on the Inference page appear here with llama.cpp's prompt and decode timings.</p>
          )}
        </div>
      )}

      {!records.length ? (
        <Empty title="No benchmark results yet">
          <p className="dim">Import a llama-bench JSON, JSONL or CSV file to chart throughput across models, quantizations and hardware.</p>
        </Empty>
      ) : (
        <>
          <div className="row">
            <label className="field inline">
              Model
              <select value={modelFilter} onChange={(e) => setModelFilter(e.target.value)}>
                <option value="">all ({models.length})</option>
                {models.map((m) => (
                  <option key={m}>{m}</option>
                ))}
              </select>
            </label>
            {scan && matching.length > 0 && (
              <span className="small dim">
                {matching.length} result(s) are for the open model's file ({scan.files[0]?.path.split(/[\\/]/).pop()}).
              </span>
            )}
          </div>
          {(["pp", "tg", "mixed"] as Kind[]).map((k) => {
            const rows = latest.filter((r) => kindOf(r) === k).sort((a, b) => b.avg_ts - a.avg_ts);
            if (!rows.length) return null;
            const tests = [...new Set(rows.map((r) => r.test))];
            return (
              <div className="card" key={k}>
                <div className="card-head">
                  <h3>{KIND_LABEL[k]}</h3>
                  <span className="small faint">tokens per second, higher is better · whisker = ± standard deviation · latest result per configuration</span>
                </div>
                <BarChart
                  label={`${KIND_LABEL[k]} throughput`}
                  categories={rows.slice(0, 24).map((r) => `${r.model} · ${r.test}${configLabel(r) ? ` · ${configLabel(r)}` : ""}`)}
                  series={[{ name: "tokens/s", values: rows.slice(0, 24).map((r) => r.avg_ts), errors: rows.slice(0, 24).map((r) => r.stddev_ts) }]}
                  format={(v) => `${v.toFixed(v < 10 ? 2 : 1)} t/s`}
                />
                {tests.length > 1 && <p className="small faint">Different test sizes ({tests.join(", ")}) are not directly comparable.</p>}
                {rows.length > 24 && <p className="small faint">Showing the 24 fastest of {rows.length}; filter by model to see the rest.</p>}
              </div>
            );
          })}
          <div className="card">
            <div className="card-head">
              <h3>All results</h3>
              <span className="spacer" />
              <button
                className="btn sm danger"
                onClick={() => {
                  if (confirm(`Delete ${shown.length} stored result(s)?`)) commit(records.filter((r) => !shown.includes(r)));
                }}
              >
                Delete {modelFilter ? "these" : "all"}
              </button>
            </div>
            <div className="table-wrap" style={{ maxHeight: 420 }}>
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Test</th>
                    <th className="num">tok/s</th>
                    <th className="num">ms/token</th>
                    <th>Settings</th>
                    <th>Hardware</th>
                    <th>Source</th>
                    <th>When</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {shown.map((r) => (
                    <tr key={r.id}>
                      <td className="small break">
                        {r.model}
                        <div className="faint">
                          {[r.model_type, r.model_size_bytes ? fmtBytes(r.model_size_bytes) : null, r.model_n_params ? `${fmtCount(r.model_n_params)} params` : null].filter(Boolean).join(" · ")}
                        </div>
                      </td>
                      <td className="mono small nowrap">{r.test}</td>
                      <td className="num nowrap">
                        {r.avg_ts.toFixed(2)}
                        {r.stddev_ts !== null && <span className="faint"> ± {r.stddev_ts.toFixed(2)}</span>}
                      </td>
                      <td className="num">{(1000 / r.avg_ts).toFixed(2)}</td>
                      <td className="small">
                        {configLabel(r) || "—"}
                        {(r.type_k || r.n_batch) && <div className="faint">{[r.type_k && `KV ${r.type_k}/${r.type_v ?? "?"}`, r.n_batch && `batch ${r.n_batch}`].filter(Boolean).join(" · ")}</div>}
                      </td>
                      <td className="small break">{[r.gpu, r.cpu].filter(Boolean).join(" · ") || "—"}</td>
                      <td className="small">
                        {r.source === "llama-bench" ? `llama-bench${r.build ? ` (${r.build})` : ""}` : "Model Surgery run"}
                        {r.samples !== null && <div className="faint">{r.samples} sample(s)</div>}
                      </td>
                      <td className="small nowrap">{fmtTime(r.test_time ?? r.imported_at)}</td>
                      <td>
                        <button className="btn ghost sm" aria-label="Delete result" onClick={() => commit(records.filter((x) => x.id !== r.id))}>
                          ✕
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
