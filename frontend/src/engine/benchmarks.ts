// Benchmark results: imported from llama.cpp's `llama-bench` (-o json | jsonl | csv) or recorded from local
// llama-server runs. Only measured numbers are stored; nothing is synthesised. Records stay in this browser.

import type { Measurement } from "../types";

export interface BenchRecord {
  id: string;
  /** "llama-bench" (imported file) or "model-surgery" (a generation run measured by the local app). */
  source: "llama-bench" | "model-surgery";
  imported_at: string;
  file: string | null;
  model: string;
  model_type: string | null;
  model_size_bytes: number | null;
  model_n_params: number | null;
  test: string;
  n_prompt: number;
  n_gen: number;
  n_depth: number;
  avg_ts: number;
  stddev_ts: number | null;
  avg_ms: number | null;
  backend: string | null;
  cpu: string | null;
  gpu: string | null;
  n_gpu_layers: number | null;
  n_threads: number | null;
  n_batch: number | null;
  flash_attn: string | null;
  type_k: string | null;
  type_v: string | null;
  build: string | null;
  test_time: string | null;
  samples: number | null;
}

export class BenchParseError extends Error {}

export const MAX_BENCH_FILE = 5 * 1024 * 1024;
const KEY = "model-surgery:benchmarks";
const MAX_RECORDS = 5000;

const num = (v: unknown): number | null => {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) return Number(v);
  return null;
};
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim().slice(0, 300) : typeof v === "number" || typeof v === "boolean" ? String(v) : null);

export function testName(nPrompt: number, nGen: number, nDepth: number): string {
  const base = nPrompt > 0 && nGen > 0 ? `pp${nPrompt}+tg${nGen}` : nPrompt > 0 ? `pp${nPrompt}` : `tg${nGen}`;
  return nDepth > 0 ? `${base} @ d${nDepth}` : base;
}

const uid = () => (typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`);

/** One llama-bench result row → record. Rows without a model, a test size and a throughput are rejected. */
function fromLlamaBench(r: Record<string, unknown>, file: string | null, at: string): BenchRecord {
  const model = str(r.model_filename) ?? str(r.model_type);
  const nPrompt = num(r.n_prompt) ?? 0;
  const nGen = num(r.n_gen) ?? 0;
  const avg = num(r.avg_ts);
  if (!model) throw new BenchParseError("a row has no model_filename or model_type");
  if (avg === null || avg <= 0) throw new BenchParseError(`a row for ${model} has no positive avg_ts`);
  if (nPrompt <= 0 && nGen <= 0) throw new BenchParseError(`a row for ${model} has neither n_prompt nor n_gen`);
  const depth = num(r.n_depth) ?? 0;
  const samples = Array.isArray(r.samples_ts) ? r.samples_ts.length : typeof r.samples_ts === "string" ? r.samples_ts.split(/[;,\s]+/).filter(Boolean).length : null;
  const avgNs = num(r.avg_ns);
  return {
    id: uid(),
    source: "llama-bench",
    imported_at: at,
    file,
    model: model.split(/[\\/]/).pop()!,
    model_type: str(r.model_type),
    model_size_bytes: num(r.model_size),
    model_n_params: num(r.model_n_params),
    test: testName(nPrompt, nGen, depth),
    n_prompt: nPrompt,
    n_gen: nGen,
    n_depth: depth,
    avg_ts: avg,
    stddev_ts: num(r.stddev_ts),
    avg_ms: avgNs !== null ? avgNs / 1e6 : null,
    backend: str(r.backends) ?? str(r.backend),
    cpu: str(r.cpu_info),
    gpu: str(r.gpu_info),
    n_gpu_layers: num(r.n_gpu_layers),
    n_threads: num(r.n_threads),
    n_batch: num(r.n_batch),
    flash_attn: str(r.flash_attn),
    type_k: str(r.type_k),
    type_v: str(r.type_v),
    build: str(r.build_commit) ?? str(r.build_number),
    test_time: str(r.test_time),
    samples,
  };
}

/** Minimal RFC 4180 CSV reader (quoted fields, doubled quotes, CRLF). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') {
        if (text[i + 1] === '"') (field += '"'), i++;
        else q = false;
      } else field += c;
    } else if (c === '"') q = true;
    else if (c === ",") row.push(field), (field = "");
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
    } else field += c;
  }
  row.push(field);
  if (row.some((x) => x !== "")) rows.push(row);
  return rows;
}

/** Parses llama-bench output in JSON, JSONL or CSV form. Throws BenchParseError with a reason. */
export function parseBenchFile(text: string, file: string | null = null, at = new Date().toISOString()): BenchRecord[] {
  if (text.length > MAX_BENCH_FILE) throw new BenchParseError(`file is larger than ${MAX_BENCH_FILE / 1048576} MiB`);
  const t = text.replace(/^﻿/, "").trim();
  if (!t) throw new BenchParseError("file is empty");
  let rows: Record<string, unknown>[];
  if (t.startsWith("[")) {
    let v: unknown;
    try {
      v = JSON.parse(t);
    } catch (e) {
      throw new BenchParseError(`not valid JSON: ${(e as Error).message}`);
    }
    if (!Array.isArray(v) || !v.every((x) => typeof x === "object" && x !== null && !Array.isArray(x))) throw new BenchParseError("expected a JSON array of result objects (llama-bench -o json)");
    rows = v as Record<string, unknown>[];
  } else if (t.startsWith("{")) {
    rows = t.split(/\r?\n/).filter((l) => l.trim()).map((l, i) => {
      try {
        const v = JSON.parse(l);
        if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error("not an object");
        return v as Record<string, unknown>;
      } catch (e) {
        throw new BenchParseError(`line ${i + 1} is not a JSON object (${(e as Error).message})`);
      }
    });
  } else {
    const csv = parseCsv(t);
    const head = csv[0]?.map((h) => h.trim());
    if (!head || !head.includes("avg_ts")) throw new BenchParseError("unrecognised format: expected llama-bench output as JSON (-o json), JSONL (-o jsonl) or CSV (-o csv)");
    rows = csv.slice(1).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ""])));
  }
  if (!rows.length) throw new BenchParseError("no result rows");
  if (rows.length > MAX_RECORDS) throw new BenchParseError(`too many rows (${rows.length}; limit ${MAX_RECORDS})`);
  return rows.map((r) => fromLlamaBench(r, file, at));
}

/** A generation run measured by the local app (llama.cpp's own timings) as benchmark records. */
export function fromMeasurement(m: Measurement): BenchRecord[] {
  const base = {
    source: "model-surgery" as const,
    imported_at: m.at,
    file: null,
    model: m.model_name ?? "unknown model",
    model_type: null,
    model_size_bytes: null,
    model_n_params: null,
    n_depth: 0,
    stddev_ts: null,
    backend: "llama-server",
    cpu: null,
    gpu: null,
    n_gpu_layers: m.gpu_layers_offloaded,
    n_threads: null,
    n_batch: null,
    flash_attn: null,
    type_k: null,
    type_v: null,
    build: null,
    test_time: m.at,
    samples: 1,
  };
  const out: BenchRecord[] = [];
  if (m.prompt_tokens && m.prompt_tokens_per_s) out.push({ ...base, id: uid(), test: testName(m.prompt_tokens, 0, 0), n_prompt: m.prompt_tokens, n_gen: 0, avg_ts: m.prompt_tokens_per_s, avg_ms: m.prompt_ms });
  if (m.generated_tokens && m.decode_tokens_per_s) out.push({ ...base, id: uid(), test: testName(0, m.generated_tokens, 0), n_prompt: 0, n_gen: m.generated_tokens, avg_ts: m.decode_tokens_per_s, avg_ms: m.decode_ms });
  return out;
}

export function loadBenchmarks(): BenchRecord[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? (v as BenchRecord[]).filter((r) => r && typeof r.avg_ts === "number" && typeof r.model === "string") : [];
  } catch {
    return [];
  }
}

export function saveBenchmarks(r: BenchRecord[]): boolean {
  try {
    localStorage.setItem(KEY, JSON.stringify(r.slice(0, MAX_RECORDS)));
    return true;
  } catch {
    return false;
  }
}

/** Configuration that distinguishes otherwise-identical tests (shown next to the model name). */
export function configLabel(r: BenchRecord): string {
  const parts = [r.backend, r.n_gpu_layers !== null ? `ngl ${r.n_gpu_layers}` : null, r.n_threads !== null ? `${r.n_threads} thr` : null, r.flash_attn && r.flash_attn !== "0" && r.flash_attn !== "false" ? "FA" : null];
  return parts.filter(Boolean).join(" · ");
}
