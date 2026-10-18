import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { BenchParseError, configLabel, fromMeasurement, parseBenchFile, parseCsv } from "./benchmarks";
import { bitsPerWeight, measure, runExperiment } from "./experiments";
import { shapeFlow } from "./shapeflow";
import { scanFiles } from "./scanner";
import { MemFile, ggufBytes, llamaLike } from "../test/fixtures";

// Real `llama-bench -o json` output (llama.cpp b8562, RTX 2050), model path shortened.
const BENCH = readFileSync(resolve(__dirname, "../test/llama-bench-gemma3-1b.json"), "utf8");

describe("llama-bench import", () => {
  it("parses real JSON output", () => {
    const r = parseBenchFile(BENCH, "bench.json", "2026-10-18T00:00:00Z");
    expect(r).toHaveLength(2);
    expect(r[0]).toMatchObject({ source: "llama-bench", model: "gemma-3-1b-it-Q4_K_M.gguf", test: "pp64", n_prompt: 64, avg_ts: 2619.68548, stddev_ts: 592.175772, gpu: "NVIDIA GeForce RTX 2050", backend: "CUDA", n_gpu_layers: 99, samples: 2, build: "c46758d28" });
    expect(r[1]).toMatchObject({ test: "tg16", n_gen: 16, avg_ts: 100.86358 });
    expect(r[1].avg_ms).toBeCloseTo(158.6337, 4);
    expect(configLabel(r[1])).toBe("CUDA · ngl 99 · 6 thr"); // flash_attn=false is not shown as FA
  });
  it("parses JSONL and CSV forms of the same rows", () => {
    const rows = JSON.parse(BENCH) as Record<string, unknown>[];
    expect(parseBenchFile(rows.map((x) => JSON.stringify(x)).join("\n"))).toHaveLength(2);
    const keys = ["model_filename", "model_type", "n_prompt", "n_gen", "avg_ts", "stddev_ts", "samples_ts"];
    const csv = [keys.join(","), ...rows.map((x) => keys.map((k) => `"${String(x[k]).replace(/"/g, '""')}"`).join(","))].join("\r\n");
    const r = parseBenchFile(csv);
    expect(r.map((x) => [x.test, x.avg_ts, x.samples])).toEqual([["pp64", 2619.68548, 2], ["tg16", 100.86358, 2]]);
  });
  it("rejects files that are not llama-bench results", () => {
    expect(() => parseBenchFile("")).toThrow(BenchParseError);
    expect(() => parseBenchFile("hello,world\n1,2")).toThrow(/unrecognised format/);
    expect(() => parseBenchFile('[{"model_filename":"m.gguf","n_prompt":512}]')).toThrow(/avg_ts/);
    expect(() => parseBenchFile('[{"model_filename":"m.gguf","avg_ts":5}]')).toThrow(/n_prompt nor n_gen/);
    expect(() => parseBenchFile("[1,2]")).toThrow(/array of result objects/);
  });
  it("csv reader handles quotes and newlines in fields", () => {
    expect(parseCsv('a,"b ""q""",c\n"x\ny",2,3\n')).toEqual([["a", 'b "q"', "c"], ["x\ny", "2", "3"]]);
  });
  it("local runs become records only for the phases that were measured", () => {
    const base = { at: "t", scan_id: null, model_name: "m", n_ctx: 4096, gpu_layers_offloaded: 0, wall_first_token_ms: 10, wall_total_ms: 20, process_rss_bytes: null, stop_type: null };
    expect(fromMeasurement({ ...base, prompt_tokens: 12, prompt_ms: 30, prompt_tokens_per_s: 400, generated_tokens: 0, decode_ms: null, decode_tokens_per_s: null }).map((r) => r.test)).toEqual(["pp12"]);
  });
});

describe("experiments", () => {
  const rows = 8;
  const cols = 64;
  // No exact zeros in the input, so measured sparsity counts only what pruning removed.
  const x = new Float32Array(rows * cols).map((_, i) => Math.sin(i * 0.37 + 0.1) * (1 + (i % 7)));

  it("8-bit per-block quantization is near-lossless and leaves the input untouched", () => {
    const copy = Float32Array.from(x);
    const r = runExperiment(x, rows, cols, { kind: "quant", bits: 8, symmetric: true, granularity: "block", blockSize: 32 });
    expect(x).toEqual(copy);
    expect(r.metrics.relError).toBeLessThan(0.01);
    expect(r.metrics.snrDb).toBeGreaterThan(40);
    expect(r.metrics.bitsPerWeight).toBe(8.5); // one FP16 scale per 32 values
  });
  it("fewer bits and coarser scales mean more error", () => {
    const e = (bits: 8 | 4 | 2, g: "block" | "tensor") => runExperiment(x, rows, cols, { kind: "quant", bits, symmetric: true, granularity: g, blockSize: 32 }).metrics.relError;
    expect(e(4, "block")).toBeGreaterThan(e(8, "block"));
    expect(e(2, "block")).toBeGreaterThan(e(4, "block"));
    expect(e(4, "tensor")).toBeGreaterThan(e(4, "block"));
  });
  it("symmetric quantization keeps values on the grid", () => {
    const r = runExperiment(x, rows, cols, { kind: "quant", bits: 4, symmetric: true, granularity: "tensor", blockSize: 32 });
    const levels = new Set(r.recon);
    expect(levels.size).toBeLessThanOrEqual(15); // −7 … 7
  });
  it("pruning hits its target sparsity exactly", () => {
    const m = runExperiment(x, rows, cols, { kind: "prune", method: "magnitude", sparsity: 0.5, n: 2, m: 4 });
    expect(m.metrics.sparsity).toBe(0.5);
    const nm = runExperiment(x, rows, cols, { kind: "prune", method: "n_m", sparsity: 0, n: 2, m: 4 });
    for (let s = 0; s < nm.recon.length; s += 4) expect([...nm.recon.slice(s, s + 4)].filter((v) => v !== 0).length).toBeLessThanOrEqual(2);
    const rw = runExperiment(x, rows, cols, { kind: "prune", method: "rows", sparsity: 0.25, n: 2, m: 4 });
    expect(rw.metrics.sparsity).toBe(0.25);
  });
  it("metrics: identical input has zero error", () => {
    const m = measure(x, x, rows, cols, null);
    expect(m.relError).toBe(0);
    expect(m.snrDb).toBe(Infinity);
    expect(m.outputRelError).toBe(0);
    expect(m.cosine).toBeCloseTo(1, 12);
  });
  it("refuses non-finite inputs and mismatched block sizes", () => {
    const bad = Float32Array.from(x);
    bad[3] = NaN;
    expect(() => runExperiment(bad, rows, cols, { kind: "prune", method: "magnitude", sparsity: 0.1, n: 2, m: 4 })).toThrow(/NaN/);
    expect(() => runExperiment(x, rows, cols, { kind: "quant", bits: 4, symmetric: true, granularity: "block", blockSize: 48 })).toThrow(/does not divide/);
    expect(bitsPerWeight({ kind: "quant", bits: 4, symmetric: false, granularity: "row", blockSize: 0 }, rows, cols)).toBe(4.5);
  });
});

describe("shape flow", () => {
  it("checks projection shapes against the model's metadata", async () => {
    const { kv, tensors } = llamaLike({ nLayers: 1 });
    const scan = await scanFiles([new MemFile("m.gguf", ggufBytes(kv, tensors))]);
    const q = shapeFlow(scan, scan.tensors.find((t) => t.name === "blk.0.attn_q.weight")!)!;
    expect(q.op).toMatch(/Query/);
    expect(q.checks.every((c) => c.ok)).toBe(true);
    const k = shapeFlow(scan, scan.tensors.find((t) => t.name === "blk.0.attn_k.weight")!)!;
    expect(k.steps.some((s) => /GQA/.test(s.label))).toBe(true);
    const down = shapeFlow(scan, scan.tensors.find((t) => t.name === "blk.0.ffn_down.weight")!)!;
    expect(down.checks.map((c) => c.ok)).toEqual([true, true]);
    expect(shapeFlow(scan, { ...scan.tensors[0], role: null })).toBeNull();
  });
});
