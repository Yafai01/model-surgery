// Heavy tensor work (decoding, statistics, experiments) runs in a Web Worker so the UI stays responsive.
// `work()` falls back to the calling thread where workers are unavailable (tests, very old browsers).

import { type ExperimentMetrics, type ExperimentOp, runExperiment } from "./experiments";
import { type Codec, type TensorStats, computeStats, decode, profiles } from "./tensordata";

export type WorkRequest =
  | { kind: "decode"; codec: Codec; buf: ArrayBuffer; rows: number; cols: number }
  | { kind: "experiment"; values: Float32Array; rows: number; cols: number; op: ExperimentOp };

export interface DecodeResult {
  values: Float32Array;
  stats: TensorStats;
  rowNorm: Float32Array;
  colAbsMean: Float32Array;
}

export interface ExperimentWorkResult {
  recon: Float32Array;
  error: Float32Array;
  metrics: ExperimentMetrics;
  reconStats: TensorStats;
  errorStats: TensorStats;
}

export function runWork(req: WorkRequest): DecodeResult | ExperimentWorkResult {
  if (req.kind === "decode") {
    const values = decode(req.codec, req.buf, req.rows * req.cols);
    return { values, stats: computeStats(values), ...profiles(values, req.rows, req.cols) };
  }
  const r = runExperiment(req.values, req.rows, req.cols, req.op);
  return { ...r, reconStats: computeStats(r.recon), errorStats: computeStats(r.error) };
}

let worker: Worker | null | undefined;
let seq = 0;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

function getWorker(): Worker | null {
  if (worker !== undefined) return worker;
  try {
    worker = new Worker(new URL("./tensor.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<{ id: number; res?: unknown; error?: string }>) => {
      const p = pending.get(e.data.id);
      if (!p) return;
      pending.delete(e.data.id);
      if (e.data.error !== undefined) p.reject(new Error(e.data.error));
      else p.resolve(e.data.res);
    };
    worker.onerror = (e) => {
      // A broken worker (e.g. blocked by policy) fails the pending calls; later calls run on this thread.
      for (const p of pending.values()) p.reject(new Error(e.message || "tensor worker failed"));
      pending.clear();
      worker?.terminate();
      worker = null;
    };
  } catch {
    worker = null;
  }
  return worker;
}

export function work(req: { kind: "decode" } & WorkRequest): Promise<DecodeResult>;
export function work(req: { kind: "experiment" } & WorkRequest): Promise<ExperimentWorkResult>;
export function work(req: WorkRequest): Promise<DecodeResult | ExperimentWorkResult> {
  const w = typeof Worker === "undefined" ? null : getWorker();
  if (!w) {
    try {
      return Promise.resolve(runWork(req));
    } catch (e) {
      return Promise.reject(e);
    }
  }
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
    // Decoding transfers the raw bytes; experiments copy the values so the caller keeps its original.
    w.postMessage({ id, req }, req.kind === "decode" ? [req.buf] : []);
  });
}
