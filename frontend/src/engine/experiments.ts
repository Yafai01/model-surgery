// Simulated quantization and pruning on an in-memory copy of real tensor values.
//
// These are educational simulations: round-to-nearest quantizers and magnitude pruning applied to the values
// read from the file, measured against those values. They never modify a model file and are not the algorithms
// llama.cpp, GPTQ or AWQ use (those minimise error with search, importance matrices or calibration data).

export type Granularity = "tensor" | "row" | "block";

export interface QuantOp {
  kind: "quant";
  bits: 2 | 3 | 4 | 5 | 6 | 8;
  symmetric: boolean;
  granularity: Granularity;
  /** Elements per scale group when granularity is "block" (along the contiguous dimension). */
  blockSize: number;
}

export interface PruneOp {
  kind: "prune";
  method: "magnitude" | "n_m" | "rows";
  /** Fraction of weights (magnitude) or rows (rows) set to zero. Ignored for n_m. */
  sparsity: number;
  n: number;
  m: number;
}

export type ExperimentOp = QuantOp | PruneOp;

export interface ExperimentMetrics {
  mse: number;
  rmse: number;
  /** ‖W − Ŵ‖ / ‖W‖ (Frobenius). */
  relError: number;
  snrDb: number;
  cosine: number;
  maxAbsError: number;
  /** Fraction of exact zeros after the operation. */
  sparsity: number;
  /** Storage bits per weight including scale overhead (FP16 scales/offsets), for quantization; null for pruning. */
  bitsPerWeight: number | null;
  /** Mean ‖(W − Ŵ)x‖ / ‖Wx‖ over seeded N(0, 1) inputs x: a synthetic proxy, not real activations. */
  outputRelError: number;
  nProbe: number;
}

export interface ExperimentResult {
  recon: Float32Array;
  error: Float32Array;
  metrics: ExperimentMetrics;
}

export function describeOp(op: ExperimentOp): string {
  if (op.kind === "quant") {
    const g = op.granularity === "block" ? `per-block(${op.blockSize})` : op.granularity === "row" ? "per-row" : "per-tensor";
    return `INT${op.bits} ${op.symmetric ? "symmetric" : "asymmetric"} ${g}, round-to-nearest`;
  }
  if (op.method === "n_m") return `${op.n}:${op.m} semi-structured magnitude pruning`;
  if (op.method === "rows") return `structured pruning of ${Math.round(op.sparsity * 100)}% of rows (smallest L2 norm)`;
  return `unstructured magnitude pruning, ${Math.round(op.sparsity * 100)}%`;
}

function quantize(x: Float32Array, cols: number, op: QuantOp): Float32Array {
  const y = new Float32Array(x.length);
  const group = op.granularity === "tensor" ? x.length : op.granularity === "row" ? cols : Math.max(1, Math.min(op.blockSize, cols));
  if (op.granularity === "block" && cols % group !== 0) throw new Error(`block size ${group} does not divide the row length ${cols}`);
  const qmax = 2 ** (op.bits - 1) - 1;
  const levels = 2 ** op.bits - 1;
  for (let s = 0; s < x.length; s += group) {
    const e = Math.min(x.length, s + group);
    if (op.symmetric) {
      let amax = 0;
      for (let i = s; i < e; i++) amax = Math.max(amax, Math.abs(x[i]));
      const scale = Math.fround(amax / qmax) || 1; // the scale is stored, so round it like a float would be
      for (let i = s; i < e; i++) y[i] = Math.max(-qmax, Math.min(qmax, Math.round(x[i] / scale))) * scale;
    } else {
      let lo = Infinity, hi = -Infinity;
      for (let i = s; i < e; i++) {
        lo = Math.min(lo, x[i]);
        hi = Math.max(hi, x[i]);
      }
      const scale = Math.fround((hi - lo) / levels) || 1;
      const zero = Math.fround(lo);
      for (let i = s; i < e; i++) y[i] = Math.max(0, Math.min(levels, Math.round((x[i] - zero) / scale))) * scale + zero;
    }
  }
  return y;
}

function prune(x: Float32Array, rows: number, cols: number, op: PruneOp): Float32Array {
  const y = Float32Array.from(x);
  if (op.method === "magnitude") {
    const k = Math.floor(op.sparsity * x.length);
    if (k <= 0) return y;
    const abs = Float32Array.from(x, Math.abs).sort();
    const thr = abs[Math.min(k, abs.length) - 1];
    // Zero exactly k values: everything below the threshold, then ties at the threshold in index order.
    let zeroed = 0;
    for (let i = 0; i < y.length; i++) if (Math.abs(y[i]) < thr) (y[i] = 0), zeroed++;
    for (let i = 0; i < y.length && zeroed < k; i++) if (Math.abs(x[i]) === thr && y[i] !== 0) (y[i] = 0), zeroed++;
    return y;
  }
  if (op.method === "n_m") {
    const { n, m } = op;
    if (cols % m !== 0) throw new Error(`${n}:${m} pruning needs a row length divisible by ${m}`);
    const idx = new Array<number>(m);
    for (let s = 0; s < y.length; s += m) {
      for (let j = 0; j < m; j++) idx[j] = s + j;
      idx.sort((a, b) => Math.abs(x[b]) - Math.abs(x[a]));
      for (let j = n; j < m; j++) y[idx[j]] = 0;
    }
    return y;
  }
  const k = Math.floor(op.sparsity * rows);
  const norms = Array.from({ length: rows }, (_, r) => {
    let s = 0;
    for (let c = 0; c < cols; c++) s += x[r * cols + c] ** 2;
    return [s, r] as const;
  }).sort((a, b) => a[0] - b[0]);
  for (let i = 0; i < k; i++) y.fill(0, norms[i][1] * cols, (norms[i][1] + 1) * cols);
  return y;
}

/** xorshift32 → N(0, 1) via Box–Muller; deterministic so runs are reproducible. */
function gaussian(seed: number): () => number {
  let s = seed >>> 0 || 1;
  const u = () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return (s + 0.5) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
}

export function measure(x: Float32Array, y: Float32Array, rows: number, cols: number, bitsPerWeight: number | null, nProbe = 8): ExperimentMetrics {
  let se = 0, sx = 0, sy = 0, sxy = 0, maxAbs = 0, zeros = 0;
  for (let i = 0; i < x.length; i++) {
    const e = x[i] - y[i];
    se += e * e;
    sx += x[i] * x[i];
    sy += y[i] * y[i];
    sxy += x[i] * y[i];
    maxAbs = Math.max(maxAbs, Math.abs(e));
    if (y[i] === 0) zeros++;
  }
  const rnd = gaussian(0x5eed);
  const v = new Float64Array(cols);
  let outRel = 0;
  for (let p = 0; p < nProbe; p++) {
    for (let c = 0; c < cols; c++) v[c] = rnd();
    let num = 0, den = 0;
    for (let r = 0; r < rows; r++) {
      let a = 0, b = 0;
      for (let c = 0; c < cols; c++) {
        a += x[r * cols + c] * v[c];
        b += y[r * cols + c] * v[c];
      }
      num += (a - b) ** 2;
      den += a * a;
    }
    outRel += den > 0 ? Math.sqrt(num / den) : 0;
  }
  const n = x.length || 1;
  return {
    mse: se / n,
    rmse: Math.sqrt(se / n),
    relError: sx > 0 ? Math.sqrt(se / sx) : 0,
    snrDb: se > 0 ? 10 * Math.log10(sx / se) : Infinity,
    cosine: sx > 0 && sy > 0 ? sxy / Math.sqrt(sx * sy) : 0,
    maxAbsError: maxAbs,
    sparsity: zeros / n,
    bitsPerWeight,
    outputRelError: nProbe ? outRel / nProbe : 0,
    nProbe,
  };
}

export function bitsPerWeight(op: QuantOp, rows: number, cols: number): number {
  const group = op.granularity === "tensor" ? rows * cols : op.granularity === "row" ? cols : op.blockSize;
  const overhead = (op.symmetric ? 16 : 32) / group; // one FP16 scale (+ one FP16 offset when asymmetric) per group
  return op.bits + overhead;
}

export function runExperiment(x: Float32Array, rows: number, cols: number, op: ExperimentOp): ExperimentResult {
  if (x.length !== rows * cols) throw new Error("values do not match the window shape");
  for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) throw new Error("the window contains NaN or infinite values; experiments need finite inputs");
  const recon = op.kind === "quant" ? quantize(x, cols, op) : prune(x, rows, cols, op);
  const error = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) error[i] = recon[i] - x[i];
  return { recon, error, metrics: measure(x, recon, rows, cols, op.kind === "quant" ? bitsPerWeight(op, rows, cols) : null) };
}
