// Reading real tensor values: byte-range planning, dtype decoding and statistics.
//
// Nothing here invents values. A window of rows is read from the model file (or the Hub, with a byte range),
// decoded exactly as llama.cpp / safetensors define the storage format, and summarised. Formats that cannot be
// decoded are reported as such instead of being approximated.
//
// Decoders follow ggml-quants.c (dequantize_row_*) and gguf-py/gguf/quants.py; parity with gguf-py on real
// files is checked by `tensordata.test.ts`.

import type { TensorRecord } from "../types";
import { GGML_BY_NAME } from "./ggml";

// ------------------------------------------------------------------ scalar conversions

const F16_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

export const f16 = (h: number) => F16_TABLE[h & 0xffff];

const F8_E4M3 = (() => {
  // OCP FP8 E4M3 ("fn"): bias 7, no infinities, S.1111.111 is NaN.
  const t = new Float32Array(256);
  for (let b = 0; b < 256; b++) {
    const s = b & 0x80 ? -1 : 1;
    const e = (b >> 3) & 0xf;
    const m = b & 7;
    t[b] = e === 15 && m === 7 ? NaN : e === 0 ? s * (m / 8) * 2 ** -6 : s * (1 + m / 8) * 2 ** (e - 7);
  }
  return t;
})();

const IQ4_KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

// ------------------------------------------------------------------ storage descriptions

export interface Codec {
  dtype: string;
  /** Elements per storage block (1 for plain scalars). */
  blockSize: number;
  /** Bytes per storage block. */
  blockBytes: number;
  decodable: boolean;
  /** Why it cannot be decoded, or what the decoded values mean. */
  note: string | null;
}

const SAFETENSORS_SCALARS: Record<string, number> = {
  F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1,
};

const GGML_DECODABLE = new Set([
  "F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64",
  "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL", "IQ4_XS",
]);

export function codecFor(t: TensorRecord): Codec {
  if (t.shape_order === "ggml") {
    const g = GGML_BY_NAME.get(t.dtype);
    if (!g) return { dtype: t.dtype, blockSize: 1, blockBytes: 0, decodable: false, note: `unknown GGML type ${t.dtype}` };
    const ok = GGML_DECODABLE.has(g.name);
    return {
      dtype: g.name,
      blockSize: g.blockSize,
      blockBytes: g.typeSize,
      decodable: ok,
      note: ok
        ? g.quantized
          ? `dequantized from ${g.name} blocks of ${g.blockSize} (values are what llama.cpp reconstructs, not the original training weights)`
          : null
        : `${g.name} uses lookup grids (importance-matrix quantization) that this viewer does not decode`,
    };
  }
  const size = SAFETENSORS_SCALARS[t.dtype];
  if (size === undefined) return { dtype: t.dtype, blockSize: 1, blockBytes: 0, decodable: false, note: `safetensors dtype ${t.dtype} is not decoded` };
  const intNote = /^[IU]\d+$/.test(t.dtype) && t.shape.length >= 2 ? "integer storage: in packed GPTQ/AWQ checkpoints these are packed codes, not weights" : null;
  return { dtype: t.dtype, blockSize: 1, blockBytes: size, decodable: true, note: intNote };
}

/** Logical view of a tensor as a stack of 2-D matrices: [slices][rows][cols], cols = contiguous dimension. */
export interface MatrixView {
  cols: number;
  rowsPerSlice: number;
  slices: number;
  totalRows: number;
  rowBytes: number;
  /** Labels for the outer (slice) dimensions, outermost first. */
  outer: number[];
}

export function matrixView(t: TensorRecord, codec = codecFor(t)): MatrixView | null {
  if (!codec.blockBytes || !t.shape.length || t.n_elements === 0) return null;
  // GGML lists ne0 (contiguous) first; row-major lists it last. Normalise to outermost-first.
  const dims = t.shape_order === "ggml" ? [...t.shape].reverse() : [...t.shape];
  const cols = dims[dims.length - 1];
  const rowsPerSlice = dims.length >= 2 ? dims[dims.length - 2] : 1;
  const outer = dims.slice(0, Math.max(0, dims.length - 2));
  if (cols % codec.blockSize !== 0) return null;
  const rowBytes = (cols / codec.blockSize) * codec.blockBytes;
  const totalRows = t.n_elements / cols;
  return { cols, rowsPerSlice, slices: totalRows / rowsPerSlice, totalRows, rowBytes, outer };
}

export interface RowWindow {
  /** First row, counted over all slices. */
  row: number;
  rows: number;
}

/** Byte range (relative to the tensor's first byte) holding a window of whole rows. */
export function windowBytes(v: MatrixView, w: RowWindow): { start: number; end: number } {
  return { start: w.row * v.rowBytes, end: (w.row + w.rows) * v.rowBytes };
}

/** The largest window starting at `row` that stays within `maxElements` and inside one slice. */
export function fitWindow(v: MatrixView, row: number, maxElements: number): RowWindow {
  const slice = Math.floor(row / v.rowsPerSlice);
  const sliceEnd = (slice + 1) * v.rowsPerSlice;
  const rows = Math.max(1, Math.min(sliceEnd - row, Math.floor(maxElements / v.cols)));
  return { row, rows };
}

// ------------------------------------------------------------------ decoding

export class DecodeError extends Error {}

/** Decodes `nElements` values of `dtype` from little-endian bytes. */
export function decode(codec: Codec, buf: ArrayBuffer, nElements: number): Float32Array {
  if (!codec.decodable) throw new DecodeError(codec.note ?? `cannot decode ${codec.dtype}`);
  const need = (nElements / codec.blockSize) * codec.blockBytes;
  if (nElements % codec.blockSize !== 0) throw new DecodeError(`${nElements} elements is not a whole number of ${codec.dtype} blocks`);
  if (buf.byteLength < need) throw new DecodeError(`expected ${need} bytes for ${nElements} ${codec.dtype} values, got ${buf.byteLength}`);
  const u8 = new Uint8Array(buf, 0, need);
  const dv = new DataView(buf, 0, need);
  const y = new Float32Array(nElements);
  const nb = nElements / codec.blockSize;
  const h = (o: number) => F16_TABLE[u8[o] | (u8[o + 1] << 8)];
  const i8 = (o: number) => (u8[o] << 24) >> 24;

  switch (codec.dtype) {
    case "F32":
      for (let i = 0; i < nElements; i++) y[i] = dv.getFloat32(i * 4, true);
      return y;
    case "F64":
      for (let i = 0; i < nElements; i++) y[i] = dv.getFloat64(i * 8, true);
      return y;
    case "F16":
      for (let i = 0; i < nElements; i++) y[i] = h(i * 2);
      return y;
    case "BF16": {
      const bits = new Uint32Array(y.buffer); // bfloat16 is the upper half of an IEEE float32
      for (let i = 0; i < nElements; i++) bits[i] = (u8[i * 2] | (u8[i * 2 + 1] << 8)) << 16;
      return y;
    }
    case "F8_E4M3":
      for (let i = 0; i < nElements; i++) y[i] = F8_E4M3[u8[i]];
      return y;
    case "F8_E5M2":
      for (let i = 0; i < nElements; i++) y[i] = F16_TABLE[u8[i] << 8];
      return y;
    case "I8":
      for (let i = 0; i < nElements; i++) y[i] = i8(i);
      return y;
    case "U8":
    case "BOOL":
      for (let i = 0; i < nElements; i++) y[i] = u8[i];
      return y;
    case "I16":
      for (let i = 0; i < nElements; i++) y[i] = dv.getInt16(i * 2, true);
      return y;
    case "U16":
      for (let i = 0; i < nElements; i++) y[i] = dv.getUint16(i * 2, true);
      return y;
    case "I32":
      for (let i = 0; i < nElements; i++) y[i] = dv.getInt32(i * 4, true);
      return y;
    case "U32":
      for (let i = 0; i < nElements; i++) y[i] = dv.getUint32(i * 4, true);
      return y;
    case "I64":
      for (let i = 0; i < nElements; i++) y[i] = Number(dv.getBigInt64(i * 8, true));
      return y;
    case "U64":
      for (let i = 0; i < nElements; i++) y[i] = Number(dv.getBigUint64(i * 8, true));
      return y;

    case "Q4_0":
      for (let b = 0; b < nb; b++) {
        const o = b * 18;
        const d = h(o);
        for (let j = 0; j < 16; j++) {
          const q = u8[o + 2 + j];
          y[b * 32 + j] = ((q & 0xf) - 8) * d;
          y[b * 32 + j + 16] = ((q >> 4) - 8) * d;
        }
      }
      return y;
    case "Q4_1":
      for (let b = 0; b < nb; b++) {
        const o = b * 20;
        const d = h(o);
        const m = h(o + 2);
        for (let j = 0; j < 16; j++) {
          const q = u8[o + 4 + j];
          y[b * 32 + j] = (q & 0xf) * d + m;
          y[b * 32 + j + 16] = (q >> 4) * d + m;
        }
      }
      return y;
    case "Q5_0":
      for (let b = 0; b < nb; b++) {
        const o = b * 22;
        const d = h(o);
        const qh = dv.getUint32(o + 2, true);
        for (let j = 0; j < 16; j++) {
          const q = u8[o + 6 + j];
          const h0 = ((qh >>> j) << 4) & 0x10;
          const h1 = (qh >>> (j + 12)) & 0x10;
          y[b * 32 + j] = (((q & 0xf) | h0) - 16) * d;
          y[b * 32 + j + 16] = (((q >> 4) | h1) - 16) * d;
        }
      }
      return y;
    case "Q5_1":
      for (let b = 0; b < nb; b++) {
        const o = b * 24;
        const d = h(o);
        const m = h(o + 2);
        const qh = dv.getUint32(o + 4, true);
        for (let j = 0; j < 16; j++) {
          const q = u8[o + 8 + j];
          const h0 = ((qh >>> j) << 4) & 0x10;
          const h1 = (qh >>> (j + 12)) & 0x10;
          y[b * 32 + j] = ((q & 0xf) | h0) * d + m;
          y[b * 32 + j + 16] = ((q >> 4) | h1) * d + m;
        }
      }
      return y;
    case "Q8_0":
      for (let b = 0; b < nb; b++) {
        const o = b * 34;
        const d = h(o);
        for (let j = 0; j < 32; j++) y[b * 32 + j] = i8(o + 2 + j) * d;
      }
      return y;
    case "Q8_1":
      for (let b = 0; b < nb; b++) {
        const o = b * 36;
        const d = h(o);
        for (let j = 0; j < 32; j++) y[b * 32 + j] = i8(o + 4 + j) * d;
      }
      return y;
    case "Q8_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 292;
        const d = dv.getFloat32(o, true);
        for (let j = 0; j < 256; j++) y[b * 256 + j] = i8(o + 4 + j) * d;
      }
      return y;

    case "Q2_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 84; // scales[16] qs[64] d dmin
        const d = h(o + 80);
        const dmin = h(o + 82);
        let k = b * 256;
        let is = 0;
        for (let n = 0; n < 2; n++) {
          const q = o + 16 + n * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            for (let half = 0; half < 2; half++) {
              const sc = u8[o + is++];
              const dl = d * (sc & 0xf);
              const ml = dmin * (sc >> 4);
              for (let l = 0; l < 16; l++) y[k++] = dl * ((u8[q + half * 16 + l] >> shift) & 3) - ml;
            }
          }
        }
      }
      return y;
    case "Q3_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 110; // hmask[32] qs[64] scales[12] d
        const d = h(o + 108);
        const sc = q3kScales(u8, o + 96);
        let k = b * 256;
        let is = 0;
        let m = 1;
        for (let n = 0; n < 2; n++) {
          const q = o + 32 + n * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            for (let half = 0; half < 2; half++) {
              const dl = d * (sc[is++] - 32);
              for (let l = 0; l < 16; l++) {
                const idx = half * 16 + l;
                y[k++] = dl * (((u8[q + idx] >> shift) & 3) - (u8[o + idx] & m ? 0 : 4));
              }
            }
            m <<= 1;
          }
        }
      }
      return y;
    case "Q4_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 144; // d dmin scales[12] qs[128]
        const d = h(o);
        const dmin = h(o + 2);
        let k = b * 256;
        for (let j = 0, is = 0, q = o + 16; j < 256; j += 64, is += 2, q += 32) {
          const [s1, m1] = scaleMinK4(u8, o + 4, is);
          const [s2, m2] = scaleMinK4(u8, o + 4, is + 1);
          const d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
          for (let l = 0; l < 32; l++) y[k++] = d1 * (u8[q + l] & 0xf) - mm1;
          for (let l = 0; l < 32; l++) y[k++] = d2 * (u8[q + l] >> 4) - mm2;
        }
      }
      return y;
    case "Q5_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 176; // d dmin scales[12] qh[32] qs[128]
        const d = h(o);
        const dmin = h(o + 2);
        const qh = o + 16;
        let k = b * 256;
        let u1 = 1;
        let u2 = 2;
        for (let j = 0, is = 0, ql = o + 48; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
          const [s1, m1] = scaleMinK4(u8, o + 4, is);
          const [s2, m2] = scaleMinK4(u8, o + 4, is + 1);
          const d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
          for (let l = 0; l < 32; l++) y[k++] = d1 * ((u8[ql + l] & 0xf) + (u8[qh + l] & u1 ? 16 : 0)) - mm1;
          for (let l = 0; l < 32; l++) y[k++] = d2 * ((u8[ql + l] >> 4) + (u8[qh + l] & u2 ? 16 : 0)) - mm2;
        }
      }
      return y;
    case "Q6_K":
      for (let b = 0; b < nb; b++) {
        const o = b * 210; // ql[128] qh[64] scales[16] (int8) d
        const d = h(o + 208);
        for (let n = 0; n < 2; n++) {
          const ql = o + n * 64;
          const qh = o + 128 + n * 32;
          const sc = o + 192 + n * 8;
          const base = b * 256 + n * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4;
            const q1 = ((u8[ql + l] & 0xf) | (((u8[qh + l] >> 0) & 3) << 4)) - 32;
            const q2 = ((u8[ql + l + 32] & 0xf) | (((u8[qh + l] >> 2) & 3) << 4)) - 32;
            const q3 = ((u8[ql + l] >> 4) | (((u8[qh + l] >> 4) & 3) << 4)) - 32;
            const q4 = ((u8[ql + l + 32] >> 4) | (((u8[qh + l] >> 6) & 3) << 4)) - 32;
            y[base + l] = d * i8(sc + is) * q1;
            y[base + l + 32] = d * i8(sc + is + 2) * q2;
            y[base + l + 64] = d * i8(sc + is + 4) * q3;
            y[base + l + 96] = d * i8(sc + is + 6) * q4;
          }
        }
      }
      return y;
    case "IQ4_NL":
      for (let b = 0; b < nb; b++) {
        const o = b * 18;
        const d = h(o);
        for (let j = 0; j < 16; j++) {
          const q = u8[o + 2 + j];
          y[b * 32 + j] = d * IQ4_KVALUES[q & 0xf];
          y[b * 32 + j + 16] = d * IQ4_KVALUES[q >> 4];
        }
      }
      return y;
    case "IQ4_XS":
      for (let b = 0; b < nb; b++) {
        const o = b * 136; // d scales_h(u16) scales_l[4] qs[128]
        const d = h(o);
        const sh = u8[o + 2] | (u8[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((u8[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32);
          const qs = o + 8 + ib * 16;
          const base = b * 256 + ib * 32;
          for (let j = 0; j < 16; j++) {
            y[base + j] = dl * IQ4_KVALUES[u8[qs + j] & 0xf];
            y[base + j + 16] = dl * IQ4_KVALUES[u8[qs + j] >> 4];
          }
        }
      }
      return y;
  }
  throw new DecodeError(`no decoder for ${codec.dtype}`);
}

function scaleMinK4(u8: Uint8Array, s: number, j: number): [number, number] {
  if (j < 4) return [u8[s + j] & 63, u8[s + j + 4] & 63];
  return [(u8[s + j + 4] & 0xf) | ((u8[s + j - 4] >> 6) << 4), (u8[s + j + 4] >> 4) | ((u8[s + j] >> 6) << 4)];
}

/** Unpacks Q3_K's twelve bytes into sixteen 6-bit scales (still offset by 32). */
function q3kScales(u8: Uint8Array, s: number): number[] {
  const out = new Array<number>(16);
  for (let i = 0; i < 16; i++) {
    const low = i < 8 ? u8[s + i] & 0xf : u8[s + i - 8] >> 4;
    const high = (u8[s + 8 + (i % 4)] >> (2 * Math.floor(i / 4))) & 3;
    out[i] = low | (high << 4);
  }
  return out;
}

// ------------------------------------------------------------------ statistics

export interface TensorStats {
  count: number;
  finite: number;
  nan: number;
  inf: number;
  min: number;
  max: number;
  mean: number;
  std: number;
  rms: number;
  absMean: number;
  absMax: number;
  zeros: number;
  /** Percentiles of the finite values (from a sorted sample of at most `SAMPLE` values). */
  p: { p01: number; p1: number; p50: number; p99: number; p999: number };
  sampled: boolean;
  /** Kurtosis (excess). Heavy-tailed weight distributions (outlier features) show large values. */
  kurtosis: number;
  histogram: { lo: number; hi: number; counts: number[] };
}

const SAMPLE = 1 << 20;

export function computeStats(x: Float32Array, bins = 64): TensorStats {
  let finite = 0, nan = 0, inf = 0, zeros = 0;
  let min = Infinity, max = -Infinity;
  let sum = 0, sumAbs = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (Number.isNaN(v)) { nan++; continue; }
    if (!Number.isFinite(v)) { inf++; continue; }
    finite++;
    if (v === 0) zeros++;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sumAbs += Math.abs(v);
  }
  const mean = finite ? sum / finite : NaN;
  let m2 = 0, m4 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    const d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  const variance = finite ? m2 / finite : NaN;
  const kurtosis = finite && variance > 0 ? m4 / finite / (variance * variance) - 3 : NaN;

  // Percentiles from an evenly strided sample (exact when the window is small enough).
  const stride = Math.max(1, Math.ceil(x.length / SAMPLE));
  const sample: number[] = [];
  for (let i = 0; i < x.length; i += stride) if (Number.isFinite(x[i])) sample.push(x[i]);
  const sorted = Float64Array.from(sample).sort();
  const q = (p: number) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))] : NaN);

  const lo = finite ? min : 0;
  const hi = finite ? max : 0;
  const counts = new Array<number>(bins).fill(0);
  const span = hi - lo || 1;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (!Number.isFinite(v)) continue;
    counts[Math.min(bins - 1, Math.floor(((v - lo) / span) * bins))]++;
  }
  return {
    count: x.length,
    finite,
    nan,
    inf,
    min: finite ? min : NaN,
    max: finite ? max : NaN,
    mean,
    std: Math.sqrt(variance),
    rms: finite ? Math.sqrt(m2 / finite + mean * mean) : NaN,
    absMean: finite ? sumAbs / finite : NaN,
    absMax: finite ? Math.max(Math.abs(min), Math.abs(max)) : NaN,
    zeros,
    p: { p01: q(0.001), p1: q(0.01), p50: q(0.5), p99: q(0.99), p999: q(0.999) },
    sampled: stride > 1,
    kurtosis,
    histogram: { lo, hi, counts },
  };
}

/** Per-row L2 norms and per-column mean |x| (channel profile) of a rows × cols window. */
export function profiles(x: Float32Array, rows: number, cols: number): { rowNorm: Float32Array; colAbsMean: Float32Array } {
  const rowNorm = new Float32Array(rows);
  const colAbs = new Float64Array(cols);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      const v = x[base + c];
      if (!Number.isFinite(v)) continue;
      s += v * v;
      colAbs[c] += Math.abs(v);
    }
    rowNorm[r] = Math.sqrt(s);
  }
  const colAbsMean = new Float32Array(cols);
  for (let c = 0; c < cols; c++) colAbsMean[c] = colAbs[c] / Math.max(rows, 1);
  return { rowNorm, colAbsMean };
}
