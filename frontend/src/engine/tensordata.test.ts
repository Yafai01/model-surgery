import { execFileSync } from "node:child_process";
import { closeSync, existsSync, openSync, readSync, statSync } from "node:fs";
import { basename } from "node:path";
import { describe, expect, it } from "vitest";
import type { TensorRecord } from "../types";
import { GGML_BY_NAME } from "./ggml";
import { scanFiles } from "./scanner";
import type { FileLike } from "./source";
import { codecFor, computeStats, decode, f16, fitWindow, matrixView, profiles, windowBytes } from "./tensordata";

// Reference values from gguf-py (llama.cpp/gguf-py/gguf/quants.py) for seeded random blocks: the same xorshift
// bytes as below, with the block scale fields overwritten by these FP16 bit patterns.
const F16_BITS = [8780, 7756, 9653, 8629, 10274, 9250, 10602, 9578, 10930, 9906, 11257, 10233, 11425, 10401, 11588, 10564, 11752, 10728, 11916, 10892, 12080, 11056, 12244, 11220, 12348, 11324, 12430, 11406, 12512, 11488, 12594, 11570];
const SCALE_OFFSETS: Record<string, number[]> = {
  Q4_0: [0], Q4_1: [0, 2], Q5_0: [0], Q5_1: [0, 2], Q8_0: [0], Q2_K: [80, 82], Q3_K: [108], Q4_K: [0, 2], Q5_K: [0, 2], Q6_K: [208], IQ4_NL: [0], IQ4_XS: [0],
};
const PICK = [0, 1, 17, 31, 63, 100, 200, 511];
const REF: Record<string, { sum: number; sumsq: number; pick: number[] }> = {
  Q4_0: { sum: -25.040298461914062, sumsq: 102.79204777884297, pick: [0.0, -0.061492919921875, 0.036895751953125, -0.07379150390625, -0.1560516357421875, 0.04229736328125, 0.07232666015625, 1.136474609375] },
  Q4_1: { sum: 353.08421325683594, sumsq: 411.6018391503021, pick: [0.0553436279296875, 0.0553436279296875, 0.1537322998046875, 0.1414337158203125, 0.01114654541015625, 0.190338134765625, 0.036163330078125, 0.5682373046875] },
  Q5_0: { sum: -11.245498657226562, sumsq: 421.4072774264496, pick: [-0.19677734375, -0.07379150390625, -0.135284423828125, -0.184478759765625, -0.3343963623046875, -0.0845947265625, 0.1446533203125, 0.487060546875] },
  Q5_1: { sum: 748.0223693847656, sumsq: 1806.5896748830564, pick: [0.0799407958984375, 0.0307464599609375, 0.3382110595703125, 0.2890167236328125, 0.16719818115234375, 0.993988037109375, 1.772003173828125, 4.4647216796875] },
  Q8_0: { sum: -109.48660278320312, sumsq: 26829.317866693716, pick: [0.233673095703125, -0.602630615234375, -0.1475830078125, -0.81170654296875, -2.22930908203125, -3.00311279296875, -4.918212890625, 19.80712890625] },
  Q2_K: { sum: 56.40345764160156, sumsq: 26.458918436197564, pick: [0.0061492919921875, -0.0307464599609375, 0.0307464599609375, -0.0184478759765625, 0.258270263671875, 0.0799407958984375, 0.3382110595703125, -0.0222930908203125] },
  Q3_K: { sum: -0.2438201904296875, sumsq: 229.5285386114847, pick: [0.233673095703125, -0.233673095703125, -0.184478759765625, -0.36895751953125, -0.258270263671875, 0.07379150390625, 0.3443603515625, -0.0] },
  Q4_K: { sum: 1588.8607788085938, sumsq: 11039.000568689546, pick: [1.6541595458984375, 2.6134490966796875, 5.4913177490234375, 6.4506072998046875, 4.3291015625, 4.9501800537109375, 1.5926666259765625, 1.2707061767578125] },
  Q5_K: { sum: 3534.387649536133, sumsq: 50145.36868724087, pick: [9.211639404296875, -0.086090087890625, 7.219268798828125, 6.555145263671875, 3.12384033203125, 1.45123291015625, 13.18408203125, 0.847137451171875] },
  Q6_K: { sum: 810.2702026367188, sumsq: 321881.8938821745, pick: [-8.6090087890625, -11.01953125, 33.82110595703125, 16.234130859375, -4.91943359375, 13.835906982421875, 2.68109130859375, -11.2357177734375] },
  IQ4_NL: { sum: -243.1066131591797, sumsq: 21486.967575630406, pick: [0.307464599609375, -0.799407958984375, -0.27056884765625, 0.159881591796875, 1.1815338134765625, 0.54986572265625, -0.7232666015625, 11.202392578125] },
  IQ4_XS: { sum: -187.485595703125, sumsq: 212016.31158411456, pick: [2.97625732421875, 2.97625732421875, -1.758697509765625, 6.628936767578125, 20.366455078125, 1.59881591796875, 3.382110595703125, 3.2770843505859375] },
};

function seededBlocks(name: string): Uint8Array {
  const g = GGML_BY_NAME.get(name)!;
  const nb = 512 / g.blockSize;
  const out = new Uint8Array(nb * g.typeSize);
  let s = (0x9e3779b9 ^ g.id) >>> 0;
  for (let i = 0; i < out.length; i++) {
    s = (s ^ (s << 13)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ (s << 5)) >>> 0;
    out[i] = s & 0xff;
  }
  for (let b = 0; b < nb; b++)
    SCALE_OFFSETS[name].forEach((o, k) => {
      const bits = F16_BITS[b * 2 + k];
      out[b * g.typeSize + o] = bits & 0xff;
      out[b * g.typeSize + o + 1] = bits >> 8;
    });
  return out;
}

const tensor = (dtype: string, shape: number[], order: "ggml" | "row_major" = "ggml"): TensorRecord => {
  const n = shape.reduce((a, b) => a * b, 1);
  return { name: "t", shape, shape_order: order, row_length: order === "ggml" ? shape[0] : shape[shape.length - 1], dtype, n_elements: n, n_bytes: null, offset: 0, file_index: 0, stack: null, layer: null, component: "other", role: null };
};

describe("decoders match gguf-py", () => {
  it.each(Object.keys(REF))("%s", (name) => {
    const bytes = seededBlocks(name);
    const y = decode(codecFor(tensor(name, [512])), bytes.buffer, 512);
    let sum = 0;
    let sumsq = 0;
    for (const v of y) (sum += v), (sumsq += v * v);
    const ref = REF[name];
    expect(sum).toBeCloseTo(ref.sum, 3);
    expect(sumsq / ref.sumsq).toBeCloseTo(1, 6);
    PICK.forEach((i, k) => expect(y[i]).toBeCloseTo(ref.pick[k], 5));
  });
});

describe("scalar decoders", () => {
  it("f16 special values", () => {
    expect(f16(0x3c00)).toBe(1);
    expect(f16(0xc000)).toBe(-2);
    expect(f16(0x0001)).toBeCloseTo(5.960464477539063e-8, 15);
    expect(f16(0x7c00)).toBe(Infinity);
    expect(Number.isNaN(f16(0x7e00))).toBe(true);
  });
  it("BF16, F8 and integers", () => {
    const bf = new Uint8Array([0x80, 0x3f, 0x00, 0xc0]); // 1.0, -2.0
    expect([...decode(codecFor(tensor("BF16", [2], "row_major")), bf.buffer, 2)]).toEqual([1, -2]);
    const e4 = new Uint8Array([0x38, 0xb8, 0x7e, 0x7f]); // 1, -1, 448, NaN
    const y = decode(codecFor(tensor("F8_E4M3", [4], "row_major")), e4.buffer, 4);
    expect([y[0], y[1], y[2]]).toEqual([1, -1, 448]);
    expect(Number.isNaN(y[3])).toBe(true);
    const i8 = new Int8Array([-128, -1, 0, 127]);
    expect([...decode(codecFor(tensor("I8", [4], "row_major")), i8.buffer, 4)]).toEqual([-128, -1, 0, 127]);
  });
  it("refuses short buffers and undecodable types", () => {
    expect(() => decode(codecFor(tensor("F32", [4])), new ArrayBuffer(8), 4)).toThrow(/expected 16 bytes/);
    const iq = codecFor(tensor("IQ2_XXS", [256]));
    expect(iq.decodable).toBe(false);
    expect(() => decode(iq, new ArrayBuffer(66), 256)).toThrow(/lookup grids/);
    expect(codecFor(tensor("I32", [8, 4], "row_major")).note).toMatch(/packed/);
  });
});

describe("matrix views and row windows", () => {
  it("GGML order: ne0 is the row, outer dims become slices", () => {
    const v = matrixView(tensor("Q4_K", [512, 64, 8]))!; // [ne0=512, ne1=64 rows, ne2=8 experts]
    expect(v).toMatchObject({ cols: 512, rowsPerSlice: 64, slices: 8, totalRows: 512, rowBytes: 2 * 144, outer: [8] });
    expect(windowBytes(v, { row: 64, rows: 2 })).toEqual({ start: 64 * 288, end: 66 * 288 });
    expect(fitWindow(v, 60, 512 * 100)).toEqual({ row: 60, rows: 4 }); // stops at the slice boundary
  });
  it("row-major order: the last dim is the row", () => {
    const v = matrixView(tensor("BF16", [4, 32, 16], "row_major"))!;
    expect(v).toMatchObject({ cols: 16, rowsPerSlice: 32, slices: 4, rowBytes: 32, outer: [4] });
    const one = matrixView(tensor("F32", [10], "row_major"))!;
    expect(one).toMatchObject({ cols: 10, rowsPerSlice: 1, slices: 1, totalRows: 1 });
  });
});

describe("statistics", () => {
  it("summarises exactly and counts non-finite values", () => {
    const x = new Float32Array([1, 2, 3, 4, 0, NaN, Infinity, -4]);
    const s = computeStats(x, 4);
    expect(s).toMatchObject({ count: 8, finite: 6, nan: 1, inf: 1, min: -4, max: 4, zeros: 1, absMax: 4 });
    expect(s.mean).toBeCloseTo(1, 10);
    expect(s.std).toBeCloseTo(Math.sqrt((0 + 1 + 4 + 9 + 1 + 25) / 6), 10);
    expect(s.histogram.counts.reduce((a, b) => a + b, 0)).toBe(6);
    const p = profiles(new Float32Array([3, 4, 0, -1]), 2, 2);
    expect([...p.rowNorm]).toEqual([5, 1]);
    expect([...p.colAbsMean]).toEqual([1.5, 2.5]);
  });
});

// ---- opt-in: real GGUF files against gguf-py ------------------------------------------------------------
// MODEL_SURGERY_TEST_GGUF=<file.gguf>[;<file2.gguf>] GGUF_PY=<llama.cpp/gguf-py> GGUF_PY_PYTHON=<python with numpy>

class DiskFile implements FileLike {
  readonly name: string;
  readonly size: number;
  constructor(private path: string) {
    this.name = basename(path);
    this.size = statSync(path).size;
  }
  slice(start: number, end: number) {
    return {
      arrayBuffer: async () => {
        const fd = openSync(this.path, "r");
        try {
          const b = Buffer.alloc(Math.max(0, Math.min(end, this.size) - start));
          readSync(fd, b, 0, b.length, start);
          return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
        } finally {
          closeSync(fd);
        }
      },
    };
  }
  arrayBuffer() {
    return this.slice(0, this.size).arrayBuffer();
  }
}

const REAL = (process.env.MODEL_SURGERY_TEST_GGUF ?? "").split(";").filter((p) => p && existsSync(p));
const GGUF_PY = process.env.GGUF_PY;
const PYTHON = process.env.GGUF_PY_PYTHON ?? "python";

const PY_REF = `
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize
r = GGUFReader(sys.argv[2])
want = json.loads(sys.argv[3])
out = {}
for t in r.tensors:
    if t.name in want:
        rows = want[t.name]
        y = dequantize(t.data, t.tensor_type).reshape(-1, int(t.shape[0]))[:rows].astype(np.float64)
        out[t.name] = {"sum": float(y.sum()), "sumsq": float((y * y).sum()), "head": y.ravel()[:64].tolist(), "tail": y.ravel()[-64:].tolist()}
print(json.dumps(out))
`;

describe.skipIf(!REAL.length || !GGUF_PY)("real GGUF tensors decode exactly like gguf-py", () => {
  it.each(REAL)("%s", async (path) => {
    const file = new DiskFile(path);
    const scan = await scanFiles([file]);
    const byType = new Map<string, TensorRecord>();
    for (const t of scan.tensors) if (!byType.has(t.dtype) && codecFor(t).decodable) byType.set(t.dtype, t);
    const want: Record<string, number> = {};
    for (const t of byType.values()) want[t.name] = Math.min(matrixView(t)!.totalRows, 16);
    const ref = JSON.parse(execFileSync(PYTHON, ["-c", PY_REF, GGUF_PY!, path, JSON.stringify(want)], { encoding: "utf8", maxBuffer: 256 << 20 }));
    for (const t of byType.values()) {
      const v = matrixView(t)!;
      const { start, end } = windowBytes(v, { row: 0, rows: want[t.name] });
      const y = decode(codecFor(t), await file.slice(t.offset! + start, t.offset! + end).arrayBuffer(), want[t.name] * v.cols);
      const r = ref[t.name];
      let sum = 0;
      let sumsq = 0;
      for (const x of y) (sum += x), (sumsq += x * x);
      expect(sumsq / r.sumsq, `${t.name} (${t.dtype})`).toBeCloseTo(1, 5);
      expect(Math.abs(sum - r.sum), `${t.name} (${t.dtype}) sum`).toBeLessThan(1e-3 * Math.sqrt(r.sumsq) + 1e-6);
      r.head.forEach((x: number, i: number) => expect(y[i]).toBeCloseTo(x, 5));
      r.tail.forEach((x: number, i: number) => expect(y[y.length - 64 + i]).toBeCloseTo(x, 5));
    }
  }, 120_000);
});
