// What a tensor does in the forward pass, and the shapes it maps between, derived from the model's own
// hyperparameters. The role is inferred from the tensor name; the check against metadata uses the real shape.

import type { Provenance, ScanResult, TensorRecord } from "../types";

export interface FlowStep {
  label: string;
  shape: string;
}

export interface ShapeCheck {
  ok: boolean;
  text: string;
}

export interface ShapeFlow {
  op: string;
  steps: FlowStep[];
  checks: ShapeCheck[];
  /** Always "inferred": the role comes from the tensor name. The checks compare verified shapes with metadata. */
  provenance: Provenance;
}

/** Logical dims, outermost first (row-major convention), whichever order the file stores. */
export function logicalShape(t: TensorRecord): number[] {
  return t.shape_order === "ggml" ? [...t.shape].reverse() : [...t.shape];
}

export function shapeFlow(scan: ScanResult, t: TensorRecord): ShapeFlow | null {
  const num = (key: string): number | null => {
    const v = scan.hyperparameters.find((x) => x.key === key)?.value;
    return typeof v === "number" ? v : null;
  };
  const d = num("hidden_size");
  const nh = num("n_heads");
  const nkv = num("n_kv_heads") ?? nh;
  const hd = num("head_dim");
  const hdv = num("head_dim_v") ?? hd;
  const ffn = num("ffn_size");
  const vocab = num("vocab_size");
  const ne = num("n_experts");
  const nu = num("n_experts_used");
  const L = logicalShape(t);
  const [rows, cols] = L.length >= 2 ? [L[L.length - 2], L[L.length - 1]] : [null, L[0]];
  const D = d ?? "d_model";
  const checks: ShapeCheck[] = [];
  const expect = (what: string, actual: number | null, want: number | null, name: string) => {
    if (actual === null || want === null) return;
    checks.push({ ok: actual === want, text: `${what} ${actual.toLocaleString()} ${actual === want ? "matches" : "≠"} ${name} ${want.toLocaleString()}` });
  };
  const linear = (op: string, inName: string, inDim: number | null, outName: string, outDim: number | null, after: FlowStep[] = []): ShapeFlow => {
    expect("input width (columns)", cols, inDim, inName);
    expect("output width (rows)", rows, outDim, outName);
    return {
      op,
      steps: [
        { label: "input", shape: `[T, ${inDim ?? inName}]` },
        { label: `× Wᵀ  (W is [${rows ?? "?"}, ${cols}])`, shape: `[T, ${outDim ?? outName}]` },
        ...after,
      ],
      checks,
      provenance: "inferred",
    };
  };
  let flow: ShapeFlow | null = null;
  const qDim = nh && hd ? nh * hd : null;
  const kDim = nkv && hd ? nkv * hd : null;
  const vDim = nkv && hdv ? nkv * hdv : null;
  switch (t.role) {
    case "token":
      expect("rows", rows, vocab, "vocab_size");
      expect("columns", cols, d, "hidden_size");
      flow = { op: "Embedding lookup: each token id selects one row", steps: [{ label: "token ids", shape: "[T]" }, { label: "gather rows", shape: `[T, ${D}]` }], checks, provenance: "inferred" };
      break;
    case "position":
      flow = { op: "Learned position embedding, added to the token embedding", steps: [{ label: "positions", shape: "[T]" }, { label: "gather rows, add", shape: `[T, ${D}]` }], checks, provenance: "inferred" };
      break;
    case "q":
      flow = linear("Query projection", "hidden_size", d, "n_heads × head_dim", qDim, [{ label: "split heads", shape: `[T, ${nh ?? "n_heads"}, ${hd ?? "head_dim"}]` }]);
      break;
    case "k":
      flow = linear("Key projection", "hidden_size", d, "n_kv_heads × head_dim", kDim, [
        { label: "split heads", shape: `[T, ${nkv ?? "n_kv_heads"}, ${hd ?? "head_dim"}]` },
        ...(nh && nkv && nh !== nkv ? [{ label: `shared by ${nh / nkv} query heads (GQA)`, shape: "cached per token in the KV cache" }] : [{ label: "cached per token", shape: "KV cache" }]),
      ]);
      break;
    case "v":
      flow = linear("Value projection", "hidden_size", d, "n_kv_heads × head_dim_v", vDim, [{ label: "split heads", shape: `[T, ${nkv ?? "n_kv_heads"}, ${hdv ?? "head_dim_v"}]` }, { label: "cached per token", shape: "KV cache" }]);
      break;
    case "qkv":
      flow = linear("Fused Q, K and V projection", "hidden_size", d, "(n_heads + 2·n_kv_heads) × head_dim", qDim && kDim && vDim ? qDim + kDim + vDim : null, [
        { label: "split", shape: `Q [T, ${qDim ?? "?"}] · K [T, ${kDim ?? "?"}] · V [T, ${vDim ?? "?"}]` },
      ]);
      break;
    case "o":
      flow = linear("Attention output projection", "n_heads × head_dim_v", nh && hdv ? nh * hdv : null, "hidden_size", d, [{ label: "added to the residual stream", shape: `[T, ${D}]` }]);
      break;
    case "gate":
      flow = linear("Gate projection (activated, then multiplied with up)", "hidden_size", d, "ffn_size", ffn, [{ label: "act(gate) ⊙ up", shape: `[T, ${ffn ?? "ffn"}]` }]);
      break;
    case "up":
      flow = linear("Up projection", "hidden_size", d, "ffn_size", ffn);
      break;
    case "gate_up":
      flow = linear("Fused gate + up projection", "hidden_size", d, "2 × ffn_size", ffn ? 2 * ffn : null, [{ label: "split, act(gate) ⊙ up", shape: `[T, ${ffn ?? "ffn"}]` }]);
      break;
    case "down":
      flow = linear("Down projection", "ffn_size", ffn, "hidden_size", d, [{ label: "added to the residual stream", shape: `[T, ${D}]` }]);
      break;
    case "router":
      flow = linear("Router: scores every expert per token", "hidden_size", d, "n_experts", ne, [{ label: `top-${nu ?? "k"} experts per token`, shape: `[T, ${nu ?? "k"}]` }]);
      break;
    case "experts":
      flow = {
        op: `Routed experts: ${L[0]?.toLocaleString() ?? "?"} stacked matrices; each token uses ${nu ?? "k"} of them`,
        steps: [
          { label: "per selected expert e", shape: `W[e] is [${rows ?? "?"}, ${cols}]` },
          { label: "tokens routed to e", shape: `[T_e, ${cols}] → [T_e, ${rows ?? "?"}]` },
        ],
        checks,
        provenance: "inferred",
      };
      expect("stacked experts", L.length >= 3 ? L[0] : null, ne, "n_experts");
      break;
    case "lm_head":
      expect("rows", rows, vocab, "vocab_size");
      expect("columns", cols, d, "hidden_size");
      flow = { op: "Output head: hidden state to vocabulary logits", steps: [{ label: "final hidden", shape: `[T, ${D}]` }, { label: "× Wᵀ", shape: `[T, ${vocab ?? "vocab"}]` }, { label: "softmax / sampling", shape: "next token" }], checks, provenance: "inferred" };
      break;
    case "attn_norm":
    case "ffn_norm":
    case "post_attn_norm":
    case "post_ffn_norm":
    case "final":
      expect("length", L.length === 1 ? cols : null, d, "hidden_size");
      flow = { op: "Normalisation scale (element-wise, per hidden channel)", steps: [{ label: "x", shape: `[T, ${D}]` }, { label: "normalise · γ", shape: `[T, ${D}]` }], checks, provenance: "inferred" };
      break;
    case "q_norm":
    case "k_norm":
      expect("length", L.length === 1 ? cols : null, hd, "head_dim");
      flow = { op: "Per-head normalisation of queries or keys", steps: [{ label: "per head", shape: `[T, heads, ${hd ?? "head_dim"}]` }, { label: "normalise · γ", shape: "same shape" }], checks, provenance: "inferred" };
      break;
    case "bias":
      flow = { op: "Bias added to a projection's output", steps: [{ label: "y", shape: `[T, ${cols}]` }, { label: "+ b", shape: `[T, ${cols}]` }], checks, provenance: "inferred" };
      break;
  }
  return flow;
}
