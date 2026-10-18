// Operation-level computational graph of a model, built from its scan.
//
// What is known and what is not:
//   - Tensors (names, shapes, dtypes, bytes) are verified: they were read from the file header.
//   - Which operation a tensor belongs to is inferred from naming conventions (see architecture.ts).
//   - The wiring between operations is NOT stored in GGUF or safetensors. It is reconstructed from the standard
//     definition of the recognised layer layout (pre-norm residual block, parallel block, SSM block), using
//     only the tensors that exist. Every edge therefore carries `basis: "architecture definition"`; nothing is
//     presented as a traced execution graph. Unrecognised layers are left unwired apart from the stream passing
//     through them, and say so.
//   - Shapes are symbolic in the sequence length T and use the model's own hyperparameters.

import type { Fact, Provenance, ScanResult, StackSummary, TensorRecord } from "../types";
import { logicalShape } from "./shapeflow";

export type OpKind =
  | "tokens"
  | "embedding"
  | "pos_embedding"
  | "norm"
  | "linear"
  | "split"
  | "qk_norm"
  | "rope"
  | "kv_cache"
  | "scores"
  | "softmax"
  | "attn_v"
  | "add"
  | "mul"
  | "activation"
  | "router"
  | "topk"
  | "moe_combine"
  | "ssm"
  | "unrecognised"
  | "block"
  | "logits"
  | "sample";

export type Category = "io" | "embedding" | "norm" | "attention" | "mlp" | "moe" | "residual" | "ssm" | "output" | "other";

export type EdgeKind = "data" | "residual" | "q" | "k" | "v" | "gate" | "up" | "route" | "passthrough";

export interface OpNode {
  id: string;
  kind: OpKind;
  category: Category;
  label: string;
  /** Short operation name shown in the scene, e.g. "RMSNorm", "Q proj", "softmax". */
  op: string;
  layer: number | null;
  /** Id of the transformer block this node belongs to (L<n>), or null for model-level nodes. */
  block: string | null;
  tensors: string[];
  nParams: number;
  nBytes: number;
  dtypes: string[];
  outShape: string;
  math: string;
  /** Where the operation itself comes from: tensors in the file (verified) or the architecture definition. */
  basis: "tensors in file" | "architecture definition";
  /** Provenance of the operation's type label (e.g. RMSNorm from a metadata key, SiLU from the family). */
  typeProvenance: Provenance;
  /** Horizontal lane hint for layout (0 = main column). */
  lane: number;
  /** Attention heads drawn inside score/softmax nodes. */
  heads?: number;
  notes: string[];
}

export interface OpEdge {
  id: string;
  from: string;
  to: string;
  kind: EdgeKind;
  shape: string;
  label: string;
}

export interface BlockInfo {
  id: string;
  layer: number;
  layout: "sequential" | "parallel" | "ssm" | "unrecognised";
  nodes: string[];
  nParams: number;
  nBytes: number;
  label: string;
}

export interface OpGraph {
  schema: "model-surgery/op-graph@1";
  nodes: OpNode[];
  edges: OpEdge[];
  blocks: BlockInfo[];
  stack: string | null;
  /** Tensors in the stack that could not be attached to an operation. */
  unattached: string[];
  notes: string[];
  facts: { hidden: number | null; heads: number | null; kvHeads: number | null; headDim: number | null; ffn: number | null; vocab: number | null; experts: number | null; expertsUsed: number | null };
}

const num = (facts: Fact[], key: string): number | null => {
  const v = facts.find((f) => f.key === key)?.value;
  return typeof v === "number" ? v : null;
};

const ACT_BY_FAMILY: [RegExp, string][] = [
  [/^gemma/, "GELU (tanh)"],
  [/^(gpt2|gptj|gpt-?neox|bert|nomic-bert|jina-bert|bloom|falcon|starcoder|phi2|stablelm|codeshell)/, "GELU"],
  [/^(llama|mistral|mixtral|qwen|qwen2|qwen2moe|qwen3|qwen3moe|deepseek|deepseek2|internlm|granite|olmo|olmoe|phi3|smollm|exaone|command-r|cohere|minicpm|yi|baichuan|nemotron|glm|chatglm)/, "SiLU"],
];

function activation(scan: ScanResult, family: string | null): { name: string; prov: Provenance; src: string } {
  for (const key of ["config.hidden_act", "config.hidden_activation", "config.activation_function"]) {
    const v = scan.metadata.find((m) => m.key === key)?.value;
    if (typeof v === "string") return { name: v, prov: "verified", src: key };
  }
  const tc = scan.metadata.find((m) => m.key === "config.text_config")?.value as Record<string, unknown> | undefined;
  const t = tc?.hidden_act ?? tc?.hidden_activation;
  if (typeof t === "string") return { name: t, prov: "verified", src: "config.text_config.hidden_act" };
  const f = (family ?? "").toLowerCase();
  for (const [rx, name] of ACT_BY_FAMILY) if (rx.test(f)) return { name, prov: "inferred", src: `usual activation for the ${family} family (GGUF does not store it)` };
  return { name: "activation", prov: "inferred", src: "activation function not recorded in the file" };
}

/** RMSNorm vs LayerNorm: a bias tensor means LayerNorm; otherwise the metadata key name of the epsilon. */
function normType(scan: ScanResult, normTensors: TensorRecord[]): { name: string; prov: Provenance } {
  if (normTensors.some((t) => t.name.endsWith("bias"))) return { name: "LayerNorm", prov: "derived" };
  const src = scan.hyperparameters.find((f) => f.key === "norm_eps")?.source ?? "";
  if (/rms/i.test(src)) return { name: "RMSNorm", prov: "derived" };
  if (/layer_?norm/i.test(src)) return { name: "LayerNorm", prov: "derived" };
  return { name: "Norm", prov: "inferred" };
}

const MATH: Partial<Record<OpKind, string>> = {
  tokens: "Integer token ids for the sequence (length T).",
  embedding: "x = E[ids] — gathers one row of the embedding matrix per token.",
  pos_embedding: "x = x + P[positions] — adds a learned vector per position.",
  split: "Splits the fused projection output along the feature dimension into its parts.",
  qk_norm: "Normalises each head's query or key vector before RoPE: x / rms(x) · γ.",
  rope: "Rotary position embedding: rotates pairs of features of q and k by position-dependent angles θᵢ·p.",
  kv_cache: "Appends this step's keys (or values) to the layer's cache; attention then reads every cached position, not just the new ones.",
  scores: "S = Q·Kᵀ / √d_head + causal mask — one T × T_kv matrix per query head (KV heads shared by groups of query heads).",
  softmax: "P = softmax(S) along the key axis: each row becomes a probability distribution.",
  attn_v: "O = P·V per head, then heads are concatenated back to [T, n_heads·d_v].",
  add: "Residual add: y = x + f(x). The skip path carries the stream around the sublayer.",
  mul: "Element-wise product: act(gate) ⊙ up (gated linear unit).",
  router: "Router logits: one score per expert for each token, r = x·W_rᵀ.",
  topk: "Keeps the k highest-scoring experts per token and normalises their weights.",
  moe_combine: "Weighted sum of the selected experts' outputs (by router weights).",
  ssm: "State-space / recurrent mixer: updates a fixed-size state per token instead of attending to all positions.",
  unrecognised: "This layer's tensors do not match a known layout; its internal wiring is not drawn.",
  logits: "Unnormalised scores over the vocabulary for each position.",
  sample: "Next-token choice from the last position's logits (greedy, top-k / top-p …) — done by the runtime, not stored in the model.",
};

export function buildOpGraph(scan: ScanResult, stack?: StackSummary | null): OpGraph {
  const facts = scan.hyperparameters;
  const st = stack ?? scan.architecture.stacks.find((s) => s.primary) ?? null;
  const byName = new Map(scan.tensors.map((t) => [t.name, t]));
  const d = num(facts, "hidden_size");
  const nh = num(facts, "n_heads");
  const nkv = num(facts, "n_kv_heads") ?? nh;
  const hd = num(facts, "head_dim");
  const hdv = num(facts, "head_dim_v") ?? hd;
  const ffn = num(facts, "ffn_size");
  const vocab = num(facts, "vocab_size");
  const ne = num(facts, "n_experts");
  const nu = num(facts, "n_experts_used");
  const hasRope = facts.some((f) => f.key === "rope_theta");
  const D = d ?? "d";
  const QD = nh && hd ? nh * hd : "n_h·d_h";
  const KD = nkv && hd ? nkv * hd : "n_kv·d_h";
  const VD = nkv && hdv ? nkv * hdv : "n_kv·d_v";
  const F = ffn ?? "d_ff";
  const act = activation(scan, scan.architecture.family);

  const nodes: OpNode[] = [];
  const edges: OpEdge[] = [];
  const blocks: BlockInfo[] = [];
  const notes: string[] = [];
  const unattached: string[] = [];

  const add = (n: Omit<OpNode, "nParams" | "nBytes" | "dtypes" | "basis" | "notes" | "math" | "typeProvenance"> & Partial<Pick<OpNode, "math" | "typeProvenance" | "notes">>): string => {
    const ts = n.tensors.map((x) => byName.get(x)).filter((t): t is TensorRecord => !!t);
    nodes.push({
      ...n,
      nParams: ts.reduce((a, t) => a + t.n_elements, 0),
      nBytes: ts.reduce((a, t) => a + (t.n_bytes ?? 0), 0),
      dtypes: [...new Set(ts.map((t) => t.dtype))],
      basis: ts.length ? "tensors in file" : "architecture definition",
      math: n.math ?? MATH[n.kind] ?? "",
      typeProvenance: n.typeProvenance ?? "inferred",
      notes: n.notes ?? [],
    });
    return n.id;
  };
  const link = (from: string | null, to: string, kind: EdgeKind, shape: string, label = "") => {
    if (!from) return;
    edges.push({ id: `${from}->${to}#${edges.length}`, from, to, kind, shape, label });
  };
  const linearMath = (inName: string, outName: string) => `y = x·Wᵀ (+ b): [T, ${inName}] → [T, ${outName}]. W is stored ${"[out, in]"}; quantized formats are dequantized block by block inside the matmul.`;
  const shapeOf = (names: string[]) => {
    const t = names.map((x) => byName.get(x)).find((x) => x && x.shape.length >= 2);
    return t ? `[${logicalShape(t).join(", ")}]` : "";
  };

  // ---- model input --------------------------------------------------------------
  const tokEmb = scan.tensors.filter((t) => t.layer === null && t.component === "embedding" && t.role !== "position").map((t) => t.name);
  const posEmb = scan.tensors.filter((t) => t.layer === null && t.component === "embedding" && t.role === "position").map((t) => t.name);
  let stream = add({ id: "tokens", kind: "tokens", category: "io", label: "token ids", op: "tokens", layer: null, block: null, tensors: [], lane: 0, outShape: "[T]" });
  if (tokEmb.length) {
    const e = add({ id: "tok_embd", kind: "embedding", category: "embedding", label: "Token embedding", op: "embedding", layer: null, block: null, tensors: tokEmb, lane: 0, outShape: `[T, ${D}]`, typeProvenance: "inferred" });
    link(stream, e, "data", "[T]", "token ids");
    stream = e;
  } else notes.push("no token embedding tensor recognised");
  if (posEmb.length) {
    const p = add({ id: "pos_embd", kind: "pos_embedding", category: "embedding", label: "Position embedding", op: "position emb.", layer: null, block: null, tensors: posEmb, lane: 3, outShape: `[T, ${D}]` });
    link("tokens", p, "data", "[T]", "positions");
    const s = add({ id: "embd_add", kind: "add", category: "residual", label: "token + position", op: "+", layer: null, block: null, tensors: [], lane: 0, outShape: `[T, ${D}]` });
    link(stream, s, "data", `[T, ${D}]`);
    link(p, s, "data", `[T, ${D}]`);
    stream = s;
  }

  // ---- transformer blocks ------------------------------------------------------------
  for (const layer of st?.layers ?? []) {
    const L = layer.index;
    const bid = `L${L}`;
    const id = (s: string) => `${bid}.${s}`;
    const before = nodes.length;
    const all = layer.components.flatMap((c) => c.tensors).map((n) => byName.get(n)).filter((t): t is TensorRecord => !!t);
    const used = new Set<string>();
    const take = (pred: (t: TensorRecord) => boolean) => {
      const out = all.filter((t) => !used.has(t.name) && pred(t)).map((t) => t.name);
      out.forEach((n) => used.add(n));
      return out;
    };
    const role = (comp: string | string[], ...roles: (string | null)[]) => (t: TensorRecord) => (Array.isArray(comp) ? comp.includes(t.component) : t.component === comp) && roles.includes(t.role);

    const attnNorm = take(role("norm", "attn_norm"));
    const ffnNorm = take(role("norm", "ffn_norm"));
    const postAttn = take(role("norm", "post_attn_norm"));
    const postFfn = take(role("norm", "post_ffn_norm"));
    const qNorm = take(role(["norm", "attention"], "q_norm"));
    const kNorm = take(role(["norm", "attention"], "k_norm"));
    const qkv = take(role("attention", "qkv"));
    const q = take(role("attention", "q"));
    const k = take(role("attention", "k"));
    const v = take(role("attention", "v"));
    const o = take(role("attention", "o"));
    const router = take((t) => t.component === "router");
    const exGate = take(role("experts", "gate"));
    const exUp = take(role("experts", "up"));
    const exDown = take(role("experts", "down"));
    const exOther = take((t) => t.component === "experts");
    const gateUp = take(role("ffn", "gate_up"));
    const gate = take(role("ffn", "gate"));
    const up = take(role("ffn", "up"));
    const down = take(role("ffn", "down"));
    const ssm = take((t) => t.component === "ssm");
    const ffnBias = take((t) => t.component === "ffn" && t.role === "bias");
    const attnBias = take((t) => t.component === "attention" && t.role === "bias");
    const rest = all.filter((t) => !used.has(t.name)).map((t) => t.name);

    const hasAttn = q.length + k.length + v.length + qkv.length + o.length > 0;
    const hasExperts = exGate.length + exUp.length + exDown.length + exOther.length > 0;
    const hasFfn = gate.length + up.length + down.length + gateUp.length > 0 || hasExperts;
    const nt = normType(scan, [...attnNorm, ...ffnNorm].map((n) => byName.get(n)!));
    const normNode = (key: string, label: string, tensors: string[], lane = 0) =>
      add({ id: id(key), kind: "norm", category: "norm", label, op: nt.name, layer: L, block: bid, tensors, lane, outShape: `[T, ${D}]`, typeProvenance: nt.prov, math: nt.name === "RMSNorm" ? "y = x / √(mean(x²) + ε) · γ" : nt.name === "LayerNorm" ? "y = (x − mean(x)) / √(var(x) + ε) · γ + β" : "Normalisation of the hidden vector, scaled by γ." });

    let layout: BlockInfo["layout"];
    if (hasAttn && hasFfn && attnNorm.length && !ffnNorm.length && !postAttn.length) layout = "parallel";
    else if (!hasAttn && ssm.length) layout = "ssm";
    else if (hasAttn || ssm.length) layout = "sequential";
    else layout = "unrecognised";

    /** Attention sublayer from normalised input `x`; returns the id producing its output. */
    const attention = (x: string): string => {
      let qs: string, ks: string, vs: string;
      if (qkv.length) {
        const f = add({ id: id("qkv"), kind: "linear", category: "attention", label: "QKV projection (fused)", op: "QKV proj", layer: L, block: bid, tensors: [...qkv, ...attnBias], lane: 0, outShape: `[T, ${typeof QD === "number" && typeof KD === "number" && typeof VD === "number" ? QD + KD + VD : "q+k+v"}]`, math: linearMath(String(D), "q + k + v") });
        link(x, f, "data", `[T, ${D}]`);
        const s = add({ id: id("qkv_split"), kind: "split", category: "attention", label: "split Q | K | V", op: "split", layer: L, block: bid, tensors: [], lane: 0, outShape: "Q, K, V" });
        link(f, s, "data", "fused");
        qs = ks = vs = s;
      } else {
        qs = add({ id: id("q"), kind: "linear", category: "attention", label: "Query projection", op: "Q proj", layer: L, block: bid, tensors: q, lane: -3, outShape: `[T, ${QD}]`, math: linearMath(String(D), String(QD)) });
        ks = add({ id: id("k"), kind: "linear", category: "attention", label: "Key projection", op: "K proj", layer: L, block: bid, tensors: k, lane: 0, outShape: `[T, ${KD}]`, math: linearMath(String(D), String(KD)) });
        vs = add({ id: id("v"), kind: "linear", category: "attention", label: "Value projection", op: "V proj", layer: L, block: bid, tensors: v, lane: 3, outShape: `[T, ${VD}]`, math: linearMath(String(D), String(VD)) });
        for (const p of [qs, ks, vs]) link(x, p, "data", `[T, ${D}]`);
        // Biases of q/k/v were attached by role; anything left goes to the projections as a group.
        if (attnBias.length) nodes.find((n) => n.id === qs)!.notes.push(`attention biases: ${attnBias.join(", ")}`);
      }
      let qh = qs;
      let kh = ks;
      if (qNorm.length) {
        const n = add({ id: id("q_norm"), kind: "qk_norm", category: "norm", label: "Q norm (per head)", op: "Q norm", layer: L, block: bid, tensors: qNorm, lane: -3, outShape: `[T, ${nh ?? "n_h"}, ${hd ?? "d_h"}]` });
        link(qh, n, "q", `[T, ${nh ?? "n_h"}, ${hd ?? "d_h"}]`, "Q");
        qh = n;
      }
      if (kNorm.length) {
        const n = add({ id: id("k_norm"), kind: "qk_norm", category: "norm", label: "K norm (per head)", op: "K norm", layer: L, block: bid, tensors: kNorm, lane: 0, outShape: `[T, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]` });
        link(kh, n, "k", `[T, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]`, "K");
        kh = n;
      }
      if (hasRope) {
        const rq = add({ id: id("rope_q"), kind: "rope", category: "attention", label: "RoPE on Q", op: "RoPE", layer: L, block: bid, tensors: [], lane: -3, outShape: `[T, ${nh ?? "n_h"}, ${hd ?? "d_h"}]`, typeProvenance: "derived" });
        const rk = add({ id: id("rope_k"), kind: "rope", category: "attention", label: "RoPE on K", op: "RoPE", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]`, typeProvenance: "derived" });
        link(qh, rq, "q", `[T, ${QD}]`, "Q");
        link(kh, rk, "k", `[T, ${KD}]`, "K");
        qh = rq;
        kh = rk;
      }
      // K and V are cached separately: scores read only K, the weighted sum reads only V.
      const kc = add({ id: id("k_cache"), kind: "kv_cache", category: "attention", label: "K cache (append)", op: "K cache", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T_kv, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]` });
      const vc = add({ id: id("v_cache"), kind: "kv_cache", category: "attention", label: "V cache (append)", op: "V cache", layer: L, block: bid, tensors: [], lane: 3, outShape: `[T_kv, ${nkv ?? "n_kv"}, ${hdv ?? "d_v"}]` });
      link(kh, kc, "k", `[T, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]`, "K");
      link(vs, vc, "v", `[T, ${nkv ?? "n_kv"}, ${hdv ?? "d_v"}]`, "V");
      const heads = nh ?? undefined;
      const sc = add({ id: id("scores"), kind: "scores", category: "attention", label: "Attention scores QKᵀ/√d", op: "QKᵀ/√d", layer: L, block: bid, tensors: [], lane: -1.5, outShape: `[${nh ?? "n_h"}, T, T_kv]`, heads });
      link(qh, sc, "q", `[T, ${nh ?? "n_h"}, ${hd ?? "d_h"}]`, "Q");
      link(kc, sc, "k", `[T_kv, ${nkv ?? "n_kv"}, ${hd ?? "d_h"}]`, "K (all cached positions)");
      const sm = add({ id: id("softmax"), kind: "softmax", category: "attention", label: "Softmax over keys", op: "softmax", layer: L, block: bid, tensors: [], lane: -1.5, outShape: `[${nh ?? "n_h"}, T, T_kv]`, heads, typeProvenance: "derived" });
      link(sc, sm, "data", `[${nh ?? "n_h"}, T, T_kv]`, "scores");
      const pv = add({ id: id("attn_v"), kind: "attn_v", category: "attention", label: "Weighted sum P·V", op: "P·V", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${nh && hdv ? nh * hdv : "n_h·d_v"}]`, heads });
      link(sm, pv, "data", `[${nh ?? "n_h"}, T, T_kv]`, "probabilities");
      link(vc, pv, "v", `[T_kv, ${nkv ?? "n_kv"}, ${hdv ?? "d_v"}]`, "V (all cached positions)");
      if (!o.length) return pv;
      const op = add({ id: id("o"), kind: "linear", category: "attention", label: "Attention output projection", op: "O proj", layer: L, block: bid, tensors: o, lane: 0, outShape: `[T, ${D}]`, math: linearMath(nh && hdv ? String(nh * hdv) : "n_h·d_v", String(D)) });
      link(pv, op, "data", `[T, ${nh && hdv ? nh * hdv : "n_h·d_v"}]`);
      return op;
    };

    /** Gated or plain MLP from `x`; returns its output id. Prefix distinguishes shared experts. */
    const mlp = (x: string, t: { gate: string[]; up: string[]; down: string[]; gateUp: string[] }, prefix: string, label: string, lane: number, cat: Category): string | null => {
      const width = prefix === "ex" ? "d_ff(expert)" : String(F);
      const lin = (key: string, l: string, op: string, tensors: string[], ln: number, outW: string, inW: string) =>
        add({ id: id(`${prefix}${key}`), kind: "linear", category: cat, label: `${label}${l}`, op, layer: L, block: bid, tensors, lane: lane + ln, outShape: `[T, ${outW}]`, math: linearMath(inW, outW) });
      const actNode = (ln: number) =>
        add({ id: id(`${prefix}act`), kind: "activation", category: cat, label: `${label}${act.name}`, op: act.name.split(" ")[0], layer: L, block: bid, tensors: [], lane: lane + ln, outShape: `[T, ${width}]`, typeProvenance: act.prov, math: `${act.name}, applied element-wise. Source: ${act.src}.` });
      let hidden: string;
      if (t.gateUp.length) {
        const gu = lin("gate_up", "gate+up projection (fused)", "gate|up", t.gateUp, 0, `2·${width}`, String(D));
        link(x, gu, "data", `[T, ${D}]`);
        const sp = add({ id: id(`${prefix}glu`), kind: "mul", category: cat, label: `${label}split, ${act.name}(gate) ⊙ up`, op: "act⊙", layer: L, block: bid, tensors: [], lane, outShape: `[T, ${width}]`, typeProvenance: act.prov });
        link(gu, sp, "data", `[T, 2·${width}]`);
        hidden = sp;
      } else if (t.gate.length && t.up.length) {
        const g = lin("gate", "gate projection", "gate", t.gate, -2, width, String(D));
        const u = lin("up", "up projection", "up", t.up, 2, width, String(D));
        link(x, g, "data", `[T, ${D}]`);
        link(x, u, "data", `[T, ${D}]`);
        const a = actNode(-2);
        link(g, a, "gate", `[T, ${width}]`, "gate");
        const m = add({ id: id(`${prefix}mul`), kind: "mul", category: cat, label: `${label}gate ⊙ up`, op: "⊙", layer: L, block: bid, tensors: [], lane, outShape: `[T, ${width}]` });
        link(a, m, "gate", `[T, ${width}]`, "act(gate)");
        link(u, m, "up", `[T, ${width}]`, "up");
        hidden = m;
      } else if (t.up.length) {
        const u = lin("up", "up projection", "up", t.up, 0, width, String(D));
        link(x, u, "data", `[T, ${D}]`);
        const a = actNode(0);
        link(u, a, "data", `[T, ${width}]`);
        hidden = a;
      } else return null;
      if (!t.down.length) return hidden;
      const dn = lin("down", "down projection", "down", t.down, 0, String(D), width);
      link(hidden, dn, "data", `[T, ${width}]`);
      if (prefix === "" && ffnBias.length) nodes.find((n) => n.id === dn)!.notes.push(`FFN biases: ${ffnBias.join(", ")}`);
      return dn;
    };

    /** Feed-forward sublayer (dense or mixture of experts) from `x`. */
    const feedForward = (x: string): string | null => {
      if (!hasExperts) return mlp(x, { gate, up, down, gateUp }, "", "", 0, "mlp");
      let rw: string | null = null;
      if (router.length) {
        const r = add({ id: id("router"), kind: "router", category: "moe", label: "Router", op: "router", layer: L, block: bid, tensors: router, lane: -5, outShape: `[T, ${ne ?? "n_experts"}]` });
        link(x, r, "data", `[T, ${D}]`);
        rw = add({ id: id("topk"), kind: "topk", category: "moe", label: `Top-${nu ?? "k"} experts`, op: `top-${nu ?? "k"}`, layer: L, block: bid, tensors: [], lane: -5, outShape: `[T, ${nu ?? "k"}]` });
        link(r, rw, "route", `[T, ${ne ?? "n_experts"}]`, "router logits");
      }
      const ex = mlp(x, { gate: exGate, up: exUp, down: exDown, gateUp: exOther }, "ex", "experts: ", -0.5, "moe");
      const comb = add({ id: id("moe_combine"), kind: "moe_combine", category: "moe", label: "Weighted sum of selected experts", op: "Σ wᵢ·eᵢ", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${D}]`, notes: [`${ne ?? "?"} experts stored, ${nu ?? "?"} active per token: each expert node holds all experts' stacked weights`] });
      link(ex, comb, "data", `[T, ${D}]`, "expert outputs");
      if (rw) link(rw, comb, "route", `[T, ${nu ?? "k"}]`, "routing weights");
      if (gate.length + up.length + down.length + gateUp.length) {
        const sh = mlp(x, { gate, up, down, gateUp }, "sh", "shared expert: ", 6, "mlp");
        const s = add({ id: id("moe_sum"), kind: "add", category: "moe", label: "routed + shared expert", op: "+", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${D}]` });
        link(comb, s, "data", `[T, ${D}]`);
        link(sh, s, "data", `[T, ${D}]`);
        return s;
      }
      return comb;
    };

    const residual = (key: string, sub: string, skip: string) => {
      const a = add({ id: id(key), kind: "add", category: "residual", label: "Residual add", op: "+", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${D}]` });
      link(sub, a, "data", `[T, ${D}]`);
      link(skip, a, "residual", `[T, ${D}]`, "residual stream");
      return a;
    };

    if (layout === "parallel") {
      const n = normNode("norm", "Shared pre-norm", attnNorm);
      link(stream, n, "data", `[T, ${D}]`);
      const a = attention(n);
      const f = feedForward(n);
      const s = add({ id: id("add"), kind: "add", category: "residual", label: "x + attn + mlp", op: "+", layer: L, block: bid, tensors: [], lane: 0, outShape: `[T, ${D}]` });
      link(a, s, "data", `[T, ${D}]`, "attention");
      if (f) link(f, s, "data", `[T, ${D}]`, "MLP");
      link(stream, s, "residual", `[T, ${D}]`, "residual stream");
      stream = s;
    } else if (layout === "sequential" || layout === "ssm") {
      // mixer sublayer
      let x = stream;
      if (attnNorm.length) {
        x = normNode("attn_norm", "Pre-attention norm", attnNorm);
        link(stream, x, "data", `[T, ${D}]`);
      }
      let y: string;
      if (hasAttn) y = attention(x);
      else {
        y = add({ id: id("ssm"), kind: "ssm", category: "ssm", label: "SSM mixer", op: "SSM", layer: L, block: bid, tensors: ssm, lane: 0, outShape: `[T, ${D}]` });
        link(x, y, "data", `[T, ${D}]`);
      }
      if (hasAttn && ssm.length) nodes.find((n) => n.id === y)!.notes.push(`also holds SSM tensors not wired here: ${ssm.slice(0, 4).join(", ")}${ssm.length > 4 ? " …" : ""}`);
      if (postAttn.length) {
        const p = normNode("post_attn_norm", "Post-attention norm", postAttn);
        link(y, p, "data", `[T, ${D}]`);
        y = p;
      }
      stream = residual("add_attn", y, stream);
      if (hasFfn) {
        let fx = stream;
        if (ffnNorm.length) {
          fx = normNode("ffn_norm", "Pre-FFN norm", ffnNorm);
          link(stream, fx, "data", `[T, ${D}]`);
        }
        let fy = feedForward(fx);
        if (fy) {
          if (postFfn.length) {
            const p = normNode("post_ffn_norm", "Post-FFN norm", postFfn);
            link(fy, p, "data", `[T, ${D}]`);
            fy = p;
          }
          stream = residual("add_ffn", fy, stream);
        }
      }
    } else {
      const u = add({ id: id("unrecognised"), kind: "unrecognised", category: "other", label: "Layer (layout not recognised)", op: "layer", layer: L, block: bid, tensors: all.map((t) => t.name), lane: 0, outShape: `[T, ${D}]`, notes: ["the stream passes through this layer; its internal operations are not drawn because their order cannot be established"] });
      link(stream, u, "passthrough", `[T, ${D}]`, "stream (internals unknown)");
      stream = u;
    }
    if (layout !== "unrecognised" && rest.length) unattached.push(...rest);
    const mine = nodes.slice(before);
    blocks.push({
      id: bid,
      layer: L,
      layout,
      nodes: mine.map((n) => n.id),
      nParams: layer.n_elements,
      nBytes: layer.n_bytes,
      label: `${st!.prefix}.${L}`,
    });
  }

  // ---- model output ------------------------------------------------------------------
  const finalNorm = scan.tensors.filter((t) => t.layer === null && t.component === "norm").map((t) => t.name);
  if (finalNorm.length) {
    const nt = normType(scan, finalNorm.map((n) => byName.get(n)!));
    const f = add({ id: "final_norm", kind: "norm", category: "norm", label: "Final norm", op: nt.name, layer: null, block: null, tensors: finalNorm, lane: 0, outShape: `[T, ${D}]`, typeProvenance: nt.prov, math: nt.name === "RMSNorm" ? "y = x / √(mean(x²) + ε) · γ" : "Normalises the last hidden state before the output head." });
    link(stream, f, "data", `[T, ${D}]`);
    stream = f;
  }
  const head = scan.tensors.filter((t) => t.layer === null && t.component === "output").map((t) => t.name);
  const tiedFact = facts.find((f) => f.key === "tied_embeddings");
  const lm = add({
    id: "lm_head",
    kind: "linear",
    category: "output",
    label: head.length ? "Output projection (lm_head)" : "Output projection (tied to embedding)",
    op: "lm_head",
    layer: null,
    block: null,
    tensors: head.length ? head : [],
    lane: 0,
    outShape: `[T, ${vocab ?? "vocab"}]`,
    math: head.length ? linearMath(String(D), String(vocab ?? "vocab")) : `logits = x·Eᵀ — reuses the token embedding matrix ${shapeOf(tokEmb)} (tied weights).`,
    notes: head.length ? [] : [`no separate output tensor; tied embeddings (${tiedFact?.provenance ?? "inferred"})`],
  });
  link(stream, lm, "data", `[T, ${D}]`);
  if (!head.length && tokEmb.length) link("tok_embd", lm, "passthrough", `[${vocab ?? "vocab"}, ${D}]`, "shared weights (tied)");
  const lg = add({ id: "logits", kind: "logits", category: "output", label: "Logits", op: "logits", layer: null, block: null, tensors: [], lane: 0, outShape: `[T, ${vocab ?? "vocab"}]` });
  link(lm, lg, "data", `[T, ${vocab ?? "vocab"}]`);
  const smp = add({ id: "sample", kind: "sample", category: "io", label: "Next token (runtime sampling)", op: "sample", layer: null, block: null, tensors: [], lane: 0, outShape: "[1]" });
  link(lg, smp, "data", `[${vocab ?? "vocab"}]`, "last position");

  const otherGlobals = scan.tensors.filter((t) => t.layer === null && t.component === "other").map((t) => t.name);
  unattached.push(...otherGlobals);
  for (const s of scan.architecture.stacks) if (s !== st) notes.push(`stack '${s.prefix}' (${s.n_layers} layers) is not part of this graph; select it to view it`);
  if (unattached.length) notes.push(`${unattached.length} tensor(s) are not attached to an operation (listed in the inspector, not guessed)`);
  return { schema: "model-surgery/op-graph@1", nodes, edges, blocks, stack: st?.prefix ?? null, unattached, notes, facts: { hidden: d, heads: nh, kvHeads: nkv, headDim: hd, ffn, vocab, experts: ne, expertsUsed: nu } };
}

// ------------------------------------------------------------------ collapsed views

export interface ViewGraph {
  nodes: OpNode[];
  edges: OpEdge[];
  /** For collapsed blocks: the synthetic block node id → block. */
  collapsed: Map<string, BlockInfo>;
}

/**
 * The graph as displayed: collapsed blocks become one "block" node; edges into or out of a collapsed block are
 * re-attached to it, edges inside it are hidden, and parallel duplicates are merged.
 * `only` restricts the view to one block (isolation); edges from outside it are dropped.
 */
export function viewGraph(g: OpGraph, expanded: Set<string>, only: string | null = null): ViewGraph {
  const owner = new Map<string, string>();
  const collapsed = new Map<string, BlockInfo>();
  const nodes: OpNode[] = [];
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const blockOf = new Map(g.blocks.map((b) => [b.id, b]));
  for (const n of g.nodes) {
    if (only && n.block !== only) continue;
    if (n.block && !expanded.has(n.block)) {
      owner.set(n.id, n.block);
      if (!collapsed.has(n.block)) {
        const b = blockOf.get(n.block)!;
        collapsed.set(n.block, b);
        nodes.push({
          id: b.id,
          kind: "block",
          category: "other",
          label: `${b.label} (${b.nodes.length} operations)`,
          op: b.label,
          layer: b.layer,
          block: b.id,
          tensors: b.nodes.flatMap((x) => byId.get(x)!.tensors),
          nParams: b.nParams,
          nBytes: b.nBytes,
          dtypes: [...new Set(b.nodes.flatMap((x) => byId.get(x)!.dtypes))],
          outShape: byId.get(b.nodes[b.nodes.length - 1])?.outShape ?? "",
          math: b.layout === "unrecognised" ? "Layer with an unrecognised layout." : `Transformer block (${b.layout === "parallel" ? "parallel attention + MLP" : b.layout === "ssm" ? "state-space mixer" : "pre-norm attention then feed-forward"}). Double-click to expand its ${b.nodes.length} operations.`,
          basis: "tensors in file",
          typeProvenance: "inferred",
          lane: 0,
          notes: [],
        });
      }
    } else nodes.push(n);
  }
  const keep = new Set(nodes.map((n) => n.id));
  const map = (id: string) => owner.get(id) ?? id;
  const seen = new Set<string>();
  const edges: OpEdge[] = [];
  for (const e of g.edges) {
    const from = map(e.from);
    const to = map(e.to);
    if (from === to || !keep.has(from) || !keep.has(to)) continue;
    const key = `${from}|${to}|${e.kind === "residual" && (owner.has(e.from) || owner.has(e.to)) ? "data" : e.kind}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const crossing = owner.has(e.from) || owner.has(e.to);
    edges.push({ ...e, from, to, id: crossing ? `${from}->${to}` : e.id, kind: crossing && e.kind === "residual" ? "data" : e.kind, label: crossing ? "residual stream" : e.label });
  }
  return { nodes, edges, collapsed };
}

/** All nodes upstream (dependencies) or downstream (dependents) of `id`, excluding `id`. */
export function reach(edges: OpEdge[], id: string, dir: "up" | "down"): Set<string> {
  const adj = new Map<string, string[]>();
  for (const e of edges) {
    const [a, b] = dir === "up" ? [e.to, e.from] : [e.from, e.to];
    if (!adj.has(a)) adj.set(a, []);
    adj.get(a)!.push(b);
  }
  const out = new Set<string>();
  const stack = [id];
  while (stack.length) for (const n of adj.get(stack.pop()!) ?? []) if (!out.has(n)) (out.add(n), stack.push(n));
  return out;
}
