import { describe, expect, it } from "vitest";
import { MemFile, ggufBytes, llamaLike, type KV, type TensorSpec } from "../test/fixtures";
import { type OpGraph, buildOpGraph, reach, viewGraph } from "./opgraph";
import { layoutGraph } from "./oplayout";
import { CycleError, steps, waves } from "./schedule";
import { scanFiles } from "./scanner";

async function scanOf(kv: KV[], tensors: TensorSpec[]) {
  return scanFiles([new MemFile("m.gguf", ggufBytes(kv, tensors))]);
}
const edge = (g: OpGraph, from: string, to: string) => g.edges.find((e) => e.from === from && e.to === to);

describe("operation graph: pre-norm llama block", () => {
  it("wires Q/K/V, attention, gated MLP and residuals from the architecture definition", async () => {
    const { kv, tensors } = llamaLike({ nLayers: 2, extraKv: [["llama.attention.layer_norm_rms_epsilon", "f32", 1e-5]] });
    const g = buildOpGraph(await scanOf(kv, tensors));
    const ids = g.nodes.filter((n) => n.block === "L0").map((n) => n.id.slice(3));
    expect(ids).toEqual(["attn_norm", "q", "k", "v", "rope_q", "rope_k", "k_cache", "v_cache", "scores", "softmax", "attn_v", "o", "add_attn", "ffn_norm", "gate", "up", "act", "mul", "down", "add_ffn"]);
    // Q, K and V paths
    expect(edge(g, "L0.attn_norm", "L0.q")?.kind).toBe("data");
    expect(edge(g, "L0.q", "L0.rope_q")?.kind).toBe("q");
    expect(edge(g, "L0.rope_k", "L0.k_cache")?.kind).toBe("k");
    expect(edge(g, "L0.v", "L0.v_cache")?.kind).toBe("v");
    expect(edge(g, "L0.rope_q", "L0.scores")?.kind).toBe("q");
    expect(edge(g, "L0.k_cache", "L0.scores")?.kind).toBe("k");
    expect(edge(g, "L0.scores", "L0.softmax")).toBeDefined();
    expect(edge(g, "L0.softmax", "L0.attn_v")).toBeDefined();
    expect(edge(g, "L0.v_cache", "L0.attn_v")?.kind).toBe("v");
    // gate and up converge before down
    expect(edge(g, "L0.gate", "L0.act")?.kind).toBe("gate");
    expect(edge(g, "L0.act", "L0.mul")).toBeDefined();
    expect(edge(g, "L0.up", "L0.mul")?.kind).toBe("up");
    expect(edge(g, "L0.mul", "L0.down")).toBeDefined();
    // residuals bypass each sublayer and rejoin at its add
    expect(edge(g, "tok_embd", "L0.add_attn")?.kind).toBe("residual");
    expect(edge(g, "L0.add_attn", "L0.add_ffn")?.kind).toBe("residual");
    expect(edge(g, "L0.add_ffn", "L1.attn_norm")).toBeDefined();
    expect(edge(g, "L1.add_ffn", "final_norm")).toBeDefined();
    expect(edge(g, "final_norm", "lm_head")).toBeDefined();
    // types and provenance
    const norm = g.nodes.find((n) => n.id === "L0.attn_norm")!;
    expect([norm.op, norm.typeProvenance]).toEqual(["RMSNorm", "derived"]);
    const act = g.nodes.find((n) => n.id === "L0.act")!;
    expect([act.op, act.typeProvenance]).toEqual(["SiLU", "inferred"]);
    expect(g.nodes.find((n) => n.id === "L0.scores")!.basis).toBe("architecture definition");
    expect(g.nodes.find((n) => n.id === "L0.q")!.basis).toBe("tensors in file");
    expect(g.nodes.find((n) => n.id === "L0.scores")!.outShape).toBe("[4, T, T_kv]");
    expect(g.nodes.find((n) => n.id === "L0.k")!.outShape).toBe("[T, 32]"); // 2 KV heads × 16
  });

  it("attaches every layer tensor to exactly one operation", async () => {
    const { kv, tensors } = llamaLike({ nLayers: 3 });
    const scan = await scanOf(kv, tensors);
    const g = buildOpGraph(scan);
    const owned = g.nodes.flatMap((n) => n.tensors);
    expect(new Set(owned).size).toBe(owned.length);
    expect(owned.sort()).toEqual(scan.tensors.map((t) => t.name).sort());
    expect(g.unattached).toEqual([]);
  });

  it("tied embeddings reuse the embedding matrix instead of inventing an output tensor", async () => {
    const { kv, tensors } = llamaLike({ nLayers: 1, tied: true });
    const g = buildOpGraph(await scanOf(kv, tensors));
    expect(g.nodes.find((n) => n.id === "lm_head")!.tensors).toEqual([]);
    expect(edge(g, "tok_embd", "lm_head")?.kind).toBe("passthrough");
  });
});

describe("operation graph: other layouts", () => {
  it("mixture of experts: router → top-k → routed experts, plus a shared expert", async () => {
    const kv: KV[] = [["general.architecture", "str", "qwen2moe"], ["qwen2moe.block_count", "u32", 1], ["qwen2moe.embedding_length", "u32", 64], ["qwen2moe.attention.head_count", "u32", 4], ["qwen2moe.expert_count", "u32", 8], ["qwen2moe.expert_used_count", "u32", 2]];
    const t: TensorSpec[] = [
      ["token_embd.weight", [64, 256], "F16"],
      ["blk.0.attn_norm.weight", [64], "F32"], ["blk.0.attn_q.weight", [64, 64], "F16"], ["blk.0.attn_k.weight", [64, 64], "F16"], ["blk.0.attn_v.weight", [64, 64], "F16"], ["blk.0.attn_output.weight", [64, 64], "F16"],
      ["blk.0.ffn_norm.weight", [64], "F32"], ["blk.0.ffn_gate_inp.weight", [64, 8], "F32"],
      ["blk.0.ffn_gate_exps.weight", [64, 32, 8], "F16"], ["blk.0.ffn_up_exps.weight", [64, 32, 8], "F16"], ["blk.0.ffn_down_exps.weight", [32, 64, 8], "F16"],
      ["blk.0.ffn_gate_shexp.weight", [64, 32], "F16"], ["blk.0.ffn_up_shexp.weight", [64, 32], "F16"], ["blk.0.ffn_down_shexp.weight", [32, 64], "F16"],
      ["output_norm.weight", [64], "F32"], ["output.weight", [64, 256], "F16"],
    ];
    const g = buildOpGraph(await scanOf(kv, t));
    expect(edge(g, "L0.ffn_norm", "L0.router")).toBeDefined();
    expect(edge(g, "L0.router", "L0.topk")?.kind).toBe("route");
    expect(edge(g, "L0.topk", "L0.moe_combine")?.kind).toBe("route");
    expect(edge(g, "L0.exdown", "L0.moe_combine")).toBeDefined();
    expect(edge(g, "L0.moe_combine", "L0.moe_sum")).toBeDefined();
    expect(edge(g, "L0.shdown", "L0.moe_sum")).toBeDefined();
    expect(edge(g, "L0.moe_sum", "L0.add_ffn")).toBeDefined();
    expect(g.nodes.find((n) => n.id === "L0.topk")!.op).toBe("top-2");
    expect(g.unattached).toEqual([]);
  });

  it("parallel attention + MLP shares one norm and sums both branches with the residual", async () => {
    const kv: KV[] = [["general.architecture", "str", "gptj"], ["gptj.block_count", "u32", 1], ["gptj.embedding_length", "u32", 64]];
    const t: TensorSpec[] = [
      ["token_embd.weight", [64, 128], "F16"], ["blk.0.attn_norm.weight", [64], "F32"], ["blk.0.attn_norm.bias", [64], "F32"],
      ["blk.0.attn_q.weight", [64, 64], "F16"], ["blk.0.attn_k.weight", [64, 64], "F16"], ["blk.0.attn_v.weight", [64, 64], "F16"], ["blk.0.attn_output.weight", [64, 64], "F16"],
      ["blk.0.ffn_up.weight", [64, 256], "F16"], ["blk.0.ffn_down.weight", [256, 64], "F16"], ["output.weight", [64, 128], "F16"],
    ];
    const g = buildOpGraph(await scanOf(kv, t));
    expect(g.blocks[0].layout).toBe("parallel");
    expect(g.nodes.find((n) => n.id === "L0.norm")!.op).toBe("LayerNorm"); // bias tensor present
    expect(edge(g, "L0.norm", "L0.q")).toBeDefined();
    expect(edge(g, "L0.norm", "L0.up")).toBeDefined();
    expect(edge(g, "L0.o", "L0.add")).toBeDefined();
    expect(edge(g, "L0.down", "L0.add")).toBeDefined();
    expect(edge(g, "tok_embd", "L0.add")?.kind).toBe("residual");
    expect(g.nodes.find((n) => n.id === "L0.act")!.op).toBe("GELU");
  });

  it("an unrecognised layer is not wired internally and says so", async () => {
    const kv: KV[] = [["general.architecture", "str", "mystery"], ["mystery.block_count", "u32", 1]];
    const t: TensorSpec[] = [["token_embd.weight", [8, 16], "F32"], ["blk.0.foo.weight", [8, 8], "F32"], ["blk.0.bar.weight", [8], "F32"]];
    const g = buildOpGraph(await scanOf(kv, t));
    expect(g.blocks[0].layout).toBe("unrecognised");
    const inner = g.edges.filter((e) => e.from.startsWith("L0.") && e.to.startsWith("L0."));
    expect(inner).toEqual([]);
    expect(edge(g, "tok_embd", "L0.unrecognised")?.kind).toBe("passthrough");
  });
});

describe("collapsed views, tracing, scheduling and layout", () => {
  const graph = async () => {
    const { kv, tensors } = llamaLike({ nLayers: 3 });
    return buildOpGraph(await scanOf(kv, tensors));
  };

  it("collapsed blocks become single nodes connected in sequence", async () => {
    const g = await graph();
    const v = viewGraph(g, new Set());
    expect(v.nodes.map((n) => n.id)).toEqual(["tokens", "tok_embd", "L0", "L1", "L2", "final_norm", "lm_head", "logits", "sample"]);
    expect(v.edges.map((e) => `${e.from}>${e.to}`)).toEqual(["tokens>tok_embd", "tok_embd>L0", "L0>L1", "L1>L2", "L2>final_norm", "final_norm>lm_head", "lm_head>logits", "logits>sample"]);
    const one = viewGraph(g, new Set(["L1"]));
    expect(one.nodes.some((n) => n.id === "L1.scores")).toBe(true);
    expect(one.edges.some((e) => e.from === "L0" && e.to === "L1.add_attn")).toBe(true); // residual re-attached to the block
    const iso = viewGraph(g, new Set(["L1"]), "L1");
    expect(iso.nodes.every((n) => n.block === "L1")).toBe(true);
  });

  it("upstream and downstream tracing follow the dependencies", async () => {
    const g = await graph();
    const up = reach(g.edges, "L0.scores", "up");
    expect([...up]).toEqual(expect.arrayContaining(["L0.q", "L0.k", "L0.rope_q", "L0.k_cache", "L0.attn_norm", "tok_embd", "tokens"]));
    expect(up.has("L0.v")).toBe(false);
    expect(up.has("L0.o")).toBe(false);
    const down = reach(g.edges, "L0.v", "down");
    expect(down.has("L0.attn_v")).toBe(true);
    expect(down.has("L0.scores")).toBe(false);
    expect(down.has("sample")).toBe(true);
  });

  it("the schedule never runs an operation before its inputs", async () => {
    const g = await graph();
    for (const exp of [new Set<string>(), new Set(["L0", "L2"])]) {
      const v = viewGraph(g, exp);
      const ws = waves(v.nodes, v.edges);
      const at = new Map(ws.flatMap((w, i) => w.nodes.map((n) => [n, i] as const)));
      expect(at.size).toBe(v.nodes.length);
      for (const e of v.edges) expect(at.get(e.from)!, `${e.from} -> ${e.to}`).toBeLessThan(at.get(e.to)!);
    }
    const v = viewGraph(g, new Set(["L0"]));
    const ws = waves(v.nodes, v.edges);
    expect(steps(ws, "tokens", 3)).toHaveLength(ws.length * 3);
    expect(() => waves(v.nodes, [...v.edges, { id: "x", from: "sample", to: "tokens", kind: "data", shape: "", label: "" }])).toThrow(CycleError);
  });

  it("layout flows downward and routes every edge between its ports", async () => {
    const g = await graph();
    const v = viewGraph(g, new Set(["L1"]));
    const lay = layoutGraph(v.nodes, v.edges);
    expect(lay.boxes.size).toBe(v.nodes.length);
    for (const e of v.edges) {
      if (e.kind === "passthrough") continue;
      expect(lay.boxes.get(e.from)!.y, `${e.from} above ${e.to}`).toBeGreaterThan(lay.boxes.get(e.to)!.y);
      const r = lay.routes.find((x) => x.edge === e.id)!;
      expect(r.points[r.points.length - 1]).toEqual(lay.inPorts.get(e.id));
    }
    // nodes in one rank never overlap
    const byRank = new Map<number, { x: number; w: number }[]>();
    for (const b of lay.boxes.values()) (byRank.get(b.rank) ?? byRank.set(b.rank, []).get(b.rank)!).push(b);
    for (const bs of byRank.values()) {
      bs.sort((a, b) => a.x - b.x);
      for (let i = 1; i < bs.length; i++) expect(bs[i].x - bs[i].w / 2).toBeGreaterThan(bs[i - 1].x + bs[i - 1].w / 2);
    }
    expect(lay.frames.map((f) => f.block)).toEqual(["L1"]);
  });

  it("many expanded blocks wrap into columns without overlapping, and column jumps are routed", async () => {
    const { kv, tensors } = llamaLike({ nLayers: 8 });
    const g = buildOpGraph(await scanOf(kv, tensors));
    const v = viewGraph(g, new Set(g.blocks.map((b) => b.id)));
    const lay = layoutGraph(v.nodes, v.edges);
    const xs = new Set(lay.frames.map((f) => Math.round(f.min[0])));
    expect(xs.size).toBeGreaterThan(1); // more than one column
    const bs = [...lay.boxes.values()];
    for (let i = 0; i < bs.length; i++)
      for (let j = i + 1; j < bs.length; j++) {
        const a = bs[i];
        const b = bs[j];
        const overlap = Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < (a.h + b.h) / 2;
        expect(overlap, `${a.id} overlaps ${b.id}`).toBe(false);
      }
    // every block stays within one column (frames never overlap each other)
    for (let i = 0; i < lay.frames.length; i++)
      for (let j = i + 1; j < lay.frames.length; j++) {
        const a = lay.frames[i];
        const b = lay.frames[j];
        const overlap = a.min[0] < b.max[0] && b.min[0] < a.max[0] && a.min[1] < b.max[1] && b.min[1] < a.max[1];
        expect(overlap, `${a.block} overlaps ${b.block}`).toBe(false);
      }
    expect(lay.routes.some((r) => r.points.length === 6)).toBe(true);
    // the schedule is unaffected by layout
    const ws = waves(v.nodes, v.edges);
    expect(ws.flatMap((w) => w.nodes)).toHaveLength(v.nodes.length);
  });
});
