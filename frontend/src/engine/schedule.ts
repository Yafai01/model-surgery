// Deterministic execution schedule for the simulated playback of an operation graph.
//
// The schedule is a list of waves: every operation in a wave has all of its inputs produced by earlier waves
// (Kahn's algorithm by longest-path level). It is a simulation of dependency order only — no timing, values or
// hardware activity are implied.

import type { OpEdge, OpNode } from "./opgraph";

export interface Wave {
  /** Operations that execute in this wave. */
  nodes: string[];
  /** Edges delivering their inputs (drawn as moving packets). */
  edges: string[];
}

export interface Step extends Wave {
  /** Token being processed (token-by-token mode) or 0 for a single forward pass. */
  token: number;
  /** Index of the wave within its pass. */
  wave: number;
}

export class CycleError extends Error {}

export function waves(nodes: OpNode[], edges: OpEdge[]): Wave[] {
  const ids = new Set(nodes.map((n) => n.id));
  const order = new Map(nodes.map((n, i) => [n.id, i]));
  const incoming = new Map<string, OpEdge[]>();
  const indeg = new Map<string, number>(nodes.map((n) => [n.id, 0]));
  const out = new Map<string, OpEdge[]>();
  for (const e of edges) {
    if (!ids.has(e.from) || !ids.has(e.to)) continue;
    if (!incoming.has(e.to)) incoming.set(e.to, []);
    incoming.get(e.to)!.push(e);
    if (!out.has(e.from)) out.set(e.from, []);
    out.get(e.from)!.push(e);
    indeg.set(e.to, indeg.get(e.to)! + 1);
  }
  const level = new Map<string, number>();
  let ready = nodes.filter((n) => indeg.get(n.id) === 0).map((n) => n.id);
  for (const r of ready) level.set(r, 0);
  let done = 0;
  while (ready.length) {
    const next: string[] = [];
    for (const id of ready) {
      done++;
      for (const e of out.get(id) ?? []) {
        level.set(e.to, Math.max(level.get(e.to) ?? 0, level.get(id)! + 1));
        indeg.set(e.to, indeg.get(e.to)! - 1);
        if (indeg.get(e.to) === 0) next.push(e.to);
      }
    }
    ready = next;
  }
  if (done !== nodes.length) throw new CycleError("the operation graph has a cycle; it cannot be scheduled");
  const byLevel: string[][] = [];
  for (const [id, l] of level) (byLevel[l] ??= []).push(id);
  return byLevel.map((ns) => {
    const sorted = ns.sort((a, b) => order.get(a)! - order.get(b)!);
    return { nodes: sorted, edges: sorted.flatMap((n) => (incoming.get(n) ?? []).map((e) => e.id)) };
  });
}

/** Expands waves into playback steps: one forward pass, or `tokens` passes in token-by-token mode. */
export function steps(ws: Wave[], mode: "pass" | "tokens", tokens = 4): Step[] {
  const passes = mode === "tokens" ? Math.max(1, tokens) : 1;
  const out: Step[] = [];
  for (let t = 0; t < passes; t++) ws.forEach((w, i) => out.push({ ...w, token: mode === "tokens" ? t + 1 : 0, wave: i }));
  return out;
}

/** Execution state of a node at a step: before, during or after its wave in the current pass. */
export function stateAt(stepList: Step[], index: number, nodeWave: Map<string, number>, id: string): "pending" | "executing" | "done" {
  const s = stepList[index];
  if (!s) return "pending";
  const w = nodeWave.get(id);
  if (w === undefined) return "pending";
  return w < s.wave ? "done" : w === s.wave ? "executing" : "pending";
}
