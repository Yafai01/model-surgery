// 3D layout and edge routing for a (partly collapsed) operation graph. Pure geometry: no three.js here.
//
// Data flows downward (−y). Each node gets a rank (longest path from the inputs), so an operation always sits
// below everything it depends on. Lanes (x) separate parallel branches: Q | K | V, gate | up, router, shared
// experts. Edges are routed orthogonally: out-port (bottom) → bend just above the target → in-port (top).
// Residual connections run on a rail to the left of their block so they never cross the sublayer they skip.

import type { OpEdge, OpNode } from "./opgraph";

export type Vec3 = [number, number, number];

export interface Box {
  id: string;
  x: number;
  y: number;
  z: number;
  w: number;
  h: number;
  d: number;
  rank: number;
}

export interface Route {
  edge: string;
  points: Vec3[];
}

export interface Frame {
  block: string;
  min: Vec3;
  max: Vec3;
}

export interface Layout {
  boxes: Map<string, Box>;
  inPorts: Map<string, Vec3>; // keyed by edge id
  outPorts: Map<string, Vec3>; // keyed by node id
  routes: Route[];
  frames: Frame[];
  min: Vec3;
  max: Vec3;
}

const LANE = 1.3;
const GAP = 0.75;
const BLOCK_GAP = 1.1;

export function nodeSize(n: OpNode, maxBlockBytes: number): [number, number, number] {
  if (n.kind === "block") return [2.4 + 3.6 * Math.sqrt(n.nBytes / Math.max(maxBlockBytes, 1)), 0.7, 1.6];
  if (!n.tensors.length) return n.heads ? [1.5, 0.4, 0.9] : [1.05, 0.34, 0.7];
  const w = Math.min(4.2, 1.2 + 0.32 * Math.log2(1 + n.nParams / 1e5));
  return [w, 0.5, 1.0];
}

/**
 * @param wrap When several blocks are expanded the graph gets very tall; wrapping starts a new column at a block
 *   boundary so the whole model stays readable when framed. Edges that jump to the next column are routed
 *   through the gutter between columns.
 */
export function layoutGraph(nodes: OpNode[], edges: OpEdge[], wrap = true): Layout {
  const ids = new Set(nodes.map((n) => n.id));
  const es = edges.filter((e) => ids.has(e.from) && ids.has(e.to));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const maxBlockBytes = Math.max(1, ...nodes.filter((n) => n.kind === "block").map((n) => n.nBytes));

  // ---- ranks (longest path; the tied-weights shortcut does not order anything) -----------
  const rank = new Map(nodes.map((n) => [n.id, 0]));
  const ordering = es.filter((e) => e.kind !== "passthrough" || byId.get(e.to)?.kind === "unrecognised");
  for (let pass = 0; pass < nodes.length; pass++) {
    let changed = false;
    for (const e of ordering) {
      const r = rank.get(e.from)! + 1;
      if (r > rank.get(e.to)!) (rank.set(e.to, r), (changed = true));
    }
    if (!changed) break;
  }

  // ---- sizes, x by lane, collision pass per rank -----------------------------------------------
  const boxes = new Map<string, Box>();
  const ranks: string[][] = [];
  for (const n of nodes) (ranks[rank.get(n.id)!] ??= []).push(n.id);
  for (const r of ranks) {
    if (!r) continue;
    const items = r
      .map((id) => {
        const n = byId.get(id)!;
        const [w, h, d] = nodeSize(n, maxBlockBytes);
        return { id, w, h, d, x: n.lane * LANE };
      })
      .sort((a, b) => a.x - b.x);
    for (let i = 1; i < items.length; i++) {
      const prev = items[i - 1];
      const min = prev.x + prev.w / 2 + 0.35 + items[i].w / 2;
      if (items[i].x < min) items[i].x = min;
    }
    for (const it of items) boxes.set(it.id, { id: it.id, x: it.x, y: 0, z: 0, w: it.w, h: it.h, d: it.d, rank: rank.get(it.id)! });
  }

  // ---- y by rank, with extra space where one block ends and the next begins ------------------
  let y = 0;
  let prevH = 0;
  let prevBlock: string | null = null;
  let first = true;
  ranks.forEach((r) => {
    if (!r) return;
    const h = Math.max(...r.map((id) => boxes.get(id)!.h));
    const blocksHere = new Set(r.map((id) => byId.get(id)!.block));
    const block = blocksHere.size === 1 ? [...blocksHere][0] : null;
    if (!first) y -= prevH / 2 + h / 2 + GAP + (block !== prevBlock ? BLOCK_GAP / 2 : 0);
    first = false;
    for (const id of r) boxes.get(id)!.y = y;
    prevH = h;
    prevBlock = block;
  });

  // ---- wrap into columns at block boundaries -----------------------------------------------------
  const expandedBlocks = new Set(nodes.filter((n) => n.block && n.kind !== "block").map((n) => n.block));
  const bxs = [...boxes.values()];
  const width = Math.max(...bxs.map((b) => b.x + b.w / 2)) - Math.min(...bxs.map((b) => b.x - b.w / 2)) + 3;
  const height = -Math.min(...bxs.map((b) => b.y - b.h / 2));
  const columns = wrap && expandedBlocks.size >= 3 ? Math.max(1, Math.min(12, Math.round(Math.sqrt(height / (width * 1.4))))) : 1;
  let gutterX: number[] = [];
  if (columns > 1) {
    const perColumn = height / columns;
    let col = 0;
    let shiftY = 0;
    const order = ranks.map((r, i) => ({ r, i })).filter((x) => x.r);
    order.forEach(({ r }, k) => {
      const y0 = boxes.get(r[0])!.y + shiftY;
      const blockHere = byId.get(r[0])!.block;
      const prev = k > 0 ? byId.get(order[k - 1].r[0])!.block : blockHere;
      // Start a new column only between blocks, once this one is full.
      if (k > 0 && col < columns - 1 && -y0 > perColumn && blockHere !== prev) {
        col++;
        shiftY = -boxes.get(r[0])!.y;
      }
      for (const id of r) {
        const b = boxes.get(id)!;
        b.y += shiftY;
        b.x += col * (width + 2.5);
      }
    });
    gutterX = Array.from({ length: columns - 1 }, (_, c) => c * (width + 2.5) + width / 2 + 0.6);
  }

  // ---- block frames (expanded blocks only) -----------------------------------------------------
  const frames: Frame[] = [];
  const members = new Map<string, Box[]>();
  for (const n of nodes) if (n.block && n.kind !== "block") (members.get(n.block) ?? members.set(n.block, []).get(n.block)!).push(boxes.get(n.id)!);
  for (const [block, bs] of members) {
    const min: Vec3 = [Math.min(...bs.map((b) => b.x - b.w / 2)) - 1.6, Math.min(...bs.map((b) => b.y - b.h / 2)) - 0.35, -0.9];
    const max: Vec3 = [Math.max(...bs.map((b) => b.x + b.w / 2)) + 0.5, Math.max(...bs.map((b) => b.y + b.h / 2)) + 0.35, 0.9];
    frames.push({ block, min, max });
  }
  const frameOf = new Map(frames.map((f) => [f.block, f]));

  // ---- ports ---------------------------------------------------------------------------------------
  const outPorts = new Map<string, Vec3>();
  for (const b of boxes.values()) outPorts.set(b.id, [b.x, b.y - b.h / 2, 0]);
  const inPorts = new Map<string, Vec3>();
  const incoming = new Map<string, OpEdge[]>();
  for (const e of es) if (e.kind !== "residual" && e.kind !== "passthrough") (incoming.get(e.to) ?? incoming.set(e.to, []).get(e.to)!).push(e);
  for (const [to, list] of incoming) {
    const b = boxes.get(to)!;
    list.sort((p, q) => boxes.get(p.from)!.x - boxes.get(q.from)!.x || p.id.localeCompare(q.id));
    const span = Math.min(b.w * 0.7, 0.45 * (list.length - 1));
    list.forEach((e, i) => inPorts.set(e.id, [b.x + (list.length > 1 ? -span / 2 + (span * i) / (list.length - 1) : 0), b.y + b.h / 2, 0]));
  }
  let rightRail = Math.max(...[...boxes.values()].map((b) => b.x + b.w / 2)) + 1.4;

  // ---- routes --------------------------------------------------------------------------------------
  const routes: Route[] = [];
  for (const e of es) {
    const a = boxes.get(e.from)!;
    const b = boxes.get(e.to)!;
    if (e.kind === "residual") {
      const blk = byId.get(e.to)!.block;
      const f = blk ? frameOf.get(blk) : undefined;
      const rail = (f ? f.min[0] + 0.55 : Math.min(a.x - a.w / 2, b.x - b.w / 2) - 1.2) as number;
      const p: Vec3 = [b.x - b.w / 2, b.y, 0];
      inPorts.set(e.id, p);
      routes.push({ edge: e.id, points: [[a.x - a.w / 2, a.y, 0], [rail, a.y, 0], [rail, b.y, 0], p] });
    } else if (e.kind === "passthrough" && byId.get(e.to)?.kind !== "unrecognised") {
      const p: Vec3 = [b.x + b.w / 2, b.y, 0];
      inPorts.set(e.id, p);
      routes.push({ edge: e.id, points: [[a.x + a.w / 2, a.y, 0], [rightRail, a.y, 0], [rightRail, b.y, 0], p] });
      rightRail += 0.3;
    } else {
      const s = outPorts.get(e.from)!;
      const t = inPorts.get(e.id) ?? ([b.x, b.y + b.h / 2, 0] as Vec3);
      if (!inPorts.has(e.id)) inPorts.set(e.id, t);
      if (t[1] > s[1] && gutterX.length) {
        // Jump to the next column: down, across to the gutter, up, across above the target, down into it.
        const g = gutterX.find((x) => x > s[0]) ?? gutterX[gutterX.length - 1];
        routes.push({ edge: e.id, points: [s, [s[0], s[1] - 0.5, 0], [g, s[1] - 0.5, 0], [g, t[1] + 0.45, 0], [t[0], t[1] + 0.45, 0], t] });
      } else if (Math.abs(s[0] - t[0]) < 1e-6) routes.push({ edge: e.id, points: [s, t] });
      else {
        const bend = t[1] + Math.min(0.35, (s[1] - t[1]) / 2);
        routes.push({ edge: e.id, points: [s, [s[0], bend, 0], [t[0], bend, 0], t] });
      }
    }
  }

  const all = [...boxes.values()];
  const min: Vec3 = [Math.min(...all.map((b) => b.x - b.w / 2), ...frames.map((f) => f.min[0])), Math.min(...all.map((b) => b.y - b.h / 2)), -1];
  const max: Vec3 = [Math.max(...all.map((b) => b.x + b.w / 2), rightRail), Math.max(...all.map((b) => b.y + b.h / 2)), 1];
  return { boxes, inPorts, outPorts, routes, frames, min, max };
}

/** Point at fraction t ∈ [0, 1] along a polyline (by length). */
export function pointAt(points: Vec3[], t: number): Vec3 {
  const seg: number[] = [];
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    const l = Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1], points[i][2] - points[i - 1][2]);
    seg.push(l);
    total += l;
  }
  let want = Math.max(0, Math.min(1, t)) * total;
  for (let i = 0; i < seg.length; i++) {
    if (want <= seg[i] || i === seg.length - 1) {
      const f = seg[i] ? Math.min(1, want / seg[i]) : 0;
      const a = points[i];
      const b = points[i + 1];
      return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    }
    want -= seg[i];
  }
  return points[points.length - 1];
}
