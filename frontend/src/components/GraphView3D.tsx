import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { Category, EdgeKind, OpGraph, OpNode, ViewGraph } from "../engine/opgraph";
import { reach, viewGraph } from "../engine/opgraph";
import { type Layout, type Vec3, layoutGraph, pointAt } from "../engine/oplayout";
import { steps as makeSteps, waves } from "../engine/schedule";
import { fmtBytes, fmtCount } from "../format";
import { BLOCK_COLOR, CATEGORY_COLOR, EDGE_COLOR, type ExecInfo, type GraphMode, type Trace } from "./graphStyle";
import { type RenderQuality, cssVar } from "../prefs";
import { clickDetector, createViewport } from "./scene3d";

interface Props {
  graph: OpGraph;
  expanded: Set<string>;
  onToggleBlock: (block: string) => void;
  isolate: string | null;
  mode: GraphMode;
  selected: string | null;
  onSelect: (id: string | null) => void;
  matches: Set<string> | null;
  trace: Trace;
  hideUnrelated: boolean;
  ghostCategories: Set<Category>;
  quality: RenderQuality;
  showLabels: boolean;
  onStepLayer: (d: number) => void;
  onExec: (e: ExecInfo) => void;
  /** Per-layer K or V cache bytes (estimate) for Memory mode, or null when hyperparameters are missing. */
  kvBytes: number | null;
  kvContext: number;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4];
const MAX_PARTICLES = 4096;
const MAX_HEADS = 32;

/** Node colour per mode (before selection / trace / execution overlays). */
function baseColor(n: OpNode, mode: GraphMode, maxBytes: number, kvBytes: number | null): THREE.Color {
  if (mode === "memory") {
    const bytes = n.kind === "kv_cache" ? kvBytes ?? 0 : n.nBytes;
    if (!bytes) return new THREE.Color("#2b303a");
    // sequential blue ramp on log bytes (reference palette steps 650 → 150)
    const t = Math.min(1, Math.log10(1 + bytes) / Math.log10(1 + maxBytes));
    return new THREE.Color("#104281").lerp(new THREE.Color("#b7d3f6"), t);
  }
  return new THREE.Color(n.kind === "block" ? BLOCK_COLOR : CATEGORY_COLOR[n.category]);
}

export default function GraphView3D(props: Props) {
  const { graph, expanded, isolate, mode, selected, matches, trace, hideUnrelated, ghostCategories, quality, showLabels, kvBytes, kvContext } = props;
  const host = useRef<HTMLDivElement>(null);
  const labelsRef = useRef<HTMLDivElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const cb = useRef<Props & { onPlaybackEnd: () => void }>(null!);
  const [lost, setLost] = useState(false);
  const [generation, setGeneration] = useState(0);

  // ---- graph, layout, schedule (pure) --------------------------------------------------------
  const view: ViewGraph = useMemo(() => viewGraph(graph, expanded, isolate), [graph, expanded, isolate]);
  const layout: Layout = useMemo(() => layoutGraph(view.nodes, view.edges), [view]);
  const ws = useMemo(() => waves(view.nodes, view.edges), [view]);
  const [execMode, setExecMode] = useState<"pass" | "tokens">("pass");
  const [tokens, setTokens] = useState(3);
  const stepList = useMemo(() => makeSteps(ws, execMode, tokens), [ws, execMode, tokens]);
  const nodeWave = useMemo(() => new Map(ws.flatMap((w, i) => w.nodes.map((n) => [n, i] as const))), [ws]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  cb.current = { ...props, onPlaybackEnd: () => setPlaying(false) };
  const setIndexRef = useRef(setIndex);
  setIndexRef.current = setIndex;
  const clock = useRef({ t: 0, playing: false, speed: 1, total: 1 });
  clock.current.playing = playing && mode === "execution";
  clock.current.speed = speed;
  clock.current.total = stepList.length;

  useEffect(() => {
    clock.current.t = 0;
    setIndex(0);
    setPlaying(false);
  }, [stepList]);
  useEffect(() => {
    cb.current.onExec({ index, total: stepList.length, step: mode === "execution" ? stepList[index] ?? null : null, nodeWave, running: playing });
  }, [index, stepList, nodeWave, mode, playing]);

  const api = useRef<{
    restyle: () => void;
    fitAll: () => void;
    focus: (id: string | null) => void;
    kick: () => void;
  } | null>(null);
  const styleRef = useRef({ mode, selected, matches, trace, hideUnrelated, ghostCategories, showLabels, index, stepList, nodeWave, kvBytes });
  styleRef.current = { mode, selected, matches, trace, hideUnrelated, ghostCategories, showLabels, index, stepList, nodeWave, kvBytes };
  const firstBuild = useRef(true);
  const prevExpanded = useRef<Set<string>>(new Set());

  // ---- scene ------------------------------------------------------------------------------------
  useEffect(() => {
    const el = host.current!;
    const vp = createViewport(el, quality, () => setLost(true));
    if (!vp) {
      setLost(true);
      return;
    }
    const { scene, camera, canvas, controls } = vp;
    const nodes = view.nodes;
    const edges = view.edges;
    const edgeIndex = new Map(edges.map((e, i) => [e.id, i]));
    const maxBytes = Math.max(1, ...nodes.map((n) => n.nBytes));
    const unit = new THREE.BoxGeometry(1, 1, 1);

    // nodes: solid (tensor-backed or collapsed blocks) and translucent (operations without weights)
    const solidIds = nodes.filter((n) => n.tensors.length || n.kind === "block").map((n) => n.id);
    const virtIds = nodes.filter((n) => !(n.tensors.length || n.kind === "block")).map((n) => n.id);
    const solid = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.08 }), Math.max(1, solidIds.length));
    const virt = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0, transparent: true, opacity: 0.6, depthWrite: false }), Math.max(1, virtIds.length));
    solid.count = solidIds.length;
    virt.count = virtIds.length;
    const where = new Map<string, { mesh: THREE.InstancedMesh; i: number }>();
    solidIds.forEach((id, i) => where.set(id, { mesh: solid, i }));
    virtIds.forEach((id, i) => where.set(id, { mesh: virt, i }));
    const m4 = new THREE.Matrix4();
    const setNodeMatrix = (id: string, visible: boolean) => {
      const b = layout.boxes.get(id)!;
      const w = where.get(id)!;
      m4.makeScale(visible ? b.w : 0, visible ? b.h : 0, visible ? b.d : 0).setPosition(b.x, b.y, b.z);
      w.mesh.setMatrixAt(w.i, m4);
    };
    for (const n of nodes) setNodeMatrix(n.id, true);
    for (const m of [solid, virt]) {
      m.setColorAt(0, new THREE.Color());
      m.instanceMatrix.needsUpdate = true;
      scene.add(m);
    }

    // attention heads: thin slabs inside score / softmax / P·V nodes
    const headNodes = nodes.filter((n) => n.heads);
    const headCount = headNodes.reduce((a, n) => a + Math.min(n.heads!, MAX_HEADS), 0);
    const heads = new THREE.InstancedMesh(unit, new THREE.MeshStandardMaterial({ roughness: 0.5 }), Math.max(1, headCount));
    heads.count = headCount;
    const headOwner: string[] = [];
    let hi = 0;
    for (const n of headNodes) {
      const b = layout.boxes.get(n.id)!;
      const k = Math.min(n.heads!, MAX_HEADS);
      for (let j = 0; j < k; j++) {
        // one slab per head across the node's width, so heads read as stripes from the default view
        const x = b.x - b.w / 2 + ((j + 0.5) * b.w) / k;
        m4.makeScale(Math.max(0.012, (b.w / k) * 0.6), b.h * 0.8, b.d * 0.82).setPosition(x, b.y, b.z);
        heads.setMatrixAt(hi, m4);
        headOwner.push(n.id);
        hi++;
      }
    }
    heads.instanceMatrix.needsUpdate = true;
    scene.add(heads);

    // wires: one LineSegments buffer with per-vertex RGBA, plus arrowheads and ports
    const segPos: number[] = [];
    const segRange: [number, number][] = [];
    const routeOf = new Map(layout.routes.map((r) => [r.edge, r.points]));
    for (const e of edges) {
      const pts = routeOf.get(e.id)!;
      const start = segPos.length / 3;
      for (let i = 1; i < pts.length; i++) segPos.push(...pts[i - 1], ...pts[i]);
      segRange.push([start, segPos.length / 3]);
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(segPos, 3));
    const lineCol = new Float32Array((segPos.length / 3) * 4);
    lineGeo.setAttribute("color", new THREE.BufferAttribute(lineCol, 4));
    const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
    scene.add(lines);

    const arrows = new THREE.InstancedMesh(new THREE.ConeGeometry(0.08, 0.22, 10), new THREE.MeshBasicMaterial({ transparent: true }), Math.max(1, edges.length));
    arrows.count = edges.length;
    const up = new THREE.Vector3(0, 1, 0);
    const q = new THREE.Quaternion();
    const arrowMatrix = (i: number, visible: boolean) => {
      const pts = routeOf.get(edges[i].id)!;
      const a = pts[pts.length - 2];
      const b = pts[pts.length - 1];
      const dir = new THREE.Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize();
      q.setFromUnitVectors(up, dir);
      const s = visible ? 1 : 0;
      m4.compose(new THREE.Vector3(b[0] - dir.x * 0.11, b[1] - dir.y * 0.11, b[2] - dir.z * 0.11), q, new THREE.Vector3(s, s, s));
      arrows.setMatrixAt(i, m4);
    };
    edges.forEach((_, i) => arrowMatrix(i, true));
    scene.add(arrows);

    const portPos: Vec3[] = [...layout.outPorts.entries()].filter(([id]) => (view.edges.some((e) => e.from === id))).map(([, p]) => p);
    const inPortList = edges.map((e) => layout.inPorts.get(e.id)!).filter(Boolean);
    const ports = new THREE.InstancedMesh(new THREE.SphereGeometry(0.06, 10, 8), new THREE.MeshBasicMaterial({ color: new THREE.Color("#c9cfdb") }), Math.max(1, portPos.length + inPortList.length));
    ports.count = portPos.length + inPortList.length;
    [...portPos, ...inPortList].forEach((p, i) => ports.setMatrixAt(i, m4.makeTranslation(p[0], p[1], p[2])));
    scene.add(ports);

    // expanded-block frames
    const framePts: number[] = [];
    for (const f of layout.frames) {
      const [x0, y0, z0] = f.min;
      const [x1, y1, z1] = f.max;
      const c = [
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      ];
      for (const [a, b] of [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]) framePts.push(...c[a], ...c[b]);
    }
    if (framePts.length) {
      const fg = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(framePts, 3));
      scene.add(new THREE.LineSegments(fg, new THREE.LineBasicMaterial({ color: new THREE.Color("#3a4150"), transparent: true, opacity: 0.8 })));
    }

    // background grid in the graph's plane (depth cue)
    const span = Math.max(layout.max[0] - layout.min[0], layout.max[1] - layout.min[1]) + 10;
    const grid = new THREE.GridHelper(span * 1.4, Math.round(span / 1.5), new THREE.Color(cssVar("--scene-grid") || "#262a33"), new THREE.Color(cssVar("--scene-grid") || "#262a33"));
    grid.rotation.x = Math.PI / 2;
    grid.position.set((layout.min[0] + layout.max[0]) / 2, (layout.min[1] + layout.max[1]) / 2, -1.6);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.55;
    scene.add(grid);

    // selection outline
    const sel = new THREE.LineSegments(new THREE.EdgesGeometry(unit), new THREE.LineBasicMaterial({ color: new THREE.Color("#ffffff") }));
    sel.visible = false;
    scene.add(sel);

    // tensor packets (one Points buffer, positions rewritten each frame while playing)
    const pPos = new Float32Array(MAX_PARTICLES * 3);
    const pCol = new Float32Array(MAX_PARTICLES * 3);
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute("color", new THREE.BufferAttribute(pCol, 3));
    pGeo.setDrawRange(0, 0);
    const packets = new THREE.Points(pGeo, new THREE.PointsMaterial({ size: 0.2, sizeAttenuation: true, vertexColors: true, transparent: true, depthWrite: false }));
    packets.frustumCulled = false;
    scene.add(packets);

    // ---- styling ------------------------------------------------------------------------------
    const tmp = new THREE.Color();
    const bg = new THREE.Color(cssVar("--scene-bg") || "#0f1115");
    const white = new THREE.Color("#ffffff");
    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    let lastVisible = new Set<string>();
    const restyle = () => {
      const s = styleRef.current;
      const step = s.mode === "execution" ? s.stepList[s.index] : undefined;
      const executing = new Set(step?.nodes ?? []);
      const activeEdges = new Set(step?.edges ?? []);
      let traced: Set<string> | null = null;
      if (s.selected && nodeById.has(s.selected) && s.trace !== "none") {
        traced = new Set([s.selected]);
        if (s.trace === "up" || s.trace === "path") for (const x of reach(edges, s.selected, "up")) traced.add(x);
        if (s.trace === "down" || s.trace === "path") for (const x of reach(edges, s.selected, "down")) traced.add(x);
      }
      const selEdge = s.selected && edgeIndex.has(s.selected) ? edges[edgeIndex.get(s.selected)!] : null;
      const neighbours = new Set<string>();
      if (s.selected && nodeById.has(s.selected)) for (const e of edges) if (e.from === s.selected || e.to === s.selected) neighbours.add(e.id);
      const visible = new Set<string>();
      for (const n of nodes) {
        const hidden = s.hideUnrelated && traced !== null && !traced.has(n.id);
        if (!hidden) visible.add(n.id);
        const ghost =
          (s.matches !== null && !s.matches.has(n.id)) ||
          (traced !== null && !traced.has(n.id)) ||
          s.ghostCategories.has(n.category) ||
          (s.mode === "attention" && n.category !== "attention" && n.kind !== "block");
        tmp.copy(baseColor(n, s.mode, maxBytes, s.kvBytes));
        if (s.mode === "wiring") tmp.lerp(bg, 0.45);
        if (s.mode === "execution") {
          const w = s.nodeWave.get(n.id) ?? 0;
          if (executing.has(n.id)) tmp.lerp(white, 0.45);
          else if (step && w > step.wave) tmp.lerp(bg, 0.6);
        }
        if (ghost) tmp.lerp(bg, 0.82);
        const w = where.get(n.id)!;
        w.mesh.setColorAt(w.i, tmp);
      }
      if (visible.size !== lastVisible.size || [...visible].some((x) => !lastVisible.has(x))) {
        for (const n of nodes) setNodeMatrix(n.id, visible.has(n.id));
        solid.instanceMatrix.needsUpdate = true;
        virt.instanceMatrix.needsUpdate = true;
        lastVisible = visible;
      }
      for (const m of [solid, virt]) if (m.instanceColor) m.instanceColor.needsUpdate = true;

      headOwner.forEach((id, i) => {
        const n = nodeById.get(id)!;
        tmp.copy(new THREE.Color(CATEGORY_COLOR.attention)).lerp(white, 0.25);
        if (s.mode !== "attention") tmp.lerp(bg, 0.45);
        if (s.mode === "execution" && executing.has(id)) tmp.lerp(white, 0.5);
        if ((traced && !traced.has(id)) || (s.matches && !s.matches.has(id)) || s.ghostCategories.has(n.category)) tmp.lerp(bg, 0.85);
        heads.setColorAt(i, tmp);
      });
      if (heads.instanceColor) heads.instanceColor.needsUpdate = true;

      edges.forEach((e, i) => {
        const col = new THREE.Color(EDGE_COLOR[e.kind]);
        let a = s.mode === "wiring" ? 1 : s.mode === "architecture" || s.mode === "memory" ? 0.55 : 0.75;
        if (s.mode === "attention") a = e.kind === "q" || e.kind === "k" || e.kind === "v" || (nodeById.get(e.to)?.category === "attention" && nodeById.get(e.from)?.category === "attention") ? 1 : 0.12;
        if (s.mode === "execution") a = activeEdges.has(e.id) ? 1 : 0.35;
        if (traced) a = traced.has(e.from) && traced.has(e.to) ? 1 : s.hideUnrelated ? 0 : 0.08;
        if (s.matches && !(s.matches.has(e.from) || s.matches.has(e.to))) a = Math.min(a, 0.12);
        if (neighbours.has(e.id) || selEdge?.id === e.id) {
          col.lerp(white, 0.35);
          a = 1;
        }
        const [s0, s1] = segRange[i];
        for (let v = s0; v < s1; v++) lineCol.set([col.r, col.g, col.b, a], v * 4);
        arrows.setColorAt(i, col.clone().multiplyScalar(a > 0.2 ? 1 : 0.25));
        arrowMatrix(i, a > 0.05);
      });
      lineGeo.attributes.color.needsUpdate = true;
      if (arrows.instanceColor) arrows.instanceColor.needsUpdate = true;
      arrows.instanceMatrix.needsUpdate = true;
      ports.visible = s.mode === "wiring" || s.mode === "attention";

      // selection outline: node box, or the edge's target port
      sel.visible = false;
      const selFrame = s.selected ? layout.frames.find((f) => f.block === s.selected) : undefined;
      if (selFrame) {
        sel.position.set((selFrame.min[0] + selFrame.max[0]) / 2, (selFrame.min[1] + selFrame.max[1]) / 2, 0);
        sel.scale.set(selFrame.max[0] - selFrame.min[0], selFrame.max[1] - selFrame.min[1], selFrame.max[2] - selFrame.min[2]);
        sel.visible = true;
      } else if (s.selected && layout.boxes.has(s.selected)) {
        const b = layout.boxes.get(s.selected)!;
        sel.position.set(b.x, b.y, b.z);
        sel.scale.set(b.w + 0.12, b.h + 0.12, b.d + 0.12);
        sel.visible = true;
      }
      vp.requestRender();
    };

    // ---- labels (HTML, level of detail by on-screen size) ------------------------------------------
    const labelHost = labelsRef.current!;
    labelHost.replaceChildren();
    const labelEls = nodes.map((n) => {
      const d = document.createElement("div");
      d.className = `label-3d node-label ${n.tensors.length || n.kind === "block" ? "" : "illustrative"}`;
      labelHost.appendChild(d);
      return d;
    });
    const frameLabels = layout.frames.map((f) => {
      const d = document.createElement("div");
      d.className = "label-3d frame-label";
      d.textContent = graph.blocks.find((b) => b.id === f.block)?.label ?? f.block;
      labelHost.appendChild(d);
      return { f, d };
    });
    const v = new THREE.Vector3();
    const v2 = new THREE.Vector3();
    const placeLabels = () => {
      const s = styleRef.current;
      labelHost.style.display = s.showLabels ? "" : "none";
      if (!s.showLabels) return;
      const W = el.clientWidth;
      const H = el.clientHeight;
      const exec = new Set(s.mode === "execution" ? s.stepList[s.index]?.nodes ?? [] : []);
      let shown = 0;
      nodes.forEach((n, i) => {
        const d = labelEls[i];
        const b = layout.boxes.get(n.id)!;
        v.set(b.x, b.y, b.z + b.d / 2).project(camera);
        v2.set(b.x + b.w / 2, b.y, b.z + b.d / 2).project(camera);
        const px = Math.abs(v2.x - v.x) * W; // half-width on screen
        const onScreen = v.z < 1 && Math.abs(v.x) < 1.02 && Math.abs(v.y) < 1.02;
        const important = n.id === s.selected || exec.has(n.id);
        const show = onScreen && lastVisible.has(n.id) && (important || (px > 26 && shown < 140));
        d.style.display = show ? "" : "none";
        if (!show) return;
        shown++;
        const text = s.mode === "memory" ? `${n.op} · ${n.kind === "kv_cache" ? (s.kvBytes ? `≈${fmtBytes(s.kvBytes, 1)}` : "—") : n.nBytes ? fmtBytes(n.nBytes, 1) : "no weights"}` : n.op;
        if (d.textContent !== text) d.textContent = text;
        d.classList.toggle("executing", exec.has(n.id));
        d.style.transform = `translate(${((v.x + 1) / 2) * W}px, ${((1 - v.y) / 2) * H}px) translate(-50%, -50%)`;
      });
      for (const { f, d } of frameLabels) {
        v.set(f.min[0] + 0.15, f.max[1] - 0.1, f.max[2]).project(camera);
        const on = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
        d.style.display = on ? "" : "none";
        if (on) d.style.transform = `translate(${((v.x + 1) / 2) * W}px, ${((1 - v.y) / 2) * H}px)`;
      }
    };

    // ---- packets along the edges of the executing wave --------------------------------------------
    const placePackets = () => {
      const s = styleRef.current;
      const step = s.mode === "execution" ? s.stepList[s.index] : undefined;
      if (!step) {
        pGeo.setDrawRange(0, 0);
        return;
      }
      const frac = clock.current.t - Math.floor(clock.current.t);
      let k = 0;
      for (const eid of step.edges) {
        const i = edgeIndex.get(eid);
        if (i === undefined) continue;
        const e = edges[i];
        const pts = routeOf.get(eid)!;
        const col = new THREE.Color(EDGE_COLOR[e.kind]).lerp(white, 0.3);
        // A short train of packets per edge; residual paths carry one larger gap so they read differently.
        const n = e.kind === "residual" ? 2 : 3;
        for (let j = 0; j < n && k < MAX_PARTICLES; j++) {
          const p = pointAt(pts, Math.min(1, Math.max(0, frac - j * 0.07)));
          pPos.set(p, k * 3);
          pCol.set([col.r, col.g, col.b], k * 3);
          k++;
        }
      }
      pGeo.setDrawRange(0, k);
      pGeo.attributes.position.needsUpdate = true;
      pGeo.attributes.color.needsUpdate = true;
    };

    // ---- smooth camera moves -----------------------------------------------------------------------
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    let fly: { from: THREE.Vector3; to: THREE.Vector3; tFrom: THREE.Vector3; tTo: THREE.Vector3; t0: number } | null = null;
    const dir = new THREE.Vector3(0.38, 0.22, 0.9).normalize();
    const frameSphere = (center: THREE.Vector3, radius: number, animate = true) => {
      const vfov = THREE.MathUtils.degToRad(camera.fov);
      const hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
      const dist = (radius / Math.sin(Math.min(vfov, hfov) / 2)) * 1.05;
      const pos = center.clone().addScaledVector(dir, dist);
      camera.near = Math.max(0.01, dist / 800);
      camera.far = Math.max(dist * 30, 500);
      camera.updateProjectionMatrix();
      if (!animate || reduced) {
        camera.position.copy(pos);
        controls.target.copy(center);
        controls.update();
        vp.requestRender();
        return;
      }
      fly = { from: camera.position.clone(), to: pos, tFrom: controls.target.clone(), tTo: center, t0: performance.now() };
      vp.requestRender();
    };
    const boxSphere = (min: Vec3, max: Vec3) => {
      const c = new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, 0);
      return { c, r: Math.max(1.5, new THREE.Vector3(max[0] - min[0], max[1] - min[1], max[2] - min[2]).length() / 2) };
    };
    const fitAll = (animate = true) => {
      const { c, r } = boxSphere(layout.min, layout.max);
      frameSphere(c, r, animate);
    };
    const focus = (id: string | null) => {
      if (!id) return fitAll();
      const ownFrame = layout.frames.find((f) => f.block === id);
      if (ownFrame) {
        const { c, r } = boxSphere(ownFrame.min, ownFrame.max);
        frameSphere(c, r * 0.8);
        return;
      }
      const n = nodeById.get(id);
      const block = n?.block && layout.frames.find((f) => f.block === n.block);
      if (n && n.kind !== "block" && block) {
        const b = layout.boxes.get(id)!;
        frameSphere(new THREE.Vector3(b.x, b.y, 0), Math.max(3, b.w * 1.6));
        return;
      }
      if (layout.boxes.has(id)) {
        const b = layout.boxes.get(id)!;
        frameSphere(new THREE.Vector3(b.x, b.y, 0), Math.max(3.2, b.w));
        return;
      }
      const e = edges[edgeIndex.get(id) ?? -1];
      if (e) {
        const a = layout.boxes.get(e.from)!;
        const b = layout.boxes.get(e.to)!;
        const { c, r } = boxSphere([Math.min(a.x, b.x) - 1, Math.min(a.y, b.y) - 1, 0], [Math.max(a.x, b.x) + 1, Math.max(a.y, b.y) + 1, 0]);
        frameSphere(c, r);
      }
    };

    let lastTick = performance.now();
    vp.onFrame(() => {
      const now = performance.now();
      if (fly) {
        const t = Math.min(1, (now - fly.t0) / 450);
        const k = t * t * (3 - 2 * t);
        camera.position.lerpVectors(fly.from, fly.to, k);
        controls.target.lerpVectors(fly.tFrom, fly.tTo, k);
        if (t >= 1) fly = null;
        vp.requestRender();
      }
      const c = clock.current;
      if (c.playing) {
        const dt = Math.min(0.1, (now - lastTick) / 1000);
        c.t += dt * c.speed * 1.2;
        if (c.t >= c.total) {
          c.t = c.total - 1e-6;
          cb.current.onPlaybackEnd();
        }
        const idx = Math.floor(c.t);
        if (idx !== styleRef.current.index) setIndexRef.current(idx);
        vp.requestRender();
      }
      lastTick = now;
      placePackets();
      placeLabels();
    });

    // ---- picking ------------------------------------------------------------------------------------
    const ray = new THREE.Raycaster();
    const ptr = new THREE.Vector2();
    const pick = (ev: { clientX: number; clientY: number }): { node?: string; edge?: string } => {
      const r = canvas.getBoundingClientRect();
      ptr.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, camera);
      const hits = ray.intersectObjects([solid, virt], false);
      for (const h of hits) {
        const ids = h.object === solid ? solidIds : virtIds;
        const id = ids[h.instanceId!];
        if (id && lastVisible.has(id)) return { node: id };
      }
      ray.params.Line = { threshold: Math.max(0.03, camera.position.distanceTo(controls.target) * 0.006) };
      const lh = ray.intersectObject(lines, false)[0];
      if (lh?.index !== undefined) {
        const i = segRange.findIndex(([a, b]) => lh.index! >= a && lh.index! < b);
        if (i >= 0 && lineCol[lh.index * 4 + 3] > 0.05) return { edge: edges[i].id };
      }
      return {};
    };
    const tip = tipRef.current!;
    const label = (id: string) => nodeById.get(id)?.label ?? id;
    const onMove = (ev: PointerEvent) => {
      const p = pick(ev);
      const r = canvas.getBoundingClientRect();
      let text = "";
      if (p.node) {
        const n = nodeById.get(p.node)!;
        text = `${n.label} · ${n.op} → ${n.outShape}${n.nParams ? ` · ${fmtCount(n.nParams)} params` : ""}${n.kind === "block" ? " · double-click to expand" : ""}`;
      } else if (p.edge) {
        const e = edges[edgeIndex.get(p.edge)!];
        text = `${label(e.from)} → ${label(e.to)} · ${e.label || e.kind} ${e.shape}`;
      }
      tip.style.display = text ? "block" : "none";
      if (text) {
        tip.textContent = text;
        tip.style.left = `${ev.clientX - r.left}px`;
        tip.style.top = `${ev.clientY - r.top}px`;
      }
      canvas.style.cursor = text ? "pointer" : "grab";
    };
    const onLeave = () => (tip.style.display = "none");
    const stopClicks = clickDetector(canvas, (ev) => {
      const p = pick(ev);
      cb.current.onSelect(p.node ?? p.edge ?? null);
    });
    const onDbl = (ev: MouseEvent) => {
      const p = pick(ev);
      if (!p.node) return;
      const n = nodeById.get(p.node)!;
      if (n.kind === "block") cb.current.onToggleBlock(n.id);
      else if (n.block) cb.current.onToggleBlock(n.block);
    };
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerleave", onLeave);
    canvas.addEventListener("dblclick", onDbl);

    api.current = { restyle, fitAll: () => fitAll(), focus, kick: () => vp.requestRender() };
    // Camera: fit everything the first time; afterwards fly to a newly expanded block.
    const newly = [...expanded].filter((b) => !prevExpanded.current.has(b));
    prevExpanded.current = new Set(expanded);
    if (firstBuild.current) {
      // Start on the expanded block (readable operations); "Fit all" shows the whole model.
      const f = layout.frames[0];
      if (f) {
        const { c, r } = boxSphere(f.min, f.max);
        frameSphere(c, r * 0.8, false);
      } else fitAll(false);
      firstBuild.current = false;
    } else if (newly.length && layout.frames.some((f) => f.block === newly[0])) {
      const f = layout.frames.find((x) => x.block === newly[0])!;
      fitAll(false);
      const { c, r } = boxSphere(f.min, f.max);
      frameSphere(c, r * 0.8, false);
    } else fitAll(false);
    restyle();

    return () => {
      api.current = null;
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
      canvas.removeEventListener("dblclick", onDbl);
      stopClicks();
      labelHost.replaceChildren();
      vp.dispose();
    };
  }, [view, layout, quality, generation]);

  useEffect(() => {
    api.current?.restyle();
  }, [mode, selected, matches, trace, hideUnrelated, ghostCategories, showLabels, index, stepList, nodeWave, kvBytes]);
  useEffect(() => {
    if (playing) api.current?.kick();
  }, [playing]);

  const goto = (i: number) => {
    const n = Math.max(0, Math.min(stepList.length - 1, i));
    clock.current.t = n;
    setIndex(n);
  };
  const onKey = (e: KeyboardEvent) => {
    const k = e.key.toLowerCase();
    if (k === "f") api.current?.focus(selected);
    else if (k === "r" || k === "home") api.current?.fitAll();
    else if (k === "arrowdown" || k === "j") props.onStepLayer(1);
    else if (k === "arrowup" || k === "k") props.onStepLayer(-1);
    else if (mode === "execution" && k === "arrowright") goto(index + 1);
    else if (mode === "execution" && k === "arrowleft") goto(index - 1);
    else if (mode === "execution" && k === " ") setPlaying((p) => !p);
    else return;
    e.preventDefault();
  };

  if (lost)
    return (
      <div className="canvas-3d lost" role="alert">
        <p>The 3D view lost its graphics context (GPU reset, driver issue or too many open 3D views).</p>
        <button className="btn sm" onClick={() => (setLost(false), setGeneration((g) => g + 1))}>
          Restart 3D view
        </button>
      </div>
    );

  const step = stepList[index];
  const executingLabels = step ? step.nodes.map((id) => view.nodes.find((n) => n.id === id)?.op ?? id) : [];
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row toolbar-3d">
        <button className="btn sm" onClick={() => api.current?.focus(selected)} title="Frame the selection (F)">
          Fit selection
        </button>
        <button className="btn sm" onClick={() => api.current?.fitAll()} title="Frame the whole graph (R)">
          Fit all / reset
        </button>
        <span className="small faint">
          Drag to orbit · right-drag to pan · scroll to zoom · click to inspect · double-click a block to expand or collapse it · ↑/↓ step layers
        </span>
      </div>
      <div
        className="canvas-3d graph-3d"
        ref={host}
        tabIndex={0}
        onKeyDown={onKey}
        role="application"
        aria-label={`Computational graph, ${view.nodes.length} operations and ${view.edges.length} connections. F frames the selection, R resets the camera, arrow keys step layers${mode === "execution" ? ", left and right step the simulation, space plays or pauses" : ""}.`}
      >
        <div className="labels-3d" ref={labelsRef} aria-hidden />
        <div className="tooltip-3d" ref={tipRef} style={{ display: "none" }} />
        <div className="graph-legend" aria-hidden>
          {(["residual", "q", "k", "v", "data"] as EdgeKind[]).map((k) => (
            <span key={k}>
              <i style={{ background: EDGE_COLOR[k] }} />
              {k === "data" ? "tensor" : k === "residual" ? "residual" : k.toUpperCase()}
            </span>
          ))}
        </div>
      </div>
      {mode === "execution" ? (
        <div className="exec-bar" role="group" aria-label="Simulated execution playback">
          <div className="row" style={{ gap: 6 }}>
            <button className="btn sm" onClick={() => (goto(0), setPlaying(false))} aria-label="Restart">
              ⟲
            </button>
            <button className="btn sm" onClick={() => goto(index - 1)} disabled={index === 0} aria-label="Step back">
              ◀
            </button>
            <button className="btn sm primary" onClick={() => (index >= stepList.length - 1 && !playing ? (goto(0), setPlaying(true)) : setPlaying((p) => !p))} aria-label={playing ? "Pause" : "Play"}>
              {playing ? "❚❚ Pause" : index > 0 && index < stepList.length - 1 ? "▶ Resume" : "▶ Play"}
            </button>
            <button className="btn sm" onClick={() => goto(index + 1)} disabled={index >= stepList.length - 1} aria-label="Step forward">
              ▶
            </button>
            <label className="field inline small">
              speed
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Playback speed">
                {SPEEDS.map((s) => (
                  <option key={s} value={s}>
                    {s}×
                  </option>
                ))}
              </select>
            </label>
            <label className="field inline small">
              playback
              <select value={execMode} onChange={(e) => setExecMode(e.target.value as "pass")} aria-label="Playback mode">
                <option value="pass">one forward pass (layer by layer)</option>
                <option value="tokens">token by token (decode)</option>
              </select>
            </label>
            {execMode === "tokens" && (
              <label className="field inline small">
                tokens
                <input type="number" className="narrow" min={1} max={16} value={tokens} onChange={(e) => setTokens(Math.max(1, Math.min(16, Number(e.target.value) || 1)))} />
              </label>
            )}
          </div>
          <input type="range" min={0} max={Math.max(0, stepList.length - 1)} value={index} onChange={(e) => (setPlaying(false), goto(Number(e.target.value)))} aria-label="Timeline" className="timeline" />
          <div className="small mono exec-status" role="status">
            step {index + 1} / {stepList.length}
            {step && step.token > 0 && ` · token ${step.token} of ${tokens}`}
            {step && ` · wave ${step.wave + 1} of ${ws.length}`} · executing: {executingLabels.slice(0, 4).join(", ")}
            {executingLabels.length > 4 ? ` +${executingLabels.length - 4}` : ""}
          </div>
          <div className="small faint">
            Simulated dependency order only: each wave runs operations whose inputs are ready. No values are computed and no timings are implied — this is not the model running. Real token
            timings come from the Inference and Benchmarks pages.
          </div>
        </div>
      ) : (
        <div className="small faint">
          {view.nodes.length} operations · {view.edges.length} connections shown
          {mode === "memory" && ` · blue ramp = stored weight bytes (log scale); KV-cache nodes show an estimate at ${kvContext.toLocaleString()} tokens, F16`}
          {mode === "attention" && " · attention matrices are not available from the file: head slabs show structure, not attention values"}
        </div>
      )}
    </div>
  );
}

