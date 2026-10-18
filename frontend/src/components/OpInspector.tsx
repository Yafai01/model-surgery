import type { OpEdge, OpGraph, OpNode } from "../engine/opgraph";
import { componentColor, fmtBytes, fmtCount, fmtInt, shapeStr } from "../format";
import type { TensorRecord } from "../types";
import { Prov } from "./common";
import { BLOCK_COLOR, CATEGORY_COLOR, EDGE_COLOR, type ExecInfo } from "./graphStyle";

interface Props {
  graph: OpGraph;
  /** Nodes and edges currently displayed (collapsed blocks merged). */
  nodes: OpNode[];
  edges: OpEdge[];
  selected: string;
  tensors: Map<string, TensorRecord>;
  exec: ExecInfo | null;
  onSelect: (id: string) => void;
  onInspectTensor?: (name: string) => void;
  onToggleBlock: (block: string) => void;
  expanded: Set<string>;
}

/** Details of the operation or connection selected in the computational graph. */
export default function OpInspector({ graph, nodes, edges, selected, tensors, exec, onSelect, onInspectTensor, onToggleBlock, expanded }: Props) {
  const byId = new Map([...graph.nodes, ...nodes].map((n) => [n.id, n]));
  const edge = edges.find((e) => e.id === selected) ?? graph.edges.find((e) => e.id === selected);
  if (edge) return <EdgeDetails edge={edge} byId={byId} onSelect={onSelect} />;
  const n = byId.get(selected);
  const expandedBlock = !n || n.kind === "block" ? graph.blocks.find((b) => b.id === selected && expanded.has(b.id)) : undefined;
  if (expandedBlock)
    return (
      <div className="col" style={{ gap: 12 }}>
        <h3>{expandedBlock.label}</h3>
        <div className="row small" style={{ gap: 6 }}>
          <span className="chip">transformer block</span>
          <span className="chip">layer {expandedBlock.layer}</span>
          <span className="chip">{expandedBlock.layout === "sequential" ? "pre-norm residual" : expandedBlock.layout}</span>
        </div>
        <dl className="kv-grid">
          <span>parameters</span>
          <b>{fmtCount(expandedBlock.nParams)}</b>
          <span>stored size</span>
          <b>{fmtBytes(expandedBlock.nBytes)}</b>
          <span>operations</span>
          <b>{expandedBlock.nodes.length}</b>
        </dl>
        <button className="btn sm" onClick={() => onToggleBlock(expandedBlock.id)}>
          Collapse block
        </button>
        <h4>Operations in dataflow order</h4>
        <ul className="conn-list">
          {expandedBlock.nodes.map((id) => {
            const o = byId.get(id)!;
            return (
              <li key={id}>
                <i style={{ background: CATEGORY_COLOR[o.category] }} />
                <button className="linklike" onClick={() => onSelect(id)}>
                  {o.label}
                </button>
                <span className="mono small faint">{o.outShape}</span>
              </li>
            );
          })}
        </ul>
      </div>
    );
  if (!n) return <p className="dim">The selection is not part of the current view.</p>;
  const incoming = edges.filter((e) => e.to === n.id);
  const outgoing = edges.filter((e) => e.from === n.id);
  const ts = n.tensors.map((x) => tensors.get(x)).filter((t): t is TensorRecord => !!t);
  const wave = exec?.nodeWave.get(n.id);
  const state = !exec?.step || wave === undefined ? null : wave < exec.step.wave ? "done" : wave === exec.step.wave ? "executing" : "pending";
  const block = n.kind === "block" ? graph.blocks.find((b) => b.id === n.id) : null;

  return (
    <div className="col" style={{ gap: 12 }}>
      <div className="col" style={{ gap: 4 }}>
        <div className="row" style={{ gap: 8 }}>
          <span className="dot" style={{ background: n.kind === "block" ? BLOCK_COLOR : CATEGORY_COLOR[n.category], width: 10, height: 10 }} />
          <h3>{n.label}</h3>
        </div>
        <div className="row small" style={{ gap: 6 }}>
          <span className="chip mono">{n.op}</span>
          <span className="chip">{n.kind === "block" ? "transformer block" : n.category}</span>
          {n.layer !== null && <span className="chip">layer {n.layer}</span>}
          <span className={`badge ${n.basis === "tensors in file" ? "ok" : "info"}`} title={n.basis === "tensors in file" ? "backed by tensors read from the file" : "an operation of the layer's architecture that holds no weights"}>
            {n.basis === "tensors in file" ? "weights in file" : "no weights"}
          </span>
        </div>
      </div>

      {state && (
        <div className={`exec-state ${state}`} role="status">
          Simulated execution: <strong>{state}</strong> at step {exec!.index + 1}
          {exec!.step && exec!.step.token > 0 ? ` (token ${exec!.step.token})` : ""}
        </div>
      )}

      <dl className="kv-grid">
        <span>output</span>
        <b className="mono">{n.outShape || "—"}</b>
        <span>type</span>
        <b>
          {n.op} <Prov p={n.typeProvenance} />
        </b>
        <span>parameters</span>
        <b>{n.nParams ? `${fmtCount(n.nParams)} (${fmtInt(n.nParams)})` : "none"}</b>
        <span>stored size</span>
        <b>{n.nBytes ? fmtBytes(n.nBytes) : "—"}</b>
        <span>formats</span>
        <b className="mono">{n.dtypes.join(", ") || "—"}</b>
        <span>topology</span>
        <b>
          architecture definition <Prov p="inferred" />
        </b>
      </dl>

      {block && (
        <button className="btn sm" onClick={() => onToggleBlock(block.id)}>
          {expanded.has(block.id) ? "Collapse block" : `Expand block (${block.nodes.length} operations)`}
        </button>
      )}
      {!block && n.block && expanded.has(n.block) && (
        <button className="btn sm ghost" onClick={() => onToggleBlock(n.block!)}>
          Collapse {graph.blocks.find((b) => b.id === n.block)?.label}
        </button>
      )}

      {n.math && (
        <div className="col" style={{ gap: 4 }}>
          <h4>What it computes</h4>
          <p className="small" style={{ margin: 0 }}>
            {n.math}
          </p>
        </div>
      )}

      <Connections title={`Inputs (${incoming.length})`} edges={incoming} side="from" byId={byId} onSelect={onSelect} />
      <Connections title={`Outputs (${outgoing.length})`} edges={outgoing} side="to" byId={byId} onSelect={onSelect} />

      {ts.length > 0 && (
        <div className="col" style={{ gap: 4 }}>
          <h4>Weights ({ts.length})</h4>
          <div className="table-wrap" style={{ maxHeight: 220 }}>
            <table>
              <tbody>
                {ts.slice(0, 60).map((t) => (
                  <tr key={t.name}>
                    <td className="mono small break">
                      <span className="dot" style={{ background: componentColor(t.component), marginRight: 6 }} />
                      {t.name}
                      <div className="faint">
                        {shapeStr(t.shape)} · {t.dtype} · {fmtBytes(t.n_bytes)}
                      </div>
                    </td>
                    <td>
                      {onInspectTensor && (
                        <button className="btn ghost sm" onClick={() => onInspectTensor(t.name)} title="Open in the tensor explorer and read its values">
                          values →
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {ts.length > 60 && <p className="small faint">… {ts.length - 60} more</p>}
        </div>
      )}

      {n.notes.map((x, i) => (
        <p key={i} className="small dim" style={{ margin: 0 }}>
          {x}
        </p>
      ))}
      <p className="small faint" style={{ margin: 0 }}>
        Profiling: no per-operation measurement is available. llama.cpp does not report per-layer timings through its server API, so none are shown. Measured throughput is on the Benchmarks
        page.
      </p>
    </div>
  );
}

function Connections({ title, edges, side, byId, onSelect }: { title: string; edges: OpEdge[]; side: "from" | "to"; byId: Map<string, OpNode>; onSelect: (id: string) => void }) {
  if (!edges.length) return null;
  return (
    <div className="col" style={{ gap: 4 }}>
      <h4>{title}</h4>
      <ul className="conn-list">
        {edges.map((e) => {
          const other = byId.get(side === "from" ? e.from : e.to);
          return (
            <li key={e.id}>
              <i style={{ background: EDGE_COLOR[e.kind] }} />
              <button className="linklike" onClick={() => onSelect(other?.id ?? "")}>
                {other?.label ?? (side === "from" ? e.from : e.to)}
              </button>
              <span className="mono small faint">{e.shape}</span>
              <button className="btn ghost sm" onClick={() => onSelect(e.id)} title="Select this connection">
                {e.kind === "data" ? "tensor" : e.kind}
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function EdgeDetails({ edge, byId, onSelect }: { edge: OpEdge; byId: Map<string, OpNode>; onSelect: (id: string) => void }) {
  const a = byId.get(edge.from);
  const b = byId.get(edge.to);
  return (
    <div className="col" style={{ gap: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <span className="dot" style={{ background: EDGE_COLOR[edge.kind], width: 10, height: 10 }} />
        <h3>Connection</h3>
        <span className="chip">{edge.kind === "data" ? "tensor" : edge.kind}</span>
      </div>
      <dl className="kv-grid">
        <span>from</span>
        <b>
          <button className="linklike" onClick={() => onSelect(edge.from)}>
            {a?.label ?? edge.from}
          </button>
        </b>
        <span>to</span>
        <b>
          <button className="linklike" onClick={() => onSelect(edge.to)}>
            {b?.label ?? edge.to}
          </button>
        </b>
        <span>tensor</span>
        <b className="mono">{edge.shape || "—"}</b>
        {edge.label && (
          <>
            <span>carries</span>
            <b>{edge.label}</b>
          </>
        )}
        <span>basis</span>
        <b>
          architecture definition <Prov p="inferred" />
        </b>
      </dl>
      <p className="small dim" style={{ margin: 0 }}>
        {edge.kind === "residual"
          ? "Residual (skip) connection: the input of the sublayer is added back to its output, bypassing it."
          : edge.kind === "passthrough"
            ? "Not a data dependency computed in sequence: shared weights or a stream whose internal path is unknown."
            : "A tensor produced by the first operation and consumed by the second."}{" "}
        Model files store weights, not the execution graph, so connections come from the standard definition of this layer layout.
      </p>
    </div>
  );
}
