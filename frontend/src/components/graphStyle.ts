// Colours and shared types for the computational-graph view. Kept free of three.js so the inspector and page can
// import them without pulling the 3D bundle into the main chunk.
import type { Category, EdgeKind } from "../engine/opgraph";
import type { Step } from "../engine/schedule";
import { COMPONENT_COLORS } from "../format";

export type GraphMode = "architecture" | "wiring" | "attention" | "execution" | "memory";
export type Trace = "none" | "up" | "down" | "path";

export interface ExecInfo {
  index: number;
  total: number;
  step: Step | null;
  /** Wave index of every node in the current view. */
  nodeWave: Map<string, number>;
  running: boolean;
}

export const CATEGORY_COLOR: Record<Category, string> = {
  io: "#6b7280",
  embedding: COMPONENT_COLORS.embedding,
  norm: COMPONENT_COLORS.norm,
  attention: COMPONENT_COLORS.attention,
  mlp: COMPONENT_COLORS.ffn,
  moe: COMPONENT_COLORS.router,
  residual: "#9085e9",
  ssm: COMPONENT_COLORS.ssm,
  output: COMPONENT_COLORS.output,
  other: "#6b7280",
};
export const BLOCK_COLOR = "#4b5567";

export const EDGE_COLOR: Record<EdgeKind, string> = {
  data: "#8b93a7",
  residual: "#9085e9",
  q: "#eb6834",
  k: "#1baf7a",
  v: "#eda100",
  gate: "#14b8a6",
  up: "#5eead4",
  route: "#f59e0b",
  passthrough: "#6b7280",
};

/** Architecture-explorer component chips → graph categories they ghost when switched off. */
export const COMPONENT_TO_CATEGORY: Record<string, Category[]> = {
  embedding: ["embedding"],
  attention: ["attention"],
  ffn: ["mlp"],
  experts: ["moe"],
  router: ["moe"],
  norm: ["norm"],
  ssm: ["ssm"],
  output: ["output"],
  other: ["other", "io"],
};
