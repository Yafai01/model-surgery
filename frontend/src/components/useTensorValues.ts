import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BROWSER_EDITION, NeedsFilesError, api } from "../api";
import { codecFor, type MatrixView, type RowWindow, fitWindow, matrixView, windowBytes } from "../engine/tensordata";
import { type DecodeResult, work } from "../engine/tensorwork";
import type { ScanResult, TensorRecord } from "../types";

export const WINDOW_SIZES = [65_536, 262_144, 1_048_576, 4_194_304];

export type ValuesState =
  | { status: "idle" }
  | { status: "loading"; window: RowWindow }
  | { status: "loaded"; window: RowWindow; data: DecodeResult; bytes: number; ms: number }
  | { status: "needs_files"; message: string }
  | { status: "error"; message: string };

/** Where the bytes come from, stated before anything is read. */
export function sourceLabel(scan: ScanResult): string {
  if (scan.hub) return "huggingface.co (HTTP range request, pinned to the scanned commit)";
  return BROWSER_EDITION ? "the file on your computer (read in this tab, never uploaded)" : "the model file on disk, via the local Model Surgery server";
}

/** Reads and decodes a window of rows of one tensor, on explicit request. Stale requests are discarded. */
export function useTensorValues(scan: ScanResult, tensor: TensorRecord | null) {
  const codec = useMemo(() => (tensor ? codecFor(tensor) : null), [tensor]);
  const view: MatrixView | null = useMemo(() => (tensor && codec ? matrixView(tensor, codec) : null), [tensor, codec]);
  const [state, setState] = useState<ValuesState>({ status: "idle" });
  const ctrl = useRef<AbortController | null>(null);

  useEffect(() => {
    ctrl.current?.abort();
    setState({ status: "idle" });
  }, [tensor]);
  useEffect(() => () => ctrl.current?.abort(), []);

  const load = useCallback(
    async (w: RowWindow) => {
      if (!tensor || !view || !codec?.decodable) return;
      ctrl.current?.abort();
      const c = new AbortController();
      ctrl.current = c;
      setState({ status: "loading", window: w });
      const t0 = performance.now();
      try {
        const { start, end } = windowBytes(view, w);
        const buf = await api.tensorBytes(scan, tensor, start, end, c.signal);
        if (c.signal.aborted) return;
        const data = await work({ kind: "decode", codec, buf, rows: w.rows, cols: view.cols });
        if (c.signal.aborted) return;
        setState({ status: "loaded", window: w, data, bytes: end - start, ms: performance.now() - t0 });
      } catch (e) {
        if (c.signal.aborted) return;
        if (e instanceof NeedsFilesError) setState({ status: "needs_files", message: e.message });
        else setState({ status: "error", message: (e as Error).message });
      }
    },
    [scan, tensor, view, codec],
  );

  const plan = useCallback((row: number, maxElements: number) => (view ? fitWindow(view, Math.max(0, Math.min(row, view.totalRows - 1)), maxElements) : null), [view]);
  return { codec, view, state, load, plan };
}
