// Decodes tensor bytes and computes statistics off the UI thread. See tensorwork.ts for the client side.
import { type WorkRequest, runWork } from "./tensorwork";

self.onmessage = (e: MessageEvent<{ id: number; req: WorkRequest }>) => {
  const { id, req } = e.data;
  try {
    const res = runWork(req);
    const transfer: Transferable[] = [];
    for (const v of Object.values(res)) if (v instanceof Float32Array) transfer.push(v.buffer);
    (self as unknown as Worker).postMessage({ id, res }, transfer);
  } catch (err) {
    (self as unknown as Worker).postMessage({ id, error: (err as Error).message });
  }
};
