// Browser edition: the model files a scan was made from, kept for this tab only so tensor values can be read
// on request. Nothing is copied or persisted; after a reload the user re-attaches the same files.

import type { ScanResult } from "../types";
import { relPath } from "./hf";
import type { FileLike } from "./source";

const attached = new Map<string, Map<number, FileLike>>();

const base = (p: string) => p.split(/[\\/]/).pop() ?? p;

/**
 * Attach files to a scan's file entries. Files picked for the scan itself match by relative path; files picked
 * again later match by file name and exact size. Returns how many scan files are now attached.
 */
export function attachFiles(scan: ScanResult, files: FileLike[]): number {
  const m = attached.get(scan.id) ?? new Map<number, FileLike>();
  scan.files.forEach((sf, i) => {
    if (!sf.parsed) return;
    const hit = files.find((f) => relPath(f) === sf.path && f.size === sf.size_bytes) ?? files.find((f) => f.name === base(sf.path) && f.size === sf.size_bytes);
    if (hit) m.set(i, hit);
  });
  attached.set(scan.id, m);
  return m.size;
}

export function attachedFile(scanId: string, fileIndex: number): FileLike | undefined {
  return attached.get(scanId)?.get(fileIndex);
}

export function forget(scanId: string): void {
  attached.delete(scanId);
}
