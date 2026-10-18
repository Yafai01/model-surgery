// Shared WebGL viewport plumbing: renderer, camera, orbit controls, on-demand rendering, resize and disposal.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { RenderQuality } from "../prefs";

export const QUALITY: Record<RenderQuality, { aa: boolean; dpr: number; edges: boolean }> = {
  high: { aa: true, dpr: 2, edges: true },
  balanced: { aa: true, dpr: 1.5, edges: true },
  low: { aa: false, dpr: 1, edges: false },
};

export interface Viewport {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  canvas: HTMLCanvasElement;
  requestRender: () => void;
  /** Frames a sphere around `center`, using both fields of view so nothing is clipped. */
  frame: (center: THREE.Vector3, radius: number, dir?: THREE.Vector3) => void;
  /** Called after every rendered frame (labels, overlays). */
  onFrame: (fn: () => void) => void;
  dispose: () => void;
}

export function createViewport(el: HTMLElement, quality: RenderQuality, onLost: () => void): Viewport | null {
  const q = QUALITY[quality];
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: q.aa, alpha: true, powerPreference: "low-power" });
  } catch {
    return null;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, q.dpr));
  renderer.setSize(el.clientWidth || 1, el.clientHeight || 1);
  el.prepend(renderer.domElement);
  const canvas = renderer.domElement;
  canvas.setAttribute("aria-hidden", "true");

  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const key = new THREE.DirectionalLight(0xffffff, 1.0);
  key.position.set(6, 10, 8);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.35);
  fill.position.set(-8, 4, -6);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(40, (el.clientWidth || 1) / (el.clientHeight || 1), 0.1, 5000);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  controls.screenSpacePanning = true;

  const hooks: (() => void)[] = [];
  let raf = 0;
  const tick = () => {
    raf = 0;
    const moving = controls.update();
    renderer.render(scene, camera);
    hooks.forEach((h) => h());
    if (moving) requestRender();
  };
  function requestRender() {
    if (!raf) raf = requestAnimationFrame(tick);
  }
  controls.addEventListener("change", requestRender);

  const lost = (e: Event) => {
    e.preventDefault();
    cancelAnimationFrame(raf);
    onLost();
  };
  canvas.addEventListener("webglcontextlost", lost);
  const ro = new ResizeObserver(() => {
    const w = el.clientWidth;
    const h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    requestRender();
  });
  ro.observe(el);

  const defaultDir = new THREE.Vector3(0.55, 0.25, 0.8).normalize();
  const frame = (center: THREE.Vector3, radius: number, dir = defaultDir) => {
    const vfov = THREE.MathUtils.degToRad(camera.fov);
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
    const dist = (radius / Math.sin(Math.min(vfov, hfov) / 2)) * 1.05;
    camera.position.copy(center).addScaledVector(dir, dist);
    camera.near = Math.max(0.01, dist / 500);
    camera.far = dist * 20;
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.update();
    requestRender();
  };

  return {
    renderer,
    scene,
    camera,
    controls,
    canvas,
    requestRender,
    frame,
    onFrame: (fn) => hooks.push(fn),
    dispose: () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("webglcontextlost", lost);
      controls.removeEventListener("change", requestRender);
      controls.dispose();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else mat?.dispose();
      });
      renderer.dispose();
      renderer.forceContextLoss(); // dispose() alone keeps the GL context alive until GC; browsers cap live contexts
      canvas.remove();
    },
  };
}

/** Distinguishes a click from the end of an orbit drag. */
export function clickDetector(canvas: HTMLCanvasElement, onClick: (ev: PointerEvent) => void): () => void {
  let at = 0;
  let x = 0;
  let y = 0;
  const down = (e: PointerEvent) => {
    at = performance.now();
    x = e.clientX;
    y = e.clientY;
  };
  const up = (e: PointerEvent) => {
    if (performance.now() - at > 300 || Math.hypot(e.clientX - x, e.clientY - y) > 5) return;
    onClick(e);
  };
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointerup", up);
  return () => {
    canvas.removeEventListener("pointerdown", down);
    canvas.removeEventListener("pointerup", up);
  };
}
