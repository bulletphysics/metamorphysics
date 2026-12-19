// The page's side of the WebAssembly physics (physics_worker.js): one step in flight at a time, so the worker
// computes the next step while the page draws the last one, and the simulation never runs ahead of real time.
import { toWorld } from './picking.js';

export class WasmPhysics {
  constructor() {
    this.worker = new Worker(new URL('./physics_worker.js', import.meta.url), { type: 'module' });
    this.inFlight = false;
    this.onPoses = null;
    this.stepMs = 0;
    this.contacts = 0;
    this.drag = null;      // { id, local, target }: a body pulled toward a point
    this.lastPoses = null;
  }

  // Dragging (picking), as WebGpuPhysics does: before each step the body's velocity is set toward the target, so
  // its picked point follows it; its angular velocity is set to zero.
  setDrag(drag) { this.drag = drag; }

  init(nx, ny, nz) {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') {
          this.worker.onmessage = (ev) => this._message(ev.data);
          resolve(m);
        } else if (m.type === 'error') reject(new Error(m.message));
      };
      this.worker.onerror = (e) => reject(new Error(e.message || 'the physics worker failed to load'));
      this.worker.postMessage({ type: 'init', nx, ny, nz });
    });
  }

  _message(m) {
    if (m.type === 'poses') {
      this.inFlight = false;
      this.stepMs = m.ms;
      this.contacts = m.contacts;
      this.lastPoses = m.poses;
      this.onPoses?.(m.poses);
    } else if (m.type === 'error') {
      this.inFlight = false;
      this.onError?.(new Error(m.message));
    }
  }

  // Asks for `frames` steps of 1/60 s unless one is in flight; returns whether it asked.
  step(frames = 1) {
    if (this.inFlight) return false;
    this.inFlight = true;
    let drag = null;
    if (this.drag && this.lastPoses) {
      const { id, local, target } = this.drag;
      const at = toWorld(this.lastPoses, id, local);
      const gain = 12, max = 40;
      let v = [0, 1, 2].map((k) => (target[k] - at[k]) * gain);
      const s = Math.hypot(...v);
      if (s > max) v = v.map((x) => (x * max) / s);
      drag = { id, v };
    }
    this.worker.postMessage({ type: 'step', frames, drag });
    return true;
  }
}
