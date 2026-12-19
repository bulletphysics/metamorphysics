// The page's side of the WebGPU physics (mmp_gpu/engine.js, the CUDA engine's kernels in WGSL): the same interface
// as WasmPhysics. A step is submitted to the GPU and the bodies are read back when it is done, one step in flight
// at a time; the poses go to onPoses as the worker's do (8 floats a body: position, half extent, quaternion).
import { MmpWebGpuEngine } from '../mmp_gpu/engine.js';
import { toWorld } from './picking.js';

export class WebGpuPhysics {
  constructor() {
    this.engine = null;
    this.inFlight = false;
    this.onPoses = null;
    this.onError = null;
    this.stepMs = 0;
    this.contacts = 0;
    this.staging = null;
    this.drag = null;      // { id, local, target }: a body pulled toward a point
    this.lastPoses = null;
  }

  // Dragging (picking): before each step the body's velocity is set toward the target, so its picked point follows
  // it (a spring of stiffness gain, critically damped by setting the velocity; the angular velocity is damped).
  // render_boxes.py drags with a point-to-point joint; the WebGPU port has no joints yet.
  setDrag(drag) { this.drag = drag; }

  async init(nx, ny, nz) {
    const t0 = performance.now();
    if (this.engine) this.engine.destroy?.();
    this.engine = await MmpWebGpuEngine.create({ nx, ny, nz });
    const e = this.engine;
    this.numBodies = e.numBodies;
    this.ground = e.scene.ground;
    // (the bodies, and the contact count if the engine has one, read back after each step)
    this.bodyBytes = e.numBodies * 80;
    this.staging = e.device.createBuffer({ size: this.bodyBytes + 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    return { ms: performance.now() - t0, adapter: e.device.adapterInfo?.description || '' };
  }

  // Asks for `frames` steps of 1/60 s unless one is in flight; returns whether it asked.
  step(frames = 1) {
    if (this.inFlight || !this.engine) return false;
    this.inFlight = true;
    const e = this.engine;
    const t0 = performance.now();
    if (this.drag && this.lastPoses) {
      const { id, local, target } = this.drag;
      const at = toWorld(this.lastPoses, id, local);
      const gain = 12, max = 40;
      let v = [0, 1, 2].map((k) => (target[k] - at[k]) * gain);
      const s = Math.hypot(...v);
      if (s > max) v = v.map((x) => (x * max) / s);
      // (MMP_cuRigidBodyData: linear velocity at byte 32, angular at 48)
      e.device.queue.writeBuffer(e.buffers.bodies, id * 80 + 32, new Float32Array([v[0], v[1], v[2], 0]));
      const w = new Float32Array(4);
      e.device.queue.writeBuffer(e.buffers.bodies, id * 80 + 48, w);
    }
    const encoder = e.device.createCommandEncoder();
    e.encodeSteps(encoder, frames);
    e.frames += frames;
    encoder.copyBufferToBuffer(e.buffers.bodies, 0, this.staging, 0, this.bodyBytes);
    const count = e.contactCountBuffer?.();
    if (count) encoder.copyBufferToBuffer(count, 0, this.staging, this.bodyBytes, 4);
    e.device.queue.submit([encoder.finish()]);
    this.staging.mapAsync(GPUMapMode.READ).then(() => {
      const data = this.staging.getMappedRange();
      const f = new Float32Array(data, 0, this.numBodies * 20);
      if (count) this.contacts = new Int32Array(data, this.bodyBytes, 1)[0];
      const poses = new Float32Array(this.numBodies * 8);
      for (let i = 0; i < this.numBodies; i++) {
        const b = i * 20, p = i * 8;
        poses[p] = f[b]; poses[p + 1] = f[b + 1]; poses[p + 2] = f[b + 2];
        poses[p + 3] = i ? 1 : this.ground;
        poses[p + 4] = f[b + 4]; poses[p + 5] = f[b + 5]; poses[p + 6] = f[b + 6]; poses[p + 7] = f[b + 7];
      }
      this.staging.unmap();
      this.lastPoses = poses;
      this.stepMs = performance.now() - t0;
      this.inFlight = false;
      this.onPoses?.(poses);
    }, (err) => {
      this.inFlight = false;
      this.onError?.(err);
    });
    return true;
  }
}
