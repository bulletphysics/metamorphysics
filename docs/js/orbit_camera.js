// An orbiting camera with render_boxes' controls: left-drag orbits, right- or middle-drag pans, the wheel zooms.
// toDescriptor() gives the path tracer's camera: eye, target, up, fovY (degrees).
export class OrbitCamera {
  constructor({ target, distance, yaw, pitch, fov }) {
    this.home = { target: [...target], distance, yaw, pitch };
    this.fov = fov;
    this.reset();
  }

  reset() {
    this.target = [...this.home.target];
    this.distance = this.home.distance;
    this.yaw = this.home.yaw;
    this.pitch = this.home.pitch;
  }

  eye() {
    const y = (this.yaw * Math.PI) / 180, p = (this.pitch * Math.PI) / 180;
    const d = [Math.cos(p) * Math.sin(y), Math.sin(p), Math.cos(p) * Math.cos(y)];
    return [this.target[0] - d[0] * this.distance, this.target[1] - d[1] * this.distance, this.target[2] - d[2] * this.distance];
  }

  toDescriptor() {
    return { eye: this.eye(), target: [...this.target], up: [0, 1, 0], fovY: this.fov };
  }

  attach(canvas) {
    let drag = null;
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('pointerdown', (e) => {
      drag = { x: e.clientX, y: e.clientY, button: e.button };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointerup', () => { drag = null; });
    canvas.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.button === 0) {
        this.yaw -= dx * 0.3;
        this.pitch = Math.max(-89, Math.min(89, this.pitch - dy * 0.3));
      } else {
        const y = (this.yaw * Math.PI) / 180;
        const s = this.distance * 0.0015;
        const right = [Math.cos(y), 0, -Math.sin(y)];
        this.target[0] -= right[0] * dx * s;
        this.target[2] -= right[2] * dx * s;
        this.target[1] += dy * s;
      }
    });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.distance = Math.max(2, Math.min(2000, this.distance * Math.exp(e.deltaY * 0.001)));
    }, { passive: false });
    canvas.addEventListener('dblclick', () => this.reset());
  }
}
