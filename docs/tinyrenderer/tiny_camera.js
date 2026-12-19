// A port of Tiny Differentiable Simulator's TinyCamera (src/visualizer/tiny_camera.cpp) and the matrix helpers
// pytinyopengl3 uses (b3CreateLookAt, b3CreateFrustum, b3CreateOrtho): yaw and pitch in degrees, a distance, a
// target and an up axis (1: y, 2: z). Matrices are column-major Float32Arrays, as OpenGL and WebGL take them.

export function lookAt(eye, center, up) {
  const f = norm(sub(center, eye));
  let u = norm(up);
  const s = norm(cross(f, u));
  u = cross(s, f);
  const m = new Float32Array(16);
  m[0] = s[0]; m[4] = s[1]; m[8] = s[2];
  m[1] = u[0]; m[5] = u[1]; m[9] = u[2];
  m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2];
  m[12] = -dot(s, eye); m[13] = -dot(u, eye); m[14] = dot(f, eye); m[15] = 1;
  return m;
}

export function frustum(l, r, b, t, n, f) {
  const m = new Float32Array(16);
  m[0] = (2 * n) / (r - l);
  m[5] = (2 * n) / (t - b);
  m[8] = (r + l) / (r - l);
  m[9] = (t + b) / (t - b);
  m[10] = -(f + n) / (f - n);
  m[11] = -1;
  m[14] = -(2 * f * n) / (f - n);
  return m;
}

export function ortho(l, r, b, t, n, f) {
  const m = new Float32Array(16);
  m[0] = 2 / (r - l);
  m[5] = 2 / (t - b);
  m[10] = -2 / (f - n);
  m[12] = -(r + l) / (r - l);
  m[13] = -(t + b) / (t - b);
  m[14] = -(f + n) / (f - n);
  m[15] = 1;
  return m;
}

// a * b (column-major)
export function mul(a, b) {
  const m = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      m[c * 4 + r] = s;
    }
  return m;
}

export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// TinyVector3::plane_space (Bullet's btPlaneSpace1): two unit vectors perpendicular to n and to each other
export function planeSpace(n) {
  if (Math.abs(n[2]) > Math.SQRT1_2) {
    const a = n[1] * n[1] + n[2] * n[2], k = 1 / Math.sqrt(a);
    const p = [0, -n[2] * k, n[1] * k];
    return [p, [a * k, -n[0] * p[2], n[0] * p[1]]];
  }
  const a = n[0] * n[0] + n[1] * n[1], k = 1 / Math.sqrt(a);
  const p = [-n[1] * k, n[0] * k, 0];
  return [p, [-n[2] * p[1], n[2] * p[0], a * k]];
}

// TinyQuaternion::set_euler_rpy, as a rotation matrix's application to v
function quatFromRpy(roll, pitch, yaw) {
  const phi = roll / 2, the = pitch / 2, psi = yaw / 2;
  const q = [
    Math.sin(phi) * Math.cos(the) * Math.cos(psi) - Math.cos(phi) * Math.sin(the) * Math.sin(psi),
    Math.cos(phi) * Math.sin(the) * Math.cos(psi) + Math.sin(phi) * Math.cos(the) * Math.sin(psi),
    Math.cos(phi) * Math.cos(the) * Math.sin(psi) - Math.sin(phi) * Math.sin(the) * Math.cos(psi),
    Math.cos(phi) * Math.cos(the) * Math.cos(psi) + Math.sin(phi) * Math.sin(the) * Math.sin(psi),
  ];
  const l = Math.hypot(...q);
  return q.map((x) => x / l);
}
export function quatRotate(q, v) {
  const [x, y, z, w] = q;
  const t = scale3(cross([x, y, z], v), 2);
  return add(add(v, scale3(t, w)), cross([x, y, z], t));
}

export class TinyCamera {
  // (fov: the vertical field of view in degrees; pytinyopengl3's frustum is +-near, 90 degrees)
  constructor({ distance = 20, yaw = 20, pitch = 0, target = [0, 0, 0], upAxis = 1, near = 0.01, far = 1000, fov = 90 } = {}) {
    Object.assign(this, { distance, yaw, pitch, target: [...target], upAxis, near, far, fov, aspect: 1 });
    this.home = { distance, yaw, pitch, target: [...target] };
    this.update();
  }

  // TinyCamera::update
  update() {
    const yawRad = this.yaw * (Math.PI / 180), pitchRad = this.pitch * (Math.PI / 180);
    let forwardAxis, eyeRot;
    if (this.upAxis === 1) {
      forwardAxis = 2;
      this.up = [0, 1, 0];
      eyeRot = quatFromRpy(-pitchRad, yawRad, 0);
    } else {
      forwardAxis = 1;
      this.up = [0, 0, 1];
      eyeRot = quatFromRpy(pitchRad, 0, yawRad);
    }
    const eye = [0, 0, 0];
    eye[forwardAxis] = -this.distance;
    this.position = add(quatRotate(eyeRot, eye), this.target);
    this.forward = norm(sub(this.target, this.position));
  }

  // The vertical field of view drawn: fov, or on a portrait view (aspect < 1) wider, so that the horizontal one is
  // fov (a phone held upright sees as much of the scene's width as a landscape screen)
  fovY(aspect = this.aspect) {
    if (aspect >= 1) return this.fov;
    return (360 / Math.PI) * Math.atan(Math.tan((this.fov * Math.PI) / 360) / aspect);
  }
  // get_camera_projection_matrix: a frustum of +-near vertically at 90 degrees, as pytinyopengl3's
  projection() {
    const t = this.near * Math.tan((this.fovY() * Math.PI) / 360);
    return frustum(-this.aspect * t, this.aspect * t, -t, t, this.near, this.far);
  }
  view() { return lookAt(this.position, this.target, this.up); }
  reset() { Object.assign(this, { ...this.home, target: [...this.home.target] }); this.update(); }

  // A ray from the camera through a point of the view (CSS pixels of an element w x h): { origin, dir }
  ray(x, y, w, h) {
    this.update();
    const f = this.forward, right = norm(cross(f, this.up)), up = cross(right, f);
    const aspect = w / h, t = Math.tan((this.fovY(aspect) * Math.PI) / 360);
    const nx = (2 * x) / w - 1, ny = 1 - (2 * y) / h;
    return { origin: [...this.position], dir: norm(add(f, add(scale3(right, nx * t * aspect), scale3(up, ny * t)))) };
  }

  // The mouse as TinyOpenGL3App moves the camera: left drag yaw/pitch, right or middle drag the target, the wheel the
  // distance; on a touch screen one finger orbits, two pinch (distance) and pan. attach(element, onChange, pick):
  // pick(event, x, y) is asked first on a right press or a one-finger touch, and owns the drag when it returns an
  // object { move(x, y), end() } (dragging a body).
  attach(el, onChange = () => {}, pick = null) {
    el.style.touchAction = 'none';
    const pointers = new Map();
    let mode = 0, lx = 0, ly = 0, grab = null, pinch = 0, mid = null;
    const local = (e) => { const b = el.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    const pan = (dx, dy) => {
      this.update();
      const right = norm(cross(this.forward, this.up)), upv = cross(right, this.forward);
      const s = this.distance * 0.0015 * (this.fov / 90);
      this.target = add(this.target, add(scale3(right, -dx * s), scale3(upv, dy * s)));
    };
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('pointerdown', (e) => {
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      el.setPointerCapture(e.pointerId);
      if (pointers.size === 2) {   // (a second finger: pinch and pan; a drag in progress ends)
        if (grab) { grab.end(); grab = null; }
        const [a, b] = [...pointers.values()];
        pinch = Math.hypot(a[0] - b[0], a[1] - b[1]);
        mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        mode = 3;
        return;
      }
      const touch = e.pointerType === 'touch';
      if (pick && (e.button === 2 || touch)) {
        const [x, y] = local(e);
        grab = pick(e, x, y);
        if (grab) { mode = 4; return; }
      }
      mode = e.button === 0 && !e.shiftKey ? 1 : 2;
      lx = e.clientX; ly = e.clientY;
    });
    const up = (e) => {
      pointers.delete(e.pointerId);
      if (grab) { grab.end(); grab = null; }
      mode = pointers.size === 1 ? 0 : mode;
      if (!pointers.size) mode = 0;
    };
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (mode === 4 && grab) { const [x, y] = local(e); grab.move(x, y); return; }
      if (mode === 3 && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]), m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        if (pinch > 0) this.distance = Math.max(this.near * 10, this.distance * (pinch / d));
        pan(m[0] - mid[0], m[1] - mid[1]);
        pinch = d; mid = m;
        this.update();
        onChange();
        return;
      }
      if (!mode || mode > 2) return;
      const dx = e.clientX - lx, dy = e.clientY - ly;
      lx = e.clientX; ly = e.clientY;
      if (mode === 1) {
        this.yaw -= dx * 0.4;
        this.pitch = Math.max(-89, Math.min(89, this.pitch - dy * 0.4));
      } else pan(dx, dy);
      this.update();
      onChange();
    });
    el.addEventListener('dblclick', () => { this.reset(); onChange(); });
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.distance = Math.max(this.near * 10, this.distance * Math.exp(e.deltaY * 0.001));
      this.update();
      onChange();
    }, { passive: false });
  }
}
