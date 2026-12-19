// Mouse and touch picking of bodies, as render_boxes.py picks (a ray from the camera; the nearest body it hits; that
// point dragged at its distance from the camera): the ray against each body's box (poses: 8 floats a body - position,
// half extent, quaternion x y z w), skipping static bodies.
import { quatRotate } from '../tinyrenderer/tiny_camera.js';

const conj = (q) => [-q[0], -q[1], -q[2], q[3]];

// The nearest box a ray hits: { id, t, point } or null. firstDynamic: the first body that can move.
export function pickBox(poses, numBodies, ray, firstDynamic = 1) {
  let best = null;
  for (let i = firstDynamic; i < numBodies; i++) {
    const o = i * 8, h = poses[o + 3];
    const p = [poses[o], poses[o + 1], poses[o + 2]], q = [poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 7]];
    // (a cheap bounding-sphere test first)
    const rel = [ray.origin[0] - p[0], ray.origin[1] - p[1], ray.origin[2] - p[2]];
    const b = rel[0] * ray.dir[0] + rel[1] * ray.dir[1] + rel[2] * ray.dir[2];
    const c = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2] - 3 * h * h;
    if (b * b - c < 0) continue;
    // the slabs, in the box's frame
    const qi = conj(q), ol = quatRotate(qi, rel), dl = quatRotate(qi, ray.dir);
    let t0 = -Infinity, t1 = Infinity;
    for (let k = 0; k < 3; k++) {
      if (Math.abs(dl[k]) < 1e-12) { if (Math.abs(ol[k]) > h) { t0 = Infinity; break; } continue; }
      let a = (-h - ol[k]) / dl[k], e = (h - ol[k]) / dl[k];
      if (a > e) [a, e] = [e, a];
      t0 = Math.max(t0, a); t1 = Math.min(t1, e);
    }
    if (t0 <= t1 && t0 > 0 && (!best || t0 < best.t)) best = { id: i, t: t0 };
  }
  if (best) best.point = [0, 1, 2].map((k) => ray.origin[k] + ray.dir[k] * best.t);
  return best;
}

// A body's point in its own frame, and back in the world
export function toLocal(poses, id, point) {
  const o = id * 8, q = [poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 7]];
  return quatRotate(conj(q), [point[0] - poses[o], point[1] - poses[o + 1], point[2] - poses[o + 2]]);
}
export function toWorld(poses, id, local) {
  const o = id * 8, q = [poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 7]];
  const r = quatRotate(q, local);
  return [poses[o] + r[0], poses[o + 1] + r[1], poses[o + 2] + r[2]];
}
