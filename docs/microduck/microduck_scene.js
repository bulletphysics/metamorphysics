// The Microduck scene in a TinyRenderer: the robot's visual meshes with their finishes (assets/meshes.json: metal
// brackets, clear-coated shells and servos), on the polished marble floor of microduck_rl's films (10 cm checks in
// #ADC7EF and #DEF6FF, scripts/render_walk_comparison.py's marble_floor), under a sky and a soft sun. z is up, as in
// the simulation; the ground is the plane z = 0.
import { MATERIAL_METAL } from '../tinyrenderer/tiny_renderer.js';

export const FLOOR_PERIOD = 0.8;   // (m) the floor texture's repeat: 8 x 8 checks of 10 cm
const FLOOR_HALF = 60;             // (m) the floor's half size; it moves with the duck by whole periods

// Smooth noise that tiles over the texture: value noise on periodic lattices, octaves from 2 to 128 cells, each
// octave's amplitude `falloff` times the last's (a power spectrum like marble_floor's 1 / f^power), scaled to std 1.
function tilingNoise(size, rand, falloff) {
  const out = new Float32Array(size * size);
  let amp = 1;
  for (let cells = 2; cells <= 128; cells *= 2, amp *= falloff) {
    const lat = new Float32Array(cells * cells);
    for (let i = 0; i < lat.length; i++) lat[i] = rand() * 2 - 1;
    const step = cells / size;
    for (let y = 0; y < size; y++) {
      const fy = y * step, y0 = Math.floor(fy), ty = fy - y0, sy = ty * ty * (3 - 2 * ty);
      const r0 = y0 * cells, r1 = ((y0 + 1) % cells) * cells;
      for (let x = 0; x < size; x++) {
        const fx = x * step, x0 = Math.floor(fx), tx = fx - x0, sx = tx * tx * (3 - 2 * tx), x1 = (x0 + 1) % cells;
        const a = lat[r0 + x0] + (lat[r0 + x1] - lat[r0 + x0]) * sx;
        const b = lat[r1 + x0] + (lat[r1 + x1] - lat[r1 + x0]) * sx;
        out[y * size + x] += amp * (a + (b - a) * sy);
      }
    }
  }
  let s = 0;
  for (let i = 0; i < out.length; i++) s += out[i] * out[i];
  const k = 1 / Math.sqrt(s / out.length);
  for (let i = 0; i < out.length; i++) out[i] *= k;
  return out;
}

// marble_floor's stone (render_walk_comparison.py): checks of PyBullet blue (#ADC7EF) and ice blue (#DEF6FF), mineral
// bands and seams bent by the noise, darker blue veins. RGBA bytes, size x size, 8 checks a side.
export function marbleTexture(size = 1024, seed = 42) {
  let st = seed >>> 0;
  const rand = () => {   // (mulberry32)
    st = (st + 0x6d2b79f5) >>> 0;
    let t = st;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const layers = tilingNoise(size, rand, 0.55), grain = tilingNoise(size, rand, 0.70);
  const rgba = new Uint8Array(size * size * 4), check = size / 8, vein = [57, 117, 182];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x, u = x / size, v = y / size, L = layers[i], G = grain[i];
      const blue = ((Math.floor(x / check) + Math.floor(y / check)) & 1) === 0;
      const base = blue ? [173, 199, 239] : [222, 246, 255];
      const band = Math.sin(2 * Math.PI * (3 * u + v) + 2.5 * L + 0.48 * G);
      const seam = Math.sin(2 * Math.PI * (u - 4 * v) + 2.3 * L - 0.65 * G);
      const density = 0.34 * Math.exp(-8 * Math.abs(band)) + 0.16 * Math.exp(-17 * Math.abs(seam));
      const glow = 36 * Math.exp(-19 * Math.abs(band - 0.22));
      for (let c = 0; c < 3; c++) {
        let s = base[c] + 8 * L + 4 * G;
        s += (vein[c] - s) * density + glow;
        rgba[4 * i + c] = Math.max(0, Math.min(255, Math.round(s)));
      }
      rgba[4 * i + 3] = 255;
    }
  }
  return { rgba, width: size, height: size };
}

// The meshes, the floor and the lights into r. Returns { meta, parts: [{ link, id }], floor (instance id), coats:
// shape index -> [coat, fuzz, grazing] (the path tracer's clear coats, which TinyRenderer does not pass on) }.
export async function loadMicroduckScene(r, { base = new URL('./assets/', import.meta.url), floorTextureSize = 1024 } = {}) {
  const [meta, buf] = await Promise.all([
    fetch(new URL('meshes.json', base)).then((x) => { if (!x.ok) throw new Error(`meshes.json: ${x.status}`); return x.json(); }),
    fetch(new URL('meshes.bin', base)).then((x) => { if (!x.ok) throw new Error(`meshes.bin: ${x.status}`); return x.arrayBuffer(); }),
  ]);
  const rows = new Float32Array(buf, 0, meta.numVertices * 9);
  const idx = new Uint32Array(buf, meta.indexByteOffset, meta.numIndices);
  const coats = [], parts = [];
  for (const m of meta.meshes) {
    // (each mesh is one link's geoms of one finish, in the link's frame; its indices from 0)
    const shape = r.register_shape(rows.slice(m.vertexOffset * 9, (m.vertexOffset + m.vertexCount) * 9),
      idx.slice(m.indexOffset, m.indexOffset + m.indexCount), -1, false);
    if (m.material === 'metal') r.set_shape_material(shape, MATERIAL_METAL, m.fuzz);
    else if (m.coat) coats[shape] = m.coat;
    // (the MJCF's colours, as the films' renderer gives them: sRGB)
    parts.push({ link: m.link, id: r.register_graphics_instance(shape, [0, 0, 0], [0, 0, 0, 1], [...m.color, 1], [1, 1, 1]) });
  }
  // the floor: one large quad, its texture repeating every FLOOR_PERIOD, polished (the films' coat)
  const tex = marbleTexture(floorTextureSize);
  const floorTex = r.register_texture(tex.rgba, tex.width, tex.height);
  const h = FLOOR_HALF, k = 1 / FLOOR_PERIOD;
  const fv = new Float32Array([-h, -h, 0, 1, 0, 0, 1, -h * k, -h * k, h, -h, 0, 1, 0, 0, 1, h * k, -h * k,
    h, h, 0, 1, 0, 0, 1, h * k, h * k, -h, h, 0, 1, 0, 0, 1, -h * k, h * k]);
  const floorShape = r.register_shape(fv, new Uint32Array([0, 1, 2, 0, 2, 3]), floorTex, false);
  coats[floorShape] = [0.56, 0.006, 0.93];
  const floor = r.register_graphics_instance(floorShape, [0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1], [1, 1, 1]);
  // the films' sky and sun, the sun wider (softer shadows); no lamp: lights stay put while the duck walks away
  const sunDir = [0.69, -0.13, 0.95], sun = [1.34, 1.23, 1.10], sunAngle = 5;
  r.set_lights({
    up: [0, 0, 1],
    skyZenith: [0.09, 0.15, 0.29], skyHorizon: [0.32, 0.39, 0.52], skyGround: [0.18, 0.21, 0.24],
    sunOn: true, sunDir, sunRadiance: sun, sunCos: Math.cos((sunAngle * Math.PI) / 180),
    sunDisk: sun.map((c) => 16 * c),
    lampOn: false, bgOn: false,
  }, sunDir.map((c) => c * 6));
  Object.assign(r.pathTracerSettings, { exposure: 0.62, saturation: 1.14, contrast: 1.15, coatSamples: 2 });
  r.set_shadow_map_world_size(0.6);
  r.set_background_color(0.70, 0.79, 0.90);
  return { meta, parts, floor, coats };
}

// Moves the floor under the duck, by whole texture periods (the checks stay where they are), when it walked far.
export function followFloor(r, floor, at, state) {
  const dx = at[0] - state.x, dy = at[1] - state.y;
  if (Math.abs(dx) < FLOOR_HALF / 3 && Math.abs(dy) < FLOOR_HALF / 3) return;
  state.x = Math.round(at[0] / FLOOR_PERIOD) * FLOOR_PERIOD;
  state.y = Math.round(at[1] / FLOOR_PERIOD) * FLOOR_PERIOD;
  r.write_single_instance_transform_to_cpu([state.x, state.y, 0], [0, 0, 0, 1], floor);
}
