// The Wuji Hand 2 scene in a TinyRenderer: the hand's visual meshes with their finishes, the red die and the blue
// goal die, a floor, and the studio light of Wuji-Hand2-Metamorphysics' render.py ("studio" look). Assets from
// tools/export_wuji_meshes.py (web/wuji/assets/). z is up, as in the simulation.
import { MATERIAL_LAMBERTIAN, MATERIAL_METAL, linearToSrgb } from '../tinyrenderer/tiny_renderer.js';

async function image(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const c = new OffscreenCanvas(img.width, img.height);
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  return { rgba: new Uint8Array(g.getImageData(0, 0, img.width, img.height).data.buffer), width: img.width, height: img.height };
}

// A box mesh (9 floats a vertex) of half extents 1, for the floor
function boxMesh() {
  const v = [], idx = [];
  const faces = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [1, 0, 0], [0, -1, 0]]];
  for (const [n, u, w] of faces) {
    const base = v.length / 9;
    for (const [su, sw] of [[-1, -1], [1, -1], [1, 1], [-1, 1]])
      v.push(n[0] + su * u[0] + sw * w[0], n[1] + su * u[1] + sw * w[1], n[2] + su * u[2] + sw * w[2], 1, ...n, (su + 1) / 2, (sw + 1) / 2);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

export async function loadWujiScene(r, base = new URL('./assets/', import.meta.url)) {
  const meta = await (await fetch(new URL('meshes.json', base))).json();
  const buf = await (await fetch(new URL('meshes.bin', base))).arrayBuffer();
  const rows = new Float32Array(buf, 0, meta.numVertices * 9);
  const idx = new Uint32Array(buf, meta.indexByteOffset, meta.numIndices);
  const red = await image(new URL('die_red.png', base)), blue = await image(new URL('die_blue.png', base));
  const redTex = r.register_texture(red.rgba, red.width, red.height);
  const blueTex = r.register_texture(blue.rgba, blue.width, blue.height);
  const shapeOf = (m, tex = -1) => {
    // (the mesh's own indices from 0)
    const v = rows.slice(m.vertexOffset * 9, (m.vertexOffset + m.vertexCount) * 9);
    const i = idx.slice(m.indexOffset, m.indexOffset + m.indexCount);
    return r.register_shape(v, i, tex, false);
  };
  const srgb = (c) => [linearToSrgb(c[0]), linearToSrgb(c[1]), linearToSrgb(c[2]), 1];
  const links = {};   // link index -> instance id
  let dieMesh = null;
  for (const m of meta.meshes) {
    if (m.name === 'die') { dieMesh = m; continue; }
    const shape = shapeOf(m);
    r.set_shape_material(shape, m.material === 'metal' ? MATERIAL_METAL : MATERIAL_LAMBERTIAN, m.fuzz);
    links[m.link] = r.register_graphics_instance(shape, [0, 0, 0], [0, 0, 0, 1], srgb(m.color), [1, 1, 1]);
  }
  const h = meta.cubeHalf, gh = meta.goalScale * h;
  const cubeShape = shapeOf(dieMesh, redTex), goalShape = shapeOf(dieMesh, blueTex);
  const cube = r.register_graphics_instance(cubeShape, [0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1], [h, h, h]);
  const goal = r.register_graphics_instance(goalShape, [0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1], [gh, gh, gh]);
  // the studio floor: white, below the mount (render.py: floor_z 0.415)
  const box = boxMesh();
  const floorShape = r.register_shape(box.vertices, box.indices, -1, false);
  const floorZ = 0.415;
  const floor = r.register_graphics_instance(floorShape, [-0.05, 0, floorZ - 0.01], [0, 0, 0, 1], [0.95, 0.95, 0.95, 1], [2, 2, 0.01]);
  // render.py's "studio" look: a white seamless background, a large softbox above
  const size = 0.8, rad = 12.0;
  r.set_lights({
    up: [0, 0, 1],
    skyZenith: [0.80, 0.80, 0.81], skyHorizon: [0.90, 0.90, 0.905], skyGround: [0.55, 0.55, 0.55],
    bgOn: true, bg: [[0.96, 0.96, 0.965], [0.96, 0.96, 0.965], [0.90, 0.90, 0.905], [0.90, 0.90, 0.905]],
    lampOn: true, lampQ: [0.10 - 0.5 * size, -0.25 - 0.5 * size, 1.30], lampU: [0, size, 0], lampV: [size, 0, 0],
    lampEmit: [rad, rad, 0.98 * rad],
  }, [0.3, -0.4, 1.0]);
  r.pathTracerSettings.exposure = 0.72;
  r.set_shadow_map_world_size(0.4);
  r.set_background_color(0.94, 0.94, 0.945);
  const mount = meta.mountPos;
  Object.assign(r.camera, { target: [mount[0] - 0.07, mount[1], mount[2] + 0.06], distance: 0.21, yaw: 40, pitch: -26 });
  return { meta, links, cube, goal, mount, floor };
}
