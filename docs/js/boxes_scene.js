// render_boxes' scene for the path tracer: every box an instance of one cube mesh (half extent 1), the floor a
// checkered quad at y = 0 (the physics floor is a static box below it), sky and sun. Body i of the physics is
// instance i: 0 the floor, 1..n the boxes.

// The initial layout of examples/Metamorphysics/cpp/render_boxes/BoxWorld.h (and wasm/mmp_boxes.cpp): one-based ids,
// z varying fastest, every other layer shifted by one.
export function initialPosition(nx, ny, nz, id) {
  const row = Math.floor((id - 1) / nz);
  const i = Math.floor(row / ny), j = row % ny, k = (id - 1) % nz;
  const offset = (j + 1) & 1;
  return [offset + i * 2.2, 1 + j * 2.0, offset + k * 2.2];
}

// 8 floats a body, as mmp_boxes_poses(): position, half extent, quaternion xyzw.
export function initialPoses(nx, ny, nz) {
  const n = nx * ny * nz;
  const poses = new Float32Array((n + 1) * 8);
  poses.set([0, -400, 0, 400, 0, 0, 0, 1], 0);
  for (let id = 1; id <= n; id++) {
    const p = initialPosition(nx, ny, nz, id);
    poses.set([p[0], p[1], p[2], 1, 0, 0, 0, 1], id * 8);
  }
  return poses;
}

function pushVertex(v, p, n, uv) {
  v.push(p[0], p[1], p[2], 1, n[0], n[1], n[2], uv[0], uv[1]);
}

function cubeMesh() {
  const v = [], idx = [];
  const faces = [
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [n, u, w] of faces) {
    const base = v.length / 9;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const p = [n[0] + a * u[0] + b * w[0], n[1] + a * u[1] + b * w[1], n[2] + a * u[2] + b * w[2]];
      pushVertex(v, p, n, [(a + 1) / 2, (b + 1) / 2]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { vertices: new Float32Array(v), indices: new Int32Array(idx) };
}

function floorMesh(half, tiles) {
  const v = [];
  const n = [0, 1, 0];
  for (const [a, b] of [[-1, -1], [-1, 1], [1, 1], [1, -1]]) {
    pushVertex(v, [a * half, 0, b * half], n, [((a + 1) / 2) * tiles, ((b + 1) / 2) * tiles]);
  }
  return { vertices: new Float32Array(v), indices: new Int32Array([0, 1, 2, 0, 2, 3]) };
}

function checkerTexture(size, a, b) {
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = ((x < size / 2) ^ (y < size / 2)) ? a : b;
      rgba.set([c[0], c[1], c[2], 255], (y * size + x) * 4);
    }
  }
  return { width: size, height: size, rgba, filter: 1 };
}

// Box colours (sRGB), by layer.
const PALETTE = [
  [0.86, 0.35, 0.27], [0.95, 0.67, 0.25], [0.36, 0.66, 0.42], [0.27, 0.55, 0.82], [0.58, 0.42, 0.75],
];

export function buildBoxesScene(nx, ny, nz, poses) {
  const n = nx * ny * nz;
  const cube = cubeMesh();
  const floor = floorMesh(200, 100);
  const shapes = [
    { kind: 'mesh', vertices: floor.vertices, indices: floor.indices, texture: 0, material: 0, param: 0 },
    { kind: 'mesh', vertices: cube.vertices, indices: cube.indices, texture: -1, material: 0, param: 0 },
  ];
  const instances = [{ shape: 0, pos: [0, 0, 0], orn: [0, 0, 0, 1], color: [1, 1, 1, 1] }];
  for (let id = 1; id <= n; id++) {
    const o = id * 8;
    const layer = Math.floor(((id - 1) / nz)) % ny;
    instances.push({
      shape: 1,
      pos: [poses[o], poses[o + 1], poses[o + 2]],
      orn: [poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 7]],
      color: [...PALETTE[layer % PALETTE.length], 1],
    });
  }
  // The stack's centre and size, for the camera.
  const cx = (nx - 1) * 1.1 + 0.5, cz = (nz - 1) * 1.1 + 0.5, h = ny * 2;
  const extent = Math.max(nx * 2.2, nz * 2.2, h);
  return {
    name: 'render_boxes',
    label: `render_boxes ${nx}x${ny}x${nz}`,
    textures: [checkerTexture(64, [200, 200, 205], [150, 152, 160])],
    shapes,
    instances,
    lights: {
      up: [0, 1, 0],
      skyZenith: [0.26, 0.42, 0.72],
      skyHorizon: [0.80, 0.88, 0.98],
      skyGround: [0.35, 0.34, 0.33],
      sunOn: true,
      sunDir: [0.45, 0.8, 0.35],
      sunRadiance: [3.4, 3.1, 2.7],
      sunDisk: [2400, 2200, 1900],
      sunCos: Math.cos((0.8 * Math.PI) / 180),
    },
    orbitCamera: { target: [cx, h * 0.45, cz], distance: extent * 2.7, yaw: -35, pitch: -18, fov: 40 },
  };
}
