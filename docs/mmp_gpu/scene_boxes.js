// The box stack's initial data, byte for byte what the C++ engine builds for it (wasm/mmp_boxes.cpp, through
// MMP_GpuNarrowPhaseCUDA::registerConvexHullShape and MMP_GpuRigidBodyPipelineCUDA::registerPhysicsInstance):
// nx * ny * nz unit-half-extent boxes stacked on a floor, a box hull of half extent `ground` whose top is at y = 0.
// Body 0 is the floor (static), bodies 1..n the boxes. test/scene.html compares these arrays with a capture.

// MMP_Config of the scene (mmp_boxes.cpp's configFor)
export function boxConfig(dynamicBodies) {
  const maxConvexBodies = dynamicBodies + 11;
  const maxBroadphasePairs = 16 * maxConvexBodies;
  return {
    maxConvexBodies,
    maxConvexShapes: 12,
    maxBroadphasePairs,
    maxContactCapacity: maxBroadphasePairs,
  };
}

// mmp_boxes.cpp's initialPosition. offset + i * 2.2f rounded once, as the reference build computes it (the CPU
// engine targets x86-64-v3, where the compiler fuses it into an FMA; i * 2.2f is exact in a double).
export function initialPosition(id, nx, ny, nz, ground) {
  if (id === 0) return [0, -ground, 0];
  const row = Math.floor((id - 1) / nz);
  const i = Math.floor(row / ny), j = row % ny, k = (id - 1) % nz;
  const offset = (j + 1) & 1;
  const f22 = Math.fround(2.2);
  return [Math.fround(offset + i * f22), 1 + j * 2, Math.fround(offset + k * f22)];
}

// The hull MMP_BuildConvexHullCUDA makes of a cube of half extent h: its vertices, faces (plane, first index, index
// count) and indices in the order it makes them, and its unique edges.
function cubeHull(h) {
  const s = [[1, 1, 1], [1, 1, -1], [-1, 1, 1], [1, -1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]];
  const vertices = s.map(v => [v[0] * h, v[1] * h, v[2] * h, 0]);
  // (the planes' zero components are -0 where the hull builder negated them)
  const planes = [[-0, -1, -0], [-1, -0, -0], [-0, -0, -1], [1, 0, 0], [0, 0, 1], [0, 1, 0]];
  const faceIndices = [[3, 6, 7, 4], [2, 5, 7, 6], [1, 4, 7, 5], [0, 3, 4, 1], [0, 2, 6, 3], [0, 1, 5, 2]];
  return {
    vertices,
    faces: planes.map((n, f) => ({ plane: [n[0], n[1], n[2], -h], indices: faceIndices[f] })),
    uniqueEdges: [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]],
  };
}

const BODY_BYTES = 80, INERTIA_BYTES = 96, COLLIDABLE_BYTES = 16, AABB_BYTES = 32, POLY_BYTES = 96, FACE_BYTES = 32;

export function buildBoxScene(nx, ny, nz) {
  const n = nx * ny * nz;
  const ground = Math.max(400, 11 * Math.max(nx, nz));
  const config = boxConfig(n);
  const numBodies = n + 1;
  const friction = Math.fround(Math.sqrt(0.7));
  const registrationMargin = 0.01;   // setBodyRegistrationMargin

  // shapes: the floor (collidable 0), the box (1)
  const hulls = [cubeHull(ground), cubeHull(1)];
  const collidables = new DataView(new ArrayBuffer(config.maxConvexShapes * COLLIDABLE_BYTES));
  const localAabbs = new DataView(new ArrayBuffer(config.maxConvexShapes * AABB_BYTES));
  const polys = new DataView(new ArrayBuffer(config.maxConvexShapes * POLY_BYTES));
  const vertices = [], faces = [], indices = [], uniqueEdges = [];
  hulls.forEach((hull, c) => {
    // MMP_cuCollidable: m_numChildShapes 0, m_radius 0, m_shapeType SHAPE_CONVEX_HULL (3), m_shapeIndex c
    collidables.setInt32(c * 16 + 8, 3, true);
    collidables.setInt32(c * 16 + 12, c, true);
    const h = hull.vertices[0][0];
    for (let k = 0; k < 3; k++) {
      localAabbs.setFloat32(c * 32 + 4 * k, -h, true);
      localAabbs.setFloat32(c * 32 + 16 + 4 * k, h, true);
    }
    // MMP_cuConvexPolyhedronData: the offsets and counts (the rest the kernels of this scene do not read)
    const p = c * POLY_BYTES;
    polys.setInt32(p + 68, faces.length, true);
    polys.setInt32(p + 72, hull.faces.length, true);
    polys.setInt32(p + 76, hull.vertices.length, true);
    polys.setInt32(p + 80, vertices.length, true);
    polys.setInt32(p + 84, uniqueEdges.length, true);
    polys.setInt32(p + 88, hull.uniqueEdges.length, true);
    for (const f of hull.faces) {
      faces.push({ plane: f.plane, indexOffset: indices.length, numIndices: f.indices.length });
      indices.push(...f.indices);
    }
    vertices.push(...hull.vertices);
    uniqueEdges.push(...hull.uniqueEdges);
  });
  const f4 = (list) => new Float32Array(list.flat());
  const faceBytes = new DataView(new ArrayBuffer(faces.length * FACE_BYTES));
  faces.forEach((f, i) => {
    f.plane.forEach((v, k) => faceBytes.setFloat32(i * 32 + 4 * k, v, true));
    faceBytes.setInt32(i * 32 + 16, f.indexOffset, true);
    faceBytes.setInt32(i * 32 + 20, f.numIndices, true);
  });

  // bodies: MMP_cuRigidBodyData; inertia: MMP_cuInertiaData (the box's own, MMP_INERTIA_AUTO; none for the floor)
  const bodies = new DataView(new ArrayBuffer(config.maxConvexBodies * BODY_BYTES));
  const inertias = new DataView(new ArrayBuffer(config.maxConvexBodies * INERTIA_BYTES));
  const boxInvInertia = Math.fround(1 / Math.fround(1 / 12 * (4 + 4)));   // mass 1, lx = ly = lz = 2
  for (let id = 0; id < numBodies; id++) {
    const pos = initialPosition(id, nx, ny, nz, ground);
    const b = id * BODY_BYTES;
    pos.forEach((v, k) => bodies.setFloat32(b + 4 * k, v, true));
    bodies.setFloat32(b + 28, 1, true);   // quat w
    bodies.setInt32(b + 64, id ? 1 : 0, true);   // collidable
    bodies.setFloat32(b + 68, id ? 1 : 0, true);   // inverse mass
    bodies.setFloat32(b + 76, friction, true);
    if (id) {
      const q = id * INERTIA_BYTES;
      for (const m of [0, 48]) {   // world and initial inverse inertia, identity orientation
        inertias.setFloat32(q + m + 0, boxInvInertia, true);
        inertias.setFloat32(q + m + 20, boxInvInertia, true);
        inertias.setFloat32(q + m + 40, boxInvInertia, true);
      }
    }
  }

  // the broadphase's proxies: an AABB per body (its registration AABB, which the first step overwrites), the
  // static floor a large proxy, the boxes small ones
  const allAabbs = new DataView(new ArrayBuffer(numBodies * AABB_BYTES));
  for (let id = 0; id < numBodies; id++) {
    const pos = initialPosition(id, nx, ny, nz, ground);
    const h = Math.fround((id ? 1 : ground) + Math.fround(registrationMargin));   // (float arithmetic, as C++)
    for (let k = 0; k < 3; k++) {
      allAabbs.setFloat32(id * 32 + 4 * k, Math.fround(pos[k] - h), true);
      allAabbs.setFloat32(id * 32 + 16 + 4 * k, Math.fround(pos[k] + h), true);
    }
    allAabbs.setInt32(id * 32 + 12, id, true);
    allAabbs.setInt32(id * 32 + 28, id, true);
  }
  const smallMapping = new Int32Array(n).map((_, i) => i + 1);
  const largeMapping = new Int32Array([0]);

  return {
    nx, ny, nz, n, numBodies, ground, config,
    bodies: new Uint8Array(bodies.buffer), inertias: new Uint8Array(inertias.buffer),
    collidables: new Uint8Array(collidables.buffer), localAabbs: new Uint8Array(localAabbs.buffer),
    convexPolyhedra: new Uint8Array(polys.buffer), vertices: f4(vertices), uniqueEdges: f4(uniqueEdges),
    faces: new Uint8Array(faceBytes.buffer), indices: new Int32Array(indices),
    allAabbs: new Uint8Array(allAabbs.buffer), smallMapping, largeMapping,
  };
}
