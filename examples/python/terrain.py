"""A real static triangle mesh: a heightfield terrain, with bodies dropped on it.

The ramp in shapes.py is four triangles, which proves the code path and nothing
else. This is the same feature at the size you would actually use it: a
heightfield of up to a few hundred thousand triangles, with a BVH built over it
and traversed on the GPU, and a thousand rigid bodies landing on it.

    python terrain.py --check              # headless, asserts it holds up
    python terrain.py --check --scaling    # triangle-count scaling table
    python terrain.py                      # viewer: right-drag pulls a body, left-drag orbits, middle-drag pans, wheel zooms
    python terrain.py 8 8  # one world of 8 x 8 terrains: 524k triangles, 38400 bodies
    python terrain.py 8 8 --check --steps 600   # headless timing (dashboard)
    python terrain.py --viewer newton      # drawn by Newton's OpenGL viewer (newton_viewer.py)
    python terrain.py --sdf bunny          # SDF bunnies too, collided with the mesh by SDF-DCD (sdf_dcd.md)
    python terrain.py --sdf cow --sdf-count 40 --check

Two things to know before building a level out of this.

**Size the mesh buffers up front.** A concave mesh is stored in the same
fixed-size vertex/index/face arrays as the convex hulls, one "face" per triangle,
and they are allocated when the World is created. Past roughly 8k triangles the
registration used to abort inside a cudaMemcpy with "invalid argument" and no
indication of which limit was hit. Pass the sizes:

    world = mmp.World(max_bodies=1200, max_mesh_vertices=nv, max_mesh_triangles=nt)

**Fixed: concave contacts used to be destroyed by unrelated contact load.** Until
recently a stack of boxes on a mesh fell straight through it, and so did boxes
resting quietly on a mesh if enough *unrelated* contacts existed anywhere else in
the scene. The cause was one expression in `MMP_ConvexHullContactCUDA.cpp`:

    int newContactCapacity = nContacts + numConcavePairs;   // wrong

`newContactReductionKernel` compares the **global running** contact index against
that capacity, but `nContacts` is the host-side count, which is always 0 - the
device counter is reset each frame. So the cap was just `numConcavePairs`, and the
MPR pass runs earlier and had already advanced the counter with every convex-convex
contact in the scene. Once the running count passed the number of concave pairs,
every single convex-against-triangle contact was silently discarded, and a body
with no mesh contact falls through a mesh for good. It is `maxContactCapacity` now,
which is what the convex-convex reduction below it already used, and what
`findConcaveSphereContactsKernel` always used - which is exactly why spheres on a
mesh were never affected and boxes always were.

`python terrain.py --bug` and `--leak` are the regression tests. 1000 boxes on a
flat mesh, four seconds, before and after:

    layers            1      2      4      7
    before            0      0     68   1000     fell through
    after             0      0      0      0

**A mesh is still a surface, not a solid.** Once a body's centre is below it,
nothing pushes it back:

    start y  +0.45  +0.35  +0.20   0.00   -0.20
    ends at  +0.395 +0.395 +0.417  +1.153  falls forever

That is inherent to a zero-thickness triangle and is unchanged. It only bites now
under genuinely violent conditions: 1000 bodies dropped as a 7-high pile onto 32
degree slopes still lose 37, all within the first 1.3 s while the pile is
collapsing, and none after it settles. Anything gentler - the 65x65 terrain this
example builds, a single layer, a stack on flat ground - loses nobody.

Ruled out along the way, so you needn't re-test them: not tunnelling (an 8x
smaller timestep leaked identically), not solver softness (4, 20 and 50 iterations
leaked the same), not broadphase pair capacity (peak pairs is ~1 per body, and
raising `max_pairs_per_body` to 128 changed nothing), and not quasi-static load (a
six-high column holds its bottom box at y = 0.3950 indefinitely).

MMP_OpenCL does not have this bug, despite carrying the same expression at
MMP_ConvexHullContact.cpp:3921. There, nContacts is read back from the device
after every stage (nContacts = m_totalContactsOut.at(0) at 3784 and 3808) and the
device counter is re-seeded from it at 3829, so by the time the concave reduction
runs nContacts *is* the current device count and nContacts + numConcavePairs is
a correct bound. The CUDA port removed those read-backs - they were exactly the
per-step DtoH stalls the optimisation work eliminated - which left nContacts
frozen at 0 while the device counter ran ahead. So this was introduced by the port,
not inherited, and there is nothing to fix on the OpenCL side.

Verified rather than argued: BackendComparison --scene concave runs the same
scene on both back-ends. With the CUDA fix reverted, OpenCL loses 0 of 16 resting
boxes and CUDA loses 16 of 16; with it in place both lose 0 and agree to 1e-4.
Adding up to 64 spheres to the same mesh (--concave-spheres 64), which eats into
the same capacity budget, does not break OpenCL either.

**SDF objects (--sdf MODEL).** Models of assets/sdf_dcd (signed-distance grids or
analytic shapes) dropped on the same mesh collide with it by SDF-DCD: the World's
mesh and its BVH go to an SdfCollider (register_world_mesh), which searches each
triangle of the BVH under an object's box. The step is metamorphysics.SdfStep's
mixed one: the mesh, the boxes, spheres and composites stay World bodies, whose
pairs the World's narrowphase finds; the pairs with an SDF object (the mesh's, and
the boxes', spheres' and composites', which get analytic fields) are the collider's.
"""

import argparse
import math
import os
from pathlib import Path
import sys
import time

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import demo_scale
import newton_viewer
import viewer_options
import viewer_sync
import video_capture

import numpy as np

import metamorphysics as mmp
import profiling
import multigpu

# register_concave_mesh_shape(identify_edges=...): --no-identify-edges turns it off.
IDENTIFY_EDGES = True

TERRAIN_SIZE = 60.0
TERRAIN_AMPLITUDE = 0.8


def heightfield(n, size=TERRAIN_SIZE, amplitude=TERRAIN_AMPLITUDE, nz=None, size_z=None):
    """An n x nz grid of vertices (nz = n by default) over size x size_z, centred on the origin ->
    2*(n-1)*(nz-1) triangles. Returns (verts, indices, y)."""
    nz = n if nz is None else nz
    size_z = size if size_z is None else size_z
    X, Z = np.meshgrid(np.linspace(-size / 2, size / 2, n), np.linspace(-size_z / 2, size_z / 2, nz), indexing="ij")
    Y = amplitude * np.sin(X * 0.25) * np.cos(Z * 0.25)
    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    a = np.arange(n - 1)[:, None] * nz + np.arange(nz - 1)[None, :]
    b, c = a + 1, a + nz
    idx = np.stack([a, c, b, b, c, a + nz + 1], axis=-1).reshape(-1)
    return verts, idx.astype(np.int32), Y


def terrain_height(x, z, size=TERRAIN_SIZE, amplitude=TERRAIN_AMPLITUDE):
    """The height at (x, z); x and z may be arrays."""
    return amplitude * np.sin(np.asarray(x) * 0.25) * np.cos(np.asarray(z) * 0.25)


def add_bodies(world, shape, positions, scale):
    """Add one dynamic body of `shape` per row of `positions` (N, 3, unscaled) with one call; returns their indices."""
    n = len(positions)
    if n == 0:
        return []
    orientations = np.zeros((n, 4), dtype=np.float32)
    orientations[:, 3] = 1.0
    first = world.add_bodies(np.ones(n, np.float32), np.asarray(positions, np.float64) * scale, orientations,
                             np.full(n, shape, np.int32), np.full(n, math.sqrt(0.7), np.float32))
    return list(range(first, first + n))


def build_stack_scene(columns=4, layers=7, gap=0.2, flat=True, solid_ground=False, scale=1.0):
    """A box stack on a static mesh - the case that leaks. `--stack` renders it.

    `solid_ground=True` swaps the mesh for a large solid box, the control: the
    identical stack on a solid ground does not leak at all.
    """
    n = 33
    xs = np.linspace(-TERRAIN_SIZE / 2, TERRAIN_SIZE / 2, n)
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    Y = np.zeros_like(X) if flat else TERRAIN_AMPLITUDE * np.sin(X * 0.25) * np.cos(Z * 0.25)
    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    a = np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]
    idx = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], axis=-1).reshape(-1).astype(np.int32)

    num = columns * columns * layers
    world = mmp.World(max_bodies=num + 40,
                     max_mesh_vertices=len(verts) + 16, max_mesh_triangles=len(idx) // 3 + 16)
    demo_scale.configure_world(world, scale)
    world.set_gravity([0.0, -9.8, 0.0])
    world.set_angular_damping(1.0)

    if solid_ground:
        world.add_body(0.0, demo_scale.lengths([0.0, -400.0, 0.0], scale), [0, 0, 0, 1],
                       world.register_box_shape((400.0) * scale, (400.0) * scale, (400.0) * scale))
    else:
        world.add_body(0.0, demo_scale.lengths([0.0, 0.0, 0.0], scale), [0, 0, 0, 1],
                       world.register_concave_mesh_shape(demo_scale.lengths(verts.flatten().tolist(), scale), idx.tolist(), identify_edges=IDENTIFY_EDGES))

    h = 0.4
    box = world.register_box_shape((h) * scale, (h) * scale, (h) * scale)
    ids = []
    for l in range(layers):
        for r in range(columns):
            for c in range(columns):
                ids.append(world.add_body(1.0, demo_scale.lengths([c * 1.4 - columns * 0.7,
                                                h + 0.002 + l * (2 * h + gap),
                                                r * 1.4 - columns * 0.7], scale), [0, 0, 0, 1], box))
    world.finalize()
    announce_solver(world)
    return world, {"box": ids}, (verts * scale, idx), float(Y.min()) * scale


#   Composite bodies: child shapes welded into one rigid body, as (kind, offset) in units of HALF.
HALF = 0.4
COMPOSITES = {"box3": [("box", (0.0, 0.0, 0.0)), ("box", (2 * HALF, 0.0, 0.0)), ("box", (0.0, 2 * HALF, 0.0))],
              "boxsphere": [("box", (0.0, 0.0, 0.0)), ("sphere", (0.0, 2 * HALF, 0.0))]}


def build_scene(n=65, num_bodies=600, drop=3.0, dim_x=1, dim_z=1, scale=1.0, composites=0, sdf=None, sdf_count=0,
                sdf_size=1.5):
    """One layer of bodies, spread over the terrain and dropped onto it; with sdf (a model of assets/sdf_dcd),
    sdf_count SDF objects of size sdf_size too, on every tile, after the spheres (groups["sdf"]: their bodies,
    groups["sdf_objects"]: cloth.SdfObject's).

    dim_x x dim_z tiles of the TERRAIN_SIZE terrain, each with n x n vertices and num_bodies bodies,
    make one world: one continuous mesh and dim_x * dim_z * num_bodies bodies. Boxes come before spheres
    in body order, as the renderer orders its instances by shape (the GPU transform sync needs the two to
    agree)."""
    verts, idx, Y = heightfield((n - 1) * dim_x + 1, TERRAIN_SIZE * dim_x, nz=(n - 1) * dim_z + 1,
                                size_z=TERRAIN_SIZE * dim_z)
    total = num_bodies * dim_x * dim_z
    total += 2 * composites * dim_x * dim_z
    total += (sdf_count if sdf else 0) * dim_x * dim_z
    world = multigpu.new_world(max_bodies=total + 40,
                     max_mesh_vertices=len(verts) + 16,
                     max_mesh_triangles=len(idx) // 3 + 16)
    demo_scale.configure_world(world, scale)
    world.set_gravity([0.0, -9.8, 0.0])
    world.set_angular_damping(1.0)

    mesh = world.register_concave_mesh_shape((verts * scale).astype(np.float32), idx, identify_edges=IDENTIFY_EDGES)
    world.add_body(0.0, demo_scale.lengths([0.0, 0.0, 0.0], scale), [0, 0, 0, 1], mesh)      # body 0, static

    sphere = world.register_sphere_shape((0.4) * scale)
    box = world.register_box_shape((0.4) * scale, (0.4) * scale, (0.4) * scale)

    #   A single layer: bodies spread across the surface rather than piled up. See
    #   the note at the top about why a stack on a mesh does not survive. The same
    #   layout on every tile.
    side = int(math.ceil(math.sqrt(num_bodies)))
    pitch = (TERRAIN_SIZE - 8.0) / side
    groups = {"sphere": [], "box": []}
    tiles = [((tx - (dim_x - 1) / 2) * TERRAIN_SIZE, (tz - (dim_z - 1) / 2) * TERRAIN_SIZE)
             for tx in range(dim_x) for tz in range(dim_z)]
    k = np.arange(num_bodies)
    for name in ("box", "sphere"):
        kk = k[(k % 2 == 1) if name == "sphere" else (k % 2 == 0)]
        positions = []
        for cx, cz in tiles:
            x = cx + (kk % side) * pitch - (side - 1) * pitch / 2
            z = cz + (kk // side) * pitch - (side - 1) * pitch / 2
            positions.append(np.stack([x, terrain_height(x, z) + drop, z], axis=-1))
        groups[name] = add_bodies(world, sphere if name == "sphere" else box, np.concatenate(positions), scale)

    #   SDF objects drop from higher still, on a grid of their own, turned at random; after the spheres, so the
    #   bodies drawn as themselves stay one run (mesh, boxes, spheres, SDF objects) before the composites.
    groups["sdf"], groups["sdf_objects"] = [], []
    if sdf and sdf_count:
        from cloth import SdfObject
        rng = np.random.default_rng(7)
        cols = max(1, int(math.ceil(math.sqrt(sdf_count))))
        sp = (TERRAIN_SIZE - 8.0) / cols
        j = np.arange(sdf_count)
        for cx, cz in tiles:
            x = cx + (j % cols + 0.25) * sp - (TERRAIN_SIZE - 8.0) / 2
            z = cz + (j // cols + 0.25) * sp - (TERRAIN_SIZE - 8.0) / 2
            for xi, zi in zip(x, z):
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle = rng.uniform(0, math.pi)
                q = tuple(axis * math.sin(angle / 2)) + (math.cos(angle / 2),)
                obj = SdfObject(sdf, sdf_size, (xi, terrain_height(xi, zi) + drop + 4.0, zi), q,
                                colour=(0.85, 0.78, 0.62))
                obj.position = tuple(v * scale for v in obj.position)
                obj.size *= scale
                half = np.abs(obj.bounds()).max(axis=0) + .025 * scale
                obj.body = world.add_body(obj.mass, obj.body_position(), list(q),
                                          shape=world.register_box_shape(*half.tolist()), friction=math.sqrt(0.7),
                                          local_inertia=obj.inertia())
                groups["sdf"].append(obj.body)
                groups["sdf_objects"].append(obj)

    #   Composites drop from higher up, on a grid offset half a pitch from the single bodies.
    child = {"box": world.register_box_shape(HALF * scale, HALF * scale, HALF * scale),
             "sphere": world.register_sphere_shape(HALF * scale)}
    cols = max(1, int(math.ceil(math.sqrt(2 * composites))))
    cp = (TERRAIN_SIZE - 8.0) / cols
    for name, children in COMPOSITES.items():
        shape = world.register_compound_shape([(child[kind], demo_scale.lengths(list(off), scale), (0.0, 0.0, 0.0, 1.0))
                                               for kind, off in children])
        #   A coarser grid than the single bodies, offset so the two kinds start on different spots.
        j = 2 * np.arange(composites) + (name == "boxsphere")
        positions = []
        for cx, cz in tiles:
            x = cx + (j % cols + 0.5) * cp - (TERRAIN_SIZE - 8.0) / 2
            z = cz + (j // cols + 0.5) * cp - (TERRAIN_SIZE - 8.0) / 2
            positions.append(np.stack([x, terrain_height(x, z) + drop + 2.0, z], axis=-1))
        groups[name] = add_bodies(world, shape, np.concatenate(positions), scale) if positions else []

    world.finalize()

    announce_solver(world)
    return world, groups, (verts * scale, idx), float(Y.min()) * scale


def sdf_stepper(world, groups, scale):
    """The step of a world with SDF objects (groups["sdf_objects"]): an SdfCollider with the World's mesh (body 0,
    register_world_mesh: its triangles and the World's BVH), analytic fields for the boxes, spheres and composites,
    and the objects' fields; and SdfStep's mixed step, in which the World's narrowphase keeps the pairs without an SDF
    object. Returns step(dt) - without SDF objects, world.step."""
    objects = groups.get("sdf_objects", [])
    if not objects:
        return world.step
    from cloth import sdf_asset
    collider = world.engine.SdfCollider(max_bodies=world.num_bodies, max_pairs=128 * len(objects) + 1024,
                                        device=world.device)
    # sdf_dcd.py's settings, a wider margin, and the spheres' contacts without a search (sphere_contacts)
    collider.configure(iterations=50, seeds=5, margin=.05 * scale, contact_offset=.02 * scale, tolerance=.01 * scale,
                       epsilon=.1 * scale ** 2, alpha=.01, cache_replacement_threshold=.01 * scale,
                       sphere_contacts=True)
    #   The mesh: a surface rounded by 0.05, more than a resting contact's depth.
    collider.set_body_shape(0, collider.register_world_mesh(world, 0, .05 * scale))
    unit_box, unit_sphere = sdf_asset("box")["seeds"], sdf_asset("sphere")["seeds"]      # half extents, radius .5

    def box(h):
        return collider.register_shape("box", [h] * 3, [-h] * 3 + [h] * 3, seeds=(unit_box * h / .5).astype(np.float32))

    def sphere(r):
        return collider.register_shape("sphere", [r], [-r] * 3 + [r] * 3,
                                       seeds=(unit_sphere * r / .5).astype(np.float32))
    for name, shape in (("box", box(.4 * scale)), ("sphere", sphere(.4 * scale))):
        if groups[name]:
            collider.set_body_shapes(np.asarray(groups[name], np.int32), np.array([shape], np.int32))
    child = {"box": box(HALF * scale), "sphere": sphere(HALF * scale)}
    for name, children in COMPOSITES.items():
        if groups.get(name):
            shape = collider.register_compound([(child[kind], tuple(v * scale for v in off), (0.0, 0.0, 0.0, 1.0))
                                                for kind, off in children])
            collider.set_body_shapes(np.asarray(groups[name], np.int32), np.array([shape], np.int32))
    registered = {}
    for obj in objects:
        key = (obj.model, obj.size)
        if key not in registered:
            registered[key] = obj.register(collider)
        collider.set_body_shape(obj.body, registered[key])
    kinds = np.ones(world.num_bodies, np.int32)          # World bodies (1), and the SDF objects (2)
    kinds[groups["sdf"]] = 2
    #   The World's engine's SdfStep (the CPU engine has its own: the CUDA module's would read a CPU World as its own)
    return world.engine.SdfStep(world, collider, kinds, sdf_mixed=True).step      # (the step keeps the collider)


_announced = False


def announce_solver(world):
    """Print the solver once per run, from the first world built."""
    global _announced
    if not _announced:
        print("solver: %s" % world.describe_solver())
        _announced = True


# --- checks ------------------------------------------------------------------

def check(n=65, num_bodies=600, steps=1200, dt=1.0 / 240.0, profiler=None, dim_x=1, dim_z=1, scale=1.0, moves=(),
          sdf=None, sdf_count=0, sdf_size=1.5):
    """moves: --move-at's, at world steps. sdf: SDF objects too (build_scene), which must not go into the mesh."""
    profiler = profiler or profiling.Profiler(False, "")
    t0 = time.perf_counter()
    world, groups, (verts, idx), ymin = build_scene(n, num_bodies, dim_x=dim_x, dim_z=dim_z, scale=scale, sdf=sdf,
                                                    sdf_count=sdf_count, sdf_size=sdf_size)
    step = sdf_stepper(world, groups, scale)
    if not groups["sdf"]:
        viewer_sync.Mover(world, moves=list(moves)).attach()
    build_s = time.perf_counter() - t0
    ntri = len(idx) // 3
    num_bodies = len(groups["sphere"]) + len(groups["box"])

    #   The first step builds buffers and kernels: keep it out of the timing.
    step(dt)
    world.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps - 1):
        step(dt)
        profiler.frame()
    world.synchronize()
    seconds = time.perf_counter() - t0
    ms = seconds / max(steps - 1, 1) * 1e3
    profiler.report()

    pos = np.array(world.get_positions()).reshape(-1, 3)
    ids = groups["sphere"] + groups["box"]
    ys = pos[ids, 1]
    #   Spheres roll: with their real inertia (the pgs default) a few roll
    #   down the slopes and off the edge of the terrain, which is not a collision
    #   failure. Only a body below the surface *over* the mesh fell through it.
    over = (np.abs(pos[ids][:, 0]) < TERRAIN_SIZE * dim_x * scale / 2) & (np.abs(pos[ids][:, 2]) < TERRAIN_SIZE * dim_z * scale / 2)
    below = ys < ymin - scale
    fell = int((below & over).sum())
    rolled_off = int((below & ~over).sum())

    print("%d x %d tiles of %d x %d vertices = %d triangles, %d bodies, %d steps at %.0f Hz (built in %.1f s)"
          % (dim_x, dim_z, n, n, ntri, num_bodies, steps, 1.0 / dt, build_s))
    print("  %.3f ms/step, %d contacts" % (ms, world.num_contacts))
    print("  resting heights %.2f .. %.2f (terrain floor %.2f)" % (ys.min(), ys.max(), ymin))
    print("  fell through the mesh: %d of %d (%d rolled off its edge)" % (fell, len(ids), rolled_off))

    ok = True
    if fell:
        print("FAIL: %d bodies passed through the static mesh" % fell)
        ok = False
    #   Every body should be resting near the surface it landed on, not floating.
    above = np.array([ys[i] - terrain_height(pos[b, 0], pos[b, 2]) for i, b in enumerate(ids) if over[i]])
    if above.max() > 2.0:
        print("FAIL: a body is floating %.2f m above the terrain" % above.max())
        ok = False
    print("  clearance above the surface %.2f .. %.2f m (0.4 is a resting body)"
          % (above.min(), above.max()))
    if groups["sdf"]:
        ok &= check_sdf_objects(world, groups, scale, dim_x, dim_z)
    if ok:
        print("OK: %d bodies settled on a %d-triangle static mesh." % (len(ids) + len(groups["sdf"]), ntri))
    #   The line the benchmark dashboard reads (dashboard/scenarios.json).
    print("%d steps in %.2f s (%.3f ms/step)" % (steps - 1, seconds, ms), flush=True)
    return ok


def check_sdf_objects(world, groups, scale, dim_x=1, dim_z=1):
    """The SDF objects over the mesh rest on it: none of their surface (their render mesh's vertices, posed) more than
    the collider's skin below the terrain, and none floating."""
    from sdf_dcd import rotate
    pos = np.asarray(world.get_positions()).reshape(-1, 3)
    orn = np.asarray(world.get_orientations()).reshape(-1, 4)
    deepest, highest, over = np.inf, -np.inf, 0
    for obj in groups["sdf_objects"]:
        b = obj.body
        if abs(pos[b, 0]) > TERRAIN_SIZE * dim_x * scale / 2 - scale or abs(pos[b, 2]) > TERRAIN_SIZE * dim_z * scale / 2 - scale:
            continue                                               # (rolled off the terrain's edge)
        over += 1
        points = np.array([rotate(orn[b], v) for v in (obj.data["vertices"] - obj.centre) * obj.size]) + pos[b]
        clearance = points[:, 1] - terrain_height(points[:, 0] / scale, points[:, 2] / scale) * scale
        deepest = min(deepest, float(clearance.min()))
        highest = max(highest, float(clearance.min()))
    print("  %d SDF %ss over the mesh: their lowest points %.3f .. %.3f above the terrain (SDF-DCD against its %s)"
          % (over, groups["sdf_objects"][0].model, deepest, highest, "triangles"))
    ok = True
    if over and deepest < -0.1 * scale:
        print("FAIL: an SDF object went %.3f into the static mesh" % -deepest)
        ok = False
    if over and highest > 0.5 * scale:
        print("FAIL: an SDF object is floating %.2f above the static mesh" % highest)
        ok = False
    return ok


def scaling(scale=1.0):
    """Triangle count against build time and step time, at a fixed body count."""
    print("  triangles   build s   step ms   contacts   fell through")
    ok = True
    for n in (33, 65, 129, 201, 301):
        t0 = time.perf_counter()
        world, groups, (verts, idx), ymin = build_scene(n, 600, scale=scale)
        build = time.perf_counter() - t0
        for _ in range(240):
            world.step(1.0 / 240.0)
        t1 = time.perf_counter()
        for _ in range(240):
            world.step(1.0 / 240.0)
        ms = (time.perf_counter() - t1) / 240 * 1e3
        ids = groups["sphere"] + groups["box"]
        pos = np.array(world.get_positions()).reshape(-1, 3)[ids]
        over = np.all(np.abs(pos[:, [0, 2]]) < TERRAIN_SIZE / 2, axis=1)  # see check()
        fell = int(((pos[:, 1] < ymin - 1.0) & over).sum())
        ok = ok and fell == 0
        print("  %9d   %7.2f   %7.3f   %8d   %d"
              % (len(idx) // 3, build, ms, world.num_contacts, fell))
    return ok


def bug(scale=1.0):
    """Regression test: unrelated contacts elsewhere must not cost a mesh its contacts.

    Two groups that never touch each other: sixteen boxes resting on the static
    mesh, and a tall pile dropped on a solid platform 22 m away. The pile used to
    cost the first group every one of its mesh contacts, after which all sixteen
    fell through. Both groups must now be unaffected by each other.
    """
    layout = mmp.struct_layout["MMP_Contact4"]
    stride = layout["size"] // 4
    npoints = layout["worldNormalOnB"] // 4 + 3
    lane_a = layout["bodyAPtrAndSignBit"] // 4
    lane_b = layout["bodyBPtrAndSignBit"] // 4

    def run(far_layers):
        n = 33
        xs = np.linspace(-TERRAIN_SIZE / 2, TERRAIN_SIZE / 2, n)
        X, Z = np.meshgrid(xs, xs, indexing="ij")
        V = np.stack([X, np.zeros_like(X), Z], axis=-1).reshape(-1, 3)
        a = np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]
        idx = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], axis=-1).reshape(-1)

        world = mmp.World(max_bodies=400, max_mesh_vertices=len(V) + 16,
                         max_mesh_triangles=len(idx) // 3 + 16)
        demo_scale.configure_world(world, scale)
        world.set_gravity([0.0, -9.8, 0.0])
        world.set_angular_damping(1.0)
        world.add_body(0.0, demo_scale.lengths([0, 0, 0], scale), [0, 0, 0, 1],
                       world.register_concave_mesh_shape(demo_scale.lengths(V.flatten().tolist(), scale), idx.tolist(), identify_edges=IDENTIFY_EDGES))
        world.add_body(0.0, demo_scale.lengths([22, 0.5, 0], scale), [0, 0, 0, 1], world.register_box_shape((6) * scale, (0.5) * scale, (6) * scale))

        h = 0.4
        box = world.register_box_shape((h) * scale, (h) * scale, (h) * scale)
        on_mesh = [world.add_body(1.0, demo_scale.lengths([c * 1.4 - 2.8, h + 0.002, r * 1.4 - 2.8], scale), [0, 0, 0, 1], box)
                   for r in range(4) for c in range(4)]
        for l in range(far_layers):
            for r in range(4):
                for c in range(4):
                    world.add_body(1.0, demo_scale.lengths([22 + c * 1.4 - 2.8, 1.0 + h + 0.002 + l * (2 * h + 0.2),
                                         r * 1.4 - 2.8], scale), [0, 0, 0, 1], box)
        world.finalize()
        announce_solver(world)

        rows = []
        for step in range(421):
            world.step(1.0 / 240.0)
            if step % 60:
                continue
            nc = world.num_contacts
            raw = (np.frombuffer(mmp.download_device(world.contacts_ptr, nc * layout["size"]),
                                 dtype=np.float32).reshape(nc, stride)
                   if nc else np.zeros((0, stride), np.float32))
            as_int = raw.view(np.int32)
            live = raw[:, npoints] > 0
            vs_mesh = live & ((np.abs(as_int[:, lane_a]) == 0) | (np.abs(as_int[:, lane_b]) == 0))
            ys = np.array(world.get_positions()).reshape(-1, 3)[on_mesh, 1]
            rows.append((step, nc, int(vs_mesh.sum()), int((ys < 0).sum())))
        return rows

    ok = True
    for far, label in ((0, "16 boxes on the mesh, nothing else"),
                       (7, "the same 16, plus 112 boxes on a platform 22 m away")):
        print(label)
        print("   step   total   vs-mesh   of the 16, below y=0")
        rows = run(far)
        for step, nc, m, below in rows:
            print("   %4d %7d %9d %21d" % (step, nc, m, below))
        if rows[-1][2] == 0 or rows[-1][3] != 0:
            print("FAIL: the 16 lost their mesh contacts (%d left) and %d fell through - "
                  "the concave contact-capacity bug is back" % (rows[-1][2], rows[-1][3]))
            ok = False
    if ok:
        print("OK: the distant pile no longer costs them their mesh contacts.")
    return ok


def leak(scale=1.0):
    """The stacking limitation, measured rather than asserted."""
    def run(layers, nb=1000, hz=240, secs=4):
        n = 33
        xs = np.linspace(-30.0, 30.0, n)
        X, Z = np.meshgrid(xs, xs, indexing="ij")
        V = np.stack([X, np.zeros_like(X), Z], axis=-1).reshape(-1, 3)
        a = np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]
        idx = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], axis=-1).reshape(-1)
        world = mmp.World(max_bodies=nb + 40, max_mesh_vertices=len(V) + 16,
                         max_mesh_triangles=len(idx) // 3 + 16)
        demo_scale.configure_world(world, scale)
        world.set_gravity([0.0, -9.8, 0.0])
        world.set_angular_damping(1.0)
        world.add_body(0.0, demo_scale.lengths([0, 0, 0], scale), [0, 0, 0, 1],
                       world.register_concave_mesh_shape(demo_scale.lengths(V.flatten().tolist(), scale), idx.tolist(), identify_edges=IDENTIFY_EDGES))
        box = world.register_box_shape((0.4) * scale, (0.4) * scale, (0.4) * scale)
        side = int(math.ceil(math.sqrt(nb / layers)))
        ids = []
        for k in range(nb):
            layer = k // (side * side)
            r, c = (k % (side * side)) // side, (k % (side * side)) % side
            ids.append(world.add_body(1.0, demo_scale.lengths([c * 1.4 - side * 0.7, 1.0 + layer, r * 1.4 - side * 0.7], scale),
                                      [0, 0, 0, 1], box))
        world.finalize()
        announce_solver(world)
        for _ in range(hz * secs):
            world.step(1.0 / hz)
        ys = np.array(world.get_positions()).reshape(-1, 3)[ids, 1]
        return int((ys < -1.0).sum())

    print("1000 boxes on a flat static mesh, 4 s (all of these used to leak above 2 layers):")
    ok = True
    for layers in (1, 2, 4, 7):
        fell = run(layers)
        print("  %d layer%s  %4d of 1000 fell through" % (layers, " " if layers == 1 else "s", fell))
        if fell:
            ok = False
    print("OK: stacks stay on the mesh." if ok else
          "FAIL: boxes are falling through again - see the note on newContactReductionKernel")
    return ok


# --- viewer ------------------------------------------------------------------

def composite_links(groups, scale):
    """Render instances for the children of the composites: (kind, body, local position) rows, boxes
    first and then spheres, the order the viewer registers them in. A child is drawn as a plain box or
    sphere instance and follows its body on the GPU (World.set_render_links), so a composite needs no mesh."""
    rows = []
    for kind in ("box", "sphere"):
        for name, children in COMPOSITES.items():
            for body in groups.get(name, []):
                for child, offset in children:
                    if child == kind:
                        rows.append((kind, name, body, [v * scale for v in offset]))
    return rows


def run_viewer(args, profiler=None):
    profiler = profiler or profiling.Profiler(False, "")
    from example_viewer import tiny_viewer
    p = tiny_viewer()

    import shapes  # the mesh/sphere geometry helpers

    if args.stack:
        world, groups, (verts, idx), _ = build_stack_scene(
            columns=args.stack_columns, layers=args.stack, gap=args.stack_gap,
            flat=True, solid_ground=args.solid_ground, scale=args.scale)
        groups.setdefault("sphere", [])
    else:
        world, groups, (verts, idx), _ = build_scene(args.resolution, args.bodies, dim_x=args.dim_x,
                                                     dim_z=args.dim_y, scale=args.scale, composites=args.composites,
                                                     sdf=args.sdf, sdf_count=args.sdf_count, sdf_size=args.sdf_size)
    groups.setdefault("sdf", [])
    groups.setdefault("sdf_objects", [])
    step = sdf_stepper(world, groups, args.scale)

    #   Instances: one per body that is drawn as itself, one per composite child (the composites' own bodies
    #   have no instance), so the capacity is not the body count.
    links = composite_links(groups, args.scale)
    n_plain = 1 + len(groups["box"]) + len(groups["sphere"]) + len(groups["sdf"])
    closeup = getattr(args, "closeup", False) and not args.stack
    focus_x = (args.dim_x // 2 - (args.dim_x - 1) / 2.0) * TERRAIN_SIZE if closeup else 0.0
    focus_z = (args.dim_y // 2 - (args.dim_y - 1) / 2.0) * TERRAIN_SIZE if closeup else 0.0
    if closeup and not newton_viewer.enabled(args):
        from scene_shadows import create_app
        app = create_app(p, 'Metamorphysics - static triangle mesh terrain',
                         maxNumObjectCapacity=n_plain + len(links) + 16,
                         shadow_center=(focus_x * args.scale, 0.0, focus_z * args.scale),
                         shadow_extent=35.0 * args.scale,
                         **viewer_options.window_kwargs(args))
    else:
        app = newton_viewer.create_app(args, p, 'Metamorphysics - static triangle mesh terrain',
            maxNumObjectCapacity=n_plain + len(links) + 16,
            **viewer_options.window_kwargs(args))
        app.renderer.init()
    if not app.set_vsync(bool(args.vsync)):
        raise RuntimeError("The renderer could not set the requested VSYNC mode")
    cam = newton_viewer.create_camera(app, p)
    cam.set_camera_up_axis(1)
    if args.stack:
        yaw, pitch, distance = 35.0, -14.0, 16.0
        cam.set_camera_target_position(0.0, 3.5 * args.scale, 0.0)
    elif closeup:
        yaw, pitch, distance = 40.0, -18.0, 22.0
        cam.set_camera_target_position(focus_x * args.scale, 1.0 * args.scale, focus_z * args.scale)
    else:
        yaw, pitch = 40.0, (-22.0 if max(args.dim_x, args.dim_y) == 1 else -35.0)
        distance = 46.0 * max(args.dim_x, args.dim_y)
        cam.set_camera_target_position(0.0, 0.0, 0.0)
    distance *= args.scale
    cam.set_camera_distance(distance)
    cam.set_camera_pitch(pitch)
    cam.set_camera_yaw(yaw)
    app.renderer.set_camera(cam)
    #   Right-drag pulls a body (a point-to-point constraint to the static mesh, body 0); left-drag
    #   orbits and the wheel zooms.
    picker = None
    if not args.no_picking:
        import picking
        picker = picking.MousePicker(app, world, p, cam, scale=args.scale)
        picker.set_camera_state(yaw, pitch, distance)
        print("Mouse: right-drag to pull a body, " + (newton_viewer.CAMERA_HELP if newton_viewer.enabled(args) else
              "left-drag to orbit, middle-drag to pan, wheel or Ctrl+right-drag to zoom"))

    #   With --solid-ground body 0 is a 400-half box centred at y=-400, so the
    #   mesh geometry is lifted by the same amount to land on its top face and
    #   the control still shows a ground plane.
    render_verts = verts.copy()
    if args.stack and args.solid_ground:
        render_verts[:, 1] += 400.0 * args.scale
    mv, mi = shapes.mesh_render_data(render_verts, idx, shared=True)
    mesh_gfx = app.renderer.register_shape(mv, mi, -1, True)
    app.renderer.register_graphics_instances(
        mesh_gfx, [p.TinyVector3f(0, 0, 0)], [p.TinyQuaternionf(0, 0, 0, 1)],
        [p.TinyVector3f(0.40, 0.45, 0.40)], [p.TinyVector3f(1, 1, 1)], 1.0, True)

    #   The renderer orders instances by shape, in the order the shapes are registered: mesh,
    #   boxes, spheres - the body order (build_scene), so the GPU sync below maps them 1:1.
    cube_gfx = app.register_cube_shape(1.0, 1.0, 1.0, -1, 4.0)
    sv, si = shapes.sphere_render_data()
    sphere_gfx = app.renderer.register_shape(sv, si, -1, False)

    pos, orn = world.get_positions(), world.get_orientations()
    #   Bodies were created interleaved, so register instances in body order or the
    #   1:1 instance/body mapping the GPU sync relies on breaks.
    for name, gfx, colour in (("box", cube_gfx, (0.30, 0.65, 0.95)),
                              ("sphere", sphere_gfx, (0.95, 0.75, 0.25))):
        ps, qs, cs, ss = [], [], [], []
        for b in groups[name]:
            ps.append(p.TinyVector3f(pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]))
            qs.append(p.TinyQuaternionf(orn[b * 4], orn[b * 4 + 1], orn[b * 4 + 2], orn[b * 4 + 3]))
            cs.append(p.TinyVector3f(*colour))
            ss.append(p.TinyVector3f(*([0.4 * args.scale] * 3)))
        app.renderer.register_graphics_instances(gfx, ps, qs, cs, ss, 1.0, True)
    #   The SDF objects: their render meshes, one shape a model, after the spheres (their bodies follow them).
    sdf_gfx = {}
    for obj in groups["sdf_objects"]:
        if obj.model not in sdf_gfx:
            sdf_gfx[obj.model] = app.renderer.register_shape(*obj.render_mesh(), -1, False)
        app.renderer.register_graphics_instance(sdf_gfx[obj.model], p.TinyVector3f(*pos[obj.body * 3:obj.body * 3 + 3]),
                                                p.TinyQuaternionf(*orn[obj.body * 4:obj.body * 4 + 4]),
                                                p.TinyVector3f(*obj.colour), p.TinyVector3f(*([obj.size] * 3)), 1.0, True)
    #   Composites are not drawn as bodies: each child is an instance of its own, a plain box or sphere
    #   registered after the bodies' shapes (so the instances after body n_plain are the children), and
    #   moved by a CUDA kernel from the body's transform and the child's local offset.
    if links:
        child_cube_gfx = app.register_cube_shape(1.0, 1.0, 1.0, -1, 4.0)
        child_sphere_gfx = app.renderer.register_shape(sv, si, -1, False)
        colours = {"box3": (0.35, 0.85, 0.45), "boxsphere": (0.90, 0.40, 0.40)}
        for kind, gfx in (("box", child_cube_gfx), ("sphere", child_sphere_gfx)):
            rows = [r for r in links if r[0] == kind]
            ps = [p.TinyVector3f(pos[r[2] * 3], pos[r[2] * 3 + 1], pos[r[2] * 3 + 2]) for r in rows]
            qs = [p.TinyQuaternionf(orn[r[2] * 4], orn[r[2] * 4 + 1], orn[r[2] * 4 + 2], orn[r[2] * 4 + 3]) for r in rows]
            cs = [p.TinyVector3f(*colours[r[1]]) for r in rows]
            ss = [p.TinyVector3f(*([0.4 * args.scale] * 3)) for _ in rows]
            app.renderer.register_graphics_instances(gfx, ps, qs, cs, ss, 1.0, True)
        world.set_render_links([r[2] for r in links], [r[3] for r in links], [[0.0, 0.0, 0.0, 1.0]] * len(links))
    app.renderer.write_transforms()

    #   The stack scene interleaves nothing either (boxes only), so instance i is body i.
    assert [0] + groups["box"] + groups["sphere"] + groups["sdf"] == list(range(n_plain))
    assert app.renderer.get_total_num_instances() == n_plain + len(links)

    dt = 1.0 / 60.0 / args.substeps
    step(dt)                            # builds buffers and kernels: not timed
    world.synchronize()
    frame, steps, step_seconds = 0, 0, 0.0
    #   (SdfStep is made for one World on one device: no moves with SDF objects)
    mover = None if groups["sdf"] else viewer_sync.Mover(world, args, app=app,
                                                         title='Metamorphysics - static triangle mesh terrain')
    with video_capture.recording(args, 60.0) as video:
        while (not app.window.requested_exit()) and not video.finished:
            if mover:
                mover.update()
            if picker:
                picker.update()
            t0 = time.perf_counter()
            for _ in range(args.substeps):
                step(dt)
            world.synchronize()
            step_seconds += time.perf_counter() - t0
            steps += args.substeps

            #   Transforms go from the simulation to the renderer on the GPU, no copy to the host - on the CPU
            #   (or another GPU) through host arrays: viewer_sync, whatever device the world is on now.
            viewer_sync.draw(app, world, num_bodies=n_plain, links=n_plain)
            if args.orbit:
                yaw = (picker._yaw if picker else yaw) + args.orbit / 60.0
                cam.set_camera_yaw(yaw)
                app.renderer.set_camera(cam)
                if picker:
                    picker.set_camera_state(yaw, picker._pitch, picker._distance)
            if args.capture and (frame + 1) % int(args.capture[1]) == 0:
                os.makedirs(args.capture[0], exist_ok=True)
                app.dump_next_frame_to_png(os.path.join(args.capture[0], "frame_%05d.png" % (frame + 1)))

            demo_scale.update_camera(app, 1, args.scale)
            app.renderer.render_scene()
            video.capture()
            app.swap_buffer()

            frame += 1
            profiler.frame()
            if args.screenshot and frame == args.screenshot_frame:
                app.dump_next_frame_to_png(args.screenshot)
                app.renderer.render_scene()
                app.swap_buffer()
                print("wrote", args.screenshot)
                break
            if args.steps >= 0 and frame >= args.steps:
                break
    print("%d steps in %.2f s (%.3f ms/step)" % (steps, step_seconds, step_seconds / max(steps, 1) * 1e3),
          flush=True)
    profiler.report()
    if picker:
        picker.release()
        #   pytinyopengl3's mouse callbacks crash in static destructors after Py_Finalize (see picking.py).
        picking.exit_now()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    vsync_options = ap.add_mutually_exclusive_group()
    vsync_options.add_argument("--vsync", dest="vsync", action="store_true", default=False,
                               help="Enable display synchronization (default: off)")
    vsync_options.add_argument("--no-vsync", dest="vsync", action="store_false",
                               help="Disable display synchronization")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-identify-edges", action="store_true",
                    help="register the mesh without edge flags (identify_edges=False), to compare with the "
                         "default: hulls then catch on the flat seams between triangles")
    ap.add_argument("--scaling", action="store_true", help="triangle-count scaling table")
    ap.add_argument("--leak", action="store_true",
                    help="regression test: box stacks of 1/2/4/7 layers on a flat mesh")
    ap.add_argument("--bug", action="store_true",
                    help="regression test for the concave contact-capacity bug: "
                         "unrelated contacts elsewhere must not destroy mesh contacts")
    ap.add_argument("--stack", type=int, metavar="LAYERS", default=0,
                    help="render a box stack of LAYERS layers on a flat static mesh - "
                         "the case that leaks. Try --stack 7")
    ap.add_argument("--stack-columns", type=int, default=4)
    ap.add_argument("--stack-gap", type=float, default=0.2,
                    help="vertical gap between layers at t=0; each layer drops onto the "
                         "one below, so this sets how hard the pile lands. 0 for a "
                         "stack that starts already touching")
    ap.add_argument("--solid-ground", action="store_true",
                    help="control: the same stack on a solid box ground instead of a mesh")
    ap.add_argument("--resolution", type=int, default=65, help="heightfield grid size of one tile")
    ap.add_argument("--bodies", type=int, default=600, help="bodies per tile")
    ap.add_argument("--sdf", choices=("bunny", "cow", "chair", "gear", "torus", "sphere", "cone", "wheel", "spikes"),
                    help="SDF objects too (a model of assets/sdf_dcd), collided with the mesh by SDF-DCD (SdfCollider "
                         "register_world_mesh) and stepped by SdfStep's mixed step")
    ap.add_argument("--sdf-count", type=int, default=25, help="SDF objects per tile (default 25)")
    ap.add_argument("--sdf-size", type=float, default=1.5, help="their size, the model's longest side (default 1.5)")
    ap.add_argument("--composites", type=int, default=20, metavar="N",
                    help="per tile, N 3-box and N box+sphere compound bodies (viewer only)")
    ap.add_argument("dim_x", nargs="?", type=int, default=1, metavar="DIM_X",
                    help="tiles along X (default 1): one world of dim_x x dim_y copies of the %g m terrain (one "
                         "continuous mesh) and --bodies bodies on each, for large single-world scenes" % TERRAIN_SIZE)
    ap.add_argument("dim_y", nargs="?", type=int, default=1, metavar="DIM_Y",
                    help="tiles along Z (default 1; Y is up)")
    ap.add_argument("--orbit", type=float, default=0.0, metavar="DEG_PER_SEC", help="rotate the camera slowly")
    ap.add_argument("--closeup", action="store_true",
                    help="frame a central terrain tile up close even on a multi-tile grid")
    ap.add_argument("--no-picking", action="store_true", help="no mouse picking (right-drag pulls a body)")
    ap.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                    help="write every EVERY-th frame to DIR/frame_N.png")
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--steps", type=int, default=-1,
                    help="viewer: frames to run (default -1: until the window is closed); --check: steps (default 1200)")
    ap.add_argument("--screenshot", metavar="PNG")
    ap.add_argument("--screenshot-frame", type=int, default=150)
    ap.add_argument("--profile", action="store_true",
                    help=profiling.PROFILE_HELP + " (the viewer and --check; not --scaling/--bug/--leak)")
    profiling.add_tables_argument(ap)
    video_capture.add_arguments(ap)
    multigpu.add_arguments(ap)
    viewer_options.add_arguments(ap)
    viewer_sync.add_arguments(ap)
    newton_viewer.add_arguments(ap)
    demo_scale.add_arguments(ap)
    args = ap.parse_args()
    multigpu.configure(args, single="drives an SDF collider itself (SdfStep)" if args.sdf else None)
    if args.sdf and (args.sdf_count < 1 or not math.isfinite(args.sdf_size) or args.sdf_size <= 0):
        ap.error("--sdf-count must be at least 1 and --sdf-size positive")
    if args.sdf and (args.stack or args.move_at):
        ap.error("--sdf drops SDF objects on the terrain, on one device: not with --stack or --move-at")
    video_capture.validate(args, ap, viewer=not (args.check or args.scaling or args.bug or args.leak))
    if args.dim_x < 1 or args.dim_y < 1:
        ap.error("the tile counts must be at least 1")
    global IDENTIFY_EDGES
    IDENTIFY_EDGES = not args.no_identify_edges
    profiler = profiling.Profiler(args.profile, "terrain.py", unit="step" if args.check else "frame")

    if args.bug:
        sys.exit(0 if bug(args.scale) else 1)
    if args.leak:
        sys.exit(0 if leak(args.scale) else 1)
    if args.scaling:
        sys.exit(0 if scaling(args.scale) else 1)
    if args.check:
        sys.exit(0 if check(args.resolution, args.bodies, steps=args.steps if args.steps >= 0 else 1200, profiler=profiler,
                            dim_x=args.dim_x, dim_z=args.dim_y, scale=args.scale, moves=args.move_at, sdf=args.sdf,
                            sdf_count=args.sdf_count, sdf_size=args.sdf_size) else 1)
    run_viewer(args, profiler)


if __name__ == "__main__":
    main()
