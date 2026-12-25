"""Metamorphysics rigid bodies rendered with pytinyopengl3, synchronised on the GPU.

The simulation runs entirely on the GPU (src/Metamorphysics), and after every step
the world transforms are written straight into the renderer's OpenGL instance
buffer by a CUDA kernel:

    world.step(dt)
    vbo = app.cuda_map_vbo(False)                    # GL buffer -> device pointers
    world.sync_transforms_to_vbo(vbo.positions, vbo.orientations)
    app.cuda_unmap_vbo()

Body state never reaches the CPU. `--cpu-sync` switches to the usual
read-back-and-upload path so the two can be compared.

With `--cpu` the world runs on the CPU engine (World(device="cpu"): the same
kernels built for the host, the module metamorphysics_cpu, built beside the CUDA
module) and the same sync writes host arrays, which go into the renderer's
instance buffer and up to OpenGL; there is no interop to use. Picking works the
same. viewer_sync.draw() picks the path from the device the world is on in each
frame, so the world can move while the window is open: M moves it to the next of
the CPU, GPU 0, GPU 1 and both GPUs (the device shows in the title), and
`--move-at 30:cpu,60:cuda` moves it at those frames, also headless.

`--viewer newton` draws the same scene in Newton's OpenGL viewer instead
(newton_viewer.py): the same kernel writes into its instance arrays, and Newton
copies them into its OpenGL buffers, also GPU to GPU.

`--gpus` picks the GPUs that simulate: `--gpus 1` runs on the second GPU (the
transforms are copied over, peer-to-peer, to the one OpenGL renders on), and `--gpus 0,1` or
`--gpus all` splits the scene in space across them - World(device=[0, 1]), see
the module's world_split.py:

    python render_boxes.py 60 60 60 --gpus all     # 216k boxes on 2 GPUs

The scene is the ExampleBrowser's "OpenCL (experimental) > Box-Box" example: a
ground plane and a num_x * num_y * num_z grid of boxes.

Usage:
    conda activate tds
    pip install ./examples/Metamorphysics/python      # or: uv pip install ...
    python examples/Metamorphysics/python/render_boxes.py

The viewer comes from the Metamorphysics build.
"""

import os
import sys
from pathlib import Path
_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
#   numpy's math library (OpenBLAS) would keep a thread per core spinning between the few small calls made here,
#   taking the cores the CPU backend's kernels run on (set before numpy is imported).
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import demo_scale
import newton_viewer
import viewer_options
import viewer_sync
import video_capture
import argparse
import profiling
import math
import os
import sys
import time


import mmp_backend

try:
    mmp = mmp_backend.load()   # metamorphysics: both engines (or only the CPU engine, where that is all there is)
except ImportError as e:
    sys.exit(
        "Could not import %s (%s). Install it into this interpreter:\n"
        "  pip install ./examples/Metamorphysics/python\n"
        "  (or: uv pip install ./examples/Metamorphysics/python)" % (mmp_backend.module_name(), e)
    )


from example_viewer import tiny_viewer


def __getattr__(name):
    if name == "p":  # older examples share render_boxes.p
        return tiny_viewer()
    raise AttributeError(name)

#   A missing attribute almost always means a stale install rather than a bug:
#   nothing rebuilds the module when C++ or CUDA sources change, so an old
#   binary can stay in use indefinitely. Say so plainly instead of failing
#   with AttributeError halfway through a run.
_REQUIRED = ("profile_start", "struct_layout", "device_count")
#   The world on the CPU engine (--cpu: World(device="cpu")): kernels on the host - so no CUDA/OpenGL interop either.
CPU_BACKEND = mmp_backend.wants_cpu() or getattr(mmp, "backend", "cuda") == "cpu"
_missing = [_n for _n in _REQUIRED if not hasattr(mmp, _n)]
if not hasattr(mmp.World, "set_solver"):
    _missing.append("World.set_solver")
import module_check
module_check.warn_if_stale(mmp)
if _missing:
    sys.exit(
        "metamorphysics is out of date - it is missing: %s\n"
        "  imported from %s\n"
        "Rebuild it:\n"
        "  %s"
        % (", ".join(_missing), mmp.__file__, module_check.rebuild_command(mmp))
    )


#   Boxes: half extent 1, laid out on the Box-Box example's 2.2 / 2.0 grid.
BOX_HALF = 1.0


def ground_half_extent(args):
    """Half extent of the static ground cube.

    A cube rather than a thin slab, and sized generously relative to the grid,
    because a tall stack does not stay put: a 50x50x50 pile spreads to roughly
    +/-240 as it collapses. With a ground that is too small in x/z the outer
    boxes walk off the edge, and with one that is too thin they can end up
    underneath it and get ejected upward - which looks exactly like the
    simulation exploding, at around step 2000, when in fact the physics is fine
    and the scene is simply too small. The C++ examples use a fixed 400 for the
    same reason; this scales with the grid so bigger runs stay safe too.
    """
    span = max(args.num_x, args.num_z) * 2.2
    return max(400.0, 5.0 * span) * demo_scale.factor(args)


#   Measured, not derived: the renderer's projection is not readable before the first
#   frame. A sphere of radius R around the scene fills about half of the window height
#   at distance 2.1 * R.
FRAME_DISTANCE_PER_RADIUS = 2.1


def camera_framing(args):
    """(target, distance) that frames the whole box grid, whatever its size."""
    wx = (args.num_x - 1) * 2.2 + 2.0 * BOX_HALF + 1.0
    wz = (args.num_z - 1) * 2.2 + 2.0 * BOX_HALF + 1.0
    h = args.num_y * 2.0
    radius = 0.5 * math.sqrt(wx * wx + wz * wz + h * h)
    s = demo_scale.factor(args)
    return tuple(v*s for v in (0.5 * wx, 0.5 * h, 0.5 * wz)), s*max(8.0, FRAME_DISTANCE_PER_RADIUS * radius)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    vsync_options = ap.add_mutually_exclusive_group()
    vsync_options.add_argument("--vsync", dest="vsync", action="store_true", default=False,
                               help="Enable display synchronization (default: off)")
    vsync_options.add_argument("--no-vsync", dest="vsync", action="store_false",
                               help="Disable display synchronization")
    ap.add_argument("num_x", nargs="?", type=int, default=40)
    ap.add_argument("--gpus", default="0",
                    help="GPUs to simulate on: '0' (default), '1', '0,1' or 'all'. More than one splits the "
                         "scene along x, one slab per GPU (World(device=[0, 1]), the module's world_split.py). "
                         "OpenGL renders on GPU 0")
    ap.add_argument("--broadphase", choices=["auto", "sap", "lbvh", "dbvh"], default="auto",
                    help="auto (default): DBVH on CPU, LBVH on CUDA; explicit choices override it")
    ap.add_argument("--batch-cell-size", type=demo_scale.positive_scale, default=None, metavar="LENGTH",
                    help="solver cell width before --scale (auto: 12 for >=500k boxes, 6 otherwise)")
    ap.add_argument("--no-p2p", action="store_true",
                    help="--gpus with several GPUs: do not enable peer-to-peer (NVLink / PCIe) copies between them; "
                         "seam bands then travel through the host (default: use them where the hardware allows)")
    ap.add_argument("--solver", choices=("pgs", "dvi", "primal_newton"), default="pgs")
    ap.add_argument("--solver-grid", type=int, nargs=3, metavar=("X", "Y", "Z"), default=(32, 16, 32),
                    help="spatial solver grid: powers of two >=2, product <=65536 (default 32 16 32)")
    ap.add_argument("--headless", action="store_true", help="benchmark physics without a window (default 240 steps)")
    ap.add_argument("--warmup", type=int, default=20, help="headless benchmark warmup frames (default 20)")
    ap.add_argument("--halo", type=float, default=4.0 * BOX_HALF + 1.0,
                    help="multi-GPU: depth of the band copied on each side of a cut (default 5: two boxes deep)")
    ap.add_argument("num_y", nargs="?", type=int, default=40)
    ap.add_argument("num_z", nargs="?", type=int, default=40)
    ap.add_argument("--steps", type=int, default=-1,
                    help="stop after N steps (default -1: until the window is closed)")
    ap.add_argument("--cpu", action="store_true",
                    help="simulate on the CPU: World(device='cpu'), the CPU engine")
    ap.add_argument("--cpu-sync", action="store_true",
                    help="read transforms back to the CPU and upload them, instead of "
                         "the GPU path; for comparison")
    demo_scale.add_pgs_arguments(ap)
    ap.add_argument("--inertia", choices=["auto", "aabb", "box"], default="auto",
                    help="'aabb' uses AABB-based inertia; 'box' / 'auto' use the shape's exact inertia.")
    ap.add_argument("--batching", choices=["parallel", "serial", "legacy"],
                    default="serial" if CPU_BACKEND else "parallel",
                    help="constraint batching kernel (default parallel; serial on the CPU backend, where it is "
                         "faster: a thread per cell instead of a block whose threads wait for each other)")
    ap.add_argument("--no-determinism-sort", action="store_true",
                    help="skip the solver's contact sort")
    ap.add_argument("--sim-fps", type=float, default=60.0,
                    help="frame rate the timestep comes from: dt = 1/sim_fps/substeps "
                         "(default 60)")
    ap.add_argument("--substeps", type=int, default=1,
                    help="simulation steps per rendered frame. Costs a full pipeline "
                         "run each, but a smaller step is the most effective way to "
                         "stiffen contacts and friction")
    ap.add_argument("--profile", action="store_true",
                    help="time each stage and kernel and print a breakdown on exit. "
                         "Adds a GPU sync around every zone, so the reported "
                         "step+sync time goes up while it is on")
    profiling.add_tables_argument(ap)
    ap.add_argument("--no-picking", action="store_true",
                    help="disable mouse picking; left-drag then does nothing")
    ap.add_argument("--screenshot", metavar="PNG",
                    help="dump the last frame to this file and exit; with --steps it lands "
                         "on step N, so it can show a settled stack. Useful for checking the "
                         "sync without watching the window")
    ap.add_argument("--orbit", type=float, default=0.0, metavar="DEG_PER_SEC",
                    help="slowly rotate the camera around the scene, in degrees per simulated "
                         "second (try 15), for videos and --capture")
    ap.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                    help="while running, write every EVERY-th frame to DIR/frame_NNNN.png "
                         "(the performance dashboard assembles them into an animated PNG)")
    video_capture.add_arguments(ap)
    viewer_options.add_arguments(ap)
    viewer_sync.add_arguments(ap)
    newton_viewer.add_arguments(ap)
    demo_scale.add_arguments(ap)
    args = ap.parse_args()
    video_capture.validate(args, ap, viewer=not args.headless)
    if min(args.num_x, args.num_y, args.num_z, args.substeps) < 1:
        ap.error("dimensions and substeps must be positive")
    if args.warmup < 0 or args.steps < -1 or not math.isfinite(args.sim_fps) or args.sim_fps <= 0:
        ap.error("warmup must be nonnegative, steps >=-1, and sim-fps finite and positive")
    if any(v < 2 or v & (v-1) for v in args.solver_grid) or math.prod(args.solver_grid) > 65536:
        ap.error("solver-grid dimensions must be powers of two >=2, with at most 65536 cells")
    demo_scale.validate_pgs(args, ap)
    if args.headless and (args.screenshot or args.capture):
        ap.error("screenshots and capture require a viewer")
    count = args.num_x * args.num_y * args.num_z
    if args.broadphase == "auto":
        args.broadphase = "dbvh" if (CPU_BACKEND or args.cpu) else "lbvh"
    if args.batch_cell_size is None:
        args.batch_cell_size = 12.0 if count >= 500000 else 6.0
    if args.batch_cell_size < 2 * math.sqrt(3) * BOX_HALF:
        ap.error("batch-cell-size must cover the rotating box diagonal (at least sqrt(12))")
    return args


def configure_world(world, args):
    demo_scale.configure_world(world, demo_scale.factor(args), args.batch_cell_size)
    world.set_solver(args.solver)
    world.set_solver_grid_dimensions(list(args.solver_grid))
    world.set_gravity([0.0, -9.8, 0.0])
    world.set_batching_mode(args.batching)
    world.set_sort_contacts_for_determinism(not args.no_determinism_sort)
    demo_scale.configure_pgs(world, args)
    #   'auto' is the pipeline's default: the shape's own inertia.
    world.set_inertia_model({"auto": "auto", "aabb": "aabb", "box": "shape"}[args.inertia])


def build_world(args, device=None):
    """Creates the Box-Box scene on device (World's: None, 'cpu', a CUDA device, or several, which split the scene
    along x). Body 0 is the ground, bodies 1..N the boxes."""
    num_boxes = args.num_x * args.num_y * args.num_z

    if device is None and CPU_BACKEND:
        device = "cpu"
    world = mmp.World(max_bodies=num_boxes + 1, broadphase=args.broadphase, device=device,
                      halo=args.halo * demo_scale.factor(args), peer_to_peer=not args.no_p2p, report=True)
    configure_world(world, args)

    no_rotation = [0.0, 0.0, 0.0, 1.0]

    #   Registered first, so it is body 0 - the index the solver treats as static.
    gh = ground_half_extent(args)
    ground_shape = world.register_box_shape(gh, gh, gh)
    world.add_body(0.0, [0.0, -gh, 0.0], no_rotation, ground_shape)

    # Bulk registration avoids one Python/native call and several Python objects
    # per body. Preserve the original i,j,k order for picking and rendering.
    import numpy as np
    scale = demo_scale.factor(args)
    box_shape = world.register_box_shape(*([BOX_HALF * scale] * 3))
    i, j, k = np.indices((args.num_x, args.num_y, args.num_z)).reshape(3, -1)
    offset = (j + 1) & 1
    positions = np.column_stack((offset + i*2.2, 1.0 + j*2.0, offset + k*2.2)) * scale
    orientations = np.zeros((num_boxes, 4), dtype=np.float32)
    orientations[:, 3] = 1
    world.add_bodies(np.ones(num_boxes, np.float32), positions, orientations,
                     np.full(num_boxes, box_shape, np.int32),
                     np.full(num_boxes, math.sqrt(.7), np.float32))

    world.finalize()
    return world, num_boxes


def build_renderer(args, world, num_boxes, layout=None):
    p = tiny_viewer()
    """One cube shape, one instance per body, registered in body order.

    Instance i therefore corresponds to body i, which is what lets the sync
    kernel write straight into the instance buffer with no indirection.
    """
    #   Which body each instance shows: body i by default.
    layout = range(num_boxes + 1) if layout is None else [int(g) for g in layout]
    title = build_renderer.title = 'Metamorphysics - Box-Box, %d bodies' % world.num_bodies
    app = newton_viewer.create_app(args, p, title, maxNumObjectCapacity=len(layout) + 16,
        **viewer_options.window_kwargs(args))
    if not app.set_vsync(bool(args.vsync)):
        raise RuntimeError("The renderer could not set the requested VSYNC mode")
    app.renderer.init()

    cam = newton_viewer.create_camera(app, p)
    cam.set_camera_up_axis(1)  # y up, matching the physics
    target, distance = camera_framing(args)
    cam.set_camera_distance(distance)
    cam.set_camera_pitch(-25)
    cam.set_camera_yaw(35)
    cam.set_camera_target_position(*target)
    app.renderer.set_camera(cam)
    build_renderer.camera = cam
    build_renderer.camera_state = (35.0, -25.0, distance)

    #   A single unit cube; per-instance scaling gives the ground and the boxes
    #   their sizes, so every instance shares one shape and instance indices stay
    #   contiguous and in registration order.
    shape = app.register_cube_shape(1.0, 1.0, 1.0, -1, 4.0)

    # Every pose is overwritten by CUDA before the first rendered frame.
    # Reuse the constant Python vectors instead of allocating millions of them.
    positions = [p.TinyVector3f(0, 0, 0)] * len(layout)
    orientations = [p.TinyQuaternionf(0, 0, 0, 1)] * len(layout)
    gh = ground_half_extent(args)
    ground_size = p.TinyVector3f(gh, gh, gh)
    box_size = p.TinyVector3f(*([BOX_HALF * demo_scale.factor(args)] * 3))
    ground_colour = p.TinyVector3f(0.35, 0.35, 0.40)
    palette = [p.TinyVector3f(0.9, 0.3, 0.3), p.TinyVector3f(0.3, 0.9, 0.3),
               p.TinyVector3f(0.3, 0.7, 0.9), p.TinyVector3f(0.9, 0.85, 0.3)]
    colors = [palette[g & 3] if g else ground_colour for g in layout]
    scalings = [box_size if g else ground_size for g in layout]

    app.renderer.register_graphics_instances(shape, positions, orientations, colors, scalings, 1.0, True)
    app.renderer.write_transforms()

    assert app.renderer.get_total_num_instances() == len(layout), (
        "instance count must match the body layout for the index mapping")
    return app


def sync_gpu(app, world):
    """The world's sync kernel writes the transforms: into the mapped GL buffer (CUDA/OpenGL interop) on the GPU
    OpenGL renders on, else into host arrays that go up from there (viewer_sync.draw: a world on the CPU, or on
    another GPU)."""
    viewer_sync.draw(app, world)


def sync_cpu(app, world):
    """The read-back path: the transforms into host arrays, into the renderer's instance buffer (all at once), and
    up to OpenGL. For comparison with the interop on a GPU (--cpu-sync)."""
    import numpy as np
    pos = np.asarray(world.get_positions(), np.float32).reshape(-1, 3)
    orn = np.asarray(world.get_orientations(), np.float32).reshape(-1, 4)
    ids = getattr(sync_cpu, "ids", None)
    if ids is None or len(ids) != len(pos):
        ids = sync_cpu.ids = np.arange(len(pos), dtype=np.int32)  # instance i shows body i
    app.renderer.write_instance_transforms_to_cpu(ids, pos, orn)
    app.renderer.write_transforms()


def benchmark(args, world):
    import numpy as np
    steps = args.steps if args.steps >= 0 else 240
    dt = 1.0 / args.sim_fps / args.substeps
    mover = viewer_sync.Mover(world, args)
    def advance():
        mover.update()
        for _ in range(args.substeps):
            world.step(dt)
    def synchronize():
        for device_world in getattr(world, "worlds", (world,)):
            device_world.synchronize()
    print(f"{world.num_bodies-1:,} boxes, scale {args.scale:g}, {args.broadphase}, "
          f"cell {args.batch_cell_size * args.scale:g}, grid {tuple(args.solver_grid)}, "
          + (args.solver if args.solver != "pgs" else f"PGS classic, {args.solver_iterations} iterations" if args.pgs_classic
             else f"PGS, {args.solver_substeps} substeps, {args.push_iterations} push, {args.relax_iterations} relax")
          + (", Nesterov" if args.nesterov else ""))
    for _ in range(args.warmup):
        advance()
    synchronize()
    profiler = profiling.Profiler(args.profile, "render_boxes.py headless", unit="frame")
    samples = []
    for _ in range(steps):
        start = time.perf_counter()
        advance()
        synchronize()
        samples.append(1000 * (time.perf_counter() - start))
        profiler.frame()
    profiler.report()
    if samples:
        print(f"{steps} measured frames after {args.warmup} warmup: "
              f"{np.mean(samples):.3f} ms/frame, {1000/np.mean(samples):.2f} physics frames/s; "
              f"median {np.median(samples):.3f}, p95 {np.percentile(samples, 95):.3f} ms")
    pos = np.asarray(world.get_positions()).reshape(-1, 3)[1:]
    if not np.isfinite(pos).all():
        raise RuntimeError("non-finite body positions")
    print(f"box height: min {pos[:,1].min():.3f} max {pos[:,1].max():.3f} "
          f"mean {pos[:,1].mean():.3f}; centres below floor: {(pos[:,1] < 0).sum()}; "
          f"contacts {world.num_contacts}")
    # Compare settling at the same simulated time. Read back velocities outside the timed loop.
    velocity = np.asarray(world.get_linear_velocities(), dtype=float).reshape(-1, 3)[1:]
    if not np.isfinite(velocity).all():
        raise RuntimeError("non-finite box velocities")
    print(f"final RMS box speed: {np.sqrt(np.mean(np.sum(velocity**2, axis=1))):.6f} m/s")


def main():
    args = parse_args()
    import multigpu
    try:
        devices = multigpu.parse_gpus("cpu" if CPU_BACKEND else args.gpus)
    except ValueError as e:
        sys.exit(str(e))
    partitioned = len(devices) > 1   # one scene split along x across the GPUs (World(device=devices))
    if getattr(mmp, "backend", "cuda") == "cpu" and newton_viewer.enabled(args) and not args.headless:
        sys.exit("--viewer newton needs CUDA (its instance arrays are on the GPU); the CPU engine alone draws with "
                 "pytinyopengl3")
    if partitioned and args.cpu_sync:
        sys.exit("--cpu-sync is for the single-GPU path; drop it with --gpus")
    #   (A world on the CPU, or on a GPU OpenGL does not render on, has no interop to the instance buffer: its sync
    #   kernel writes host arrays, or arrays on its GPU that come back - viewer_sync.draw, each frame.)
    world, num_boxes = build_world(args, "cpu" if CPU_BACKEND else devices if partitioned else devices[0])
    p = None if args.headless else tiny_viewer()
    app = None if args.headless else build_renderer(args, world, num_boxes)

    if args.headless:
        benchmark(args, world)
        return

    #   A split scene picks through its SplitWorld, which casts the ray on every
    #   GPU and puts the drag constraint in each world holding the body.
    picker = None
    if not args.no_picking:
        import picking
        picker = picking.MousePicker(app, world, p, build_renderer.camera, scale=args.scale)
        picker.set_camera_state(*build_renderer.camera_state)

    sync = sync_cpu if args.cpu_sync else sync_gpu
    mover = viewer_sync.Mover(world, args, app=app, title=build_renderer.title)
    print("Metamorphysics: %d x %d x %d = %d boxes + ground = %d bodies"
          % (args.num_x, args.num_y, args.num_z, num_boxes, world.num_bodies))
    print("simulating on: %s" % (world.describe() if partitioned else
                                 world.device_name if CPU_BACKEND else "GPU %d (%s)" % (world.device, world.device_name)))
    print("broadphase: %s, cell %.3g, solver grid %s" % (args.broadphase, args.batch_cell_size * args.scale, (world.worlds[0] if partitioned else world).get_solver_grid_dimensions()))
    print("transform sync: %s, batching: %s"
          % ("CPU read-back" if args.cpu_sync else {
              "host": "host arrays -> OpenGL (CPU engine)", "copy": "the world's GPU -> OpenGL's, peer-to-peer (its first frame through the host)",
              "interop": "GPU (CUDA/GL interop)" + (", other GPUs' copied across" if partitioned else "")}[
              viewer_sync.path(world)], args.batching)
          + ("; Newton's viewer" if newton_viewer.enabled(args) else ""))
    if not args.no_picking:
        print("mouse: right-drag to pull a box, " + (newton_viewer.CAMERA_HELP if newton_viewer.enabled(args) else
              "left-drag to orbit, middle-drag to pan, wheel or Ctrl+right-drag to zoom"))
    print("%.0f fps, %d substep%s -> dt = %.6f s"
          % (args.sim_fps, args.substeps, "" if args.substeps == 1 else "s", 1.0 / args.sim_fps / args.substeps))
    print("solver: %s" % (world.worlds[0] if partitioned else world).describe_solver())

    profiler = profiling.Profiler(args.profile, "render_boxes.py", unit="frame")

    if args.substeps < 1:
        sys.exit("--substeps must be at least 1")
    frame_dt = 1.0 / args.sim_fps
    dt = frame_dt / args.substeps
    frame = 0
    step_seconds = 0.0
    started = time.time()

    #   Every device-to-host copy in the CUDA tree goes through MMP_CudaArray, so
    #   this accounts for all of them and shows what the loop actually costs in
    #   read-back. Reset after the first step so one-off setup is excluded.
    counters_reset = False

    orbit_yaw = build_renderer.camera_state[0]
    with video_capture.recording(args, args.sim_fps) as video:
        while (not app.window.requested_exit()) and not video.finished:
            t0 = time.time()
            mover.update()
            if picker is not None:
                with profiler.zone("Picking"):
                    picker.update()
            with profiler.zone("Physics"):
                for _ in range(args.substeps):
                    world.step(dt)
            with profiler.zone("Transform sync"):
                sync(app, world)
            step_seconds += time.time() - t0

            with profiler.zone("Render submission"):
                demo_scale.update_camera(app, 1, args.scale)
                dg = p.DrawGridData()
                dg.upAxis = 1
                app.draw_grid(dg)
                app.renderer.render_scene()
            with profiler.zone("Swap buffers"):
                video.capture()
                app.swap_buffer()

            frame += 1
            if args.orbit:
                orbit_yaw += args.orbit / args.sim_fps
                build_renderer.camera.set_camera_yaw(orbit_yaw)
                app.renderer.set_camera(build_renderer.camera)
                if picker is not None:    # keep a later mouse drag continuing from this view
                    picker.set_camera_state(orbit_yaw, build_renderer.camera_state[1], picker._distance)
            profiler.frame()
            if not counters_reset:
                mmp.reset_readback_counters()
                counters_reset = True
                frame_at_reset = frame

            if args.capture and frame % int(args.capture[1]) == 0:
                os.makedirs(args.capture[0], exist_ok=True)
                app.dump_next_frame_to_png(os.path.join(args.capture[0], "frame_%04d.png" % frame))

            if args.screenshot and frame == (args.steps if args.steps >= 0 else 2):
                app.dump_next_frame_to_png(args.screenshot)
                app.renderer.render_scene()
                app.swap_buffer()
                print("wrote %s" % args.screenshot)
                break
            if args.steps >= 0 and frame >= args.steps:
                break

    wall = time.time() - started
    profiler.report()
    if frame:
        #   Read the counters before the summary below, which itself reads back.
        measured = max(1, frame - frame_at_reset + 1)
        calls = mmp.readback_calls() / measured
        rb_bytes = mmp.readback_bytes() / measured

        print("%d frames in %.2f s (%.2f fps); step+sync %.3f ms/frame"
              % (frame, wall, frame / wall if wall else 0.0, 1000.0 * step_seconds / frame))
        print("device-to-host per frame: %.1f copies, %.0f bytes%s"
              % (calls, rb_bytes,
                 "  (pipeline control counters only - no body data)" if not args.cpu_sync else
                 "  (includes the CPU-sync read-back of every body)"))
        pos = world.get_positions()
        ys = [pos[i * 3 + 1] for i in range(1, world.num_bodies)]
        print("box height: min %.3f max %.3f mean %.3f, contacts %d"
              % (min(ys), max(ys), sum(ys) / len(ys), world.num_contacts))
        if partitioned and len(devices) > 1:
            print("seam exchange: %.2f MB/frame; strays (bodies near a cut the other GPU has no copy of): %d"
                  % (world.exchanged_bytes / 1e6 / frame, world.count_strays()))


if __name__ == "__main__":
    main()
    #   See picking.exit_now: a mouse callback left installed crashes
    #   pytinyopengl3 at interpreter shutdown. main() is finished here, so
    #   skipping the static destructors costs nothing.
    if "--headless" not in sys.argv:
        import picking
        picking.exit_now()
