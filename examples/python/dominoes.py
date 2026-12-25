"""PEEL's "Dominos" test on the Metamorphysics pipeline, as concentric rings.

Based on DominosConfigurable in Pierre Terdiman's PEEL
(https://github.com/Pierre-Terdiman/PEEL_PhysX_Edition, PEEL/Src/TestScenes_Behavior.cpp):
dominoes of half extents 0.1 x 0.5 x 1.0 (thin along the line, 2 tall), mass 1,
standing on a circle, knocked over by giving the first one PEEL's push (4 m/s
and 4 rad/s). PEEL builds its larger scenes as a spiral that shrinks inward,
which runs into itself after about 20 rounds; here they are rings instead:

    --rounds 1   one ring of radius 10, 128 dominoes (PEEL's circle presets)
    --rounds N   the same inner ring plus N-1 more outside it, 2 apart

Dominoes keep PEEL's spacing along a ring (a ring of 10 holds 128), so outer
rings hold more. The first domino of every ring is pushed, so all rings fall
together, each wave running once around its ring.

    python dominoes.py                       # 16 rings, radii 10 to 40, 5120 dominoes
    python dominoes.py --rounds 1            # PEEL's single circle
    python dominoes.py --rounds 60           # scalability: 60 rings out to 128, 53k dominoes
    python dominoes.py 4 4                   # or a 4 x 4 grid of the whole scene
    python dominoes.py --friction 1.0        # PEEL's high-friction preset (default 0.1, its low one)
    python dominoes.py --spiral              # PEEL's own layout instead: its default 16-round spiral, 3200
    python dominoes.py --headless --steps 1200
    python dominoes.py --viewer newton       # drawn by Newton's OpenGL viewer (newton_viewer.py)

--spiral builds PEEL's default "Dominos" layout exactly, for comparing with it:
200 dominoes per round on a circle of radius 40, the scale shrinking by 0.05/200
per domino, so 16 rounds end at radius 8, and the first domino of every round
pushed. At 16 rounds the innermost dominoes are 0.25 apart, barely more than
their 0.2 thickness; more rounds would put them inside each other, so --spiral
allows at most 16.

PEEL's description: "Things to look for are whether the dominoes drift or not
after they have all been knocked down. The speed at which dominoes are falling
greatly depends on friction." The summary on exit reports how many have fallen
and how much the fallen ones still move.

Friction: PEEL gives every domino the same coefficient; Bullet multiplies the two
bodies' coefficients, so each body (and the ground) gets its square root, making
every pair the requested value.
"""

import argparse
import math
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

import multigpu
import profiling
import render_boxes  # reuses its pytinyopengl3 import and stale-install checks

from example_viewer import tiny_viewer
mmp = render_boxes.mmp

from dominoes_layout import (HALF, INNER_RADIUS, SPACING, RING_GAP, SPIRAL_RADIUS, SPIRAL_PER_ROUND,  # noqa: F401
                             SPIRAL_SHRINK, SPIRAL_MAX_ROUNDS, rings, spiral, quat_from_matrix)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vsync_options = ap.add_mutually_exclusive_group()
    vsync_options.add_argument("--vsync", dest="vsync", action="store_true", default=False,
                               help="Enable display synchronization (default: off)")
    vsync_options.add_argument("--no-vsync", dest="vsync", action="store_false",
                               help="Disable display synchronization")
    ap.add_argument("num_x", nargs="?", type=int, default=1,
                    help="scalability: copies of the whole scene along X (default 1)")
    ap.add_argument("num_z", nargs="?", type=int, default=1, help="copies along Z (default 1)")
    ap.add_argument("--rounds", type=int, default=16,
                    help="scalability: rings, the first of radius %g and each next one %g further out (default 16)"
                         % (INNER_RADIUS, RING_GAP))
    ap.add_argument("--spiral", action="store_true",
                    help="PEEL's exact layout: an inward spiral of 200 per round from radius 40 (at most %d rounds)"
                         % SPIRAL_MAX_ROUNDS)
    ap.add_argument("--friction", type=float, default=0.1,
                    help="pair friction (default 0.1, PEEL's Dominos and low-friction presets; 1.0 is its high one)")
    ap.add_argument("--push-line", action=argparse.BooleanOptionalAction, default=True,
                    help="push the first domino of every ring (default), or with --no-push-line only the inner ring's")
    ap.add_argument("--broadphase", choices=("auto", "sap", "lbvh", "dbvh"), default="auto",
                    help="auto (default): DBVH on CPU, LBVH on CUDA")
    demo_scale.add_pgs_arguments(ap)
    ap.add_argument("--hertz", type=float, default=60.0, help="steps per second (default 60)")
    ap.add_argument("--steps", type=int, default=-1, help="stop after N steps (default -1: until the window is closed)")
    ap.add_argument("--screenshot", metavar="PNG", help="write the last frame to a PNG and exit")
    ap.add_argument("--no-picking", action="store_true", help="disable right-drag picking")
    ap.add_argument("--profile", action="store_true", help=profiling.PROFILE_HELP)
    profiling.add_tables_argument(ap)
    ap.add_argument("--headless", action="store_true", help="no window: just step and print the summary")
    ap.add_argument("--orbit", type=float, default=0.0, metavar="DEG_PER_SEC", help="rotate the camera slowly")
    ap.add_argument("--camera-view", choices=("auto", "corner", "center", "overview"), default="auto",
                    help="auto: corner view for grids, fitted overview for one scene; corner/center keep one ring large")
    ap.add_argument("--closeup", action="store_true",
                    help="frame a central domino scene up close even on a multi-scene grid")
    ap.add_argument("--camera-distance", type=float, metavar="METRES", help="override the initial camera distance")
    ap.add_argument("--camera-pitch", type=float, metavar="DEGREES", help="override the initial camera pitch (negative looks down)")
    ap.add_argument("--camera-yaw", type=float, metavar="DEGREES", help="override the initial camera yaw")
    ap.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                    help="write every EVERY-th frame to DIR/frame_N.png (the dashboard's preview)")
    video_capture.add_arguments(ap)
    multigpu.add_arguments(ap)
    viewer_options.add_arguments(ap)
    viewer_sync.add_arguments(ap)
    newton_viewer.add_arguments(ap)
    demo_scale.add_arguments(ap)
    args = ap.parse_args()
    demo_scale.validate_pgs(args, ap)
    video_capture.validate(args, ap, viewer=not args.headless)
    if args.num_x < 1 or args.num_z < 1 or args.rounds < 1:
        ap.error("num_x, num_z and --rounds must be at least 1")
    for name in ("camera_distance", "camera_pitch", "camera_yaw"):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            ap.error(name.replace("_", "-") + " must be finite")
    if args.camera_distance is not None and args.camera_distance <= 0:
        ap.error("--camera-distance must be positive")
    if args.camera_pitch is not None and not -89 <= args.camera_pitch <= -1:
        ap.error("--camera-pitch must be between -89 and -1 degrees")
    if args.spiral and args.rounds > SPIRAL_MAX_ROUNDS:
        ap.error("--spiral allows at most %d rounds: PEEL's spiral shrinks by %g of its radius per round, and past "
                 "%d the innermost dominoes would be closer than their thickness" % (SPIRAL_MAX_ROUNDS, SPIRAL_SHRINK,
                                                                                   SPIRAL_MAX_ROUNDS))
    args.outer_radius = SPIRAL_RADIUS if args.spiral else INNER_RADIUS + (args.rounds - 1) * RING_GAP
    return args


def build_world_arrays(args):
    """Vectorized bulk builder for large domino grids (e.g. 10x10 x 16 rings = 512,000 dominoes).

    Returns (world, positions (N,3), orientations (N,4), colors (N,3), ground_half) in exact body order 1..N
    so instance i maps 1:1 to body i for zero-copy CUDA-GL transform sync.
    """
    scale = demo_scale.factor(args)
    one = spiral(args) if args.spiral else rings(args)
    span = 2.0 * args.outer_radius + 10.0  # one scene's footprint, with a margin
    copies = [((x - (args.num_x - 1) / 2.0) * span, (z - (args.num_z - 1) / 2.0) * span)
              for x in range(args.num_x) for z in range(args.num_z)]
    total = len(one) * len(copies)

    bp = getattr(args, "broadphase", None)
    if bp in (None, "auto"):
        on_cpu = multigpu.gpus_argument(args).strip().lower() == "cpu" or getattr(mmp, "backend", "cuda") == "cpu"
        bp = "dbvh" if on_cpu else "lbvh"
    world_kw = dict(
        max_bodies=total + 1,
        max_shapes=16,
        max_pairs_per_body=6 if total >= 500000 else (8 if total >= 100000 else 16),
        max_compound_pairs=1024,
        max_tri_convex_pairs=1024,
        broadphase=bp,
    )
    world = multigpu.make_world(args, **world_kw)
    demo_scale.configure_world(world, scale)
    if total >= 500000:
        world.set_solver_grid_dimensions([128, 2, 128])
    elif total >= 50000:
        world.set_solver_grid_dimensions([64, 2, 64])
    world.set_gravity([0.0, -9.81, 0.0])  # PEEL's
    demo_scale.configure_pgs(world, args)
    friction = math.sqrt(args.friction)

    ground_half = max(100.0, 0.5 * span * max(args.num_x, args.num_z) + 20.0)
    ground_half *= scale
    ground = world.register_box_shape(ground_half, scale, ground_half)
    world.add_body(0.0, [0.0, -scale, 0.0], [0, 0, 0, 1], ground, friction=friction)

    box = world.register_box_shape(*demo_scale.lengths(HALF, scale))

    # Precompute one scene's poses & colors once, then tile with NumPy across all copies.
    m = len(one)
    base_pos = np.empty((m, 3), dtype=np.float32)
    base_quat = np.empty((m, 4), dtype=np.float32)
    base_ring = np.empty(m, dtype=np.int32)
    unp_idx = []
    psh_list = []
    for idx, (pos, rot, pushed, ring) in enumerate(one):
        base_pos[idx] = pos
        base_quat[idx] = quat_from_matrix(rot)
        base_ring[idx] = ring
        if pushed:
            fwd = rot[:, 0]
            lin = (4.0 * fwd).tolist()
            ang = (4.0 * np.cross(np.array([0.0, 1.0, 0.0]), fwd)).tolist()
            psh_list.append((idx, lin, ang))
        else:
            unp_idx.append(idx)

    base_hue = (np.arctan2(base_pos[:, 2], base_pos[:, 0]) / (2.0 * math.pi)) % 1.0
    base_shade = np.where((base_ring & 1) == 0, 1.0, 0.75).astype(np.float32)
    base_col = np.stack(
        [base_shade * (0.5 + 0.45 * np.cos(2.0 * math.pi * (base_hue + k / 3.0))) for k in range(3)],
        axis=-1,
    ).astype(np.float32)

    offsets = np.array([(cx, 0.0, cz) for cx, cz in copies], dtype=np.float32)  # (C, 3)
    num_copies = len(copies)

    # 1. Bulk-register all unpushed dominoes in one C++ call (99.7% of bodies on 10x10!).
    unp_idx_arr = np.asarray(unp_idx, dtype=np.int32)
    n_unp = len(unp_idx_arr) * num_copies
    if n_unp > 0:
        unp_pos = ((offsets[:, None, :] + base_pos[None, unp_idx_arr, :]) * scale).reshape(n_unp, 3)
        unp_quat = np.broadcast_to(base_quat[None, unp_idx_arr, :], (num_copies, len(unp_idx_arr), 4)).reshape(
            n_unp, 4
        ).copy()
        unp_col = np.broadcast_to(base_col[None, unp_idx_arr, :], (num_copies, len(unp_idx_arr), 3)).reshape(
            n_unp, 3
        ).copy()
        world.add_bodies(
            np.ones(n_unp, dtype=np.float32),
            unp_pos,
            unp_quat,
            np.full(n_unp, box, dtype=np.int32),
            np.full(n_unp, friction, dtype=np.float32),
        )
    else:
        unp_pos = np.empty((0, 3), dtype=np.float32)
        unp_quat = np.empty((0, 4), dtype=np.float32)
        unp_col = np.empty((0, 3), dtype=np.float32)

    # 2. Register the small set of pushed dominoes (e.g. 16 per copy = 1,600 on 10x10) with initial velocity.
    n_psh = len(psh_list) * num_copies
    psh_pos = np.empty((n_psh, 3), dtype=np.float32)
    psh_quat = np.empty((n_psh, 4), dtype=np.float32)
    psh_col = np.empty((n_psh, 3), dtype=np.float32)
    cursor = 0
    for cx, cz in copies:
        for idx, lin, ang in psh_list:
            p = (base_pos[idx] + np.array([cx, 0.0, cz], dtype=np.float32)) * scale
            q = base_quat[idx]
            world.add_body(
                1.0,
                p.tolist(),
                q.tolist(),
                box,
                friction=friction,
                linear_velocity=lin,
                angular_velocity=ang,
            )
            psh_pos[cursor] = p
            psh_quat[cursor] = q
            psh_col[cursor] = base_col[idx]
            cursor += 1

    world.finalize()

    all_pos = np.concatenate((unp_pos, psh_pos), axis=0) if n_psh > 0 else unp_pos
    all_quat = np.concatenate((unp_quat, psh_quat), axis=0) if n_psh > 0 else unp_quat
    all_col = np.concatenate((unp_col, psh_col), axis=0) if n_psh > 0 else unp_col
    return world, all_pos, all_quat, all_col, ground_half


def build_world(args):
    world, all_pos, all_quat, all_col, ground_half = build_world_arrays(args)
    return world, (all_pos, all_quat, all_col), ground_half


def camera_framing(args, aspect):
    """Frame the layout without downloading any simulated body positions."""
    radius = args.outer_radius
    span = 2 * radius + 10
    cx, cz = (args.num_x - 1) * span / 2, -(args.num_z - 1) * span / 2
    mode = "center" if getattr(args, "closeup", False) and args.num_x * args.num_z > 1 else args.camera_view
    if mode == "auto":
        mode = "corner" if args.num_x * args.num_z > 1 else "overview"
    close = mode in ("corner", "center")
    yaw = args.camera_yaw if args.camera_yaw is not None else (-45.0 if close else 30.0)
    pitch = args.camera_pitch if args.camera_pitch is not None else (-42.0 if close else -48.0)
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    backward = np.array([-sy * cp, -sp, -cy * cp])
    if close:
        # Stand just outside the focused circle's diagonal edge. The downward
        # view puts distant rows near the top and the nearest arc near the
        # bottom, filling the frame while retaining foreground detail.
        if mode == "center" and (args.num_x > 2 or args.num_z > 2):
            fx = (args.num_x // 2 - (args.num_x - 1) / 2.0) * span
            fz = (args.num_z // 2 - (args.num_z - 1) / 2.0) * span
        else:
            fx, fz = cx, cz
        height = max(12.0, .9 * radius)
        offset = max(.8 * radius, (radius + 3.5) / math.sqrt(2))
        eye = np.array([fx + offset, height, fz - offset])
        distance = height / -sp
        target = eye - distance * backward
    else:
        target = np.array([0.0, HALF[2], 0.0])
        right = np.array([-cy, 0.0, sy])
        up = np.array([-sy * sp, cp, -cy * sp])
        extent_x, extent_z = cx + radius + 2.0, -cz + radius + 2.0
        # TinyCamera has a 90-degree vertical field of view. Fit every corner
        # of the grid in both image axes, including non-square grids/windows.
        distance = max(
            float(np.dot(v, backward)) + max(abs(float(np.dot(v, right))) / aspect,
                                             abs(float(np.dot(v, up))))
            for x in (-extent_x, extent_x) for y in (-HALF[2], HALF[2]) for z in (-extent_z, extent_z)
            for v in (np.array([x, y, z]),)
        ) * 1.12
    if args.camera_distance is not None:
        distance = args.camera_distance
    return target, (yaw, pitch, distance)


def update_camera_projection(app, ground_half, scale=1.0):
    """Keep the whole grid inside the depth range, also after interactive zoom."""
    app.renderer.update_camera(1)
    view = app.renderer.view_matrix
    eye_distance = math.sqrt(sum(v * v for v in view[12:15]))
    far = max(1000.0 * scale, eye_distance + 3 * ground_half)
    # TinyCamera's Python binding has no frustum setters. update_camera resets
    # this matrix each frame; change only depth, retaining its FOV and aspect.
    projection = list(app.renderer.projection_matrix)
    near = 0.1 * scale  # improves depth precision on kilometre-wide grids
    projection[10] = -(far + near) / (far - near)
    projection[14] = -2 * far * near / (far - near)
    app.renderer.projection_matrix = projection


def build_renderer(world, placed, ground_half, args):
    p = tiny_viewer()
    scale = demo_scale.factor(args)
    app = newton_viewer.create_app(args, p, 'Metamorphysics - PEEL Dominos', maxNumObjectCapacity=world.num_bodies + 16,
        **viewer_options.window_kwargs(args))
    if not app.set_vsync(bool(args.vsync)):
        raise RuntimeError("The renderer could not set the requested VSYNC mode")
    app.renderer.init()
    cam = newton_viewer.create_camera(app, p)
    cam.set_camera_up_axis(1)
    target, camera_state = camera_framing(args, app.renderer.get_screen_width() / app.renderer.get_screen_height())
    yaw, pitch, distance = camera_state
    target = np.asarray(target) * scale
    distance *= scale
    camera_state = yaw, pitch, distance
    cam.set_camera_distance(distance)
    cam.set_camera_pitch(pitch)
    cam.set_camera_yaw(yaw)
    cam.set_camera_target_position(*map(float, target))
    app.renderer.set_camera(cam)

    shape = app.register_cube_shape(1.0, 1.0, 1.0, -1, 4.0)
    pos = [p.TinyVector3f(0.0, -scale, 0.0)]
    orn = [p.TinyQuaternionf(0, 0, 0, 1)]
    col = [p.TinyVector3f(0.35, 0.35, 0.40)]
    scl = [p.TinyVector3f(ground_half, scale, ground_half)]
    all_pos, all_quat, all_col = placed
    n = len(all_pos)
    half_sc = demo_scale.lengths(HALF, scale)
    dom_scl = p.TinyVector3f(*half_sc)
    for xyz, q, rgb in zip(all_pos.tolist(), all_quat.tolist(), all_col.tolist()):
        pos.append(p.TinyVector3f(*xyz))
        orn.append(p.TinyQuaternionf(*q))
        col.append(p.TinyVector3f(*rgb))
        scl.append(dom_scl)
    app.renderer.register_graphics_instances(shape, pos, orn, col, scl, 1.0, True)
    app.renderer.write_transforms()
    assert n + 1 == world.num_bodies
    return app, cam, camera_state


def fallen(world):
    """Which dominoes have tipped past 45 degrees: their local z axis (the tall
    one) has dropped below 45 degrees from vertical."""
    q = np.asarray(world.get_orientations(), np.float64).reshape(-1, 4)[1:]
    x, y, z, w = q.T
    up_y = 2.0 * (y * z - w * x)  # world y of the local z axis (row 1, column 2 of the rotation)
    return up_y < math.cos(math.radians(45.0))


def summary(world, frames, seconds, previous):
    down = fallen(world)
    now = np.asarray(world.get_positions(), np.float64).reshape(-1, 3)[1:]
    motion = np.linalg.norm(now - previous, axis=1)[down] if previous is not None else np.zeros(0)
    print("%d steps in %.2f s (%.2f ms/step)" % (frames, seconds, 1000.0 * seconds / max(frames, 1)))
    print("fallen: %d of %d%s" % (down.sum(), len(down),
          "" if not len(motion) else " | fallen ones still moving: mean %.3f mm, max %.3f mm per step"
          % (1000.0 * motion.mean(), 1000.0 * motion.max())))


def main():
    args = parse_args()
    world, placed, ground_half = build_world(args)
    dt = 1.0 / args.hertz
    profiler = profiling.Profiler(args.profile, "dominoes.py")
    if args.spiral:
        layout = "a %d-round spiral (PEEL's: radius %g shrinking to %g, %d per round)" % (
            args.rounds, SPIRAL_RADIUS, SPIRAL_RADIUS * (1.0 - SPIRAL_SHRINK * args.rounds), SPIRAL_PER_ROUND)
    else:
        layout = "%d rings (radius %g to %g, %g apart)" % (args.rounds, INNER_RADIUS, args.outer_radius, RING_GAP)
    print("PEEL Dominos: %d x %d scenes of %s = %d dominoes; friction %g, push %s, broadphase %s"
          % (args.num_x, args.num_z, layout, len(placed[0]), args.friction,
             "every round" if args.push_line else "first only", world.broadphase))
    print("solver: %s" % world.describe_solver())

    if args.headless:
        steps = args.steps if args.steps >= 0 else 1200
        t0 = time.time()
        previous = None
        mover = viewer_sync.Mover(world, args)
        for f in range(steps):
            mover.update()
            if f == steps - 1:
                previous = np.asarray(world.get_positions(), np.float64).reshape(-1, 3)[1:]
            world.step(dt)
            profiler.frame()
        world.synchronize()
        summary(world, steps, time.time() - t0, previous)
        profiler.report()
        return

    p = tiny_viewer()
    app, camera, camera_state = build_renderer(world, placed, ground_half, args)
    picker = None
    if not args.no_picking:
        import picking
        picker = picking.MousePicker(app, world, p, camera, scale=args.scale)
        picker.set_camera_state(*camera_state)
        print("mouse: right-drag to pull a domino, " + (newton_viewer.CAMERA_HELP if newton_viewer.enabled(args) else
              "left-drag to orbit, middle-drag to pan, wheel or Ctrl+right-drag to zoom"))

    mover = viewer_sync.Mover(world, args, app=app, title='Metamorphysics - PEEL Dominos')
    frame = 0
    t0 = time.time()
    previous = None
    yaw = camera_state[0]
    with video_capture.recording(args, args.hertz) as video:
        while (not app.window.requested_exit()) and not video.finished:
            mover.update()
            if picker is not None:
                picker.update()
            if args.orbit:
                yaw = (picker._yaw if picker else yaw) + args.orbit * dt
                camera.set_camera_yaw(yaw)
                app.renderer.set_camera(camera)
                if picker:
                    picker.set_camera_state(yaw, picker._pitch, picker._distance)
            if args.capture and (frame + 1) % int(args.capture[1]) == 0:
                import os
                os.makedirs(args.capture[0], exist_ok=True)
                app.dump_next_frame_to_png(os.path.join(args.capture[0], "frame_%05d.png" % (frame + 1)))
            world.step(dt)
            viewer_sync.draw(app, world)
            update_camera_projection(app, ground_half, args.scale)
            app.renderer.render_scene()
            video.capture()
            app.swap_buffer()
            frame += 1
            profiler.frame()
            if frame % 60 == 0:
                print("t = %5.1f s: %d of %d fallen" % (frame * dt, fallen(world).sum(), len(placed[0])), flush=True)
            if args.screenshot and frame == (args.steps if args.steps >= 0 else 2):
                app.dump_next_frame_to_png(args.screenshot)
                app.renderer.render_scene()
                app.swap_buffer()
                print("wrote %s" % args.screenshot)
                break
            if args.steps >= 0 and frame >= args.steps:
                break
    summary(world, frame, time.time() - t0, previous)
    profiler.report()


if __name__ == "__main__":
    main()
    import picking
    picking.exit_now()
