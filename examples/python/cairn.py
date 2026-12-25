"""Convex-shape benchmark: cairns of lumpy convex stones on a flat static plane.

    python cairn.py                      # 4 x 4 cairns, 720 stones, in a window
    python cairn.py 1 1                  # one cairn
    python cairn.py 16 16 --headless --steps 600     # 11520 stones, timing only
    python cairn.py 8 8 --check          # settle for 4 s and verify the cairns still stand
    python cairn.py --viewer newton      # drawn by Newton's OpenGL viewer (newton_viewer.py)

Each cairn is 45 convex stones (3.6 cm to 30 cm, up to 14 vertices / 24 triangles each) in nine tapering
courses, resting on a static plane. All cairns share the same 45 stone shapes (assets/cairn/stone-NN.obj,
made by generate_cairn_stones.py) and assemble them the same way (assets/cairn/cairn.json), so a scene of
N cairns is 45 shapes and 45 N bodies. The stones collide as convex hulls through the CUDA SAT, clipping
and PGS contact pipeline.

The last line printed is "N steps in X s (Y ms/step)" (stepping only, GPU synchronised; rendering included
unless --headless). Mouse: right-drag to pull a stone, left-drag to look around (the view turns about the eye, as in a
shooter), middle-drag to pan, wheel or Ctrl+right-drag to zoom; keys: W, S, A, D fly forward, back, left and right,
E and Q up and down (Shift faster), Esc quits.
With --viewer newton right-drag still pulls a stone, and the camera keeps Newton's controls.
"""
import argparse
import json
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

import profiling
import multigpu
from example_viewer import asset, load_extension
CAIRN = asset('cairn')
SPACING = 1.7           # metres between cairn centres: the base ring is about 1.3 m across
CELL = 0.35             # solver cell edge: at least the largest stone (30 cm)
COLOURS = [(.85, .45, .25), (.8, .55, .3), (.75, .65, .35), (.55, .7, .4), (.4, .7, .5),
           (.35, .65, .7), (.4, .55, .85), (.55, .5, .85), (.75, .5, .8)]   # one per course


def read_obj(path):
    vertices = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == 'v':
            vertices.append([float(v) for v in fields[1:4]])
    return vertices


def yaw_quaternion(yaw):
    return [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]


def build_scene(mmp, args):
    scale = demo_scale.factor(args)
    layout = json.loads((CAIRN / 'cairn.json').read_text())
    stones = layout['stones']
    count = args.num_x * args.num_y
    world = multigpu.new_world(max_bodies=1 + len(stones) * count, max_pairs_per_body=128,
                     max_mesh_vertices=4096, max_mesh_triangles=4096)
    world.set_solver('pgs')
    world.set_inertia_model('shape')
    world.set_gravity([0, -9.81, 0])
    demo_scale.configure_world(world, scale, CELL)
    world.set_pgs(substeps=args.sub_steps, linear_slop=.0005 * scale, contact_speed=.5)
    grid = lambda n: min(64, 2 ** max(1, (2 * n - 1).bit_length()))
    world.set_solver_grid_dimensions([grid(args.num_x * 4), 4, grid(args.num_y * 4)])
    half_x, half_z = (args.num_x * SPACING) / 2 + 1.0, (args.num_y * SPACING) / 2 + 1.0
    plane = world.register_box_shape(half_x * scale, .5 * scale, half_z * scale)
    world.add_body(0, [0, -.5 * scale, 0], shape=plane, friction=1.0)
    meshes = [(0, mmp.convex_hull_mesh([v for x in (-half_x, half_x) for y in (-.5, .5) for z in (-half_z, half_z)
                                       for v in (x * scale, y * scale, z * scale)]), -1)]
    # Body order = stone-major, so the renderer's per-shape instance groups match the body order.
    for stone in stones:
        cloud = [c * scale for v in read_obj(CAIRN / stone['file']) for c in v]
        shape = world.register_convex_hull_shape(cloud)
        mesh = mmp.convex_hull_mesh(cloud)
        if args.assembled:       # the poses the generator assembled (they slump), not the settled ones
            pose = stone['assembled'] if 'assembled' in stone else stone
            position, orientation = pose['position'], yaw_quaternion(pose['yaw'])
        else:
            position, orientation = stone['position'], stone.get('orientation') or yaw_quaternion(stone['yaw'])
        for i in range(args.num_x):
            for j in range(args.num_y):
                ox, oz = (i - (args.num_x - 1) / 2) * SPACING, (j - (args.num_y - 1) / 2) * SPACING
                x, y, z = position
                body = world.add_body(stone['mass'], demo_scale.lengths([x + ox, y, z + oz], scale), orientation, shape, friction=.7)
                meshes.append((body, mesh, stone['course']))
    world.finalize()
    return world, meshes, layout


def xyz(values):
    return [values[i:i + 3] for i in range(0, len(values), 3)]


def flat_mesh(vertices, indices):
    points, out = xyz(vertices), []
    for a, b, c in xyz(indices):
        pa, pb, pc = np.array(points[a]), np.array(points[b]), np.array(points[c])
        n = np.cross(pb - pa, pc - pa)
        n = n / np.linalg.norm(n) if np.linalg.norm(n) else np.array([0, 1, 0])
        for p in (pa, pb, pc):
            out.extend([*p, 0, *n, 0, 0])
    return out, list(range(len(out) // 9))


class Viewer:
    def __init__(self, world, meshes, args, video=None):
        self.video = video
        from example_viewer import tiny_viewer
        p = tiny_viewer()
        import picking
        self.p, self.world, self.args = p, world, args
        closeup = args.closeup or (args.num_x * args.num_y == 1)
        extent = SPACING if closeup else max(args.num_x, args.num_y) * SPACING
        focus_x = (args.num_x // 2 - (args.num_x - 1) / 2) * SPACING if closeup else 0.0
        focus_z = (args.num_y // 2 - (args.num_y - 1) / 2) * SPACING if closeup else 0.0
        self.distance = (0.55 * extent + 0.5) * args.scale
        self.yaw, self.pitch = 35.0, -22.0
        app = self.app = newton_viewer.create_app(args, p, 'Metamorphysics cairn', maxNumObjectCapacity=world.num_bodies + 16,
            **viewer_options.window_kwargs(args))
        if not app.set_vsync(bool(args.vsync)):
            raise RuntimeError('The renderer could not set the requested VSYNC mode')
        app.renderer.init()
        app.set_background_color(.55, .65, .8)
        app.set_up_axis(1)
        camera = self.camera = newton_viewer.create_camera(app, p)
        camera.set_camera_up_axis(1)
        camera.set_camera_distance(self.distance)
        camera.set_camera_pitch(self.pitch)
        camera.set_camera_yaw(self.yaw)
        camera.set_camera_target_position(focus_x * args.scale, 0.3 * args.scale, focus_z * args.scale)
        app.renderer.set_camera(camera)
        positions = xyz(world.get_positions())
        # Instances of one mesh are consecutive in body order, as the direct CUDA-to-GL sync requires.
        from itertools import groupby
        for _, group in groupby(meshes, key=lambda entry: id(entry[1])):
            instances = list(group)
            vertices, indices = flat_mesh(*instances[0][1])
            shape = app.renderer.register_shape(vertices, indices, -1, True)
            n = len(instances)
            app.renderer.register_graphics_instances(
                shape, [p.TinyVector3f(*positions[b]) for b, _, _ in instances], [p.TinyQuaternionf(0, 0, 0, 1)] * n,
                [p.TinyVector3f(*(COLOURS[c % len(COLOURS)] if c >= 0 else (.35, .45, .35))) for _, _, c in instances],
                [p.TinyVector3f(1, 1, 1)] * n, 1.0, True)
        app.renderer.write_transforms()
        assert app.renderer.get_total_num_instances() == world.num_bodies
        self.picker = None if args.no_picking else picking.MousePicker(app, world, p, camera, scale=args.scale)
        if self.picker:
            self.picker.set_camera_state(self.yaw, self.pitch, self.distance)
            self.picker.look_from_eye = not newton_viewer.enabled(args)   # left-drag turns the view about the eye, as in a shooter
            self.picker.MIN_DISTANCE = .1    # the wheel may bring the eye this close to the look-at point (default 1 m; stones are 4-30 cm)
        # WASD/QE flight (viewer_controls, as piper_imgui.py): it flies at the picker's camera distance. Newton's
        # viewer has its own WASD.
        self.fly = None
        if self.picker and not newton_viewer.enabled(args):
            from viewer_controls import FlyCamera
            self.fly = FlyCamera(app=app, g=p, camera=camera, picker=self.picker, up_axis=1)
        if self.picker:
            print('mouse: right-drag pulls a stone; ' + (newton_viewer.CAMERA_HELP if newton_viewer.enabled(args) else
                  'left-drag looks around, middle-drag pans, Ctrl/Alt + right-drag or the wheel zooms; '
                  'keys: WASD/QE fly, Shift faster, Esc quits'), flush=True)
        self.frames = 0

    def draw(self, profiler):
        app, args = self.app, self.args
        if app.window.requested_exit() or (self.video and self.video.finished) or (self.fly and self.fly.escape):
            return False
        self.frames += 1
        if args.orbit:
            self.yaw += args.orbit / 60
            self.camera.set_camera_yaw(self.yaw)
            app.renderer.set_camera(self.camera)
            if self.picker:
                self.picker.set_camera_state(self.yaw, self.pitch, self.picker._distance)
        if self.fly:
            self.fly.fly()
        if args.capture and self.frames % int(args.capture[1]) == 0:
            import os
            os.makedirs(args.capture[0], exist_ok=True)
            app.dump_next_frame_to_png(os.path.join(args.capture[0], 'frame_%05d.png' % self.frames))
        if self.picker:
            self.picker.update()
        with profiler.zone('render sync'):
            viewer_sync.draw(app, self.world)   # (the interop, or host arrays: whatever device the world is on now)
        with profiler.zone('render'):
            demo_scale.update_camera(app, 1, self.args.scale)
            app.renderer.render_scene()
            if self.video:
                self.video.capture()
            app.swap_buffer()
        return True


def settle(world, layout, dt, window=0.5, limit=15.0, scale=1.0):
    """Run one cairn until its stones are at rest (every stone moves < 1 mm over `window` seconds), then store the
    resting poses in cairn.json: `position` and `orientation` become the settled pose and the pose the generator
    assembled is kept as `assembled`. The cairns of a scene then start in equilibrium."""
    n = len(layout['stones'])
    t, previous = 0.0, np.array(xyz(world.get_positions()))
    while t < limit:
        for _ in range(int(window / dt)):
            world.step(dt)
        t += window
        now = np.array(xyz(world.get_positions()))
        moved = np.linalg.norm(now[1:] - previous[1:], axis=1).max()
        print(f't={t:4.1f} s: largest stone move in the last {window:g} s {moved * 1000:.2f} mm', flush=True)
        if moved < 0.001 * scale:
            break
        previous = now
    else:
        print('warning: not at rest after %g s' % limit)
    positions, orientations = xyz(world.get_positions()), [world.get_orientations()[i:i + 4]
                                                           for i in range(0, 4 * world.num_bodies, 4)]
    for k, stone in enumerate(layout['stones']):
        stone.setdefault('assembled', dict(position=stone['position'], yaw=stone['yaw']))
        stone['position'] = [round(v / scale, 5) for v in positions[1 + k]]
        stone['orientation'] = [round(v, 6) for v in orientations[1 + k]]
    height = max(p[1] for p in positions[1:])
    spread = max(math.hypot(p[0], p[2]) for p in positions[1:])
    (CAIRN / 'cairn.json').write_text(json.dumps(layout, indent=1) + '\n')
    print(f'settled cairn written to {CAIRN / "cairn.json"}: height {height * 100:.0f} cm, radius {spread * 100:.0f} cm')


def check(world, count, layout, seconds, dt, scale=1.0):
    """Settle and verify that the cairns stand: no stone flung away, the top stones stay near the top."""
    stones = layout['stones']
    n = len(stones)
    start = np.array(xyz(world.get_positions()))
    for _ in range(int(seconds / dt)):
        world.step(dt)
    now = np.array(xyz(world.get_positions()))
    assert np.isfinite(now).all(), 'non-finite state'
    # Bodies are stone-major: body 1 + s * count + k is stone s of cairn k.
    top = 1 + (n - 1) * count + np.arange(count)
    drift = np.linalg.norm(now[1:] - start[1:], axis=1)
    top_drop = start[top, 1] - now[top, 1]
    print(f'settled {seconds:g} s: mean stone shift {drift.mean() * 100:.1f} cm, max {drift.max() * 100:.1f} cm; '
          f'top stone drop {top_drop.mean() * 100:.1f} cm (cairns {count}); contacts {world.num_contacts}')
    fallen = int((top_drop > 0.15 * scale).sum())
    if fallen or drift.max() > 0.05 * scale:
        raise AssertionError(f'{fallen} of {count} cairns lost their top stone; largest stone shift {drift.max() * 100:.1f} cm')
    print('PASS: the cairns stand')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('num_x', nargs='?', type=int, default=4, help='cairns along X (default 4)')
    parser.add_argument('num_y', nargs='?', type=int, default=4, help='cairns along Z (default 4)')
    parser.add_argument('--module-dir', type=Path)
    parser.add_argument('--steps', type=int, default=-1, help='stop after N steps (default -1: until the window is closed)')
    parser.add_argument('--dt', type=float, default=1 / 240)
    parser.add_argument('--sub-steps', type=int, default=8)
    parser.add_argument('--assembled', action='store_true',
                        help='start from the assembled cairn, which slumps, instead of the settled one')
    parser.add_argument('--headless', action='store_true', help='no window: just step and print the timing')
    parser.add_argument('--check', action='store_true', help='simulate headless for 4 s and verify the cairns stand')
    parser.add_argument('--settle', action='store_true',
                        help='simulate one cairn to rest and store the resting poses in assets/cairn/cairn.json')
    parser.add_argument('--profile', action='store_true', help=profiling.PROFILE_HELP)
    profiling.add_tables_argument(parser)
    parser.add_argument('--no-picking', action='store_true')
    parser.add_argument('--orbit', type=float, default=0.0, metavar='DEG_PER_SEC', help='rotate the camera slowly')
    parser.add_argument('--closeup', action='store_true',
                        help='frame a central cairn up close even on a multi-cairn grid')
    parser.add_argument('--capture', nargs=2, metavar=('DIR', 'EVERY'),
                        help='write every EVERY-th drawn frame (60 per simulated second) to DIR/frame_N.png')
    parser.add_argument('--exit-when-done', action='store_true',
                        help='kept for older command lines: the run ends after --steps anyway')
    vsync = parser.add_mutually_exclusive_group()
    vsync.add_argument('--vsync', dest='vsync', action='store_true', default=False)
    vsync.add_argument('--no-vsync', dest='vsync', action='store_false')
    video_capture.add_arguments(parser)
    multigpu.add_arguments(parser)
    viewer_options.add_arguments(parser)
    viewer_sync.add_arguments(parser)
    newton_viewer.add_arguments(parser)
    demo_scale.add_arguments(parser)
    args = parser.parse_args()
    multigpu.configure(args)
    video_capture.validate(args, parser, viewer=not (args.headless or args.check or args.settle))
    if args.num_x < 1 or args.num_y < 1 or args.sub_steps < 1 or not args.dt > 0 or args.steps < -1:
        parser.error('positive cairn counts, sub-steps and time step required')
    mmp = load_extension(args.module_dir)
    world, meshes, layout = build_scene(mmp, args)
    count = args.num_x * args.num_y
    print(f'Cairn: {count} cairns x {len(layout["stones"])} stones = {world.num_bodies - 1} convex bodies + plane; '
          f'{world.describe_solver()}', flush=True)
    if args.settle:
        if count != 1:
            parser.error('--settle takes one cairn: python cairn.py 1 1 --settle')
        settle(world, layout, args.dt, scale=args.scale)
        return
    if args.check:
        viewer_sync.Mover(world, args).attach()     # --move-at, at world steps
        check(world, count, layout, 4.0, args.dt, args.scale)
        return
    video = video_capture.recording(args, 1.0 / (max(1, round(1 / (60 * args.dt))) * args.dt))
    viewer = None if args.headless else Viewer(world, meshes, args, video)
    #   --move-at counts world steps here (8 a drawn frame by default); M in the window moves it at the next step
    viewer_sync.Mover(world, args, app=viewer and viewer.app, title='Metamorphysics cairn').attach()
    profiler = profiling.Profiler(args.profile, 'cairn.py', backend=mmp)
    per_frame = max(1, round(1 / (60 * args.dt)))
    steps = args.steps if args.steps >= 0 else sys.maxsize
    # The first step builds buffers and kernels: keep it out of the timing.
    world.step(args.dt)
    world.synchronize()
    start = time.perf_counter()
    done = 0
    with video:
        while done < steps:
            if video.finished:
                break
            with profiler.zone('step'):
                world.step(args.dt)
            done += 1
            if viewer and done % per_frame == 0 and not viewer.draw(profiler):
                break
            profiler.frame()
    if viewer:
        viewer.video = None
    world.synchronize()
    seconds = time.perf_counter() - start
    print(f'{done} steps in {seconds:.2f} s ({1000 * seconds / max(done, 1):.3f} ms/step)', flush=True)
    profiler.report()
    if viewer:
        from picking import exit_now
        exit_now()


if __name__ == '__main__':
    main()
