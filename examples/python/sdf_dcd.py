"""CUDA SDF collision examples from Giles and Andrews (2026).

    python sdf_dcd.py --scene gears
    python sdf_dcd.py --scene cows --check --steps 240
    python sdf_dcd.py --scene twist --scale 0.5
    python sdf_dcd.py --scene gears 4 3
    python sdf_dcd.py --scene gears --viewer newton   # drawn by Newton's OpenGL viewer (newton_viewer.py)

Collision detection uses mmp.SdfCollider; contact solving uses Metamorphysics.
See sdf_dcd.md for the representation, algorithms, and source attribution.
"""
# Scene layouts adapted from sdf-dcd-demo, Copyright (c) 2026 Chris Giles.
# Distributed under the accompanying assets/sdf_dcd/LICENSE.
from __future__ import annotations

import argparse
import colorsys
import importlib
import importlib.machinery
import importlib.util
from itertools import groupby
import sys
from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np
mmp = None
from concurrent.futures import ThreadPoolExecutor

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import module_check
import multigpu
import newton_viewer
import viewer_options
import viewer_sync
import video_capture
import profiling

ASSETS = Path(__file__).resolve().parent / 'assets' / 'sdf_dcd'
SCENES = ('boxes', 'gears', 'falling-boxes', 'bend', 'twist', 'displace',
          'chairs', 'wheel', 'cows', 'bunnies', 'primitives')
ANALYTIC = {'box': ('box', [.5, .5, .5]), 'plank': ('box', [1.15, .28, .55]),
            'sphere': ('sphere', [.5]), 'capsule': ('capsule', [.3, .4]),
            'cylinder': ('cylinder', [.4, .4]), 'torus': ('torus', [.5, .2])}


def load_extension(module_dir=None):
    """Explicitly select this branch's extension despite editable-install hooks."""
    if module_dir is None:
        module = importlib.import_module('metamorphysics')
    else:
        directory = str(Path(module_dir).resolve())
        spec = importlib.machinery.PathFinder.find_spec('metamorphysics', [directory])
        if spec is None:
            raise ImportError(f'No metamorphysics extension in {directory}')
        module_check.require_not_imported_elsewhere(directory)
        loaded = sys.modules.get('metamorphysics')
        if loaded is not None:
            module = loaded
        else:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    if not hasattr(module, 'SdfCollider'):
        raise RuntimeError(f'{module.__file__} does not contain the CUDA SDF addon; '
                           'use --module-dir /path/to/metamorphysics-sdf-dcd/build-sdf')
    sys.modules['metamorphysics'] = module
    return module


class MovableCollider:
    """An SdfCollider that follows its World to another device or engine (World.to): it keeps the calls that set it up
    (configure, the shapes, the bodies' shapes) and, when the world moves, makes the collider anew on the world's new
    engine and repeats them (World.on_move). Everything else - compute, contacts_ptr, ... - is the collider's. Its
    cached contacts begin anew after a move. With a world that does not move (a native world), module's SdfCollider on
    the world's device, as it is."""

    _SETUP = frozenset(('configure', 'register_shape', 'register_grid', 'register_compound', 'set_body_shape'))

    def __init__(self, world, module=None, **kwargs):
        self._module = module
        self._kwargs = kwargs
        self._calls = []
        self._collider = self._make(world)
        if hasattr(world, 'on_move'):
            world.on_move(self._moved)

    def _make(self, world):
        engine = getattr(world, 'engine', None) or self._module or mmp
        return engine.SdfCollider(device=world.device, **self._kwargs)

    def _moved(self, world, old):
        collider = self._make(world)
        for name, a, k in self._calls:
            getattr(collider, name)(*a, **k)
        self._collider = collider

    def __getattr__(self, name):
        attr = getattr(self._collider, name)
        if name not in self._SETUP:
            return attr

        def kept(*a, **k):
            result = attr(*a, **k)
            self._calls.append((name, a, k))
            return result
        return kept


def rotate(q, p):
    """Rotate one or more xyz vectors by an xyzw quaternion."""
    q = np.asarray(q)
    p = np.asarray(p)
    t = 2 * np.cross(q[:3], p)
    return p + q[3] * t + np.cross(q[:3], t)


def axis_angle(axis, angle):
    return [*(np.asarray(axis) * np.sin(angle / 2)), np.cos(angle / 2)]


def positive(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be positive and finite')
    return number


def positive_count(value):
    try:
        number = int(value)
    except (ValueError, TypeError, OverflowError):
        raise argparse.ArgumentTypeError('must be a positive integer') from None
    if number < 1 or str(number) != str(value):
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


@dataclass
class Scene:
    world: object
    collider: object
    scale: float
    target: tuple = (0, 1.2, 0)
    distance: float = 11
    single_distance: float = 11
    focus_offset: tuple = (0, 0, 0)
    visuals: list = field(default_factory=list)
    assets: dict = field(default_factory=dict)
    registrations: dict = field(default_factory=dict)
    rng: object = field(default_factory=lambda: np.random.default_rng(12345))
    contacts: int = 0
    placements: list = field(default_factory=list)
    ground_half_extents: tuple = (60, 1, 60)

    def orientation(self):
        q = self.rng.normal(size=4)
        return q / np.linalg.norm(q)

    def spawn(self, name, position, orientation=(0, 0, 0, 1), size=1, static=False,
              heavy=1, linear_velocity=(0, 0, 0), angular_velocity=(0, 0, 0)):
        if name not in self.assets:
            with np.load(ASSETS / (name + '.npz'), allow_pickle=False) as archive:
                self.assets[name] = dict(archive)
        color = (.72, .72, .76) if static else colorsys.hsv_to_rgb(
            self.rng.uniform(), self.rng.uniform(.25, .45), self.rng.uniform(.75, .9))
        self.placements.append(dict(name=name, position=position, orientation=orientation,
            size=size, static=static, heavy=heavy, linear_velocity=linear_velocity,
            angular_velocity=angular_velocity, color=color))

    def body_parameters(self, name, position, orientation, size, static, heavy,
                        linear_velocity, angular_velocity, color):
        data = self.assets[name]
        s = size * self.scale
        # Imported fields and render meshes share the same center-of-mass frame.
        center = data['center'] if name not in ANALYTIC else np.zeros(3)
        key = (name, size)
        if key not in self.registrations:
            bounds = (data['bounds'] - center) * s
            seeds = (data['seeds'] - center) * s
            if name in ANALYTIC:
                kind, parameters = ANALYTIC[name]
                shape = self.collider.register_shape(kind, (np.asarray(parameters) * s).tolist(),
                    bounds.ravel().tolist(), seeds=seeds.astype(np.float32))
            else:
                shape = self.collider.register_grid(np.ascontiguousarray(data['values'] * s),
                    ((data['origin'] - center) * s).tolist(), [float(data['spacing']) * s] * 3,
                    seeds=seeds.astype(np.float32))
            # Only these conservative boxes enter the broadphase, never the contact solver.
            half = np.max(np.abs(bounds), axis=0) + .025 * self.scale
            proxy = self.world.register_box_shape(*half.tolist())
            self.registrations[key] = (shape, proxy)
        shape, proxy = self.registrations[key]
        mass = 0 if static else max(1e-5, float(data['volume']) * size ** 3 * heavy)
        # The engine accepts diagonal body-frame inertia. Keep the original sampled
        # diagonal; unlike AABB inertia, this captures the thin parts of the assets.
        inertia = np.diag(data['inertia']) * size ** 5 * self.scale ** 2 * heavy
        return (shape, proxy, mass, inertia if mass else np.zeros(3),
                rotate(orientation, center * s), (name, size, center, color))

    def add_copies(self, placements, offsets):
        """Expand a mesh's template once, preserving copy/placement body order."""
        parameters = [self.body_parameters(**placement) for placement in placements]
        copies = len(offsets)
        count = copies * len(placements)
        # Match add_body's arithmetic order, including the scaled COM correction.
        positions = ((np.asarray([p['position'] for p in placements])[None, :, :] + offsets[:, None, :])
                     * self.scale + np.asarray([p[4] for p in parameters])[None, :, :]).reshape(-1, 3)
        orientations = np.tile([p['orientation'] for p in placements], (copies, 1))
        masses = np.tile([p[2] for p in parameters], copies)
        proxies = np.tile([p[1] for p in parameters], copies).astype(np.int32)
        inertias = np.tile([p[3] for p in parameters], (copies, 1))
        moving = any(np.any(p['linear_velocity']) or np.any(p['angular_velocity']) for p in placements)
        if not moving:
            first = self.world.add_bodies(masses, positions, orientations, proxies,
                                         np.full(count, .5, dtype=np.float32), inertias)
        else:
            # The bulk API has no initial-velocity arguments; preserve the wheel's launch.
            first = self.world.num_bodies
            for i in range(count):
                placement = placements[i % len(placements)]
                self.world.add_body(float(masses[i]), positions[i].tolist(), orientations[i].tolist(),
                    int(proxies[i]), friction=.5,
                    local_inertia=inertias[i].tolist() if masses[i] else [],
                    linear_velocity=(np.asarray(placement['linear_velocity']) * self.scale).tolist(),
                    angular_velocity=list(placement['angular_velocity']))
        shapes = [p[0] for p in parameters] * copies
        for i, shape in enumerate(shapes, first):
            self.collider.set_body_shape(i, shape)
        self.visuals.extend([p[5] for p in parameters] * copies)

    def step(self, dt, profiler=None):
        if profiler is not None and profiler.enabled:
            with profiler.zone('SDF collision detection'):
                self.contacts = self.collider.compute(self.world)
            with profiler.zone('Joint preparation'):
                self.world.solve_joints(dt)
            with profiler.zone('Contact solve and integration'):
                self.world.solve_and_integrate(self.contacts, self.collider.contacts_ptr, dt)
            return
        self.contacts = self.collider.compute(self.world)
        self.world.solve_joints(dt)
        self.world.solve_and_integrate(self.contacts, self.collider.contacts_ptr, dt)


def build_scene(name='boxes', scale=1.0, *, iterations=50, seeds=5, device=0,
                num_x=1, num_z=1, stochastic_sampling=True, contact_hertz=60.,
                contact_damping_ratio=10., contact_speed=3., push_pass_friction=False,
                solver='pgs', pgs_substeps=1, copies=None, broadphase=None):
    """copies: which of the num_x * num_z scene copies (row-major over z, then x) this world simulates; default all.
    A scene split across GPUs gives each GPU's world its own share (see build_sharded_scene)."""
    global mmp
    if mmp is None:
        mmp = load_extension()
    if name not in SCENES:
        raise ValueError(f'unknown scene: {name}')
    scale = positive(scale)
    contact_hertz = positive(contact_hertz)
    contact_damping_ratio = positive(contact_damping_ratio)
    contact_speed = positive(contact_speed)
    num_x, num_z = positive_count(num_x), positive_count(num_z)
    if not hasattr(mmp, 'SdfCollider'):
        raise RuntimeError('This module needs a Metamorphysics build with the CUDA SDF addon.')
    scene = Scene(None, None, scale)

    if name == 'boxes':
        scene.target, scene.distance = (0, 2.5, 0), 13
        for level in range(7):
            for i in range(7 - level):
                scene.spawn('box', ((i - .5 * (6 - level)) * 1.05, .515 + level * 1.015, 0))
    elif name in ('falling-boxes', 'bend', 'twist', 'displace'):
        for layer in range(2):
            for z in range(2):
                for x in range(3):
                    p = ((x - 1) * 1.85 + scene.rng.uniform(-.1, .1),
                         2.2 + layer * 3 + .35 * (x + z),
                         (z - .5) * 1.55 + scene.rng.uniform(-.1, .1))
                    scene.spawn('plank' if name == 'falling-boxes' else name,
                                p, scene.orientation(), .9)
    elif name == 'gears':
        scene.target, scene.distance = (0, 2, 0), 9
        for i in range(10):
            scene.spawn('gear', (scene.rng.uniform(-.05, .05), .2 + i * .45,
                                scene.rng.uniform(-.05, .05)),
                        axis_angle((0, 1, 0), scene.rng.uniform(0, 2 * np.pi)), 1.5)
    elif name in ('chairs', 'bunnies', 'cows'):
        scene.distance = {'chairs': 7, 'bunnies': 7.5, 'cows': 9}[name]
        scene.target = (0, {'chairs': 1, 'bunnies': .8, 'cows': 1.2}[name], 0)
        if name == 'cows':
            scene.spawn('spikes', (0, .32, 0), size=4, static=True)
        for layer in range(2 if name == 'cows' else 3):
            for z in range(3):
                for x in range(3):
                    if name == 'chairs':
                        model, pos, size = 'chair', ((x - 1) * 1.4, .8 + layer * 1.6, (z - 1) * 1.3), 1.15
                    elif name == 'bunnies':
                        model, pos, size = 'bunny', ((x - 1) * 1.1 + .2 * layer, .8 + layer * 1.1, (z - 1) * 1.1), 1
                    else:
                        model, pos, size = 'cow', ((x - 1) * 1.3, 2.2 + layer * 1.2, (z - 1) * 1.3), 1.3
                    scene.spawn(model, pos, scene.orientation(), size)
    elif name == 'wheel':
        scene.target, scene.distance = (1, 1.2, 0), 13
        scene.spawn('wheel', (-6, 2, 0), axis_angle((1, 0, 0), .5 * np.pi), 1.2,
                    heavy=4, linear_velocity=(6, 0, 0), angular_velocity=(0, 0, -4))
        for row in range(4):
            for i in range(row + 1):
                scene.spawn('capsule', (3 + row * .8, .7, (i - .5 * row) * .9))
    elif name == 'primitives':
        scene.target, scene.distance = (0, 1, 0), 10
        names = ('box', 'sphere', 'capsule', 'cylinder', 'cone', 'torus')
        placements = []
        for n in range(48):
            layer, j = divmod(n, 16)
            z, x = divmod(j, 4)
            placements.append((names[n % 6], ((x - 1.5) * 1.3, 1 + layer * 1.4,
                                            (z - 1.5) * 1.3), scene.orientation()))
        # The OpenGL instance VBO groups meshes: create physics bodies in that
        # same order so direct GPU transform copies retain their 1:1 mapping.
        for shape, position, orientation in sorted(placements, key=lambda item: names.index(item[0])):
            scene.spawn(shape, position, orientation)
    # Bound a whole copy using rotated collision proxies, including static props.
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for placement in scene.placements:
        data = scene.assets[placement['name']]
        center = data['center'] if placement['name'] not in ANALYTIC else np.zeros(3)
        half = np.max(np.abs((data['bounds'] - center) * placement['size']), axis=0) + .025
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                            for z in (-1, 1)]) * half
        points = rotate(placement['orientation'], corners + center * placement['size'])
        points += placement['position']
        lower = np.minimum(lower, points.min(axis=0))
        upper = np.maximum(upper, points.max(axis=0))
    # Leave at least one scene-height of empty space for settling/toppling stacks.
    gap = max(2., upper[1] - lower[1])
    pitch = upper - lower + gap
    spread = np.array([(num_x - 1) * pitch[0], 0, (num_z - 1) * pitch[2]])
    scene.ground_half_extents = (max(60., max(abs(lower[0]), abs(upper[0])) + spread[0] / 2 + 10),
                                1.,
                                max(60., max(abs(lower[2]), abs(upper[2])) + spread[2] / 2 + 10))
    scene.single_distance = scene.distance
    scene.focus_offset = (
        float((num_x // 2) * pitch[0] - spread[0] / 2),
        0.0,
        float((num_z // 2) * pitch[2] - spread[2] / 2),
    )
    scene.distance += float(np.linalg.norm(spread))
    num_copies = num_x * num_z if copies is None else len(copies)
    capacity = max(128, 1 + len(scene.placements) * num_copies)
    world_kw = {'broadphase': broadphase} if broadphase else {}
    world = scene.world = mmp.World(max_bodies=capacity, device=device, **world_kw)
    world.set_gravity([0, -9.81, 0])
    world.set_solver('pgs')
    world.set_pgs(linear_slop=.01 * scale, warm_start_tolerance=.05 * scale,
                        contact_hertz=contact_hertz, contact_damping_ratio=contact_damping_ratio,
                        contact_speed=contact_speed)
    if push_pass_friction:
        world.set_pgs(push_pass_friction=True)
    if solver == 'pgs-classic':
        # Classic PGS with 20 iterations, warm starting, split-impulse Baumgarte (0.2, capped at 2 m/s)
        # beyond the allowed penetration, and light damping.
        world.set_pgs(manifold_model=False, warm_starting=True, split_impulse=True, baumgarte=.2,
                      slop=.01 * scale, max_correction=2. * scale, warm_start_tolerance=.05 * scale,
                      linear_damping=.05, substeps=pgs_substeps)
        world.set_num_solver_iterations(20)
        world.set_angular_damping(float(np.exp(-.3 / 240)))
    else:
        world.set_angular_damping(1.0)
    world.set_batch_cell_size(6 * scale)
    collider = scene.collider = MovableCollider(world, max_bodies=capacity, max_pairs=capacity * 64)
    collider.configure(iterations=iterations, seeds=seeds, margin=.02 * scale, contact_offset=.02 * scale,
                       tolerance=.01 * scale, epsilon=.1 * scale ** 2, alpha=.01,
                       stochastic_sampling=stochastic_sampling, cache_replacement_threshold=.01 * scale)
    half = np.asarray(scene.ground_half_extents) * scale
    ground_shape = collider.register_shape('box', half.tolist(), np.r_[-half, half].tolist())
    proxy = world.register_box_shape(*half.tolist())
    ground = world.add_body(0, [0, -scale, 0], [0, 0, 0, 1], proxy, friction=.5)
    collider.set_body_shape(ground, ground_shape)
    scene.visuals.append(('ground', 1, np.zeros(3), (.6, .62, .65)))
    # Keep each mesh's bodies contiguous for the renderer's direct GPU VBO copy.
    names = dict.fromkeys(p['name'] for p in scene.placements)
    offsets = np.array([[x * pitch[0], 0, z * pitch[2]]
                        for z in range(num_z) for x in range(num_x)]) - spread / 2
    if copies is not None:
        offsets = offsets[list(copies)]
    for model in names:
        placements = [p for p in scene.placements if p['name'] == model]
        scene.add_copies(placements, offsets)
    world.finalize()
    return scene


class ShardedScene:
    """The scene copies of one build_scene() split over several GPUs, one world and collider per GPU. The copies
    never touch, so the shards just step in parallel. `world` presents them as one (body i is visuals[i]), so the
    headless checks and the viewer work unchanged."""

    def __init__(self, shards, devices):
        self.shards, self.devices = shards, devices
        first = shards[0]
        self.scale, self.target, self.distance = first.scale, first.target, first.distance
        self.single_distance, self.focus_offset = first.single_distance, first.focus_offset
        self.assets, self.ground_half_extents = first.assets, first.ground_half_extents
        self.pool = ThreadPoolExecutor(max_workers=len(shards))
        self.contacts = 0
        # Global render order: the ground (once), then each model's bodies, shard after shard - the order the viewer
        # registers its instances in. ids[k][b] is shard k's body b in that order.
        self.visuals = [first.visuals[0]]
        ids = [np.full(len(s.visuals), -1, np.int64) for s in shards]
        ids[0][0] = 0
        names = list(dict.fromkeys(v[0] for v in first.visuals[1:]))
        for name in names:
            for k, s in enumerate(shards):
                for b, v in enumerate(s.visuals):
                    if b and v[0] == name:
                        ids[k][b] = len(self.visuals)
                        self.visuals.append(v)
        self.slots = ids
        # Each shard's ground sits at the same place; only the first is drawn. The others still get a global id
        # (after the drawn bodies) so every body of every world is addressable.
        global_ids, next_free = [], len(self.visuals)
        for row in ids:
            row = row.copy()
            for b in np.nonzero(row < 0)[0]:
                row[b] = next_free
                next_free += 1
            global_ids.append(row)
        self.world = multigpu.ShardedWorld([s.world for s in shards], ids=global_ids, gl_device=None, router_slots=ids)

    def step(self, dt, profiler=None):
        def run(shard):
            mmp.set_device(shard.world.device)  # this thread drives that GPU: profiler zones are filed under it
            shard.step(dt, profiler)
        list(self.pool.map(run, self.shards))
        self.contacts = sum(s.contacts for s in self.shards)


def build_sharded_scene(name, scale, devices, *, num_x=1, num_z=1, **kwargs):
    """build_scene() with its num_x * num_z copies divided among `devices`."""
    copies = list(range(positive_count(num_x) * positive_count(num_z)))
    if len(copies) < len(devices):
        raise SystemExit(f'--gpus: {len(devices)} GPUs need at least that many scene copies; '
                         f'{num_x} x {num_z} = {len(copies)} (give larger NUM_X NUM_Z)')
    shards = []
    for device, share in zip(devices, multigpu.split_evenly(copies, len(devices))):
        shards.append(build_scene(name, scale, num_x=num_x, num_z=num_z, device=device, copies=share, **kwargs))
    return ShardedScene(shards, devices)


def run_headless(scene, args):
    frames = args.steps if args.steps >= 0 else 240
    profiler = profiling.Profiler(args.profile, 'sdf_dcd.py headless', unit='frame')
    start = time.perf_counter()
    maximum_contacts = 0
    for _ in range(frames):
        for _ in range(args.substeps):
            scene.step(1 / 60 / args.substeps, profiler)
            maximum_contacts = max(maximum_contacts, scene.contacts)
        with profiler.zone('State download and validation'):
            positions = np.asarray(scene.world.get_positions()).reshape(-1, 3)
            rotations = np.asarray(scene.world.get_orientations()).reshape(-1, 4)
            if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
                raise AssertionError('Non-finite body state')
        profiler.frame()
    elapsed = time.perf_counter() - start
    profiler.report()
    print(f'{args.scene}: {scene.world.num_bodies} bodies, {frames} frames, '
          f'{elapsed * 1000 / max(frames, 1):.3f} ms/frame (including validation downloads), '
          f'peak {maximum_contacts} contact manifolds')
    if args.check and frames:
        lowest = np.inf
        for body, (name, size, center, _) in enumerate(scene.visuals[1:], 1):
            vertices = (scene.assets[name]['vertices'] - center) * size * scene.scale
            points = rotate(rotations[body], vertices) + positions[body]
            lowest = min(lowest, float(points[:, 1].min()))
        print(f'lowest surface: {lowest / scene.scale:.5f} scene units')
        if lowest < -.15 * scene.scale:
            raise AssertionError('A body passed through the floor')
        if frames >= 120 and not maximum_contacts:
            raise AssertionError('No contacts were generated')
        print('OK: finite state and floor penetration is within the check tolerance.')


def run_viewer(scene, args):
    from example_viewer import tiny_viewer
    p = tiny_viewer()
    app = newton_viewer.create_app(args, p, 'Metamorphysics CUDA SDF: ' + args.scene,
        maxNumObjectCapacity=scene.world.num_bodies + 16, **viewer_options.window_kwargs(args))
    app.renderer.init()
    if not app.set_vsync(bool(args.vsync)):
        raise RuntimeError('Could not set the requested VSYNC mode')
    camera = newton_viewer.create_camera(app, p)
    camera.set_camera_up_axis(1)
    closeup = getattr(args, 'closeup', False)
    view_distance = (scene.single_distance if closeup else scene.distance) * scene.scale
    view_target = (np.asarray(scene.target) + (np.asarray(scene.focus_offset) if closeup else 0.0)) * scene.scale
    camera.set_camera_distance(view_distance)
    camera.set_camera_pitch(-20)
    camera.set_camera_yaw(34)
    camera.set_camera_target_position(*view_target.tolist())
    app.renderer.set_camera(camera)
    # Register a complete mesh group at once: each registration rebuilds the
    # renderer's instance storage, so one call per body makes setup quadratic.
    # The first frame copies real poses directly from CUDA before rendering.
    origin = p.TinyVector3f(0, 0, 0)
    identity = p.TinyQuaternionf(0, 0, 0, 1)
    colors, scalings = {}, {}
    for name, group in groupby(scene.visuals, key=lambda visual: visual[0]):
        instances = list(group)
        center = instances[0][2]
        if name == 'ground':
            shape = app.register_cube_shape(1, 1, 1, -1, 4)
            sizes = [p.TinyVector3f(*(np.asarray(scene.ground_half_extents) * scene.scale))]
        else:
            data = scene.assets[name]
            vertices = data['vertices'] - center
            packed = np.zeros((len(vertices), 9), dtype=np.float32)
            packed[:, :3] = vertices
            packed[:, 4:7] = data['normals']
            shape = app.renderer.register_shape(packed.ravel().tolist(),
                data['indices'].tolist(), -1, False)
            for _, size, _, _ in instances:
                if size not in scalings:
                    scalings[size] = p.TinyVector3f(*([size * scene.scale] * 3))
            sizes = [scalings[size] for _, size, _, _ in instances]
        for _, _, _, color in instances:
            if color not in colors:
                colors[color] = p.TinyVector3f(*color)
        count = len(instances)
        app.renderer.register_graphics_instances(shape, [origin] * count, [identity] * count,
            [colors[color] for _, _, _, color in instances], sizes, 1, True)
    app.renderer.write_transforms()
    assert app.renderer.get_total_num_instances() == len(scene.visuals)
    picker = None
    if not args.no_picking and isinstance(scene, ShardedScene):
        print('mouse picking is off with several GPUs', flush=True)
    elif not args.no_picking:
        import picking
        picker = picking.MousePicker(app, scene.world, p, camera, scale=scene.scale)
        picker.set_camera_state(34, -20, view_distance)
    frame = 0
    if args.capture:
        args.capture[0].mkdir(parents=True, exist_ok=True)
    profiler = profiling.Profiler(args.profile, 'sdf_dcd.py', unit='frame')
    mover = viewer_sync.Mover(scene.world, args, app=app, title='Metamorphysics SDF: ' + args.scene)
    with video_capture.recording(args, 60) as video:
        while not app.window.requested_exit() and not video.finished:
            mover.update()
            for _ in range(args.substeps):
                scene.step(1 / 60 / args.substeps, profiler)
            if picker:
                with profiler.zone('Picking'):
                    picker.update()
            with profiler.zone('Transform sync'):
                viewer_sync.draw(app, scene.world)   # (the interop, or host arrays: whatever device it is on now)
            with profiler.zone('Render submission'):
                app.renderer.update_camera(1)
                projection = list(app.renderer.projection_matrix)
                near, far = .01 * scene.scale, max(1000, 4 * scene.distance) * scene.scale
                projection[10] = -(far + near) / (far - near)
                projection[14] = -2 * far * near / (far - near)
                app.renderer.projection_matrix = projection
                if args.capture and (frame + 1) % args.capture[1] == 0:
                    app.dump_next_frame_to_png(str(args.capture[0] / f'frame_{frame + 1:05d}.png'))
                app.renderer.render_scene()
            with profiler.zone('Swap buffers and capture'):
                video.capture()
                app.swap_buffer()
            frame += 1
            profiler.frame()
            if args.screenshot and frame == (args.steps if args.steps > 0 else 90):
                app.dump_next_frame_to_png(args.screenshot)
                app.renderer.render_scene()
                app.swap_buffer()
                print('wrote', args.screenshot)
                break
            if args.steps >= 0 and frame >= args.steps:
                break
    profiler.report()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module-dir', type=Path, help='load the extension from this build directory')
    parser.add_argument('--scene', choices=SCENES, default='boxes')
    parser.add_argument('--scale', type=positive, default=1.)
    parser.add_argument('num_x', nargs='?', type=positive_count, default=1, help='scene copies along horizontal X (default: 1)')
    parser.add_argument('num_z', nargs='?', type=positive_count, default=1, help='scene copies along horizontal Z (default: 1)')
    parser.add_argument('--solver', choices=('pgs', 'pgs-classic'), default='pgs',
                        help="contact solver: 'pgs' is PGS's default manifold model, and "
                             "'pgs-classic' the classic batched PGS with its sequential-impulse options "
                             "(default: pgs)")
    parser.add_argument('--pgs-substeps', type=positive_count, default=1,
                        help='--solver pgs-classic: internal sub-steps per collision step (default: 1)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--steps', type=int, default=-1, help='number of 60 Hz frames')
    parser.add_argument('--substeps', type=int, default=4, help='collision/physics steps per frame (default: 4)')
    parser.add_argument('--contact-hertz', type=positive, default=60., help='PGS contact frequency in Hz (default: 60)')
    parser.add_argument('--contact-damping-ratio', type=positive, default=10., help='PGS contact damping ratio (default: 10)')
    parser.add_argument('--contact-speed', type=positive, default=3., help='maximum contact push-out speed in m/s (default: 3)')
    parser.add_argument('--push-pass-friction', action=argparse.BooleanOptionalAction, default=False,
                        help='pgs: also apply friction in the push pass, not only the relax pass (default: off)')
    parser.add_argument('--iterations', type=int, default=50, help='Nelder-Mead iterations per seed')
    parser.add_argument('--seeds', type=int, default=5, help='total seed budget per overlapping pair, including cached points (1..16)')
    parser.add_argument('--no-stochastic-sampling', action='store_true',
                        help='use an unjittered low-discrepancy sequence instead of pseudorandom collision seeds')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--profile', action='store_true', help=profiling.PROFILE_HELP)
    profiling.add_tables_argument(parser)
    parser.add_argument('--no-picking', action='store_true')
    parser.add_argument('--screenshot')
    parser.add_argument('--closeup', action='store_true',
                        help='frame a central scene copy up close even on a multi-copy grid')
    parser.add_argument('--capture', nargs=2, metavar=('DIR', 'N'),
                        help='save every Nth viewer frame as frame_*.png for dashboard previews')
    vsync_options = parser.add_mutually_exclusive_group()
    vsync_options.add_argument('--vsync', dest='vsync', action='store_true', default=False,
                               help='enable display synchronization (default: off)')
    vsync_options.add_argument('--no-vsync', dest='vsync', action='store_false',
                               help='disable display synchronization (the default)')
    multigpu.add_arguments(parser)
    viewer_options.add_arguments(parser)
    viewer_sync.add_arguments(parser)
    newton_viewer.add_arguments(parser)
    video_capture.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.steps < -1 or min(args.substeps, args.iterations, args.seeds) < 1 or args.seeds > 16:
        parser.error('steps must be -1 or nonnegative; substeps and iterations must be positive; seeds must be 1..16')
    if args.screenshot and (args.headless or args.check):
        parser.error('--screenshot requires the viewer')
    if args.capture:
        if args.headless or args.check:
            parser.error('--capture requires the viewer')
        try:
            args.capture = (Path(args.capture[0]), positive_count(args.capture[1]))
        except argparse.ArgumentTypeError as error:
            parser.error(f'--capture interval {error}')
    video_capture.validate(args, parser, viewer=not (args.headless or args.check))
    return args


def main():
    global mmp
    args = parse_args()
    multigpu.configure(args)
    devices = multigpu.parse_gpus(args.gpus)
    if args.gpus != '0' and len(devices) == 1:
        args.device = devices[0]  # --gpus 1 is --device 1
    mmp = load_extension(args.module_dir)
    options = dict(iterations=args.iterations, seeds=args.seeds, num_x=args.num_x, num_z=args.num_z,
                   stochastic_sampling=not args.no_stochastic_sampling,
                   contact_hertz=args.contact_hertz, contact_damping_ratio=args.contact_damping_ratio,
                   contact_speed=args.contact_speed, push_pass_friction=args.push_pass_friction,
                   solver=args.solver, pgs_substeps=args.pgs_substeps)
    if len(devices) > 1:
        # The scene copies are independent, so each GPU simulates its own share of them.
        scene = build_sharded_scene(args.scene, args.scale, devices, **options)
        print(f'{len(devices)} GPUs: {args.num_x * args.num_z} scene copies split ' +
              ', '.join(f'GPU {d}: {s.world.num_bodies - 1} bodies' for d, s in zip(devices, scene.shards)), flush=True)
    else:
        scene = build_scene(args.scene, args.scale, device=args.device, **options)
    print('solver:', scene.world.describe_solver())
    if args.headless or args.check:
        run_headless(scene, args)
    else:
        run_viewer(scene, args)
        import picking
        picking.exit_now()


if __name__ == '__main__':
    main()
