"""piper_pick.py and piper_imgui.py across several GPUs: each GPU simulates its own share of the setups.

The setups (a robot, its table and a cube) never touch each other, so a grid of them splits into independent
shards: one PiperScene, with its own world and GPU stages, per device, built for a contiguous share of the grid and
stepped in parallel threads. ShardedPiper presents the shards as one scene, so the headless runs, the viewer and the
checks work unchanged. Bodies are numbered shard after shard.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import metamorphysics as mmp
import multigpu


class _RenderRouter:
    """Stands in for PiperGPU's render stage: each shard's transforms go to the instances of its own bodies."""

    def __init__(self, scene):
        self.scene = scene

    def set_render_order(self, body_indices):
        """body_indices[j]: the (global) body drawn as instance j."""
        scene = self.scene
        slots = [np.full(w.num_bodies, -1, np.int32) for w in scene.worlds]
        for instance, body in enumerate(body_indices):
            shard = scene.world.shard_of(body)
            slots[shard][scene.world._local[body]] = instance
        scene.world._router = multigpu.InstanceRouter(scene.worlds, slots, gl_device=None)
        scene.render_count = len(body_indices)

    def transforms(self, positions, orientations):
        self.scene.world._router.sync(positions, orientations, 0)


class ShardedPiper:
    def __init__(self, args, scene_class, devices, **scene_kwargs):
        cells = [(x, y) for y in range(args.dim_y) for x in range(args.dim_x)]
        if len(cells) < len(devices):
            raise SystemExit('--gpus: %d GPUs need at least that many setups; %d x %d = %d' %
                             (len(devices), args.dim_x, args.dim_y, len(cells)))
        self.args = args
        self.devices = devices
        self.shards = []
        for device, share in zip(devices, multigpu.split_evenly(cells, len(devices))):
            # One model and one state machine for all: the shards follow the same sequence.
            shared = {}
            if self.shards:
                shared['model'] = self.shards[0].model
                if hasattr(self.shards[0], 'machine'):
                    shared['machine'] = self.shards[0].machine
            self.shards.append(scene_class(args, cells=share, device=device, **shared, **scene_kwargs))
        self.shared_machine = hasattr(self.shards[0], 'machine')
        self.worlds = [s.world for s in self.shards]
        self.world = multigpu.ShardedWorld(self.worlds)
        self.pool = ThreadPoolExecutor(max_workers=len(self.shards))
        offsets = self.world.offsets
        # Setups, visuals and static bodies in global body numbers.
        self.setups, self.visuals, self.static_bodies = [], [], set()
        for k, s in enumerate(self.shards):
            o = int(offsets[k])
            for setup in s.setups:
                g = dict(setup)
                g['bodies'] = {name: b + o for name, b in setup['bodies'].items()}
                g['cube'] = setup['cube'] + o
                g['joints'] = [(uid, a + o, b + o, pa, pb, kind) for uid, a, b, pa, pb, kind in setup['joints']]
                self.setups.append(g)
            self.visuals.extend(s.visuals)
            self.static_bodies.update(b + o for b in getattr(s, 'static_bodies', ()))
        import viewer_sync
        mmp.set_device(viewer_sync.gl_device())  # building the shards may have left another GPU current
        self.gpu = _RenderRouter(self)
        self.time = 0.0
        self.num_contacts = 0

    def __getattr__(self, name):
        # Scene-wide parameters and helpers that do not depend on the shard.
        if name.startswith('_') or name in ('shards',):
            raise AttributeError(name)
        return getattr(self.shards[0], name)

    @property
    def samples(self):
        return [row for s in self.shards for row in s.samples]

    def step(self, *args):
        if self.shared_machine:
            list(self.pool.map(lambda s: self._on_device(s, lambda: s.step(advance=False)), self.shards))
            self.time += self.args.dt
            self.machine.advance(self.args.dt)
        else:
            list(self.pool.map(lambda s: self._on_device(s, lambda: s.step(*args)), self.shards))
        self.num_contacts = sum(s.num_contacts for s in self.shards)

    @staticmethod
    def _on_device(shard, fn):
        mmp.set_device(shard.world.device)  # this thread drives that GPU: zones are filed under it
        return fn()

    def control(self, *args):
        for s in self.shards:
            s.control(*args)

    def measure(self, t):
        return [row for s in self.shards for row in s.measure(t)]

    def check(self):
        for s in self.shards:
            s.check()

    def set_grip_force(self, force):
        for s in self.shards:
            s.set_grip_force(force)

    def refresh_constraints(self):
        for s in self.shards:
            s.refresh_constraints()

    def ray_fingers(self, origin, target):
        best = None
        for k, s in enumerate(self.shards):
            hit = s.ray_fingers(origin, target)
            if hit is not None and (best is None or hit['fraction'] < best['fraction']):
                best = dict(hit, body=int(hit['body']) + int(self.world.offsets[k]))
        return best

    def joint_state(self, setup, p, q):
        return self.shards[0].joint_state(setup, p, q)
