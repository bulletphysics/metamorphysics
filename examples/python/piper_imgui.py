"""AgileX Piper grasps a 2 cm textured cube, driven from an ImGui state-machine panel.

python piper_imgui.py                        # sequence loaded but suspended: press Resume
python piper_imgui.py --autostart            # run the sequence straight away
python piper_imgui.py --sequence my.json     # load (and Save to) a step list
python piper_imgui.py --headless --check     # run the sequence without a window, assert the hold
python piper_imgui.py 4 4 --closeup          # close-up on a central arm of a grid

The same scene and physics as piper_pick.py, but the hard-coded pick script is replaced
by a state machine: an editable list of steps - go down, go up, close gripper, open
gripper, rotate base, wait - each with its own duration. The panel runs, pauses, loops,
jumps to and edits steps while the robot moves, and its Manual buttons run single steps.
Every step eases from wherever the arm is to its target, so steps can follow in any order.
Mouse: right-drag pulls the cube or a robot link, left-drag orbits, middle-drag pans,
the wheel zooms, WASD/QE fly.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

_COMMON = str(Path(__file__).resolve().parent / 'common')
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import demo_scale
import multigpu
import numpy as np
import picking
import profiling
import video_capture
import viewer_options
import viewer_sync
from example_viewer import load_extension, tiny_viewer
from piper_pick_assets import PiperModel, VISUAL_ASSETS, assets, load_obj_render_mesh, pose, transform

TABLE_TOP = .625
CUBE_SIDE = .02
CUBE_MASS = .005
PICK_X = .25
CLEARANCE = .002   # Go down stops with the fingertips (the gripper's lowest point) this far above the table
SAG = .0013        # what the arm still sags at the pick pose with --joint-hertz 240 / --arm-gain .3 (measured)
PICK_Z = CLEARANCE + SAG
LIFT = .09
WAIT_SECONDS = 0.5
SETTLE_SECONDS = 0.15
REACH_SECONDS = 3.0
GRIP_SECONDS = 1.0
LIFT_SECONDS = 3.0
HOLD_SECONDS = 12.0
HOLD_ROTATE = 60.0
BASE_LIMIT = 150.0   # degrees, joint1 of the URDF
FINGER_BOXES = [([0, -.011, .002], [.012, .011, .002]), ([0, -.0485, .012], [.014, .0265, .006])]
JAW_OPEN = .025      # m, each jaw's travel from closed
MIRROR_FORCE = 20.0  # N, servo limit of the jaw that mirrors the gripping one (see JawMirror)

ACTIONS = {
    'Go down': ('down', 1.0),
    'Go up': ('down', 0.0),
    'Close gripper': ('opening', 0.0),
    'Open gripper': ('opening', 1.0),
    'Rotate base': ('yaw', None),     # target is the step's degrees
    'Wait': (None, None),
}
ACTION_NAMES = list(ACTIONS)


def make_step(action, seconds, degrees=0.0):
    return dict(action=action, seconds=float(seconds), degrees=float(degrees))


def default_sequence(args):
    """piper_pick.py's script as steps: pick, hold while swinging out and back, put down, retreat."""
    steps = [make_step('Wait', WAIT_SECONDS), make_step('Go down', args.reach_seconds),
             make_step('Close gripper', args.grip_seconds),
             make_step('Wait', SETTLE_SECONDS), make_step('Go up', args.lift_seconds)]
    if args.hold_rotate and args.hold_seconds > 0:
        steps += [make_step('Rotate base', args.hold_seconds / 2, args.hold_rotate),
                  make_step('Rotate base', args.hold_seconds / 2, 0)]
    elif args.hold_seconds > 0:
        steps.append(make_step('Wait', args.hold_seconds))
    return steps + [make_step('Go down', args.lift_seconds), make_step('Open gripper', args.grip_seconds),
                    make_step('Go up', args.reach_seconds)]


def load_sequence(path):
    steps = [make_step(s['action'], s['seconds'], s.get('degrees', 0.0)) for s in json.loads(Path(path).read_text())]
    for s in steps:
        if (s['action'] not in ACTIONS or not math.isfinite(s['seconds']) or s['seconds'] < 0
                or not math.isfinite(s['degrees'])):
            raise ValueError(f'{path}: bad step {s}; actions are {", ".join(ACTION_NAMES)} with seconds >= 0')
    return steps


def hold_window(steps):
    """(start, end) simulated seconds in which a sequence started at t=0 holds the cube up."""
    t, closed, lifted = 0.0, False, None
    for s in steps:
        action = s['action']
        if lifted is not None and action in ('Go down', 'Open gripper'):
            return lifted + .5, t
        closed = (closed or action == 'Close gripper') and action != 'Open gripper'
        t += s['seconds']
        if action == 'Go up' and closed and lifted is None:
            lifted = t
    return (lifted + .5, t) if lifted is not None else None


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


class StateMachine:
    """Plays a list of steps on simulated time. Each step eases one state variable from its value
    when the step began to the step's target, so the arm moves smoothly whatever came before."""

    def __init__(self, steps, loop=False):
        self.steps = steps
        self.loop = loop
        self.state = dict(down=0.0, opening=1.0, yaw=0.0)
        self.program = None
        self.index = 0
        self.elapsed = 0.0
        self.origin = 0.0
        self.paused = False

    @property
    def running_sequence(self):
        return self.program is self.steps

    def current(self):
        return self.program[self.index] if self.program and self.index < len(self.program) else None

    def progress(self):
        s = self.current()
        return 1.0 if s is None or s['seconds'] <= 0 else min(1.0, self.elapsed / s['seconds'])

    def start(self, index=0):
        self.program, self.paused = self.steps, False
        self._begin(index) if index < len(self.steps) else self.stop()

    def run(self, s):
        self.program, self.paused = [s], False
        self._begin(0)

    def stop(self):
        self.program = None

    def restart_current(self):
        if self.running_sequence:
            self.start(self.index)

    def _begin(self, index, elapsed=0.0):
        self.index, self.elapsed = index, elapsed
        key = ACTIONS[self.program[index]['action']][0]
        self.origin = self.state[key] if key else 0.0

    def advance(self, dt):
        if self.program is None or self.paused:
            return
        self.elapsed += dt
        for _ in range(len(self.program) + 1):
            s = self.current()
            if s is None:
                return self.stop()
            key, target = ACTIONS[s['action']]
            if key:
                target = s['degrees'] if target is None else target
                self.state[key] = self.origin + (target - self.origin) * smooth(self.progress())
            if self.elapsed < s['seconds']:
                return
            carry = self.elapsed - s['seconds']
            if self.index + 1 < len(self.program):
                self._begin(self.index + 1, carry)
            elif self.loop and self.running_sequence and sum(x['seconds'] for x in self.program) > 0:
                self._begin(0, carry)
            else:
                return self.stop()

    def joints(self, qhover, qpick):
        q = qhover + (qpick - qhover) * self.state['down']
        q[0] += math.radians(self.state['yaw'])
        return q


def describe(s):
    return f"{s['action']} {s['degrees']:+.0f} deg" if s['action'] == 'Rotate base' else s['action']


def gripper_clock(opening):
    """Invert the motors kernel's smoothstep jaw-closing clock (2.5..3.15 s) to opening fraction."""
    closed = min(1.0, max(0.0, 1.0 - opening))
    return 2.5 + .65 * (.5 - math.sin(math.asin(1.0 - 2.0 * closed) / 3.0))


def _jaw_mirror_kernel():
    import warp as wp

    @wp.func
    def slider_position(bodies: wp.array(dtype=float), joints: wp.array(dtype=float), ints: wp.array(dtype=wp.int32),
                        c: int, body_stride: int, quat: int):
        a = ints[c + 1] * body_stride
        b = ints[c + 2] * body_stride
        qa = wp.quat(bodies[a + quat], bodies[a + quat + 1], bodies[a + quat + 2], bodies[a + quat + 3])
        qb = wp.quat(bodies[b + quat], bodies[b + quat + 1], bodies[b + quat + 2], bodies[b + quat + 3])
        d = (wp.vec3(bodies[b], bodies[b + 1], bodies[b + 2])
             + wp.quat_rotate(qb, wp.vec3(joints[c + 8], joints[c + 9], joints[c + 10]))
             - wp.vec3(bodies[a], bodies[a + 1], bodies[a + 2])
             - wp.quat_rotate(qa, wp.vec3(joints[c + 4], joints[c + 5], joints[c + 6])))
        return wp.dot(d, wp.normalize(wp.quat_rotate(qa, wp.vec3(joints[c + 16], joints[c + 17], joints[c + 18]))))

    @wp.kernel
    def mirror(bodies: wp.array(dtype=float), joints: wp.array(dtype=float), ints: wp.array(dtype=wp.int32),
               stride: int, body_stride: int, quat: int, motor: int):
        s = wp.tid()
        joints[(8 * s + 7) * stride + motor] = -slider_position(
            bodies, joints, ints, (8 * s + 6) * stride, body_stride, quat
        )

    return wp, mirror


class JawMirror:
    """Couples each gripper's jaws so joint8 mirrors joint7's measured rail position.
    Uses a Warp kernel on GPU when warp-lang is installed, else falls back cleanly to host numpy."""

    def __init__(self, scene):
        self.world, self.mmp = scene.world, scene.mmp
        self.count = len(scene.setups)
        joint, body = self.mmp.struct_layout['MMP_GpuGenericConstraint'], self.mmp.struct_layout['MMP_RigidBodyData']
        if joint['size'] < 128 or joint['size'] % 4 != 0 or joint['motor'] != 96 or joint['rbA'] != 4 or body['pos'] != 0:
            raise RuntimeError('MMP_GpuGenericConstraint layout changed: update JawMirror (or use --independent-jaws)')
        self.stride, self.motor = joint['size'] // 4, joint['motor'] // 4
        self.body_stride, self.quat = body['size'] // 4, body['quat'] // 4
        self.wp = self.kernel = None
        self._no_warp = False
        self.rebind()

    def rebind(self):
        w = self.world
        self._bound = (w.device, w.bodies_ptr)
        if w.device == 'cpu' or self._no_warp:
            self.device = None
        else:
            if self.wp is None:
                try:
                    self.wp, self.kernel = _jaw_mirror_kernel()
                except ImportError:
                    self._no_warp = True
                    self.device = None
                    self.refresh()
                    return
            self.device = self.wp.get_device(f'cuda:{w.device}')
            self.stream = self.wp.Stream(device=self.device, cuda_stream=w.stream_ptr)
            self.bodies = self.wp.array(ptr=w.bodies_ptr, shape=(w.num_bodies * self.body_stride,),
                                        dtype=self.wp.float32, device=self.device)
        self.refresh()

    def refresh(self):
        if self.device is None:
            return
        ptr, size = self.world.constraints_ptr, self.world.num_constraints * self.stride
        self.joints = self.wp.array(ptr=ptr, shape=(size,), dtype=self.wp.float32, device=self.device)
        self.ints = self.wp.array(ptr=ptr, shape=(size,), dtype=self.wp.int32, device=self.device)

    def launch(self):
        if (self.world.device, self.world.bodies_ptr) != self._bound:
            self.rebind()
        if self.device is None:
            return self.mirror_on_host()
        self.wp.launch(self.kernel, dim=self.count, stream=self.stream,
                       inputs=[self.bodies, self.joints, self.ints, self.stride, self.body_stride, self.quat, self.motor])

    def mirror_on_host(self):
        w = self.world
        engine = getattr(w, 'engine', self.mmp)
        w.synchronize()
        bodies = np.frombuffer(engine.download_device(w.bodies_ptr, w.num_bodies * self.body_stride * 4),
                               np.float32).reshape(-1, self.body_stride)
        joints = np.frombuffer(engine.download_device(w.constraints_ptr, w.num_constraints * self.stride * 4),
                               np.float32).reshape(-1, self.stride).copy()
        jaw7 = joints[8 * np.arange(self.count) + 6]
        a, b = (jaw7[:, 1:3].view(np.int32)).T
        qa, qb = bodies[a, self.quat:self.quat + 4], bodies[b, self.quat:self.quat + 4]

        def rotate(q, v):
            t = 2 * np.cross(q[:, :3], v)
            return v + q[:, 3:4] * t + np.cross(q[:, :3], t)

        d = bodies[b, :3] + rotate(qb, jaw7[:, 8:11]) - bodies[a, :3] - rotate(qa, jaw7[:, 4:7])
        axis = rotate(qa, jaw7[:, 16:19])
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        joints[8 * np.arange(self.count) + 7, self.motor] = -np.einsum('ij,ij->i', d, axis)
        engine.upload_device(w.constraints_ptr, joints.tobytes())


class PiperScene:
    def __init__(self, args, cells=None, device=None, model=None, machine=None):
        self.args = args
        cells = [(x, y) for y in range(args.dim_y) for x in range(args.dim_x)] if cells is None else list(cells)
        self.scale = demo_scale.factor(args)
        self.mmp = load_extension(args.module_dir, require_dvi=True)
        self.profiler = profiling.Profiler(getattr(args, 'profile', False), 'piper_imgui.py')
        if not hasattr(self.mmp.World, 'create_slider_constraint'):
            raise RuntimeError('Rebuild Metamorphysics: this example needs slider joints and PGS joint routing.')
        self.model = model or PiperModel(assets(args.asset_dir))
        world_kw = {'broadphase': args.broadphase} if getattr(args, 'broadphase', None) else {}
        self.world = self.mmp.World(device=multigpu.device() if device is None else device,
                                    max_bodies=16 * len(cells) + 1, max_pairs_per_body=128,
                                    max_mesh_vertices=16384, max_mesh_triangles=32768, **world_kw)
        w = self.world
        w.set_solver('pgs')
        w.set_inertia_model('shape')
        grid_x = min(64, 2 ** max(1, (2 * args.dim_x - 1).bit_length()))
        grid_y = min(64, 2 ** max(1, (2 * args.dim_y - 1).bit_length()))
        w.set_solver_grid_dimensions([grid_x, grid_y, 2])
        demo_scale.configure_world(w, self.scale, 1.0)
        w.set_gravity([0, 0, -9.81])
        pgs_kwargs = dict(
            substeps=args.sub_steps, linear_slop=.0002 * self.scale, contact_speed=args.contact_speed,
            contact_hertz=args.contact_hertz, contact_damping_ratio=3, warm_start_tolerance=.002 * self.scale,
            joint_hertz=args.joint_hertz,
        )
        try:
            w.set_pgs(**pgs_kwargs)
        except TypeError:
            pgs_kwargs.pop('joint_hertz', None)
            w.set_pgs(**pgs_kwargs)
        w.set_joint_coupling_iterations(args.coupling_iterations)
        w.set_dvi(iterations=args.dvi_iterations, coupling_iterations=args.dvi_coupling_iterations, alpha=.001,
                  regularization=1e-8, single_precision=args.dvi_single_precision)
        self.visuals, self.filters, self.setups = [], [], []
        self.static_bodies = set()
        self.shapes = {}
        self._rig = None
        self.qpick = self.model.ik(np.array([PICK_X, 0, PICK_Z]), np.array([0, 1.6, -.8, 0, .8, 0]))
        self.qhover = self.model.ik(np.array([PICK_X, 0, PICK_Z + LIFT]), self.qpick)
        self.qstart = self.qhover.copy()
        self.fk0 = self.model.fk(self.qstart)
        offsets = {(x, y): np.array([(x - (args.dim_x - 1) / 2) * 1.9, (y - (args.dim_y - 1) / 2) * 1.5, 0])
                   for x, y in cells}
        floor_half = [max(abs(o[0]) for o in offsets.values()) + .95,
                      max(abs(o[1]) for o in offsets.values()) + .75, .025]
        self.add_box(0, [0, 0, -.025], floor_half, 'floor', [0.22, .26, .30])
        for x, y in cells:
            mode = args.solvers[(y * args.dim_x + x) % len(args.solvers)]
            self.add_setup(offsets[(x, y)], mode, x, y)
        hinge_uids = [uid for setup in self.setups for uid in setup['hinges']]
        w.set_hinge_motors(hinge_uids, [0.] * len(hinge_uids), [0.] * len(hinge_uids),
                           position_gain=args.arm_gain, max_torque=35)
        self.set_jaw_motors(args.grip_force, JAW_OPEN * self.scale)
        w.finalize()
        from piper_pick_gpu import PiperGPU
        self.gpu = PiperGPU(self)
        self.mirror = None if args.independent_jaws else JawMirror(self)
        self.machine = machine or StateMachine(args.steps, loop=args.loop)
        self.time = 0.0
        self.commanded = None
        self.control()
        self.samples = []
        self.num_contacts = 0

    def add_box(self, mass, position, half, visual, color, friction=.8):
        half = demo_scale.lengths(half, self.scale)
        position = demo_scale.lengths(position, self.scale)
        key = tuple(half)
        if key not in self.shapes:
            self.shapes[key] = self.world.register_box_shape(*half)
        body = self.world.add_body(mass, list(position), shape=self.shapes[key], friction=friction)
        if mass == 0:
            self.static_bodies.add(body)
        self.visuals.append(dict(kind=visual, half=half, color=color))
        self.filters.append((1, 0x7fffffff))
        return body

    def rig(self):
        if self._rig is not None:
            return self._rig
        w, m = self.world, self.model
        base = transform([-.35, 0, TABLE_TOP])
        links, bodyposes = [], {}
        for name, link in m.links.items():
            if name not in self.shapes:
                if name in ('link7', 'link8'):
                    children = []
                    for center, half in FINGER_BOXES:
                        child = w.register_box_shape(*demo_scale.lengths(half, self.scale))
                        local = np.linalg.inv(link['com']) @ transform(center)
                        pos, orn = pose(local)
                        children.append((child, demo_scale.lengths(pos, self.scale), orn))
                    self.shapes[name] = w.register_compound_shape(children)
                else:
                    directions = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
                                           for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
                    vertices = np.asarray(link['mesh'].vertices)
                    hull = vertices[np.unique(np.argmax(vertices @ directions.T, axis=0))]
                    self.shapes[name] = w.register_convex_hull_shape(
                        (hull * self.scale).astype(np.float32).ravel().tolist()
                    )
            t = base @ self.fk0[name] @ link['com']
            pos, orn = pose(t)
            links.append(dict(name=name, mass=link['mass'], pos=np.array(pos), orn=orn,
                              inertia=link['inertia'].tolist(),
                              friction=1.5 if name in ('link7', 'link8') else .6, color=link['color']))
            bodyposes[name] = t
        bodyposes['gripper_base'] = bodyposes['link6']
        specs = []
        for joint in m.joints:
            if joint['kind'] == 'fixed':
                continue
            a, b = joint['parent'], joint['child']
            frame = base @ self.fk0[a] @ joint['origin']
            ta, tb = bodyposes[a], bodyposes[b]
            axis = frame[:3, :3] @ joint['axis']
            pa = (np.linalg.inv(ta) @ frame)[:3, 3]
            if joint['kind'] == 'revolute':
                pb = (np.linalg.inv(tb) @ frame)[:3, 3]
                axis_b = (tb[:3, :3].T @ axis).tolist()
            else:
                pb = np.linalg.inv(m.links[b]['com'])[:3, 3]
                axis_b = None
            specs.append(dict(kind=joint['kind'], a=a, b=b, pa=pa.tolist(), pb=pb.tolist(),
                              axis_a=(ta[:3, :3].T @ axis).tolist(), axis_b=axis_b))
        self._rig = links, specs
        return self._rig

    def add_setup(self, offset, mode, x, y):
        w = self.world
        self.add_box(0, offset + [0, 0, .6], [.75, .5, .025], 'table', [1, 1, 1])
        for lx in (-.65, .65):
            for ly in (-.4, .4):
                self.add_box(0, offset + [lx, ly, .29], [.05, .05, .29], 'table', [1, 1, 1])
        links, joint_specs = self.rig()
        o = np.asarray(offset)
        bodies, hinges, sliders, joints = {}, [], [], []
        for link in links:
            name = link['name']
            body = w.add_body(0 if name == 'base_link' else link['mass'], ((link['pos'] + o) * self.scale).tolist(),
                              link['orn'], self.shapes[name],
                              local_inertia=demo_scale.lengths(link['inertia'], self.scale ** 2),
                              friction=link['friction'])
            bodies[name] = body
            if name == 'base_link':
                self.static_bodies.add(body)
            self.visuals.append(dict(kind=name, color=link['color'], half=[self.scale] * 3))
            self.filters.append((2, 0x7fffffff & ~2))
        bodies['gripper_base'] = bodies['link6']
        for j in joint_specs:
            a, b = bodies[j['a']], bodies[j['b']]
            pa = demo_scale.lengths(j['pa'], self.scale)
            pb = demo_scale.lengths(j['pb'], self.scale)
            if j['kind'] == 'revolute':
                uid = w.create_hinge_constraint(a, b, pa, pb, j['axis_a'], j['axis_b'])
                hinges.append(uid)
            else:
                uid = w.create_slider_constraint(a, b, pa, pb, j['axis_a'])
                sliders.append(uid)
            w.set_joint_solver(uid, 'dvi' if mode == 'pgs+dvi' else 'pgs', iterations=self.args.pgs_iterations)
            joints.append((uid, a, b, np.array(pa), np.array(pb), j['kind']))
        base = transform(offset + [-.35, 0, TABLE_TOP])
        cube = self.add_box(CUBE_MASS, offset + [-.35 + PICK_X, 0, TABLE_TOP + .0101], [CUBE_SIDE / 2] * 3,
                            'cube', [1, 1, 1], friction=1.2)
        self.setups.append(dict(x=x, y=y, mode=mode, bodies=bodies, base=base,
                                hinges=hinges, sliders=sliders, cube=cube, joints=joints))

    def control(self):
        q = np.r_[self.qhover, self.machine.joints(self.qhover, self.qpick)].astype(np.float32)
        if self.commanded is None or not np.array_equal(q, self.commanded):
            self.gpu.trajectory.upload(q)
            self.commanded = q
        self.gpu.motors(gripper_clock(self.machine.state['opening']), 0.0)
        if self.mirror:
            self.mirror.launch()

    def set_jaw_motors(self, grip_force, opening):
        n = len(self.setups)
        mirror = not self.args.independent_jaws
        self.world.set_slider_motors([s['sliders'][0] for s in self.setups], [opening] * n, [0.] * n,
                                     position_gain=.1, max_force=grip_force)
        self.world.set_slider_motors([s['sliders'][1] for s in self.setups], [-opening] * n, [0.] * n,
                                     position_gain=.3 if mirror else .1,
                                     max_force=max(MIRROR_FORCE, 5 * grip_force) if mirror else grip_force)

    def set_grip_force(self, force):
        self.args.grip_force = force
        self.set_jaw_motors(force, JAW_OPEN * self.scale * self.machine.state['opening'])
        self.refresh_constraints()

    def refresh_constraints(self):
        self.gpu.refresh_constraints()
        if self.mirror:
            self.mirror.refresh()

    def ray_fingers(self, origin, target):
        Rotation = self.mmp.Rotation
        if not hasattr(self, '_finger_boxes'):
            bodies, frames, halves = [], [], []
            for setup in self.setups:
                for name in ('link7', 'link8'):
                    for center, half in FINGER_BOXES:
                        box = np.linalg.inv(self.model.links[name]['com']) @ transform(center)
                        box[:3, 3] *= self.scale
                        bodies.append(setup['bodies'][name])
                        frames.append(box)
                        halves.append(np.array(half) * self.scale)
            self._finger_boxes = np.array(bodies), np.array(frames), np.array(halves)
        bodies, frames, halves = self._finger_boxes
        p = np.asarray(self.world.get_positions()).reshape(-1, 3)[bodies]
        r = Rotation.from_quat(np.asarray(self.world.get_orientations()).reshape(-1, 4)[bodies]).as_matrix()
        rot = r @ frames[:, :3, :3]
        center = p + np.einsum('nij,nj->ni', r, frames[:, :3, 3])
        o, d = np.asarray(origin, float), np.asarray(target, float) - np.asarray(origin, float)
        lo = np.einsum('nji,nj->ni', rot, o - center)
        ld = np.einsum('nji,nj->ni', rot, np.broadcast_to(d, center.shape))
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (-halves - lo) / ld, (halves - lo) / ld
        near = np.where(ld == 0, np.where(np.abs(lo) <= halves, -np.inf, np.inf), np.minimum(t1, t2)).max(axis=1)
        far = np.where(ld == 0, np.where(np.abs(lo) <= halves, np.inf, -np.inf), np.maximum(t1, t2)).min(axis=1)
        hit = (near <= far) & (far >= 0) & (near <= 1)
        if not hit.any():
            return None
        k = np.flatnonzero(hit)[np.argmin(np.maximum(near[hit], 0))]
        fraction = max(float(near[k]), 0.0)
        return dict(body=int(bodies[k]), fraction=fraction, point=(o + fraction * d).tolist())

    def step(self, advance=True):
        with self.profiler.zone('piper control'):
            self.control()
        w = self.world
        with self.profiler.zone('piper broadphase'):
            w.compute_aabbs()
            pairs = w.compute_overlapping_pairs()
        with self.profiler.zone('piper narrowphase'):
            n = w.compute_contacts(0, pairs)
        self.num_contacts = n
        with self.profiler.zone('piper contact filter'):
            self.gpu.filter(n)
        with self.profiler.zone('piper solve and integrate'):
            w.solve_and_integrate(n, dt=self.args.dt)
        if advance:
            self.time += self.args.dt
            self.machine.advance(self.args.dt)

    def measure(self, t):
        Rotation = self.mmp.Rotation
        with self.profiler.zone('piper measure body readback'):
            p = np.asarray(self.world.get_positions()).reshape(-1, 3)
            q = np.asarray(self.world.get_orientations()).reshape(-1, 4)
            if not np.isfinite(p).all() or not np.isfinite(q).all():
                raise RuntimeError(f'Nonfinite body state at t={t:.3f}')
            r = Rotation.from_quat(q).as_matrix()
        with self.profiler.zone('piper measure contacts'):
            contacts = set()
            if self.num_contacts:
                layout = self.mmp.struct_layout['MMP_Contact4']
                engine = getattr(self.world, 'engine', self.mmp)
                raw = engine.download_device(self.world.contacts_ptr, self.num_contacts * layout['size'])
                floats = np.frombuffer(raw, dtype=np.float32).reshape(-1, layout['size'] // 4)
                ints = floats.view(np.int32)
                for f, i in zip(floats, ints):
                    if f[layout['worldNormalOnB'] // 4 + 3] > 0:
                        contacts.add(frozenset((abs(int(i[layout['bodyAPtrAndSignBit'] // 4])),
                                                abs(int(i[layout['bodyBPtrAndSignBit'] // 4])))))
        with self.profiler.zone('piper measure kinematics'):
            rows = []
            for setup in self.setups:
                gap = max(np.linalg.norm(p[a] + r[a] @ pa - p[b] - r[b] @ pb)
                          for _, a, b, pa, pb, kind in setup['joints'] if kind == 'revolute')
                cube = p[setup['cube']]
                body = setup['bodies']['link6']
                body_transform = np.eye(4)
                body_transform[:3, :3], body_transform[:3, 3] = r[body], p[body]
                local_tool = np.linalg.inv(self.model.links['link6']['com']) @ transform([0, 0, .1358])
                local_tool[:3, 3] *= self.scale
                tool = body_transform @ local_tool
                relative = (np.linalg.inv(tool) @ np.r_[cube, 1])[:3]
                rows.append(dict(x=setup['x'], y=setup['y'], solver=setup['mode'], time=t,
                                 cube_height=float(cube[2] - TABLE_TOP * self.scale), pivot_gap=float(gap),
                                 tool_height=float(tool[2, 3] - TABLE_TOP * self.scale), cube_in_tool=relative.tolist(),
                                 jaw_contacts=sum(frozenset((setup['cube'], setup['bodies'][name])) in contacts
                                                  for name in ('link7', 'link8'))))
        self.samples.extend(rows)
        return rows

    def joint_state(self, setup, p, q):
        Rotation = self.mmp.Rotation
        links, specs = self.rig()
        if not hasattr(self, '_build_relative'):
            orn = {l['name']: Rotation.from_quat(l['orn']) for l in links}
            orn['gripper_base'] = orn['link6']
            self._build_relative = [orn[j['a']].inv() * orn[j['b']] for j in specs]
        values = []
        for (uid, a, b, pa, pb, kind), spec, rel0 in zip(setup['joints'], specs, self._build_relative):
            ra, rb = Rotation.from_quat(q[a]), Rotation.from_quat(q[b])
            if kind == 'revolute':
                turn = (ra.inv() * rb * rel0.inv()).as_rotvec()
                values.append(self.qstart[len(values)] + float(turn @ spec['axis_a']))
            else:
                d = p[b] + rb.apply(pb) - p[a] - ra.apply(pa)
                values.append(float(d @ ra.apply(spec['axis_a'])) / self.scale)
        return values

    def check(self):
        hold_start, hold_end = hold_window(self.args.steps)
        for s in self.setups:
            samples = [r for r in self.samples if r['x'] == s['x'] and r['y'] == s['y']
                       and hold_start <= r['time'] <= hold_end]
            if not samples:
                raise AssertionError(f'Run at least {hold_start + .5:.1f} seconds to validate the hold phase.')
            height = min(r['cube_height'] for r in samples)
            drift = max(r['cube_height'] for r in samples) - height
            gap = max(r['pivot_gap'] for r in samples)
            centered = all(abs(r['cube_in_tool'][0]) < .02 * self.scale
                           and abs(r['cube_in_tool'][1]) < .02 * self.scale
                           and -.04 * self.scale < r['cube_in_tool'][2] < .015 * self.scale for r in samples)
            touching = sum(r['jaw_contacts'] == 2 for r in samples) >= .8 * len(samples)
            if height < .065 * self.scale or drift > .015 * self.scale or gap > .01 * self.scale or not centered or not touching:
                raise AssertionError(
                    f"setup ({s['x']},{s['y']}) {s['mode']}: height={height:.5f}, hold drift={drift:.5f}, "
                    f"joint gap={gap:.5f}, centered={centered}, touching={touching}"
                )


class PiperPicker(picking.MousePicker):
    MIN_DISTANCE = .1

    def __init__(self, scene, app, p, camera):
        self.scene = scene
        super().__init__(app, scene.world, p, camera, scale=scene.scale)

    def _raycast(self, origin, target):
        hit, finger = super()._raycast(origin, target), self.scene.ray_fingers(origin, target)
        return finger if finger and (hit is None or finger['fraction'] < hit['fraction']) else hit

    def _resolve_hit(self, hit):
        return None if hit is None or hit['body'] in self.scene.static_bodies else hit

    def _pick(self, x, y):
        super()._pick(x, y)
        if self.constraint_uid >= 0:
            self.scene.refresh_constraints()

    def release(self):
        grabbed = self.constraint_uid >= 0
        super().release()
        if grabbed:
            self.scene.refresh_constraints()


def cube_image():
    """The cube's texture: an orange and blue checkerboard with a white border."""
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (128, 128), '#e39c29')
    draw = ImageDraw.Draw(image)
    for y in range(4):
        for x in range(4):
            if (x + y) % 2:
                draw.rectangle((x * 32, y * 32, x * 32 + 31, y * 32 + 31), fill='#293c62')
    draw.rectangle((3, 3, 124, 124), outline='white', width=3)
    return image


def robot_visual_quality(scene):
    quality = getattr(scene.args, 'visual_quality', 'auto')
    if quality == 'auto':
        quality = 'grid' if len(scene.setups) >= 16 else 'detail'
    return quality


class StateMachinePanel:
    mouse_hint = 'right: pull  left: orbit  middle: pan'

    def init_panel(self):
        self.ui.set_scale(self.scene.args.ui_scale)
        self.ui_scale_edit = self.ui.scale
        self.resize_ratio = None
        self.panel_size = None
        self.manual_seconds, self.manual_yaw = 1.5, HOLD_ROTATE
        self.sequence_path = self.scene.args.sequence or Path('piper_sequence.json')
        self.message = ''
        self.readout = None

    def panel_position(self):
        return 10, 10

    def panel(self):
        from imgui_bundle import imgui
        scene, m = self.scene, self.scene.machine
        Rotation = scene.mmp.Rotation
        if self.frames % 6 == 1:
            setup = scene.setups[0]
            p = np.asarray(scene.world.get_positions()).reshape(-1, 3)
            q = np.asarray(scene.world.get_orientations()).reshape(-1, 4)
            self.readout = dict(cube=p[setup['cube']] / scene.scale,
                                rpy=Rotation.from_quat(q[setup['cube']]).as_euler('xyz', degrees=True),
                                joints=scene.joint_state(setup, p, q))
        imgui.set_next_window_pos(imgui.ImVec2(*self.panel_position()), imgui.Cond_.first_use_ever)
        px = self.ui.px
        if self.resize_ratio and self.panel_size:
            imgui.set_next_window_size(imgui.ImVec2(self.panel_size.x * self.resize_ratio,
                                                    self.panel_size.y * self.resize_ratio))
        else:
            imgui.set_next_window_size(imgui.ImVec2(px(450), 0), imgui.Cond_.first_use_ever)
        self.resize_ratio = None
        imgui.begin('Piper state machine')

        imgui.set_next_item_width(px(140))
        _, self.ui_scale_edit = imgui.slider_float('UI scale', self.ui_scale_edit, .5, 4, '%.2f')
        if imgui.is_item_deactivated_after_edit() and self.ui_scale_edit != self.ui.scale:
            old = self.ui.scale
            self.ui.set_scale(self.ui_scale_edit)
            self.resize_ratio = self.ui.scale / old
            self.ui_scale_edit = self.ui.scale
        imgui.same_line()
        imgui.text_disabled('(on release)')

        imgui.separator_text('Status')
        s = m.current()
        what = 'sequence' if m.running_sequence else 'manual'
        imgui.text(f't = {scene.time:7.2f} s    '
                   + (f'{what}, step {m.index + 1}' + (' (paused)' if m.paused else '') if s else 'idle'))
        overlay = f"{describe(s)}   {m.elapsed:.2f} / {s['seconds']:.2f} s" if s else 'idle - holding the last pose'
        imgui.progress_bar(m.progress() if s else 0.0, imgui.ImVec2(-1, 0), overlay)
        if self.readout:
            self.status_readout(imgui)
        st = m.state
        imgui.text(f"arm down {100 * st['down']:3.0f}%   gripper open {100 * st['opening']:3.0f}%   "
                   f"base {st['yaw']:+5.1f} deg")
        _, self.paused = imgui.checkbox('Pause physics', self.paused)
        if self.picker:
            imgui.same_line()
            imgui.text_disabled(self.mouse_hint)

        imgui.separator_text('Manual')
        width = imgui.ImVec2(px(140), 0)
        for row in (('Go down', 'Go up'), ('Open gripper', 'Close gripper')):
            for k, action in enumerate(row):
                if k:
                    imgui.same_line()
                if imgui.button(action, width):
                    m.run(make_step(action, self.manual_seconds))
        if imgui.button('Rotate base to', width):
            m.run(make_step('Rotate base', self.manual_seconds, self.manual_yaw))
        imgui.same_line()
        imgui.set_next_item_width(px(140))
        _, self.manual_yaw = imgui.slider_float('##yaw', self.manual_yaw, -BASE_LIMIT, BASE_LIMIT, '%.0f deg')
        if imgui.button('Stop', width):
            m.stop()
        imgui.same_line()
        imgui.set_next_item_width(px(140))
        _, self.manual_seconds = imgui.drag_float('move time', self.manual_seconds, .02, 0, 20, '%.2f s')
        imgui.set_next_item_width(px(286))
        changed, force = imgui.slider_float('grip force', scene.args.grip_force, .1, 20, '%.1f N',
                                            imgui.SliderFlags_.logarithmic)
        if changed:
            scene.set_grip_force(force)
        if imgui.is_item_hovered():
            imgui.set_tooltip('squeeze of the closing jaws; the cube weighs 0.05 N')

        imgui.separator_text('Sequence')
        if m.running_sequence:
            if imgui.button('Resume' if m.paused else 'Pause', imgui.ImVec2(px(70), 0)):
                m.paused = not m.paused
        elif imgui.button('Run', imgui.ImVec2(px(70), 0)):
            m.start()
        imgui.same_line()
        if imgui.button('Restart'):
            m.start()
        imgui.same_line()
        _, m.loop = imgui.checkbox('Loop', m.loop)
        imgui.same_line()
        imgui.text_disabled(f"total {sum(x['seconds'] for x in m.steps):.2f} s")
        edit = None
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_fixed_fit
        if imgui.begin_table('steps', 5, flags):
            imgui.table_setup_column('#')
            imgui.table_setup_column('action', imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column('seconds')
            imgui.table_setup_column('degrees')
            imgui.table_setup_column('')
            for i, step in enumerate(m.steps):
                imgui.push_id(i)
                imgui.table_next_row()
                current = m.running_sequence and i == m.index
                if current:
                    imgui.table_set_bg_color(imgui.TableBgTarget_.row_bg1,
                                             imgui.get_color_u32(imgui.ImVec4(.2, .45, .85, .6)))
                imgui.table_next_column()
                if imgui.selectable(f'{i + 1:2d}', current)[0]:
                    m.start(i)
                if imgui.is_item_hovered():
                    imgui.set_tooltip('run the sequence from here')
                imgui.table_next_column()
                imgui.set_next_item_width(-1)
                changed, k = imgui.combo('##action', ACTION_NAMES.index(step['action']), ACTION_NAMES)
                if changed:
                    step['action'] = ACTION_NAMES[k]
                    edit = 'changed'
                imgui.table_next_column()
                imgui.set_next_item_width(px(70))
                _, step['seconds'] = imgui.drag_float('##seconds', step['seconds'], .02, 0, 60, '%.2f s')
                step['seconds'] = max(0.0, step['seconds'])
                imgui.table_next_column()
                if step['action'] == 'Rotate base':
                    imgui.set_next_item_width(px(70))
                    _, step['degrees'] = imgui.drag_float('##degrees', step['degrees'], .5,
                                                          -BASE_LIMIT, BASE_LIMIT, '%.0f')
                    step['degrees'] = min(BASE_LIMIT, max(-BASE_LIMIT, step['degrees']))
                imgui.table_next_column()
                if imgui.arrow_button('##up', imgui.Dir.up) and i > 0:
                    edit = ('swap', i - 1)
                imgui.same_line()
                if imgui.arrow_button('##down', imgui.Dir.down) and i + 1 < len(m.steps):
                    edit = ('swap', i)
                imgui.same_line()
                if imgui.small_button('x'):
                    edit = ('delete', i)
                imgui.pop_id()
            imgui.end_table()
        if isinstance(edit, tuple):
            op, i = edit
            if op == 'swap':
                m.steps[i], m.steps[i + 1] = m.steps[i + 1], m.steps[i]
            else:
                del m.steps[i]
            edit = 'changed'
        if edit:
            m.restart_current()
        if imgui.button('Add step'):
            m.steps.append(make_step('Wait', 1.0))
        imgui.same_line()
        if imgui.button('Default pick & place'):
            m.steps[:] = default_sequence(scene.args)
            m.restart_current()
        imgui.same_line()
        if imgui.button('Save'):
            try:
                self.sequence_path.write_text(json.dumps(m.steps, indent=1) + '\n')
                self.message = f'saved {self.sequence_path}'
            except OSError as error:
                self.message = str(error)
        imgui.same_line()
        if imgui.button('Load'):
            try:
                m.steps[:] = load_sequence(self.sequence_path)
                m.restart_current()
                self.message = f'loaded {self.sequence_path}'
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.message = str(error)
        if self.message:
            imgui.text_disabled(self.message)
        self.panel_size = imgui.get_window_size()
        imgui.end()

    def status_readout(self, imgui):
        scene, r = self.scene, self.readout
        px = self.ui.px
        x, y, z = r['cube']
        bottom = max(0.0, 100 * (z - TABLE_TOP - CUBE_SIDE / 2))
        robot = '' if len(scene.setups) == 1 else '  (robot 1)'
        imgui.text(f'cube  x {x:+.4f}  y {y:+.4f}  z {z:+.4f} m   ({bottom:.1f} cm up){robot}')
        roll, pitch, yaw = r['rpy']
        imgui.text(f'cube  roll {roll:+6.1f}  pitch {pitch:+6.1f}  yaw {yaw:+6.1f} deg')
        target = list(scene.machine.joints(scene.qhover, scene.qpick))
        opening = .025 * scene.machine.state['opening']
        target += [opening, -opening]
        flags = imgui.TableFlags_.borders_inner_v | imgui.TableFlags_.row_bg | imgui.TableFlags_.sizing_stretch_same
        if imgui.begin_table('joints', 9, flags):
            imgui.table_setup_column('', imgui.TableColumnFlags_.width_fixed, px(44))
            for name in ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'jaw7', 'jaw8']:
                imgui.table_setup_column(name)
            imgui.table_headers_row()
            for label, values in (('actual', r['joints']), ('target', target)):
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text_disabled(label)
                for k, value in enumerate(values):
                    imgui.table_next_column()
                    imgui.text(f'{math.degrees(value):+.1f}' if k < 6 else f'{1000 * value:+.1f}')
            imgui.end_table()
        imgui.text_disabled('arm joints in degrees, jaws in mm')


class Viewer(StateMachinePanel):
    def __init__(self, scene, video=None):
        self.video = video
        from PIL import Image
        from scene_shadows import create_app

        self.scene = scene
        self.profiler = scene.profiler
        self.p = p = tiny_viewer()
        single = scene.args.dim_x * scene.args.dim_y == 1
        closeup = single or getattr(scene.args, 'closeup', False)
        focus_x = (scene.args.dim_x // 2 - (scene.args.dim_x - 1) / 2) * 1.9 if closeup else 0.0
        focus_y = (scene.args.dim_y // 2 - (scene.args.dim_y - 1) / 2) * 1.5 if closeup else 0.0
        if closeup and not single:
            shadow_center = (focus_x * scene.scale, focus_y * scene.scale, .7 * scene.scale)
            shadow_extent = scene.scale * 4.0
        else:
            half_x = .95 * (scene.args.dim_x - 1) + .75
            half_y = .75 * (scene.args.dim_y - 1) + .5
            shadow_center = (0., 0., .7 * scene.scale)
            shadow_extent = scene.scale * math.hypot(half_x, half_y, .8)
        self.app = app = create_app(
            p, 'Piper | ImGui state machine', maxNumObjectCapacity=scene.world.num_bodies + 32,
            shadow_center=shadow_center, shadow_extent=shadow_extent,
            **viewer_options.window_kwargs(scene.args, width=1280, height=800),
        )
        app.set_background_color(.16, .19, .23)
        app.set_up_axis(2)
        app.set_vsync(False)
        camera = p.TinyCamera()
        camera.set_camera_up_axis(2)
        camera.set_camera_distance(scene.scale * (.48 if closeup else 1.5 * max(scene.args.dim_x, scene.args.dim_y)))
        camera.set_camera_pitch(-20 if closeup else -25)
        camera.set_camera_yaw(45)
        camera.set_camera_target_position((focus_x - (.2 if closeup else 0)) * scene.scale,
                                          focus_y * scene.scale, .85 * scene.scale)
        app.renderer.set_camera(camera)
        self.camera, self.yaw, self.frames = camera, 45.0, 0

        def texture(image):
            image = image.convert('RGB')
            return app.renderer.register_texture(list(image.tobytes()), image.width, image.height, True)

        table_texture = texture(Image.open(scene.model.root / 'table/table.png'))
        cube_texture = texture(cube_image())
        shape_ids = {}
        visual_root = VISUAL_ASSETS
        quality = robot_visual_quality(scene)
        robot_texture = texture(Image.open(visual_root / f'materials_{quality}.png'))
        robot_triangles = 0
        for kind in scene.model.links:
            with np.load(visual_root / f'{kind}_{quality}.npz', allow_pickle=False) as mesh:
                vertices, indices = mesh['vertices'], mesh['indices']
            robot_triangles += indices.size // 3
            shape_ids[kind] = app.renderer.register_shape(vertices.ravel().tolist(), indices.tolist(),
                                                          robot_texture, True)
        print(f'Robot visuals: {quality}, {robot_triangles:,} triangles per robot, shared material atlas', flush=True)
        table_v, table_i = load_obj_render_mesh(scene.model.root / 'table/table.obj')
        shape_ids['table'] = app.renderer.register_shape(table_v.ravel().tolist(), table_i.tolist(),
                                                         table_texture, False)
        shape_ids['cube'] = app.register_cube_shape(1, 1, 1, cube_texture, 1)
        shape_ids['floor'] = app.register_cube_shape(1, 1, 1, -1, 1)
        render_bodies = []
        for kind, shape in shape_ids.items():
            positions, orientations, colors, scales = [], [], [], []
            for i, visual in enumerate(scene.visuals):
                if visual['kind'] != kind:
                    continue
                scale = np.array(visual['half']) * (2 if kind == 'table' else 1)
                positions.append(p.TinyVector3f(0, 0, 0))
                orientations.append(p.TinyQuaternionf(0, 0, 0, 1))
                colors.append(p.TinyVector3f(*([1, 1, 1] if kind in scene.model.links else visual['color'])))
                scales.append(p.TinyVector3f(*scale))
                render_bodies.append(i)
            app.renderer.register_graphics_instances(shape, positions, orientations, colors, scales, 1., True)
        app.renderer.write_transforms()
        scene.gpu.set_render_order(render_bodies)
        self.picker = None
        if not scene.args.no_picking:
            self.picker = PiperPicker(scene, app, p, camera)
            self.picker.set_camera_state(45.0, -20.0 if closeup else -25.0,
                                         scene.scale * (.48 if closeup else 1.5 * max(scene.args.dim_x, scene.args.dim_y)))
            print('mouse: right-drag pulls the cube or a robot link; left-drag orbits, middle-drag pans, '
                  'Ctrl/Alt + right-drag or the wheel zooms; keys: WASD/QE fly, Shift faster', flush=True)
        from viewer_controls import FlyCamera
        self.fly = FlyCamera(app=app, g=p, camera=camera, picker=self.picker) if self.picker else None
        from tiny_imgui import TinyImGui
        self.ui = TinyImGui(app, p)
        self.paused = False
        self.init_panel()

    def draw(self):
        app = self.app
        if app.window.requested_exit() or (self.video and self.video.finished):
            return False
        args = self.scene.args
        self.frames += 1
        if args.orbit:
            self.yaw += args.orbit / 60
            self.camera.set_camera_yaw(self.yaw)
            app.renderer.set_camera(self.camera)
            if self.picker:
                self.picker.set_camera_state(self.yaw, self.picker._pitch, self.picker._distance)
        if self.fly:
            self.fly.fly()
        if self.picker:
            with self.profiler.zone('piper picking'):
                self.picker.update()
        if args.capture and self.frames % int(args.capture[1]) == 0:
            os.makedirs(args.capture[0], exist_ok=True)
            app.dump_next_frame_to_png(os.path.join(args.capture[0], 'frame_%05d.png' % self.frames))
        with self.profiler.zone('piper viewer map VBO'):
            vbo = viewer_sync.map_vbo(app, self.scene.world)
        try:
            with self.profiler.zone('piper viewer GPU transforms'):
                self.scene.gpu.transforms(vbo.positions, vbo.orientations)
        finally:
            with self.profiler.zone('piper viewer unmap VBO'):
                viewer_sync.unmap_vbo(app, vbo)
        with self.profiler.zone('piper viewer UI'):
            self.ui.new_frame()
            self.panel()
        with self.profiler.zone('piper viewer render submission'):
            demo_scale.update_camera(app, 2, args.scale)
            app.renderer.render_scene()
            self.ui.render()
        with self.profiler.zone('piper viewer swap buffers'):
            if self.video:
                self.video.capture()
            app.swap_buffer()
        return True

    def finish(self, screenshot):
        if screenshot:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            self.draw()
            self.app.dump_next_frame_to_png(str(screenshot))
            self.draw()
        from picking import exit_now
        exit_now()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--module-dir', type=Path)
    parser.add_argument('--asset-dir', type=Path, help='Asset cache; first run downloads pinned AgileX/Bullet files')
    parser.add_argument('dim_x', nargs='?', type=int, default=1, help='setups along X (default 1)')
    parser.add_argument('dim_y', nargs='?', type=int, default=1, help='setups along Y (default 1)')
    parser.add_argument('--solvers', default='pgs', help='Comma-separated repeating row-major pattern: pgs,pgs+dvi')
    parser.add_argument('--dt', type=float, default=1 / 240)
    parser.add_argument('--sub-steps', type=int, default=4)
    parser.add_argument('--coupling-iterations', type=int, default=4)
    parser.add_argument('--pgs-iterations', type=int, default=10)
    parser.add_argument('--dvi-single-precision', action='store_true',
                        help='factor and solve the DVI joint block in float')
    parser.add_argument('--dvi-iterations', type=int, default=24)
    parser.add_argument('--dvi-coupling-iterations', type=int, default=8)
    parser.add_argument('--grip-force', type=float, default=2, help='Grip force in newtons (changeable in the panel)')
    parser.add_argument('--independent-jaws', action='store_true',
                        help="piper_pick.py's jaws: two independent force-limited servos")
    parser.add_argument('--contact-speed', type=float, default=1.0,
                        help='PGS cap on contact push-out speed, m/s (default 1.0)')
    parser.add_argument('--contact-hertz', type=float, default=120, help='PGS contact stiffness (default 120)')
    parser.add_argument('--joint-hertz', type=float, default=240, help='PGS joint stiffness (default 240)')
    parser.add_argument('--arm-gain', type=float, default=.3, help='arm servo position gain (default 0.3)')
    parser.add_argument('--seconds', type=float, default=None, help='Simulated time when not interactive')
    parser.add_argument('--sequence', type=Path, help='JSON step list to start from, and where the panel saves')
    parser.add_argument('--ui-scale', type=float, default=1.0, metavar='FACTOR',
                        help='scale the ImGui text and widgets (default 1.0)')
    parser.add_argument('--autostart', action='store_true',
                        help='in the interactive viewer, run the sequence straight away')
    parser.add_argument('--reach-seconds', type=float, default=REACH_SECONDS)
    parser.add_argument('--grip-seconds', type=float, default=GRIP_SECONDS)
    parser.add_argument('--lift-seconds', type=float, default=LIFT_SECONDS)
    parser.add_argument('--hold-seconds', type=float, default=HOLD_SECONDS)
    parser.add_argument('--hold-rotate', type=float, default=HOLD_ROTATE)
    parser.add_argument('--loop', action='store_true', help='repeat the sequence continuously')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-picking', action='store_true')
    parser.add_argument('--profile', action='store_true', help=profiling.PROFILE_HELP)
    profiling.add_tables_argument(parser)
    parser.add_argument('--kernel-backend', '--motor-backend', dest='motor_backend',
                        choices=('cuda', 'warp'), default='cuda')
    parser.add_argument('--check', action='store_true', help='Assert every cube is held above its table')
    parser.add_argument('--output', type=Path, help='Write sampled height/joint-error results as JSON')
    parser.add_argument('--exit-when-done', action='store_true')
    parser.add_argument('--orbit', type=float, default=0.0, metavar='DEG_PER_SEC')
    parser.add_argument('--closeup', action='store_true',
                        help='frame a central robot up close even on a multi-robot grid')
    parser.add_argument('--capture', nargs=2, metavar=('DIR', 'EVERY'))
    parser.add_argument('--screenshot', type=Path)
    parser.add_argument('--visual-quality', choices=['auto', 'detail', 'grid'], default='auto')
    video_capture.add_arguments(parser)
    multigpu.add_arguments(parser)
    viewer_options.add_arguments(parser, width=1280, height=800)
    demo_scale.add_arguments(parser, push_pass_friction=True)
    args = parser.parse_args()
    multigpu.configure(args)
    video_capture.validate(args, parser, viewer=not args.headless)
    durations = (args.reach_seconds, args.grip_seconds, args.lift_seconds, args.hold_seconds)
    if not all(math.isfinite(d) for d in durations) or min(durations[:3]) <= 0 or args.hold_seconds < 0 or not math.isfinite(args.hold_rotate):
        parser.error('Positive, finite step durations are required.')
    try:
        args.steps = load_sequence(args.sequence) if args.sequence and args.sequence.exists() else default_sequence(args)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(f'--sequence: {error}')
    forever = args.seconds is None and not (args.exit_when_done or args.check or args.headless or args.capture
                                            or args.screenshot or args.output)
    if args.seconds is None:
        args.seconds = sum(s['seconds'] for s in args.steps) * (2 if args.loop else 1)
    args.solvers = [name.strip() for name in args.solvers.split(',')]
    if (min(args.dim_x, args.dim_y, args.sub_steps, args.coupling_iterations, args.pgs_iterations,
            args.dvi_iterations, args.dvi_coupling_iterations) < 1
        or not math.isfinite(args.dt) or args.dt <= 0 or not math.isfinite(args.seconds)
        or (args.seconds <= 0 and not forever) or not math.isfinite(args.grip_force) or args.grip_force <= 0
        or not math.isfinite(args.joint_hertz) or args.joint_hertz < 0
        or not math.isfinite(args.arm_gain) or args.arm_gain <= 0
        or any(s not in ('pgs', 'pgs+dvi') for s in args.solvers)):
        parser.error('Positive dimensions/budgets/time and supported solver names are required.')
    if args.check:
        window = hold_window(args.steps)
        if window is None or window[1] - window[0] < .25:
            parser.error('--check needs a sequence that closes the gripper, goes up and holds for over 0.75 s')
        if args.seconds < window[0] + .5:
            parser.error(f'--check requires --seconds >= {window[0] + .5:g}: the pick, then the hold phase')
    devices = multigpu.parse_gpus(args.gpus)
    if len(devices) > 1:
        from piper_shards import ShardedPiper
        scene = ShardedPiper(args, PiperScene, devices)
    else:
        scene = PiperScene(args, device=devices[0])
    scene.machine.start()
    scene.machine.paused = forever and not args.autostart
    print(f'Piper: {args.dim_x} x {args.dim_y} setups, {scene.world.num_bodies} bodies; solvers {args.solvers}; '
          f'{len(args.steps)} steps, {sum(s["seconds"] for s in args.steps):.2f} s', flush=True)
    video = video_capture.recording(args, 1.0 / (max(1, round(1 / (60 * args.dt))) * args.dt))
    viewer = None if args.headless else Viewer(scene, video)
    profiler = scene.profiler
    start = time.perf_counter()
    steps = sys.maxsize if forever else math.ceil(args.seconds / args.dt)
    frame_steps = max(1, round(1 / (60 * args.dt)))
    i = 0
    with video:
        while i < steps and not video.finished:
            if viewer and viewer.paused:
                if not viewer.draw():
                    break
                continue
            scene.step()
            i += 1
            if (args.check or args.output) and (i % max(1, round(.25 / args.dt)) == 0 or i == steps):
                rows = scene.measure(i * args.dt)
                if i % max(1, round(1 / args.dt)) == 0:
                    with profiler.zone('piper progress output'):
                        print(f"t={i * args.dt:.2f}: " + ', '.join(
                            f"{r['solver']} cube={r['cube_height']:.3f}m tool={r['tool_height']:.3f}m gap={r['pivot_gap']:.4f}m"
                            for r in rows), flush=True)
            if viewer and i % frame_steps == 0:
                if not viewer.draw():
                    profiler.frame()
                    break
            profiler.frame()
    if viewer:
        viewer.video = None
    scene.world.get_positions()
    seconds = time.perf_counter() - start
    print(f'{i} steps in {seconds:.2f} s ({1000 * seconds / max(1, i):.3f} ms/step)', flush=True)
    profiler.report()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(dim_x=args.dim_x, dim_y=args.dim_y, solvers=args.solvers, dt=args.dt,
                      sub_steps=args.sub_steps, coupling_iterations=args.coupling_iterations,
                      motor_backend=args.motor_backend, pgs_iterations=args.pgs_iterations,
                      dvi_iterations=args.dvi_iterations, dvi_coupling_iterations=args.dvi_coupling_iterations,
                      cube_side=CUBE_SIDE, cube_mass=CUBE_MASS, grip_force=args.grip_force,
                      samples=scene.samples, positions=scene.world.get_positions(),
                      orientations=scene.world.get_orientations())
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    if args.check:
        scene.check()
        print('PASS: every cube lifted and held by gripper contact friction.', flush=True)
    print(f'Elapsed: {time.perf_counter() - start:.2f}s', flush=True)
    if args.screenshot and viewer is None:
        viewer = Viewer(scene)
    if viewer:
        viewer.finish(args.screenshot)


if __name__ == '__main__':
    main()
