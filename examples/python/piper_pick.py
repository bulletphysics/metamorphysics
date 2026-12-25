"""AgileX Piper grasps a 2 cm textured cube on Bullet's textured table.

python piper_pick.py --module-dir ../../../build-dvi --headless --check
python piper_pick.py 2 --solvers pgs,pgs+dvi
python piper_pick.py --viewer newton    # drawn by Newton's OpenGL viewer (newton_viewer.py)

Native Metamorphysics dynamics; URDF masses, principal inertia, six hinge servos,
force-limited parallel jaws, convex collision meshes and frictional grasping.
No object attachment, cube teleportation, or kinematic robot playback.
"""
import argparse
import json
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

from example_viewer import load_extension, tiny_viewer
import profiling
import multigpu
from piper_pick_assets import PiperModel, assets, transform, pose, VISUAL_ASSETS, load_obj_render_mesh

TABLE_TOP = .625
CUBE_SIDE = .02
CUBE_MASS = .005
PICK_X = .25
PICK_Z = .003
LIFT = .09
# The motors kernel (piper_pick_gpu.py) plays a pick on an authored 0..5 s clock: wait, reach down
# (0.7-2.5), close the gripper (2.5-3.15), settle (3.15-3.3), lift (3.3-5.0). The segments below
# map real seconds onto that clock, so each can be made as slow or fast as wanted.
AUTHORED = dict(wait=(0.0, 0.7), reach=(0.7, 2.5), grip=(2.5, 3.15), settle=(3.15, 3.3), lift=(3.3, 5.0))
AUTHORED_END = 5.0
WAIT_SECONDS = 0.5
SETTLE_SECONDS = 0.15
REACH_SECONDS = 3.0
GRIP_SECONDS = 1.0
LIFT_SECONDS = 3.0
HOLD_SECONDS = 12.0
HOLD_ROTATE = 60.0
HEADLESS_STEPS = 200


class PiperScene:
    def __init__(self, args, cells=None, device=None, model=None, machine=None):
        """cells: the (x, y) setups of the grid to build, default all; device, model and machine are shared by the shards
        of a scene split across GPUs (see piper_shards.py)."""
        self.args = args
        cells = [(x, y) for y in range(args.dim_y) for x in range(args.dim_x)] if cells is None else list(cells)
        self.scale = demo_scale.factor(args)
        self.mmp = load_extension(args.module_dir, require_dvi=True)
        self.profiler = profiling.Profiler(getattr(args, "profile", False), "piper_pick.py")
        if not hasattr(self.mmp.World, 'create_slider_constraint'):
            raise RuntimeError('Rebuild Metamorphysics: this example needs slider joints and PGS joint routing.')
        self.model = model or PiperModel(assets(args.asset_dir))
        self.world = self.mmp.World(device=multigpu.device() if device is None else device,
                                    max_bodies=16*len(cells)+1, max_pairs_per_body=128,
                                    max_mesh_vertices=16384, max_mesh_triangles=32768)
        w = self.world
        w.set_solver('pgs')
        w.set_inertia_model('shape')
        grid_x = min(64, 2**max(1, (2*args.dim_x-1).bit_length()))
        grid_y = min(64, 2**max(1, (2*args.dim_y-1).bit_length()))
        w.set_solver_grid_dimensions([grid_x,grid_y,2])
        demo_scale.configure_world(w, self.scale, 1.0)
        w.set_gravity([0, 0, -9.81])
        w.set_pgs(substeps=args.sub_steps, linear_slop=.0002 * self.scale, contact_speed=.2,
                        contact_hertz=120, contact_damping_ratio=3, warm_start_tolerance=.002 * self.scale)
        w.set_joint_coupling_iterations(args.coupling_iterations)
        w.set_dvi(iterations=args.dvi_iterations, coupling_iterations=args.dvi_coupling_iterations, alpha=.001, regularization=1e-8,
                  single_precision=args.dvi_single_precision)
        self.visuals, self.filters, self.setups = [], [], []
        self.shapes = {}
        self._rig = None
        self.qpick = self.model.ik(np.array([PICK_X, 0, PICK_Z]), np.array([0,1.6,-.8,0,.8,0]))
        self.qhover = self.model.ik(np.array([PICK_X, 0, PICK_Z+LIFT]), self.qpick)
        self.qstart = self.qhover.copy()
        self.fk0 = self.model.fk(self.qstart)
        offsets = {(x, y): np.array([(x-(args.dim_x-1)/2)*1.9, (y-(args.dim_y-1)/2)*1.5, 0]) for x, y in cells}
        # The floor covers this scene's setups: the whole grid, or a shard's share of it.
        floor_half = [max(abs(o[0]) for o in offsets.values())+.95, max(abs(o[1]) for o in offsets.values())+.75, .025]
        self.add_box(0, [0, 0, -.025], floor_half, 'floor', [0.22, .26, .30])
        for x, y in cells:
            mode = args.solvers[(y*args.dim_x+x) % len(args.solvers)]
            self.add_setup(offsets[(x, y)], mode, x, y)
        # Enable motors and upload constants once. Runtime targets are written
        # in place by a GPU kernel; no host motor setters run during stepping.
        hinge_uids = [uid for setup in self.setups for uid in setup['hinges']]
        slider_uids = [uid for setup in self.setups for uid in setup['sliders']]
        w.set_hinge_motors(hinge_uids, [0.]*len(hinge_uids), [0.]*len(hinge_uids),
                           position_gain=.03, max_torque=35)
        w.set_slider_motors(slider_uids, [.025*self.scale,-.025*self.scale]*len(self.setups), [0.]*len(slider_uids),
                            position_gain=.1, max_force=args.grip_force)
        w.finalize()
        from piper_pick_gpu import PiperGPU
        self.gpu = PiperGPU(self)
        self.control(0)
        self.samples = []
        self.num_contacts = 0

    def add_box(self, mass, position, half, visual, color, friction=.8):
        half = demo_scale.lengths(half, self.scale)
        position = demo_scale.lengths(position, self.scale)
        key = tuple(half)
        if key not in self.shapes:
            self.shapes[key] = self.world.register_box_shape(*half)
        body = self.world.add_body(mass, list(position), shape=self.shapes[key], friction=friction)
        self.visuals.append(dict(kind=visual, half=half, color=color))
        self.filters.append((1, 0x7fffffff))
        return body

    def rig(self):
        """Everything about one robot that does not depend on where its table is: body poses relative
        to the table, shapes, and joint frames. Computed once, then each setup only adds the offset -
        the per-setup linear algebra used to dominate start-up (scipy rotations, matrix inverses)."""
        if self._rig is not None:
            return self._rig
        w, m = self.world, self.model
        base = transform([-.35, 0, TABLE_TOP])
        links, bodyposes = [], {}
        for name, link in m.links.items():
            if name not in self.shapes:
                if name in ('link7', 'link8'):
                    # Flat rubber tip plus the backing finger. Thin coplanar
                    # CAD bevels make unreliable contact patches on a 2 cm cube;
                    # use explicit box proxies in the URDF finger frame.
                    children = []
                    for center,half in [([0,-.011,.002],[.012,.011,.002]),
                                        ([0,-.0485,.012],[.014,.0265,.006])]:
                        child = w.register_box_shape(*demo_scale.lengths(half, self.scale))
                        local = np.linalg.inv(link['com']) @ transform(center)
                        pos,orn = pose(local)
                        children.append((child,demo_scale.lengths(pos, self.scale),orn))
                    self.shapes[name] = w.register_compound_shape(children)
                else:
                    # CUDA hull faces allow <=32 vertices. A 26-direction
                    # support hull retains measured arm-link extents.
                    directions = np.array([(x,y,z) for x in (-1,0,1) for y in (-1,0,1)
                                           for z in (-1,0,1) if (x,y,z)!=(0,0,0)])
                    vertices = np.asarray(link['mesh'].vertices)
                    hull = vertices[np.unique(np.argmax(vertices @ directions.T,axis=0))]
                    self.shapes[name] = w.register_convex_hull_shape((hull * self.scale).astype(np.float32).ravel().tolist())
            t = base @ self.fk0[name] @ link['com']
            pos, orn = pose(t)
            links.append(dict(name=name, mass=link['mass'], pos=np.array(pos), orn=orn, inertia=link['inertia'].tolist(),
                              friction=1.5 if name in ('link7','link8') else .6, color=link['color']))
            bodyposes[name] = t
        bodyposes['gripper_base'] = bodyposes['link6']
        specs = []
        for joint in m.joints:
            if joint['kind'] == 'fixed':
                continue  # housing merged with flange
            a, b = joint['parent'], joint['child']
            frame = base @ self.fk0[a] @ joint['origin']
            ta, tb = bodyposes[a], bodyposes[b]
            axis = frame[:3,:3] @ joint['axis']
            pa = (np.linalg.inv(ta) @ frame)[:3,3]
            if joint['kind'] == 'revolute':
                pb = (np.linalg.inv(tb) @ frame)[:3,3]
                axis_b = (tb[:3,:3].T@axis).tolist()
            else:
                # Child pivot is its URDF origin: position target is absolute
                # displacement from the zero-opening rail origin on A.
                pb = np.linalg.inv(m.links[b]['com'])[:3,3]
                axis_b = None
            specs.append(dict(kind=joint['kind'], a=a, b=b, pa=pa.tolist(), pb=pb.tolist(),
                              axis_a=(ta[:3,:3].T@axis).tolist(), axis_b=axis_b))
        self._rig = links, specs
        return self._rig

    def add_setup(self, offset, mode, x, y):
        w, m = self.world, self.model
        self.add_box(0, offset+[0,0,.6], [.75,.5,.025], 'table', [1,1,1])
        for lx in (-.65, .65):
            for ly in (-.4, .4):
                self.add_box(0, offset+[lx,ly,.29], [.05,.05,.29], 'table', [1,1,1])
        links, joint_specs = self.rig()
        o = np.asarray(offset)
        bodies, hinges, sliders, joints = {}, [], [], []
        for link in links:
            name = link['name']
            body = w.add_body(0 if name=='base_link' else link['mass'], ((link['pos']+o) * self.scale).tolist(), link['orn'], self.shapes[name],
                              local_inertia=demo_scale.lengths(link['inertia'], self.scale**2), friction=link['friction'])
            bodies[name] = body
            self.visuals.append(dict(kind=name, color=link['color'], half=[self.scale]*3))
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
            w.set_joint_solver(uid, 'dvi' if mode=='pgs+dvi' else 'pgs', iterations=self.args.pgs_iterations)
            joints.append((uid, a, b, np.array(pa), np.array(pb), j['kind']))
        base = transform(offset+[-.35, 0, TABLE_TOP])
        cube = self.add_box(CUBE_MASS, offset+[-.35+PICK_X, 0, TABLE_TOP+.0101], [CUBE_SIDE/2]*3, 'cube', [1,1,1], friction=1.2)
        self.setups.append(dict(x=x,y=y,mode=mode,bodies=bodies,base=base,hinges=hinges,sliders=sliders,cube=cube,joints=joints))

    def segments(self):
        a = self.args
        return [(WAIT_SECONDS, 'wait'), (a.reach_seconds, 'reach'), (a.grip_seconds, 'grip'),
                (SETTLE_SECONDS, 'settle'), (a.lift_seconds, 'lift')]

    @property
    def pick_seconds(self):
        """Time from the start to the cube being lifted (the hold begins)."""
        return sum(d for d, _ in self.segments())

    @property
    def period(self):
        return 2 * self.pick_seconds + self.args.hold_seconds

    def forward_clock(self, t):
        """The authored clock after t seconds of the pick (0 -> 5)."""
        for duration, name in self.segments():
            u0, u1 = AUTHORED[name]
            if t < duration:
                return u0 + (u1 - u0) * t / duration
            t -= duration
        return AUTHORED_END

    def authored_time(self, t):
        """Map simulated time to the authored clock: pick, hold the lifted cube for exactly
        --hold-seconds, then play the pick backwards (lower, release, retreat - each taking as long
        as going up did) and, with --loop, start over. The reverse is exact: the pick begins and
        ends at the same open-gripper hover pose, and ends in the closed-gripper hover pose the
        hold starts from."""
        if self.args.loop:
            t = t % self.period      # without --loop the arm rests, released, once the cycle is over
        pick = self.pick_seconds
        if t < pick:
            return self.forward_clock(t)
        if t < pick + self.args.hold_seconds:
            return AUTHORED_END
        return self.forward_clock(self.period - t)

    def hold_yaw(self, t):
        """Radians of extra base rotation: while the cube is held the arm swings out and back, with
        zero speed at both ends, so it is at its pick pose again when it lowers the cube."""
        if self.args.loop:
            t = t % self.period
        tau = (t - self.pick_seconds) / self.args.hold_seconds if self.args.hold_seconds > 0 else -1.0
        if not 0.0 < tau < 1.0:
            return 0.0
        return math.radians(self.args.hold_rotate) * .5 * (1.0 - math.cos(2.0 * math.pi * tau))

    def control(self, t):
        # Both trajectory evaluation and writes into the solver buffer run on
        # the GPU, ordered before collision/solving on the world's CUDA stream.
        self.gpu.motors(self.authored_time(t), self.hold_yaw(t))

    def step(self, t):
        with self.profiler.zone('piper control'):
            self.control(t)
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

    def measure(self, t):
        with self.profiler.zone('piper measure body readback'):
            p = np.asarray(self.world.get_positions()).reshape(-1,3)
            q = np.asarray(self.world.get_orientations()).reshape(-1,4)
            if not np.isfinite(p).all() or not np.isfinite(q).all():
                raise RuntimeError(f'Nonfinite body state at t={t:.3f}')
            r = self.mmp.Rotation.from_quat(q).as_matrix()
        with self.profiler.zone('piper measure contacts'):
            contacts = set()
            if self.num_contacts:
                layout = self.mmp.struct_layout['MMP_Contact4']
                raw = self.mmp.download_device(self.world.contacts_ptr, self.num_contacts*layout['size'])
                floats = np.frombuffer(raw, dtype=np.float32).reshape(-1,layout['size']//4)
                ints = floats.view(np.int32)
                for f,i in zip(floats,ints):
                    if f[layout['worldNormalOnB']//4+3]>0:
                        contacts.add(frozenset((abs(int(i[layout['bodyAPtrAndSignBit']//4])),
                                               abs(int(i[layout['bodyBPtrAndSignBit']//4])))))
        with self.profiler.zone('piper measure kinematics'):
            rows = []
            for setup in self.setups:
                gap = max(np.linalg.norm(p[a]+r[a]@pa-p[b]-r[b]@pb)
                          for _,a,b,pa,pb,kind in setup['joints'] if kind=='revolute')
                cube = p[setup['cube']]
                body = setup['bodies']['link6']
                body_transform = np.eye(4)
                body_transform[:3,:3],body_transform[:3,3] = r[body],p[body]
                local_tool = np.linalg.inv(self.model.links['link6']['com']) @ transform([0,0,.1358])
                local_tool[:3,3] *= self.scale
                tool = body_transform @ local_tool
                relative = (np.linalg.inv(tool) @ np.r_[cube,1])[:3]
                rows.append(dict(x=setup['x'],y=setup['y'],solver=setup['mode'],time=t,
                                 cube_height=float(cube[2]-TABLE_TOP*self.scale),pivot_gap=float(gap),
                                 tool_height=float(tool[2,3]-TABLE_TOP*self.scale),cube_in_tool=relative.tolist(),
                                 jaw_contacts=sum(frozenset((setup['cube'],setup['bodies'][name])) in contacts
                                                  for name in ('link7','link8'))))
        self.samples.extend(rows)
        return rows

    @property
    def hold_start(self):
        """From when the cube counts as held: half a second after it is lifted."""
        return self.pick_seconds + .5

    def check(self):
        # The hold phase of the first cycle; with --loop the cube is put down again afterwards.
        hold_end = self.pick_seconds + self.args.hold_seconds
        for s in self.setups:
            samples = [r for r in self.samples if r['x']==s['x'] and r['y']==s['y'] and self.hold_start<=r['time']<=hold_end]
            if not samples:
                raise AssertionError(f'Run at least {self.hold_start+.5:.1f} seconds to validate the hold phase.')
            height = min(r['cube_height'] for r in samples)
            drift = max(r['cube_height'] for r in samples)-height
            gap = max(r['pivot_gap'] for r in samples)
            centered = all(abs(r['cube_in_tool'][0])<.02*self.scale and abs(r['cube_in_tool'][1])<.02*self.scale
                           and -.04*self.scale<r['cube_in_tool'][2]<.015*self.scale for r in samples)
            touching = sum(r['jaw_contacts']==2 for r in samples) >= .8*len(samples)
            if height < .065*self.scale or drift > .015*self.scale or gap > .01*self.scale or not centered or not touching:
                raise AssertionError(f"setup ({s['x']},{s['y']}) {s['mode']}: height={height:.5f}, hold drift={drift:.5f}, joint gap={gap:.5f}, centered={centered}, touching={touching}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--module-dir', type=Path)
    parser.add_argument('--asset-dir', type=Path, help='Asset cache; first run downloads pinned AgileX/Bullet files')
    parser.add_argument('dim_x', nargs='?', type=int, default=1, help='setups along X (default 1)')
    parser.add_argument('dim_y', nargs='?', type=int, default=1, help='setups along Y (default 1)')
    parser.add_argument('--solvers', default='pgs', help='Comma-separated repeating row-major pattern: pgs,pgs+dvi')
    parser.add_argument('--dt', type=float, default=1/240)
    parser.add_argument('--sub-steps', type=int, default=4)
    parser.add_argument('--coupling-iterations', type=int, default=4)
    parser.add_argument('--pgs-iterations', type=int, default=10)
    parser.add_argument('--dvi-single-precision', action='store_true',
                        help='factor and solve the DVI joint block in float: about 2x faster with many robots on GPUs with slow FP64')
    parser.add_argument('--dvi-iterations', type=int, default=24)
    parser.add_argument('--dvi-coupling-iterations', type=int, default=8)
    parser.add_argument('--grip-force', type=float, default=2, help='Force limit per jaw in newtons')
    parser.add_argument('--seconds', type=float, default=None,
                        help='Simulated time (default: pick + hold seconds, so the run ends with the cube still held; '
                             'two full cycles with --loop)')
    parser.add_argument('--steps', type=int, default=None,
                        help=f'Simulation steps to run instead of --seconds (default with --headless: {HEADLESS_STEPS}, '
                             'unless --check, which needs the whole pick)')
    parser.add_argument('--reach-seconds', type=float, default=REACH_SECONDS, help='Time to move down to the cube')
    parser.add_argument('--grip-seconds', type=float, default=GRIP_SECONDS, help='Time to close the gripper')
    parser.add_argument('--lift-seconds', type=float, default=LIFT_SECONDS, help='Time to lift the cube')
    parser.add_argument('--hold-seconds', type=float, default=HOLD_SECONDS,
                        help='Seconds the lifted cube stays gripped and simulated. Then the arm lowers and '
                             'releases it (taking --lift-seconds, --grip-seconds, --reach-seconds again); '
                             'with --loop it picks it up again')
    parser.add_argument('--hold-rotate', type=float, default=HOLD_ROTATE,
                        help='Degrees the arm swings about its base while holding the cube, out and back over '
                             '--hold-seconds, so it is obvious the simulation is running (0: hold still)')
    parser.add_argument('--loop', action='store_true',
                        help='repeat: reach, grasp, lift, hold, then lower, release and retreat, and pick the cube up again')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--profile', action='store_true', help=profiling.PROFILE_HELP)
    profiling.add_tables_argument(parser)
    parser.add_argument('--kernel-backend', '--motor-backend', dest='motor_backend',
                        choices=('cuda','warp'), default='cuda',
                        help='GPU kernels for motor trajectories, contact filtering and render transforms')
    parser.add_argument('--check', action='store_true', help='Assert every cube is held above its table for the final phase')
    parser.add_argument('--output', type=Path, help='Write sampled height/joint-error results as JSON')
    parser.add_argument('--exit-when-done', action='store_true',
                        help='end after one pick (or --seconds) instead of running until the viewer is closed')
    parser.add_argument('--orbit', type=float, default=0.0, metavar='DEG_PER_SEC',
                        help='slowly rotate the camera around the scene, degrees per simulated second')
    parser.add_argument('--closeup', action='store_true',
                        help='frame a central robot up close even on a multi-robot grid')
    parser.add_argument('--capture', nargs=2, metavar=('DIR', 'EVERY'),
                        help='in the viewer, write every EVERY-th drawn frame (60 per simulated second) to DIR/frame_N.png; '
                             'the performance dashboard assembles them into an animated PNG')
    parser.add_argument('--screenshot', type=Path)
    parser.add_argument('--visual-quality', choices=['auto', 'detail', 'grid'], default='auto',
                        help='Robot visual mesh detail: auto uses grid for 16+ setups; physics is unchanged')
    video_capture.add_arguments(parser)
    multigpu.add_arguments(parser)
    viewer_options.add_arguments(parser, width=1280, height=800)
    newton_viewer.add_arguments(parser)
    demo_scale.add_arguments(parser)
    args = parser.parse_args()
    multigpu.configure(args)
    video_capture.validate(args, parser, viewer=not args.headless)
    durations = (args.reach_seconds, args.grip_seconds, args.lift_seconds, args.hold_seconds)
    #   The interactive viewer runs until it is closed. Everything else - --exit-when-done (the dashboard),
    #   --check, --headless, --capture, --screenshot, --output - ends: by default after one pick, with the cube
    #   still held, or two full cycles with --loop. A bare --headless run is a quick timing run of
    #   HEADLESS_STEPS steps instead.
    if args.steps is not None and args.seconds is not None:
        parser.error('--steps and --seconds both set the run length; pass one of them')
    if args.headless and args.steps is None and args.seconds is None and not args.check:
        args.steps = HEADLESS_STEPS
    forever = args.seconds is None and args.steps is None and not (args.exit_when_done or args.check or args.headless
                                                                   or args.capture or args.screenshot or args.output)
    if args.seconds is None:    # one pick, ending with the cube still held; with --loop two full cycles
        pick = WAIT_SECONDS + SETTLE_SECONDS + sum(durations[:3])
        args.seconds = 2 * (2 * pick + args.hold_seconds) if args.loop else pick + args.hold_seconds
    args.solvers = [name.strip() for name in args.solvers.split(',')]
    if (min(args.dim_x,args.dim_y,args.sub_steps,args.coupling_iterations,args.pgs_iterations,args.dvi_iterations,args.dvi_coupling_iterations)<1
        or not math.isfinite(args.dt) or args.dt<=0 or not all(math.isfinite(d) for d in durations) or min(durations[:3])<=0 or args.hold_seconds<0 or not math.isfinite(args.hold_rotate) or not math.isfinite(args.seconds) or args.seconds<=0
        or not math.isfinite(args.grip_force) or args.grip_force<=0 or (args.steps is not None and args.steps<1)
        or any(s not in ('pgs','pgs+dvi') for s in args.solvers)):
        parser.error('Positive dimensions/budgets/time and supported solver names are required.')
    min_check = WAIT_SECONDS + SETTLE_SECONDS + sum(durations[:3]) + 1.0
    if args.check and (args.steps*args.dt if args.steps is not None else args.seconds)<min_check:
        parser.error(f'--check requires --seconds >= {min_check:g} (or as many --steps): the pick, then the hold phase')
    devices = multigpu.parse_gpus(args.gpus)
    if len(devices) > 1:
        from piper_shards import ShardedPiper
        scene = ShardedPiper(args, PiperScene, devices)
        print('%d GPUs: %d setups split %s' % (len(devices), args.dim_x * args.dim_y,
              ', '.join('GPU %d: %d' % (d, len(s.setups)) for d, s in zip(devices, scene.shards))), flush=True)
    else:
        scene = PiperScene(args, device=devices[0])
    print(f'Piper: {args.dim_x} x {args.dim_y} setups, {scene.world.num_bodies} bodies; solvers {args.solvers}', flush=True)
    video = video_capture.recording(args, 1.0 / (max(1, round(1 / (60 * args.dt))) * args.dt))
    viewer = None if args.headless else Viewer(scene, video)
    profiler = scene.profiler
    start = time.perf_counter()
    steps = sys.maxsize if forever else args.steps if args.steps is not None else math.ceil(args.seconds/args.dt)
    with video:
        for i in range(steps):
            if video.finished:
                break
            scene.step(i*args.dt)
            # Detailed diagnostics are opt-in. Normal runs do not download body
            # or contact arrays, nor compute per-environment kinematics on the CPU.
            if (args.check or args.output) and ((i+1)%max(1,round(.25/args.dt))==0 or i+1==steps):
                rows = scene.measure((i+1)*args.dt)
                if (i+1)%max(1,round(1/args.dt))==0:
                    with profiler.zone('piper progress output'):
                        print(f"t={(i+1)*args.dt:.2f}: "+', '.join(f"{r['solver']} cube={r['cube_height']:.3f}m tool={r['tool_height']:.3f}m gap={r['pivot_gap']:.4f}m" for r in rows), flush=True)
            if viewer and (i+1)%max(1,round(1/(60*args.dt)))==0:
                if not viewer.draw():
                    profiler.frame()
                    break
            profiler.frame()
    if viewer:
        viewer.video = None
    scene.world.get_positions()    # the stream is asynchronous: wait for the last step before stopping the clock
    seconds = time.perf_counter()-start
    print(f'{i+1} steps in {seconds:.2f} s ({1000*seconds/(i+1):.3f} ms/step)', flush=True)
    profiler.report()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        report = dict(dim_x=args.dim_x, dim_y=args.dim_y, solvers=args.solvers,
                      dt=args.dt, sub_steps=args.sub_steps, coupling_iterations=args.coupling_iterations,
                      motor_backend=args.motor_backend,
                      pgs_iterations=args.pgs_iterations, dvi_iterations=args.dvi_iterations,
                      dvi_coupling_iterations=args.dvi_coupling_iterations,
                      cube_side=CUBE_SIDE, cube_mass=CUBE_MASS, grip_force=args.grip_force, samples=scene.samples,
                      positions=scene.world.get_positions(), orientations=scene.world.get_orientations())
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    if args.check:
        scene.check()
        print('PASS: every cube lifted and held by gripper contact friction.', flush=True)
    print(f'Elapsed: {time.perf_counter()-start:.2f}s', flush=True)
    if args.screenshot and viewer is None:
        viewer = Viewer(scene)
    if viewer:
        viewer.finish(args.screenshot)


# Viewer is defined below; dynamics and headless checks do not need OpenGL.
class Viewer:
    def __init__(self, scene, video=None):
        self.video = video
        from PIL import Image, ImageDraw
        self.scene = scene
        self.profiler = scene.profiler
        self.p = p = tiny_viewer()
        title, capacity = 'Piper | PGS / DVI | contact grasp', scene.world.num_bodies + 32
        single = scene.args.dim_x * scene.args.dim_y == 1
        closeup = single or getattr(scene.args, 'closeup', False)
        focus_x = (scene.args.dim_x // 2 - (scene.args.dim_x - 1) / 2) * 1.9 if closeup else 0.0
        focus_y = (scene.args.dim_y // 2 - (scene.args.dim_y - 1) / 2) * 1.5 if closeup else 0.0
        window = viewer_options.window_kwargs(scene.args, width=1280, height=800)
        if newton_viewer.enabled(scene.args):    # create_app's receiver-biased shadows are pytinyopengl3's
            self.app = app = newton_viewer.App(title, maxNumObjectCapacity=capacity, **window)
        else:
            from scene_shadows import create_app
            # Cover all tables and the arm's reach, independent of camera orbit.
            if closeup and not single:
                shadow_center = (focus_x * scene.scale, focus_y * scene.scale, .7 * scene.scale)
                shadow_extent = scene.scale * 4.0
            else:
                half_x = .95 * (scene.args.dim_x - 1) + .75
                half_y = .75 * (scene.args.dim_y - 1) + .5
                shadow_center = (0., 0., .7 * scene.scale)
                shadow_extent = scene.scale * math.hypot(half_x, half_y, .8)
            self.app = app = create_app(p, title, maxNumObjectCapacity=capacity,
                                        shadow_center=shadow_center,
                                        shadow_extent=shadow_extent, **window)
        app.set_background_color(.16, .19, .23)
        app.set_up_axis(2)
        app.set_vsync(False)
        camera = newton_viewer.create_camera(app, p)
        camera.set_camera_up_axis(2)
        camera.set_camera_distance(scene.scale * (.48 if closeup else 1.5*max(scene.args.dim_x,scene.args.dim_y)))
        camera.set_camera_pitch(-20 if closeup else -25)
        camera.set_camera_yaw(45)
        camera.set_camera_target_position((focus_x - (.2 if closeup else 0))*scene.scale, focus_y*scene.scale, .85*scene.scale)
        app.renderer.set_camera(camera)
        self.camera, self.yaw, self.frames = camera, 45.0, 0
        def texture(image):
            # register_texture(..., True) already flips PIL's top-down rows.
            image = image.convert('RGB')
            return app.renderer.register_texture(list(image.tobytes()), image.width, image.height, True)
        table_texture = texture(Image.open(scene.model.root/'table/table.png'))
        cube_image = Image.new('RGB',(128,128),'#e39c29')
        draw = ImageDraw.Draw(cube_image)
        for y in range(4):
            for x in range(4):
                if (x+y)%2:
                    draw.rectangle((x*32,y*32,x*32+31,y*32+31),fill='#293c62')
        draw.rectangle((3,3,124,124),outline='white',width=3)
        cube_texture = texture(cube_image)
        shape_ids = {}
        visual_root = VISUAL_ASSETS
        quality = getattr(scene.args, 'visual_quality', 'auto')
        if quality == 'auto':
            quality = 'grid' if len(scene.setups) >= 16 else 'detail'
        robot_texture = texture(Image.open(visual_root/f'materials_{quality}.png'))
        robot_triangles = 0
        for kind in scene.model.links:
            with np.load(visual_root/f'{kind}_{quality}.npz', allow_pickle=False) as mesh:
                vertices, indices = mesh['vertices'], mesh['indices']
            robot_triangles += indices.size//3
            shape_ids[kind] = app.renderer.register_shape(vertices.ravel().tolist(), indices.tolist(), robot_texture, True)
        print(f'Robot visuals: {quality}, {robot_triangles:,} triangles per robot, shared material atlas', flush=True)
        table_v, table_i = load_obj_render_mesh(scene.model.root/'table/table.obj')
        shape_ids['table'] = app.renderer.register_shape(table_v.ravel().tolist(), table_i.tolist(), table_texture, True)
        shape_ids['cube'] = app.register_cube_shape(1,1,1,cube_texture,1)
        shape_ids['floor'] = app.register_cube_shape(1,1,1,-1,1)
        # Register by shape, so later registrations cannot shift an earlier
        # shape's VBO range. Upload the explicit instance -> body map once.
        # Initial transforms are placeholders: the GPU fills them before the
        # first render, so even viewer initialization needs no body readback.
        render_bodies = []
        for kind, shape in shape_ids.items():
            positions, orientations, colors, scales = [], [], [], []
            for i, visual in enumerate(scene.visuals):
                if visual['kind'] != kind:
                    continue
                scale = np.array(visual['half'])*(2 if kind=='table' else 1)
                positions.append(p.TinyVector3f(0,0,0))
                orientations.append(p.TinyQuaternionf(0,0,0,1))
                colors.append(p.TinyVector3f(*([1,1,1] if kind in scene.model.links else visual['color'])))
                scales.append(p.TinyVector3f(*scale))
                render_bodies.append(i)
            app.renderer.register_graphics_instances(shape, positions, orientations, colors, scales, 1., True)
        app.renderer.write_transforms()
        scene.gpu.set_render_order(render_bodies)

    def draw(self):
        app,p = self.app,self.p
        if app.window.requested_exit() or (self.video and self.video.finished):
            return False
        args = self.scene.args
        self.frames += 1
        if args.orbit:
            self.yaw += args.orbit/60
            self.camera.set_camera_yaw(self.yaw)
            app.renderer.set_camera(self.camera)
        if args.capture and self.frames % int(args.capture[1]) == 0:
            os.makedirs(args.capture[0], exist_ok=True)
            app.dump_next_frame_to_png(os.path.join(args.capture[0], 'frame_%05d.png' % self.frames))
        #   (the interop, or host arrays: whatever device the world is on, viewer_sync)
        with self.profiler.zone('piper viewer map VBO'):
            vbo = viewer_sync.map_vbo(app, self.scene.world)
        try:
            with self.profiler.zone('piper viewer GPU transforms'):
                self.scene.gpu.transforms(vbo.positions, vbo.orientations)
        finally:
            with self.profiler.zone('piper viewer unmap VBO'):
                viewer_sync.unmap_vbo(app, vbo)
        with self.profiler.zone('piper viewer render submission'):
            demo_scale.update_camera(app, 2, args.scale)
            app.renderer.render_scene()
        with self.profiler.zone('piper viewer swap buffers'):
            if self.video:
                self.video.capture()
            app.swap_buffer()
        return True

    def finish(self, screenshot):
        if screenshot:
            screenshot.parent.mkdir(parents=True,exist_ok=True)
            # A viewer created after a headless run needs one swap to apply
            # the configured clear color before recording the next frame.
            self.draw()
            self.app.dump_next_frame_to_png(str(screenshot))
            self.draw()
        # Existing viewer examples avoid the renderer's shutdown callback crash.
        from picking import exit_now
        exit_now()


if __name__ == '__main__':
    main()
