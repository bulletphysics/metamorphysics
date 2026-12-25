"""Live Bullet 4 / Metamorphysics sponge on the RoboSimStudio bent bar. Right-drag, H for controls."""

import argparse
import ctypes as ct
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
from metamorphysics import Rotation as Rot, robots
from sponge.foam import (
    METHODS,
    MODEL_NAMES,
    Foam,
    FrameGraph,
    N,
    P,
    add_model_options,
    library,
    mesh,
    mmp,
    network_weights,
)
from sponge.viewer import (
    FlyCamera,
    MousePicker,
    TinyImGui,
    add_window_arguments,
    asset,
    create_app,
    exit_now,
    tiny_viewer,
    update_camera,
    window_kwargs,
)

# RoboSimStudio wipe_the_bar/bar.py, centered with the run along local X.
RADIUS, HALF, BEND, AXIS = 0.0125, 0.170, 0.032, 0.130
CENTER = np.array([0.0, 0.0, AXIS + RADIUS + 0.015])
TABLE_START = np.array([0.326, 0.0, 0.025])
# Let the compliant hand press a little farther when carrying from the table.
SERVO_PRESS = 0.004
PICKUP_FRAMES = 565
IDENTITY = [0.0, 0.0, 0.0, 1.0]
DT = 1 / 60
TOOLS = ("mouse", "piper", "wuji")


def segments():
    yield [-HALF, 0, AXIS], [HALF, 0, AXIS]
    for sign in [-1, 1]:
        a = [sign * HALF, 0, AXIS]
        for angle in np.linspace(0, np.pi / 2, 6)[1:]:
            b = [sign * (HALF + BEND * np.sin(angle)), 0, AXIS - BEND * (1 - np.cos(angle))]
            yield a, b
            a = b
        yield a, [sign * (HALF + BEND), 0, AXIS - 0.065]


def tool(kind, root):
    """Return the mesh paths and the links' forward kinematics at closure u."""
    if kind == "mouse":
        return [], None
    if kind == "piper":
        files = [
            str(asset("piper/meshes/" + name + ".stl"))
            for name in ("gripper_base", "link7", "link8")
        ]
        rotations = Rot.from_euler(
            "xyz", [[np.pi, 0, 0], [-np.pi / 2, 0, 0], [-np.pi / 2, 0, np.pi]]
        ).as_quat()

        def jaws(u):
            gap = 0.035 - 0.015 * u
            return np.array([[0, 0, 0.1278], [0, gap, -0.008], [0, -gap, -0.008]]), rotations

        return files, jaws
    if not (root / "hand_model.py").exists():
        raise SystemExit("Set --wuji-dir to a Wuji-Hand2-Metamorphysics checkout")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import hand_model as hand

    tree = hand.kinematic_tree(hand.COLLIDERS, *hand.parse_urdf())
    # Right hand in deploy order. Fitted to the two long sides of the block.
    opened = np.array(
        [
            1.291,
            -1.07779,
            0.21329,
            0.45562,
            0.17526,
            -0.37698,
            1.254,
            0.71318,
            0.26029,
            -0.48808,
            1.23122,
            0.66373,
            0.18554,
            -0.5513,
            1.03329,
            0.85082,
            0.26258,
            -0.54447,
            0.50592,
            1.13157,
        ]
    )
    closed = np.array(
        [
            1.2907,
            -0.87753,
            0.23175,
            0.78215,
            0.43568,
            -0.3496,
            1.28368,
            0.4752,
            0.53086,
            -0.38685,
            1.25746,
            0.4085,
            0.39843,
            -0.44389,
            1.17633,
            0.5678,
            0.35804,
            -0.45552,
            0.83443,
            0.85208,
        ]
    )

    def fingers(u):
        pos, rot = hand.forward_kinematics(
            tree,
            opened + u * (closed - opened),
            [-0.0065, 0.0387, 0.13005],
            Rot.from_rotvec([-0.85, 0.04326, -0.22225]).as_matrix(),
        )
        return pos, Rot.from_matrix(rot).as_quat()

    return [Path(hand.MESH_DIR) / (s + ".STL") for s in hand.COLLIDERS], fingers


class Rub(Foam):
    def __init__(self, args, kind, device=0):
        self.kind = kind
        self.device = device
        self.steps = args.steps
        self.files, self.fk = tool(kind, args.wuji_dir.expanduser())
        self.links = len(self.files)
        self.servo = bool(self.links) and getattr(args, "drive", "prescribed") == "servo"
        if self.servo:
            self.mass, self.hertz, self.max_force = args.hand_mass, args.hand_hz, args.max_force
        material = mesh()
        arrays, props = material
        self.tets, self.vol = arrays[0], 6 * arrays[1][:, 9]
        self.rest = arrays[3]
        mmp.set_device(device)
        w = mmp.World(
            max_bodies=192,
            max_pairs_per_body=96,
            max_compound_pairs=512,
            max_tri_convex_pairs=128,
            max_mesh_vertices=8192,
            max_mesh_triangles=16384,
            device=device,
        )
        # Both hand drives compensate for tool gravity and apply gravity to the sponge.
        w.set_gravity([0, 0, 0 if self.links else -9.81])
        self.boxes = [([0, 0, 0], [0.4, 0.26, 0.01])] + [
            ([s * 0.222, -0.018, 0.045], [0.040, 0.038, 0.035]) for s in [-1, 1]
        ]
        for p, half in self.boxes:
            w.add_body(0, p, shape=w.register_box_shape(*half))
        self.pipe = []
        for a, b in segments():
            d = np.subtract(b, a)
            half = np.linalg.norm(d) * 0.5
            p = np.add(a, b) * 0.5
            q = Rot.from_euler("y", np.arctan2(d[0], d[2])).as_quat()
            self.pipe.append((p, q, half))
            w.add_body(0, p, q, shape=w.register_capsule_shape(RADIUS, half), friction=0.6)
        self.first = w.num_bodies
        self.visuals = []
        start = self.pose(CENTER, 0)
        for file, row in zip(self.files, start, strict=True):
            v = robots.load_mesh(str(file))[0]
            self.visuals.append(v)
            points = np.asarray(robots.support_points(v, 64), np.float32).ravel().tolist()
            shape = w.register_convex_hull_shape(points, [1.0, 1.0, 1.0])
            if shape < 0:
                raise RuntimeError("Hand mesh registration failed")
            mass = self.mass / self.links if self.servo else 1.0
            # The grip actuator sets each link's orientation. Only translation
            # should yield to contact in the servo's effective mass.
            w.add_body(
                mass, row[:3], row[3:7], shape=shape, friction=1.1, fixed_rotation=self.servo
            )
        self.first_node = w.num_bodies
        sphere = w.register_sphere_shape(0.005)
        for p in self.rest:
            w.add_body(
                props[0], CENTER + p, shape=sphere, friction=args.friction, fixed_rotation=True
            )
        # Only sponge-tool and sponge-scene contacts.
        group = np.ones(w.num_bodies, np.int32)
        group[-N:] = 2
        w.set_body_collision_filters(group, 3 - group)
        w.finalize()
        w.set_pgs(contact_hertz=240.0, twist_friction=0.0, friction_anchors=args.friction_anchors)
        w.reserve_counts(pairs=9600, contacts=640)
        w.set_device_only_counts(True)
        net = args.method.startswith("nedo")
        weights = network_weights(args) if net else b""
        super().__init__(
            args.lib,
            w,
            self.first_node,
            1,
            args.method,
            material,
            args.net_iters if net else args.iters,
            weights,
            args,
        )
        if self.servo:
            if not hasattr(self.lib, "foamServo"):
                self.close()
                raise SystemExit("Rebuild the sponge library with foamServo support")
            self.lib.foamServo.argtypes = [P, P, P, ct.c_int, ct.c_int, ct.c_int, ct.c_float]
            self.lib.foamServo.restype = ct.c_char_p
            self.drive_state = w.engine.DeviceBuffer(10 * 4, device=w.device)
        size = 26 * self.links + (6 if self.servo else 0)
        self.buffer = w.engine.DeviceBuffer(max(7, size) * 4, device=w.device)
        self.lib.foamDrive.argtypes = [P, P, ct.c_int, ct.c_int, ct.c_int, ct.c_float]
        self.lib.foamDrive.restype = ct.c_char_p
        self.graph = FrameGraph()
        self.initial = w.get_body_states().copy()
        self.reset()

    def pose(self, center, u):
        rows = np.zeros((self.links, 13), np.float32)
        if self.links:
            p, q = self.fk(u)
            rows[:, :3] = p + center
            rows[:, 3:7] = q
        return rows

    def reset(self, pickup=False, *, manual=False):
        self.pickup = pickup
        self.state = self.initial.copy()
        self.target = self.center = (TABLE_START if pickup else CENTER).copy()
        if pickup:
            self.state[self.first : self.first_node] = self.pose(self.center, 0)
            self.state[-N:, :3] = self.rest + self.center
        self.world.set_body_states(self.state)
        self.grab = self.running = False
        self.demo = 0 if pickup and not manual else -1
        self.grip = 0.0
        self.closure = 1.0
        self.u = 0.0
        self.last = self.pose(np.zeros(3) if self.servo else self.center, 0)
        if self.servo:
            self.velocity = np.zeros(3)
            self.peak_force = 0.0
            initial = np.zeros(10, np.float32)
            initial[:3] = self.center
            self.drive_state.upload(initial)
        self.touched = np.zeros(40, bool)
        self.min_j = 1.0

    def set_grip(self, value):
        if self.demo >= 0:
            self.demo = -1
            self.target = self.center.copy()
        self.grip = round(max(0.0, min(1.0, value)), 6)
        self.running = True

    def _drive(self, phase, dt):
        if self.servo:
            error = self.lib.foamServo(
                self.h, self.buffer.ptr, self.drive_state.ptr, self.links, phase, self.steps, dt
            )
        else:
            error = self.lib.foamDrive(self.h, self.buffer.ptr, self.links, phase, self.steps, dt)
        if error:
            raise RuntimeError(error.decode())

    def step(self, dt):
        self._drive(self.phase, dt)
        super().step(dt)
        self.phase = (self.phase + 1) % self.steps
        if self.servo and not self.phase:
            # Collect the last substep's contact impulses and publish the final pose.
            self._drive(self.steps, dt)

    def advance(self):
        if self.servo:
            # Only the grip is prescribed. The solver integrates the common translation.
            p = np.zeros(3)
        else:
            delta = self.target - self.center
            p = self.center + delta * min(1.0, 0.0025 / max(np.linalg.norm(delta), 1.0e-9))
        self.u += np.clip(self.grip - self.u, -0.045, 0.045)
        if self.links:
            x = self.pose(p, self.u)
            x[:, 7:10] = (x[:, :3] - self.last[:, :3]) / DT
            a, b = self.last[:, 3:7], x[:, 3:7]
            b[(a * b).sum(axis=1) < 0] *= -1
            x[:, 10:13] = (Rot.from_quat(b) * Rot.from_quat(a).inv()).as_rotvec() / DT
            poses = np.stack([self.last, x])
            if self.servo:
                command = np.array([*self.target, self.mass, self.hertz, self.max_force], np.float32)
                self.buffer.upload(np.concatenate([poses.ravel(), command]))
            else:
                self.buffer.upload(poses)
            self.last = x
        else:
            self.buffer.upload(np.array([*self.center, *p, self.grab], np.float32))
        self.phase = 0
        self.graph.run(self, DT / self.steps, self.steps)
        before = self.state[-N:, :3]
        self.state = self.world.get_body_states()
        if self.servo:
            drive = np.frombuffer(self.drive_state.download(), np.float32)
            self.center = drive[:3].astype(float)
            self.velocity = drive[3:6].astype(float)
            self.peak_force = float(drive[9])
        else:
            self.center = p
        x = self.state[-N:, :3]
        J = np.linalg.det(x[self.tets[:, 1:]] - x[self.tets[:, :1]]) / self.vol
        self.min_j = min(self.min_j, float(J.min()))
        if not np.isfinite(x).all() or abs(x).max() > 2 or J.min() <= 0:
            raise RuntimeError("Foam inverted or left the scene. Reset with R.")
        # A display of sliding proximity on the stripe. No estimate of ink or force.
        near = (
            (np.hypot(x[:, 1], x[:, 2] - AXIS) < RADIUS + 0.00515)
            & (x[:, 2] > AXIS)
            & (abs(x[:, 1]) < 0.005)
        )
        slide = near & (abs(x[:, 0] - before[:, 0]) > 0.00008)
        for v in x[slide, 0]:
            self.touched |= abs(np.arange(-0.0975, 0.1, 0.005) - v) < 0.005

    def auto(self, i):
        if self.pickup:
            # Close one wheel notch every five frames, then lift clear of the
            # supports, travel above the pipe, lower onto the stripe and wipe.
            self.grip = min(1.0, (i // 5 + 1) * 0.025)
            if i >= 432:
                x = np.interp(i, [463, 493, 553], [0.0, -0.075, 0.075])
                press = SERVO_PRESS if self.servo else 0.002
                self.target = CENTER + np.array([x, 0.0, -press])
            elif i >= 210:
                self.target = np.array([TABLE_START[0] if i < 290 else 0, 0, 0.198])
            return
        self.grip = self.closure if i < 165 else 0.0
        self.grab = not self.links and i < 165
        lateral = 0.082 * np.sin(np.pi * np.clip((i - 32) / 60, 0, 2))
        press = 0.002 * np.clip(min(i - 22, 165 - i) / 20, 0, 1)
        self.target = CENTER + np.array([lateral, 0, -press])


class Drag(MousePicker):
    """Use the regular viewer gestures. Move along the pipe and vertically."""

    MIN_DISTANCE = 0.12

    def _on_wheel(self, dx, dy):
        if not dy:
            return
        s = self.sim
        if not s.links or self._modifier():
            return super()._on_wheel(dx, dy)
        # Tiny's X11 backend reports +/-10 per notch. Keep fractional touchpad deltas.
        step = 0.005 if self.app.window.is_modifier_key_pressed(self.p.TINY_KEY_SHIFT) else 0.025
        base = s.u if s.demo >= 0 else s.grip
        s.set_grip(base + step * max(-1.0, min(1.0, dy)))

    def _point(self, x, y):
        ray = self._ray(x, y)
        if not ray:
            return None
        a, b = map(np.asarray, ray)
        if abs(b[1] - a[1]) < 1.0e-6:
            return None
        return a - a[1] * (b - a) / (b[1] - a[1])

    def _pick(self, x, y):
        s = self.sim
        p = self._point(x, y)
        if p is None:
            return
        if not s.links:
            a, b = map(np.asarray, self._ray(x, y))
            direction = (b - a) / np.linalg.norm(b - a)
            d = s.state[-N:, :3] - a
            if np.min(np.linalg.norm(np.cross(d, direction), axis=1)) > 0.008:
                return
            s.center = s.state[-N:, :3].mean(0).astype(float)
        s.target = s.center.copy()
        s.demo = -1
        self.offset = s.center - p
        s.grab = s.running = True

    def update(self):
        s = self.sim
        if not s.grab:
            return
        p = self._point(*self.mouse)
        if p is None:
            return
        t = p + self.offset
        # Follow either elbow below the crown. Limit finger penetration into the bar.
        edge = np.clip(abs(t[0]) - 0.171, 0, BEND)
        drop = BEND - np.sqrt(BEND**2 - edge**2)
        press = SERVO_PRESS if s.servo and s.pickup else 0.0025
        floor = 0.093 if not s.links else CENTER[2] - press - drop
        if s.pickup and s.center[0] > 0.30 and min(s.center[2], t[2]) < 0.14:
            s.target = np.clip(t, [0.305, 0, TABLE_START[2]], [0.36, 0, 0.265])
        else:
            s.target = np.clip(t, [-0.24, 0, floor], [0.36 if s.pickup else 0.24, 0, 0.265])

    def release(self):
        self.sim.grab = False
        self.sim.target = self.sim.center.copy()


def build_view(app, p, s, stone, white, *, tile_factory=None, floor_coat=None):
    from sponge.finish import LOOK, marble, mesh_shape, wuji_parts

    r = app.renderer

    def add(shape, pos, color, scale=(1.0, 1.0, 1.0), quat=IDENTITY):
        return r.register_graphics_instance(
            shape,
            p.TinyVector3f(*pos),
            p.TinyQuaternionf(*quat),
            p.TinyVector3f(*color),
            p.TinyVector3f(*scale),
            1.0,
            True,
        )

    box = app.register_cube_shape(1.0, 1.0, 1.0, -1, 1.0)
    if stone is not None:
        floor = marble(r, stone)
        if floor_coat is not None:
            r.set_shape_coat(floor, *floor_coat)
        add(floor, (0, 0, 0), (1, 1, 1))
    for i, (pos, half) in enumerate(s.boxes):
        if i == 0 and stone is not None:
            continue
        add(box, pos, (0.18, 0.25, 0.32) if i else (0.37, 0.45, 0.5), half)
    stripe = [
        add(box, [x, 0, AXIS + RADIUS], (0.92, 0.08, 0.025), (0.00247, 0.002, 0.00024))
        for x in np.arange(-0.0975, 0.1, 0.005)
    ]
    for pos, q, half in s.pipe:
        tube = app.register_graphics_capsule_shape(RADIUS, half, 2, white)
        r.set_shape_material(tube, p.MATERIAL_METAL, 0.22)
        add(tube, pos, (0.7, 0.75, 0.8), quat=q)
    ids, links = [], []
    for i, v in enumerate(s.visuals):
        if s.kind == "wuji":
            for name, part in wuji_parts(s.files[i], v):
                ids.append(add(mesh_shape(r, p, part, name), [0, 0, 0], LOOK[name][0]))
                links.append(i)
        else:
            color = (0.2, 0.25, 0.32) if i < 2 else (0.74, 0.79, 0.84)
            ids.append(add(mesh_shape(r, p, v), [0, 0, 0], color))
            links.append(i)
    links.extend(range(s.links, s.links + N))
    links = np.asarray(links, np.int32)
    # Each moving cell follows its material node. Rotate with the local tangent frame.
    tile = tile_factory(r) if tile_factory else app.register_cube_shape(1.0, 1.0, 1.0, -1, 1.0)
    for i in range(N):
        ids.append(
            add(tile, [0, 0, 0], (0.94, 0.63 if i % 3 else 0.42, 0.073), (0.00542, 0.005, 0.005))
        )
    r.write_transforms()
    ids = np.asarray(ids, np.int32)
    touched = np.zeros_like(s.touched)

    def draw(*, render=True):
        rows = s.state[s.first :][links]
        q = rows[:, 3:7].copy()
        a, b = np.gradient(rows[-N:, :3].reshape(7, 5, 3, 3), axis=(0, 1))
        a, b = a.reshape(-1, 3), b.reshape(-1, 3)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        c = np.cross(a, b)
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        q[-N:] = Rot.from_matrix(np.stack([a, np.cross(c, a), c], axis=2)).as_quat()
        r.write_instance_transforms_to_cpu(ids, np.ascontiguousarray(rows[:, :3]), q)
        for j in np.flatnonzero(s.touched != touched):
            color = (0.03, 0.65, 0.45) if s.touched[j] else (0.92, 0.08, 0.025)
            r.write_single_instance_color_to_cpu(p.TinyVector3f(*color), 1.0, int(stripe[j]))
        touched[:] = s.touched
        r.write_transforms()
        if render:
            update_camera(app, 2, 0.05)
            r.render_scene()

    return draw


def help_panel(ui, s, args, paused, action, message):
    im = ui.imgui
    px = ui.px
    im.set_next_window_pos(im.ImVec2(px(12), px(12)), im.Cond_.first_use_ever)
    im.set_next_window_size(im.ImVec2(px(292), 0))
    visible, opened = im.begin("Sponge controls   (H)elp", True, im.WindowFlags_.no_collapse)
    if visible:

        def controls(options):
            width = (
                im.get_content_region_avail().x - (len(options) - 1) * im.get_style().item_spacing.x
            ) / len(options)
            for i, (label, ch) in enumerate(options):
                if i:
                    im.same_line()
                if im.button(label, im.ImVec2(width, px(24))):
                    action(ch)

        im.separator_text("Tool")
        for i, (kind, name) in enumerate(zip(TOOLS, ("Mouse", "Piper", "Wuji 2"), strict=True), 1):
            if i > 1:
                im.same_line()
            if im.radio_button(f"{i} {name}", s.kind == kind):
                action(str(i))
        if s.links:
            if s.servo:
                im.separator_text(f"World spring   {s.hertz:g} Hz    {s.mass:g} kg")
                im.text(
                    f"Peak drive {s.peak_force:.2f} N    "
                    f"{1000 * np.linalg.norm(s.velocity):.0f} mm/s"
                )
                im.set_next_item_width(-1)
                changed, limit = im.slider_float(
                    "##force",
                    s.max_force,
                    0.1,
                    max(10.0, args.max_force),
                    "Force limit   %.1f N",
                    im.SliderFlags_.always_clamp,
                )
                if changed:
                    s.max_force = limit
            im.separator_text("Grip")
            im.set_next_item_width(-1)
            changed, percent = im.slider_float(
                "##closure", 100 * s.grip, 0, 100, "%.1f%% closed", im.SliderFlags_.always_clamp
            )
            if changed:
                s.set_grip(percent / 100)
            im.text("Wheel up / down    Close / open")
            im.text("Shift + wheel      Fine control")
            im.text(f"G   Toggle grip    [ ] Preset {s.closure:.0%}")
        else:
            im.text("Right-drag the sponge to rub.")
        im.separator_text("Simulation")
        controls([("Resume" if paused else "Pause", " "), ("Demo  T", "t"), ("Reset  R", "r")])
        if s.links:
            controls([("Start on table (manual)   B", "b")])
            controls([("Pick up from table and wipe   P", "p")])
        im.set_next_item_width(-1)
        changed, model = im.combo("##Material", s.method, MODEL_NAMES)
        if changed:
            action(METHODS[model])
        im.text_disabled("PGS / soft-step" + (" + anchors" if args.friction_anchors else ""))
        im.text(f"Minimum volume ratio   {s.min_j:.3f}")
        im.progress_bar(
            float(s.touched.mean()), im.ImVec2(-1, px(18)), f"Stripe  {s.touched.sum()} / 40"
        )
        if message:
            im.text_wrapped(message)
        im.separator_text("View")
        if s.links:
            im.text("Right-drag     Move hand / press")
        im.text("W A S D        Fly   (Shift fast)")
        im.text("Q / E          Down / up")
        im.text("Left-drag      Look around")
        im.text("Middle-drag    Pan")
        im.text("Ctrl + wheel   Zoom" if s.links else "Wheel          Zoom")
        if im.button("Reset view   F", im.ImVec2(-1, px(23))):
            action("f")
        if args.viewer == "pathtracer":
            tracer = ui.app.renderer.path_tracer
            changed, denoise = im.checkbox("Denoise  V", tracer.denoise)
            if changed:
                tracer.denoise = denoise
    im.end()
    return opened


def _load_marble_texture(app, path_arg):
    from sponge.finish import procedural_marble

    path = path_arg.expanduser() if path_arg else asset("sponge/marble.png")
    tex = None
    if path.is_file():
        try:
            from PIL import Image

            with Image.open(path) as source:
                tex = np.array(source.convert("RGB"))
        except ImportError:
            pass
    if tex is None:
        tex = procedural_marble()
    return app.renderer.register_texture(tex.ravel(), tex.shape[1], tex.shape[0], True)


def window(args):
    p = tiny_viewer()
    if args.viewer is None:
        args.viewer = (
            "pathtracer" if hasattr(p.TinyGLInstancingRenderer, "enable_path_tracer") else "tiny"
        )
    app = create_app(
        args,
        p,
        "Metamorphysics | Sponge on bent pipe | (H)elp",
        maxNumObjectCapacity=512,
        **window_kwargs(args),
    )
    app.renderer.init()
    app.set_up_axis(2)
    app.set_background_color(0.74, 0.80, 0.85)
    app.set_vsync(False)
    # Textures survive remove_all_instances() when switching tools or solvers.
    white = app.renderer.register_texture([255] * 12, 2, 2, False)
    stone = None
    if args.viewer == "pathtracer":
        tracer = app.renderer.path_tracer
        tracer.set_sky([0.09, 0.15, 0.29], [0.32, 0.39, 0.52], [0.18, 0.21, 0.24])
        tracer.set_sun([0.69, -0.13, 0.95], [1.34, 1.23, 1.10], 3.3, 16.0)
        tracer.set_lamp([-0.39, -0.36, 0.58], [1.15, 0, 0], [0, -0.085, 0], [8.0, 8.2, 8.4], True)
        tracer.coat_samples = 2
        tracer.specular_bounces = 5
        tracer.tonemap = p.TONEMAP_ACES
        tracer.exposure = 0.65
        tracer.saturation = 1.13
        tracer.contrast = 1.15
        stone = _load_marble_texture(app, args.marble_texture)
    cam = p.TinyCamera()
    cam.set_camera_up_axis(2)
    cuda_device = getattr(args, "_pathtracer_cuda_device", 0)
    s = Rub(args, args.tool, device=cuda_device)
    picker = Drag(app, s.world, p, cam, ray_length=5)
    picker.look_from_eye = True
    picker.sim = s
    fly = FlyCamera(app=app, g=p, camera=cam, picker=picker)

    def reset_view(wide=False):
        fly.fly_velocity.fill(0)
        distance = 0.56 if wide else 0.322
        cam.set_camera_target_position(0.10 if wide else 0, 0, 0.153)
        cam.set_camera_distance(distance)
        cam.set_camera_pitch(-21.0)
        cam.set_camera_yaw(12.0)
        app.renderer.set_camera(cam)
        picker.set_camera_state(12.0, -21.0, distance)

    reset_view(args.pickup or args.table)
    draw = build_view(app, p, s, stone, white)
    help_on = args.help_open
    paused = False
    if args.pickup or args.table:
        s.reset(True, manual=args.table)
    elif args.demo:
        s.demo = 0
    switch = None
    message = ""
    ui = None
    imgui_warned = False

    def action(ch):
        nonlocal help_on, paused, switch, message, imgui_warned
        if ch == "h":
            if ui is None:
                if not imgui_warned:
                    print(
                        "ImGui panel requires imgui-bundle (`pip install imgui-bundle`).",
                        flush=True,
                    )
                    imgui_warned = True
                return
            help_on = not help_on
        elif ch == "g" and s.links:
            s.set_grip(0.0 if s.grip else s.closure)
        elif ch in "[]" and s.links:
            at_preset = s.grip == s.closure
            s.closure = float(np.clip(s.closure + (0.05 if ch == "]" else -0.05), 0.2, 1.0))
            if at_preset:
                s.grip = s.closure
        elif ch == " ":
            s.running = True
            paused = not paused
        elif ch == "f":
            reset_view(s.pickup)
        elif ch in ("r", "t") or (ch in ("p", "b") and s.links):
            table = ch in ("p", "b") or (ch == "r" and args.table and bool(s.links))
            s.reset(table, manual=ch != "p")
            if s.pickup:
                reset_view(True)
            elif ch == "t":
                s.demo = 0
            message = ""
            paused = False
        elif ch in METHODS:
            switch = (s.kind, ch)
        elif ch in "123":
            switch = (TOOLS[int(ch) - 1], args.method)
        elif ch == "v" and args.viewer == "pathtracer":
            tracer = app.renderer.path_tracer
            tracer.denoise = not tracer.denoise

    def key(k, down):
        if down and 0 <= k < 256:
            action(chr(k).lower())
        fly.on_key(k, down)

    app.window.set_keyboard_callback(key)
    style = None
    try:
        ui = TinyImGui(app, p)
        im = ui.imgui
        style = im.get_style()
        for color in (im.Col_.title_bg_active, im.Col_.button_active, im.Col_.plot_histogram):
            style.set_color_(color, im.ImVec4(0.06, 0.46, 0.45, 1))
        style.set_color_(im.Col_.window_bg, im.ImVec4(0.055, 0.09, 0.125, 0.97))
        style.set_color_(im.Col_.slider_grab, im.ImVec4(0.28, 0.83, 0.76, 1))
        style.set_color_(im.Col_.check_mark, im.ImVec4(0.28, 0.83, 0.76, 1))
    except ImportError:
        if help_on:
            print(
                "ImGui panel requires imgui-bundle (`pip install imgui-bundle`); continuing without HUD.",
                flush=True,
            )
            help_on = False
    frame = 0
    try:
        while not app.window.requested_exit() and not fly.escape:
            start = time.perf_counter()
            fly.fly()
            if switch:
                kind, method = switch
                switch = None
                if kind == "wuji" and not (args.wuji_dir.expanduser() / "hand_model.py").is_file():
                    help_on = ui is not None
                    message = "Missing Wuji assets. Set --wuji-dir."
                    if ui is None:
                        print(message, flush=True)
                elif (kind, method) != (s.kind, args.method):
                    # Recreate the scene so a captured frame never runs a stale solver.
                    try:
                        replacement = Rub(
                            argparse.Namespace(**{**vars(args), "method": method}),
                            kind,
                            device=cuda_device,
                        )
                    except SystemExit as error:
                        help_on = ui is not None
                        message = str(error)
                        if ui is None:
                            print(message, flush=True)
                    else:
                        s.close()
                        s = replacement
                        args.method = method
                        if s.links and args.table:
                            s.reset(True, manual=True)
                            reset_view(True)
                        picker.world, picker.sim = s.world, s
                        app.renderer.remove_all_instances()
                        draw = build_view(app, p, s, stone, white)
                        paused = False
                        message = ""
            if not paused and (s.running or s.demo >= 0):
                if s.demo >= 0:
                    s.running = True
                    s.auto(s.demo)
                    s.demo += 1
                    if s.demo >= (PICKUP_FRAMES if s.pickup else 193):
                        s.demo = -1
                        s.running = s.servo or not s.pickup
                else:
                    picker.update()
                try:
                    s.advance()
                except RuntimeError as exc:
                    if "inverted" not in str(exc):
                        raise
                    help_on = ui is not None
                    message = str(exc)
                    if ui is None:
                        print(message, flush=True)
                    s.reset()
                    paused = True
            frame += 1
            if frame == args.frames and args.screenshot:
                app.dump_next_frame_to_png(str(args.screenshot))
            draw()
            if ui is not None:
                scale = min(2.0, max(1.0, app.window.get_height() / 630))
                if ui.scale != scale:
                    ui.set_scale(scale)
                    style.window_rounding = ui.px(8)
                    style.frame_rounding = ui.px(4)
                ui.new_frame()
                if help_on:
                    help_on = help_panel(ui, s, args, paused, action, message)
                    if not help_on:
                        message = ""
                ui.render()
            app.swap_buffer()
            if frame == args.frames:
                break
            time.sleep(max(0, DT - (time.perf_counter() - start)))
        print(s.kind, "frames", frame, "min_J", s.min_j, "stripe", s.touched.sum(), flush=True)
    finally:
        if ui is not None:
            ui.shutdown()
        s.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path)
    ap.add_argument("--tool", choices=TOOLS)
    ap.add_argument(
        "--drive",
        choices=("prescribed", "servo"),
        default="prescribed",
        help="Move the hand directly or pull it toward a world target with a force-limited spring",
    )
    ap.add_argument("--hand-mass", type=float, default=0.8, help="Servo effective mass (kg)")
    ap.add_argument("--hand-hz", type=float, default=9.0, help="Servo spring frequency (Hz)")
    ap.add_argument("--max-force", type=float, default=4.0, help="Servo force magnitude limit (N)")
    add_model_options(ap)
    ap.add_argument("--wuji-dir", type=Path, default=Path.home() / "dev/Wuji-Hand2-Metamorphysics")
    ap.add_argument("--marble-texture", type=Path, help="Optional marble floor texture for pathtracer")
    ap.add_argument("--friction", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--net-iters", type=int, default=8)
    motion = ap.add_mutually_exclusive_group()
    motion.add_argument("--demo", action="store_true")
    motion.add_argument("--table", action="store_true", help="Start on the table for manual control")
    motion.add_argument(
        "--pickup", action="store_true", help="Piper or Wuji table pickup, carry and wipe"
    )
    ap.add_argument("--check", action="store_true", help="Run a headless sweep and verify contact")
    ap.add_argument("--frames", type=int, default=-1)
    ap.add_argument("--screenshot", type=Path)
    ap.add_argument(
        "--help-open",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the ImGui controls panel on launch (default: on; pass --no-help-open to hide)",
    )
    ap.add_argument(
        "--viewer",
        choices=("tiny", "pathtracer"),
        default=None,
        help="Viewer backend (default: pathtracer when available, else tiny)",
    )
    ap.add_argument("--pathtracer-scale", type=float, default=0.75)
    add_window_arguments(ap, width=1120, height=760)
    args = ap.parse_args()
    needs_hand = args.pickup or args.table or args.drive == "servo"
    args.tool = args.tool or ("piper" if needs_hand else "mouse")
    if needs_hand and args.tool == "mouse":
        ap.error("--pickup, --table and --drive servo require --tool piper or --tool wuji")
    if args.table and args.check:
        ap.error("Use --pickup for a headless table check. --table waits for manual input.")
    if not all(0 < v < np.inf for v in (args.hand_mass, args.hand_hz, args.max_force)):
        ap.error("Hand mass, frequency and force limit must be positive and finite")
    if (
        min(args.iters, args.net_iters, args.steps) < 1
        or not 0 <= args.friction < np.inf
        or not 0 < args.pathtracer_scale <= 2
    ):
        ap.error("Check steps, friction and path tracer scale")
    if args.screenshot and args.frames < 1:
        ap.error("Use --frames for a screenshot")
    args.lib = library(args.lib)
    if args.check:
        s = Rub(args, args.tool)
        try:
            track = []
            peak = 0.0
            if args.pickup:
                s.reset(True)
            for i in range(PICKUP_FRAMES if args.pickup else 200):
                s.auto(i)
                s.advance()
                if s.servo:
                    if not 0 <= s.peak_force <= s.max_force * 1.00001:
                        raise RuntimeError(f"Servo force outside limit at frame {i}")
                    peak = max(peak, s.peak_force)
                track.append(s.state[-N:, :3].mean(axis=0))
            if s.servo:
                print(f"Peak drive force {peak:.3f} N (limit {s.max_force:g} N)")
            if args.pickup:
                offset = 1000 * (track[431][2] - 0.198)
                print("Carry offset at frame 432 (mm)", offset)
                if abs(offset) > 5:
                    raise RuntimeError("Excessive slip before reaching the pipe")
                track = track[463:]
            span = np.ptp(track, axis=0)[0] * 1000
            print(
                args.tool,
                args.method,
                "stroke mm",
                span,
                "stripe",
                s.touched.sum(),
                "min_J",
                s.min_j,
                flush=True,
            )
            if span < 100 or s.touched.sum() < 28 or any(s.world.dropped_counts().values()):
                raise RuntimeError("Insufficient sliding contact or solver overflow")
        finally:
            s.close()
        return
    try:
        window(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_now(1)
    exit_now()


if __name__ == "__main__":
    main()
