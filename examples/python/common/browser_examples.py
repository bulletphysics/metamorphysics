"""Bullet 4 Dear ImGui Example Browser adapters for all Metamorphysics dashboard examples.

Each adapter reuses the standalone example's physics scene builder directly, exposes
interactive ImGui parameters, uses zero-copy CUDA-GL transform sync when available
(with a fast C++ bulk-array fallback), and supports right-drag mouse picking.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import numpy as np

_COMMON_DIR = Path(__file__).resolve().parent
_PYTHON_DIR = _COMMON_DIR.parent
for _p in (str(_PYTHON_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import b4_browser as b4
import mmp_backend
import multigpu
import shapes

mmp = mmp_backend.load()


def _use_cpu(ctx=None):
    if mmp_backend.wants_cpu() or getattr(mmp, "backend", "cuda") == "cpu" or getattr(b4, "CPU_BACKEND", False):
        return True
    if ctx is not None and int(getattr(ctx.solver, "broadphase", 0)) == 2:
        return True
    return False


def _solver_broadphase(ctx, default=None):
    bp_id = int(getattr(ctx.solver, "broadphase", 2 if _use_cpu(ctx) else 1))
    if bp_id == 2:
        return "dbvh" if _use_cpu(ctx) else (default or "lbvh")
    if bp_id == 1:
        return "lbvh"
    return "sap"


def _quat_mul(q1, q2):
    """Hamilton product for xyzw quaternions (broadcastable, shape (..., 4))."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def _quat_rotate_batch(q, v):
    """Rotate 3-vectors v by xyzw quaternions q (broadcastable, shape (..., 3))."""
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_conj_rotate(q, v):
    x, y, z, w = q
    u = np.array([-x, -y, -z], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class _WorldBrowserBase:
    """Base mixin for Metamorphysics World examples inside b4_browser."""

    world = None
    _body_ids = None
    _inst_ids = None
    _pick_uid = -1

    def _bind_bodies(self, scene, pairs):
        """Register (body_index, instance_id) pairs for GPU interop and CPU fallback."""
        self._body_ids = np.array([b for b, _ in pairs], dtype=np.int32)
        self._inst_ids = np.array([inst for _, inst in pairs], dtype=np.int32)
        if hasattr(scene, "bind_body_instance"):
            for b, inst in pairs:
                scene.bind_body_instance(int(b), int(inst))

    def _sync_transforms(self, scene):
        if self.world is None or self._inst_ids is None or len(self._inst_ids) == 0:
            return
        if getattr(scene, "instance_count", 1) == 0:
            return
        if (
            getattr(self.world, "backend", "cuda") == "cuda"
            and hasattr(scene, "sync_bodies_from_gpu")
            and scene.sync_bodies_from_gpu(
                int(self.world.bodies_ptr), int(self.world.num_bodies), int(self.world.stream_ptr)
            )
        ):
            self._draw_pick_tether(scene)
            return
        if hasattr(self.world, "get_body_states"):
            states = np.asarray(self.world.get_body_states(), dtype=np.float32)
            if len(self._body_ids) == len(states) and self._body_ids[0] == 0 and self._body_ids[-1] == len(states) - 1:
                pos = np.ascontiguousarray(states[:, :3])
                orn = np.ascontiguousarray(states[:, 3:7])
            else:
                sel = states[self._body_ids]
                pos = np.ascontiguousarray(sel[:, :3])
                orn = np.ascontiguousarray(sel[:, 3:7])
        else:
            pos = np.asarray(self.world.get_positions(), dtype=np.float32).reshape(-1, 3)[self._body_ids]
            orn = np.asarray(self.world.get_orientations(), dtype=np.float32).reshape(-1, 4)[self._body_ids]
        if hasattr(scene, "set_transforms"):
            scene.set_transforms(self._inst_ids, pos, orn)
        else:
            for inst, p, q in zip(self._inst_ids, pos, orn):
                scene.set_transform(
                    int(inst),
                    b4.Vec3(float(p[0]), float(p[1]), float(p[2])),
                    b4.Quat(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                )
        scene.commit_transforms()
        self._draw_pick_tether(scene)

    def _draw_pick_tether(self, scene):
        if self.world is None or not hasattr(self.world, "get_pick_segment"):
            return
        seg = self.world.get_pick_segment()
        if seg is not None:
            wa, wt = seg
            scene.draw_line(
                b4.Vec3(float(wa[0]), float(wa[1]), float(wa[2])),
                b4.Vec3(float(wt[0]), float(wt[1]), float(wt[2])),
                b4.Vec3(0.2, 0.95, 0.45),
                3.0,
            )

    def _to_anchor_local(self, world_point):
        if hasattr(self.world, "body_point_to_local"):
            return self.world.body_point_to_local(0, [float(v) for v in world_point])
        pos = self.world.get_positions()[0:3]
        orn = self.world.get_orientations()[0:4]
        return _quat_conj_rotate(orn, np.asarray(world_point) - np.asarray(pos)).tolist()

    def on_pick(self, ctx, ro, rd):
        if self.world is None:
            return None
        if hasattr(self.world, "start_pick"):
            return self.world.start_pick([ro.x, ro.y, ro.z], [rd.x, rd.y, rd.z], 5000.0, 0)
        origin = [ro.x, ro.y, ro.z]
        target = [ro.x + rd.x * 5000.0, ro.y + rd.y * 5000.0, ro.z + rd.z * 5000.0]
        hit = self.world.raycast(origin, target)
        if hit is None or hit["body"] <= 0:
            return None
        body = int(hit["body"])
        point = np.asarray(hit["point"], dtype=np.float64)
        if hasattr(self.world, "body_point_to_local"):
            pivot_a = self.world.body_point_to_local(body, point.tolist())
        else:
            pos = self.world.get_positions()[body * 3 : body * 3 + 3]
            orn = self.world.get_orientations()[body * 4 : body * 4 + 4]
            pivot_a = _quat_conj_rotate(orn, point - np.asarray(pos)).tolist()
        self._pick_uid = self.world.create_point2point_constraint(
            body, 0, [float(v) for v in pivot_a], self._to_anchor_local(point)
        )
        self.world.write_all_instances_to_gpu()
        return float(np.linalg.norm(point - np.asarray(origin)))

    def on_drag(self, ctx, ro, rd, hit_dist):
        if self.world is None:
            return
        if hasattr(self.world, "drag_pick"):
            self.world.drag_pick([ro.x, ro.y, ro.z], [rd.x, rd.y, rd.z], float(hit_dist))
            return
        if self._pick_uid < 0:
            return
        target = [ro.x + rd.x * hit_dist, ro.y + rd.y * hit_dist, ro.z + rd.z * hit_dist]
        self.world.set_constraint_pivot_b(self._pick_uid, self._to_anchor_local(target))

    def on_release(self, ctx):
        if self.world is None:
            return
        if hasattr(self.world, "stop_pick"):
            self.world.stop_pick()
            return
        if self._pick_uid >= 0:
            self.world.remove_constraint(self._pick_uid)
            self._pick_uid = -1

    def teardown(self, ctx):
        self.on_release(ctx)
        self.world = None
        self._body_ids = None
        self._inst_ids = None


class RenderBoxesBrowserExample(_WorldBrowserBase):
    """Falling box stack (render_boxes.py) running live in Bullet 4's Example Browser."""

    def define_params(self, params):
        params.add_int("Grid X", 12, 2, 48, True, "Boxes along X")
        params.add_int("Grid Y", 12, 2, 48, True, "Boxes along Y (stack height)")
        params.add_int("Grid Z", 12, 2, 48, True, "Boxes along Z")
        params.add_combo("Solver", ["PGS", "Primal Newton"], 0, True, "Contact solver")

    def setup(self, ctx):
        import render_boxes

        nx = ctx.params.get_int("Grid X", 12)
        ny = ctx.params.get_int("Grid Y", 12)
        nz = ctx.params.get_int("Grid Z", 12)
        solver = "primal_newton" if ctx.params.get_int("Solver", 0) == 1 else "pgs"
        count = nx * ny * nz
        bp = _solver_broadphase(ctx)
        args = types.SimpleNamespace(
            num_x=nx,
            num_y=ny,
            num_z=nz,
            scale=1.0,
            broadphase=bp,
            batch_cell_size=12.0 if count >= 500000 else 6.0,
            solver=solver,
            solver_grid=(32, 16, 32),
            halo=5.0,
            no_p2p=False,
            batching="parallel",
            no_determinism_sort=False,
            inertia="auto",
            solver_iterations=4,
            solver_substeps=4,
            push_iterations=1,
            relax_iterations=1,
            pgs_classic=False,
            nesterov=False,
        )
        self.world, self.num_boxes = render_boxes.build_world(args, device="cpu" if _use_cpu(ctx) else None)

        gh = render_boxes.ground_half_extent(args)
        cube_shape = ctx.scene.register_box(1.0, 1.0, 1.0)
        marble_tex = ctx.scene.register_marble_texture(512)
        floor_shape = (
            ctx.scene.register_textured_box(1.0, 1.0, 1.0, marble_tex, max(1.0, (2.0 * gh) / 8.0))
            if marble_tex >= 0
            else cube_shape
        )
        ctx.scene.set_shape_coat(floor_shape, 0.22, 0.015, 0.65)
        palette = [
            b4.Vec3(0.90, 0.30, 0.30),
            b4.Vec3(0.30, 0.90, 0.30),
            b4.Vec3(0.30, 0.70, 0.90),
            b4.Vec3(0.90, 0.85, 0.30),
        ]
        pairs = []
        g_inst = ctx.scene.add_instance(
            floor_shape, b4.Vec3(0.0, -gh, 0.0), b4.Quat(), b4.Vec3(0.76, 0.80, 0.86), b4.Vec3(gh, gh, gh)
        )
        pairs.append((0, g_inst))
        for b in range(1, self.num_boxes + 1):
            inst = ctx.scene.add_instance(cube_shape, b4.Vec3(), b4.Quat(), palette[b & 3])
            pairs.append((b, inst))
        self._bind_bodies(ctx.scene, pairs)
        self._sync_transforms(ctx.scene)

        target, dist = render_boxes.camera_framing(args)
        ctx.scene.set_camera(b4.Vec3(*target), dist, 35.0, -25.0, 1, 0.1, max(1000.0, dist * 5.0))
        ctx.scene.set_shadow_map_world_size(max(30.0, dist * 0.9))
        ctx.body_count = self.world.num_bodies

    def step(self, ctx, dt):
        self.world.step(1.0 / 60.0)
        self._sync_transforms(ctx.scene)
        ctx.body_count = self.world.num_bodies
        ctx.contact_count = self.world.num_contacts
        ctx.status_text = f"Box Stack: {self.num_boxes:,} boxes, {self.world.num_contacts:,} contacts"

    def help_text(self):
        return "render_boxes.py: GPU/CPU rigid box stack collapsing onto a ground plane. Right-drag to pull a box."


class PiperPickBrowserExample(_WorldBrowserBase):
    """AgileX Piper pick-and-hold (piper_imgui.py state machine + full textures) in Bullet 4's Example Browser."""

    def define_params(self, params):
        params.add_int("Grid X", 1, 1, 8, True, "Piper setups along X")
        params.add_int("Grid Y", 1, 1, 8, True, "Piper setups along Y")
        params.add_bool("Close-up Camera", True, True, "Frame a central robot up close on multi-robot grids")
        params.add_combo("Solver", ["PGS", "PGS + DVI (fp32)"], 0, True, "Joint solver")
        params.add_bool("Coupled Jaws", True, True, "Mirror joint8 to joint7 (JawMirror)")
        params.add_float("Joint Hertz", 240.0, 30.0, 480.0, True, "PGS joint stiffness (Hz)")
        params.add_float("Arm Gain", 0.30, 0.02, 1.0, True, "Arm servo position gain per substep")
        params.add_float("Contact Speed", 1.0, 0.1, 3.0, True, "PGS contact push-out speed cap (m/s)")
        params.add_separator()
        params.add_float("Grip Force (N)", 2.0, 0.1, 20.0, False, "Squeeze of closing jaws (cube weighs 0.05 N)")
        params.add_bool("Loop Sequence", True, False, "Continuously repeat pick-and-place sequence")
        params.add_float("Hold Rotate (deg)", 60.0, -150.0, 150.0, True, "Base swing during hold phase")
        params.add_button("Pause / Resume Seq", "Pause or resume the state-machine sequence")
        params.add_button("Restart Sequence", "Restart the pick-and-place sequence from step 1")
        params.add_separator()
        params.add_float("Move Time (s)", 1.5, 0.1, 10.0, False, "Duration for manual actions")
        params.add_float("Manual Yaw (deg)", 60.0, -150.0, 150.0, False, "Target angle for Rotate Base")
        params.add_button("Go down", "Lower arm to cube")
        params.add_button("Go up", "Lift arm to hover pose")
        params.add_button("Close gripper", "Close parallel jaws")
        params.add_button("Open gripper", "Open parallel jaws")
        params.add_button("Rotate base", "Rotate base to Manual Yaw")
        params.add_button("Stop", "Hold current pose")

    def setup(self, ctx):
        from PIL import Image
        import piper_imgui
        from piper_pick_assets import VISUAL_ASSETS, load_obj_render_mesh

        dx = ctx.params.get_int("Grid X", 1)
        dy = ctx.params.get_int("Grid Y", 1)
        solver_mode = "pgs+dvi" if ctx.params.get_int("Solver", 0) == 1 else "pgs"
        args = types.SimpleNamespace(
            module_dir=None,
            asset_dir=None,
            dim_x=dx,
            dim_y=dy,
            solvers=[solver_mode],
            dt=1.0 / 240.0,
            sub_steps=4,
            coupling_iterations=4,
            pgs_iterations=10,
            dvi_single_precision=True,
            dvi_iterations=24,
            dvi_coupling_iterations=8,
            grip_force=ctx.params.get_float("Grip Force (N)", 2.0),
            independent_jaws=not ctx.params.get_bool("Coupled Jaws", True),
            contact_speed=ctx.params.get_float("Contact Speed", 1.0),
            contact_hertz=120.0,
            joint_hertz=ctx.params.get_float("Joint Hertz", 240.0),
            arm_gain=ctx.params.get_float("Arm Gain", 0.30),
            reach_seconds=1.5,
            grip_seconds=0.6,
            lift_seconds=1.5,
            hold_seconds=3.0,
            hold_rotate=ctx.params.get_float("Hold Rotate (deg)", 60.0),
            loop=ctx.params.get_bool("Loop Sequence", True),
            motor_backend="cuda",
            profile=False,
            scale=1.0,
            broadphase=_solver_broadphase(ctx),
        )
        args.steps = piper_imgui.default_sequence(args)
        self._piper_mod = piper_imgui
        self.piper = piper_imgui.PiperScene(args, device="cpu" if _use_cpu(ctx) else None)
        self.piper.machine.start()
        self.world = self.piper.world

        def reg_tex(im):
            arr = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
            return ctx.scene.register_texture(arr, True) if hasattr(ctx.scene, "register_texture") else -1

        quality = "grid" if len(self.piper.setups) >= 16 else "detail"
        robot_tex = reg_tex(Image.open(VISUAL_ASSETS / f"materials_{quality}.png"))
        table_tex = reg_tex(Image.open(self.piper.model.root / "table/table.png"))
        cube_tex = reg_tex(piper_imgui.cube_image())

        shape_ids = {}
        for kind in self.piper.model.links:
            with np.load(VISUAL_ASSETS / f"{kind}_{quality}.npz", allow_pickle=False) as mesh:
                shape_ids[kind] = ctx.scene.register_mesh(mesh["vertices"], mesh["indices"], robot_tex, True)
        table_v, table_i = load_obj_render_mesh(self.piper.model.root / "table/table.obj")
        shape_ids["table"] = ctx.scene.register_mesh(table_v, table_i, table_tex, False)
        if cube_tex >= 0 and hasattr(ctx.scene, "register_textured_box"):
            shape_ids["cube"] = ctx.scene.register_textured_box(1.0, 1.0, 1.0, cube_tex, 1.0)
        else:
            shape_ids["cube"] = ctx.scene.register_box(1.0, 1.0, 1.0)
        marble_tex = ctx.scene.register_marble_texture(512)
        shape_ids["floor"] = (
            ctx.scene.register_textured_box(1.0, 1.0, 1.0, marble_tex, 16.0)
            if marble_tex >= 0
            else ctx.scene.register_box(1.0, 1.0, 1.0)
        )
        ctx.scene.set_shape_coat(shape_ids["floor"], 0.22, 0.015, 0.65)

        pairs = []
        for body_idx, visual in enumerate(self.piper.visuals):
            kind = visual["kind"]
            scale = np.array(visual["half"], dtype=np.float32) * (2.0 if kind == "table" else 1.0)
            if kind in self.piper.model.links:
                color = (1.0, 1.0, 1.0) if robot_tex >= 0 else visual["color"]
            elif kind == "table":
                color = (1.0, 1.0, 1.0) if table_tex >= 0 else (0.76, 0.64, 0.48)
            elif kind == "cube":
                color = (1.0, 1.0, 1.0) if cube_tex >= 0 else (0.90, 0.58, 0.16)
            elif kind == "floor":
                color = (0.76, 0.80, 0.86) if marble_tex >= 0 else (0.56, 0.60, 0.66)
            else:
                color = visual["color"]
            inst = ctx.scene.add_instance(
                shape_ids[kind],
                b4.Vec3(),
                b4.Quat(),
                b4.Vec3(float(color[0]), float(color[1]), float(color[2])),
                b4.Vec3(float(scale[0]), float(scale[1]), float(scale[2])),
            )
            pairs.append((body_idx, inst))

        self._bind_bodies(ctx.scene, pairs)
        self._sync_transforms(ctx.scene)

        single = dx * dy == 1
        closeup = single or ctx.params.get_bool("Close-up Camera", True)
        focus_x = (dx // 2 - (dx - 1) / 2.0) * 1.9 if closeup else 0.0
        focus_y = (dy // 2 - (dy - 1) / 2.0) * 1.5 if closeup else 0.0
        dist = 0.62 if closeup else 1.8 * max(dx, dy)
        ctx.scene.set_background_color(0.74, 0.83, 0.93)
        ctx.scene.set_camera(
            b4.Vec3(focus_x - (0.18 if closeup else 0.0), focus_y, 0.82),
            dist, 45.0, -20.0 if closeup else -28.0, 2, 0.01, 200.0,
        )
        ctx.scene.set_shadow_map_world_size(2.8 if closeup else max(2.5, 2.2 * max(dx, dy)))
        ctx.body_count = self.world.num_bodies

    def on_pick(self, ctx, ro, rd):
        if self.world is None or self.piper is None:
            return None
        origin = [ro.x, ro.y, ro.z]
        target = [ro.x + rd.x * 5000.0, ro.y + rd.y * 5000.0, ro.z + rd.z * 5000.0]
        hit = self.world.raycast(origin, target)
        finger = self.piper.ray_fingers(origin, target)
        if finger and (hit is None or finger["fraction"] < hit["fraction"]):
            hit = finger
        if hit is None or int(hit["body"]) in self.piper.static_bodies:
            return None
        body = int(hit["body"])
        point = np.asarray(hit["point"], dtype=np.float64)
        if hasattr(self.world, "body_point_to_local"):
            pivot_a = self.world.body_point_to_local(body, point.tolist())
        else:
            pos = self.world.get_positions()[body * 3 : body * 3 + 3]
            orn = self.world.get_orientations()[body * 4 : body * 4 + 4]
            pivot_a = _quat_conj_rotate(orn, point - np.asarray(pos)).tolist()
        self._pick_uid = self.world.create_point2point_constraint(
            body, 0, [float(v) for v in pivot_a], self._to_anchor_local(point)
        )
        self.world.write_all_instances_to_gpu()
        self.piper.refresh_constraints()
        return float(np.linalg.norm(point - np.asarray(origin)))

    def on_release(self, ctx):
        had = self._pick_uid >= 0
        super().on_release(ctx)
        if had and self.piper is not None:
            self.piper.refresh_constraints()

    def step(self, ctx, dt):
        p = ctx.params
        m = self.piper.machine
        m.loop = p.get_bool("Loop Sequence", True)
        if p.consume_changed("Grip Force (N)"):
            self.piper.set_grip_force(p.get_float("Grip Force (N)", 2.0))
        if p.consume_button("Pause / Resume Seq"):
            if m.running_sequence:
                m.paused = not m.paused
            else:
                m.start()
        if p.consume_button("Restart Sequence"):
            m.start()
        move_t = p.get_float("Move Time (s)", 1.5)
        for action in ("Go down", "Go up", "Close gripper", "Open gripper"):
            if p.consume_button(action):
                m.run(self._piper_mod.make_step(action, move_t))
        if p.consume_button("Rotate base"):
            m.run(self._piper_mod.make_step("Rotate base", move_t, p.get_float("Manual Yaw (deg)", 60.0)))
        if p.consume_button("Stop"):
            m.stop()

        for _ in range(4):
            self.piper.step()
        self._sync_transforms(ctx.scene)
        ctx.body_count = self.world.num_bodies
        ctx.contact_count = self.piper.num_contacts
        cur = m.current()
        step_str = f"{self._piper_mod.describe(cur)} ({100 * m.progress():.0f}%)" if cur else "idle"
        if cur and m.paused:
            step_str += " [paused]"
        ctx.status_text = (
            f"Piper ImGui: {len(self.piper.setups)} arm(s), t={self.piper.time:.2f}s | "
            f"{step_str} | {self.piper.num_contacts} contacts"
        )

    def teardown(self, ctx):
        self.piper = None
        super().teardown(ctx)

    def help_text(self):
        return (
            "piper_imgui.py: AgileX Piper state machine & textured 2 cm cube grasp. "
            "Use Inspector buttons/sliders for manual moves & grip force; right-drag pulls the cube or fingers."
        )


class CairnBrowserExample(_WorldBrowserBase):
    """Convex stone cairns (cairn.py) in Bullet 4's Example Browser."""

    def define_params(self, params):
        params.add_int("Cairns X", 3, 1, 16, True, "Cairns along X")
        params.add_int("Cairns Z", 3, 1, 16, True, "Cairns along Z")
        params.add_bool("Assembled (Slump)", False, True, "Start from unsettled assembled poses")

    def setup(self, ctx):
        import cairn

        nx = ctx.params.get_int("Cairns X", 3)
        nz = ctx.params.get_int("Cairns Z", 3)
        args = types.SimpleNamespace(
            num_x=nx,
            num_y=nz,
            sub_steps=8,
            assembled=ctx.params.get_bool("Assembled (Slump)", False),
            scale=1.0,
        )
        multigpu._active["devices"] = ["cpu"] if _use_cpu(ctx) else [0]
        multigpu._active["broadphase"] = _solver_broadphase(ctx)
        self.world, meshes, layout = cairn.build_scene(mmp, args)

        shape_cache = {}
        pairs = []
        for body_idx, hull_mesh, course in meshes:
            if course < 0:
                if "marble_floor" not in shape_cache:
                    mtex = ctx.scene.register_marble_texture(512)
                    gh = max(25.0, 2.5 * max(nx, nz))
                    # cairn.py puts ground body 0 at y = -0.5 with half-height 0.5 (top at y = 0.0).
                    shape_cache["marble_floor"] = (
                        ctx.scene.register_textured_box(gh, 0.5, gh, mtex, max(1.0, (2.0 * gh) / 4.0))
                        if mtex >= 0
                        else ctx.scene.register_box(gh, 0.5, gh)
                    )
                    ctx.scene.set_shape_coat(shape_cache["marble_floor"], 0.22, 0.015, 0.65)
                inst = ctx.scene.add_instance(
                    shape_cache["marble_floor"], b4.Vec3(0.0, -0.5, 0.0), b4.Quat(), b4.Vec3(0.76, 0.80, 0.86)
                )
                pairs.append((body_idx, inst))
                continue
            key = id(hull_mesh)
            if key not in shape_cache:
                verts, indices = cairn.flat_mesh(*hull_mesh)
                shape_cache[key] = ctx.scene.register_mesh(
                    np.asarray(verts, dtype=np.float32), np.asarray(indices, dtype=np.int32)
                )
            col = cairn.COLOURS[course % len(cairn.COLOURS)]
            inst = ctx.scene.add_instance(shape_cache[key], b4.Vec3(), b4.Quat(), b4.Vec3(*col))
            pairs.append((body_idx, inst))

        self._bind_bodies(ctx.scene, pairs)
        self._sync_transforms(ctx.scene)

        extent = max(nx, nz) * cairn.SPACING
        dist = 0.65 * extent + 1.0
        ctx.scene.set_background_color(0.55, 0.65, 0.80)
        ctx.scene.set_camera(b4.Vec3(0.0, 0.35, 0.0), dist, 35.0, -22.0, 1, 0.02, 200.0)
        ctx.scene.set_shadow_map_world_size(max(4.0, extent * 1.4))
        self.num_cairns = nx * nz
        ctx.body_count = self.world.num_bodies

    def step(self, ctx, dt):
        for _ in range(4):
            self.world.step(1.0 / 240.0)
        self._sync_transforms(ctx.scene)
        ctx.body_count = self.world.num_bodies
        ctx.contact_count = self.world.num_contacts
        ctx.status_text = f"Cairns: {self.num_cairns} x 45 convex stones ({self.world.num_bodies - 1} stones)"

    def help_text(self):
        return "cairn.py: 45-stone convex-hull cairns stacked on a static ground. Right-drag to pull a stone."


class TerrainBrowserExample(_WorldBrowserBase):
    """Bodies and compounds on a static heightfield triangle mesh (terrain.py) in Bullet 4's Example Browser."""

    def define_params(self, params):
        params.add_int("Tiles X", 1, 1, 4, True, "60 m terrain tiles along X")
        params.add_int("Tiles Z", 1, 1, 4, True, "60 m terrain tiles along Z")
        params.add_int("Bodies / Tile", 600, 50, 600, True, "Boxes + spheres per tile")
        params.add_int("Composites / Tile", 20, 0, 60, True, "N 3-box (green) and N box+sphere (red) compounds per tile")
        params.add_bool("Close-up Camera", True, True, "Frame a central terrain tile up close")

    def setup(self, ctx):
        import terrain

        tx = ctx.params.get_int("Tiles X", 1)
        tz = ctx.params.get_int("Tiles Z", 1)
        nb = ctx.params.get_int("Bodies / Tile", 600)
        nc = ctx.params.get_int("Composites / Tile", 20)
        multigpu._active["devices"] = ["cpu"] if _use_cpu(ctx) else [0]
        multigpu._active["broadphase"] = _solver_broadphase(ctx)
        self.world, groups, (verts, idx), _ = terrain.build_scene(
            n=65, num_bodies=nb, dim_x=tx, dim_z=tz, scale=1.0, composites=nc
        )

        mv, mi = shapes.mesh_render_data(verts, idx, shared=True)
        # double_sided=True matches terrain.py: heightfield winding is downward-facing for OpenGL backface culling.
        mesh_shape = ctx.scene.register_mesh(
            np.asarray(mv, dtype=np.float32), np.asarray(mi, dtype=np.int32), -1, True
        )
        box_shape = ctx.scene.register_box(0.4, 0.4, 0.4)
        sphere_shape = ctx.scene.register_sphere(0.4)

        pairs = []
        pairs.append((0, ctx.scene.add_instance(mesh_shape, b4.Vec3(), b4.Quat(), b4.Vec3(0.40, 0.45, 0.40))))
        for b in groups["box"]:
            pairs.append((b, ctx.scene.add_instance(box_shape, b4.Vec3(), b4.Quat(), b4.Vec3(0.30, 0.65, 0.95))))
        for b in groups["sphere"]:
            pairs.append((b, ctx.scene.add_instance(sphere_shape, b4.Vec3(), b4.Quat(), b4.Vec3(0.95, 0.75, 0.25))))

        links = terrain.composite_links(groups, 1.0)
        comp_colours = {"box3": b4.Vec3(0.35, 0.85, 0.45), "boxsphere": b4.Vec3(0.90, 0.40, 0.40)}
        self._comp_inst = []
        self._comp_body = []
        self._comp_off = []
        for kind, name, parent_body, offset in links:
            shape = box_shape if kind == "box" else sphere_shape
            inst = ctx.scene.add_instance(shape, b4.Vec3(), b4.Quat(), comp_colours[name])
            self._comp_inst.append(inst)
            self._comp_body.append(int(parent_body))
            self._comp_off.append(offset)
        self._comp_inst = np.asarray(self._comp_inst, dtype=np.int32)
        self._comp_body = np.asarray(self._comp_body, dtype=np.int32)
        self._comp_off = np.asarray(self._comp_off, dtype=np.float32).reshape(-1, 3)

        self._bind_bodies(ctx.scene, pairs)
        self._sync_all(ctx.scene)

        self.num_tris = len(idx) // 3
        closeup = ctx.params.get_bool("Close-up Camera", True)
        focus_x = (tx // 2 - (tx - 1) / 2.0) * terrain.TERRAIN_SIZE if closeup else 0.0
        focus_z = (tz // 2 - (tz - 1) / 2.0) * terrain.TERRAIN_SIZE if closeup else 0.0
        if closeup:
            ctx.scene.set_camera(b4.Vec3(focus_x, 1.0, focus_z), 24.0, 40.0, -20.0, 1, 0.1, 1000.0)
            ctx.scene.set_shadow_map_world_size(40.0)
        else:
            dist = 46.0 * max(tx, tz)
            ctx.scene.set_camera(b4.Vec3(0.0, 0.0, 0.0), dist, 40.0, -25.0, 1, 0.1, max(1000.0, dist * 4.0))
            ctx.scene.set_shadow_map_world_size(max(45.0, 60.0 * max(tx, tz)))
        ctx.body_count = self.world.num_bodies

    def _sync_all(self, scene):
        if len(self._comp_inst) == 0:
            self._sync_transforms(scene)
            return
        all_pos = np.asarray(self.world.get_positions(), dtype=np.float32).reshape(-1, 3)
        all_orn = np.asarray(self.world.get_orientations(), dtype=np.float32).reshape(-1, 4)
        plain_pos = all_pos[self._body_ids]
        plain_orn = all_orn[self._body_ids]
        comp_orn = all_orn[self._comp_body]
        comp_pos = all_pos[self._comp_body] + _quat_rotate_batch(comp_orn, self._comp_off)
        inst_ids = np.concatenate((self._inst_ids, self._comp_inst))
        pos = np.concatenate((plain_pos, comp_pos), axis=0).astype(np.float32, copy=False)
        orn = np.concatenate((plain_orn, comp_orn), axis=0).astype(np.float32, copy=False)
        scene.set_transforms(inst_ids, pos, orn)
        scene.commit_transforms()

    def step(self, ctx, dt):
        for _ in range(4):
            self.world.step(1.0 / 240.0)
        self._sync_all(ctx.scene)
        ctx.body_count = self.world.num_bodies
        ctx.contact_count = self.world.num_contacts
        ctx.status_text = (
            f"Terrain: {self.num_tris:,} tris, {self.world.num_bodies - 1:,} bodies "
            f"({len(self._comp_inst)} compound parts)"
        )

    def help_text(self):
        return (
            "terrain.py: boxes, spheres, and compound shapes settling on a static heightfield triangle mesh "
            "with BVH + edge flags. Right-drag to pull a body."
        )


def _available_memory_bytes(on_cpu):
    """Best-effort free RAM (CPU) or free GPU VRAM (CUDA) in bytes, or None if unknown."""
    if not on_cpu:
        try:
            import ctypes

            for lib_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13", "cudart64_12.dll"):
                try:
                    rt = ctypes.CDLL(lib_name)
                    free_b = ctypes.c_size_t()
                    total_b = ctypes.c_size_t()
                    if rt.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
                        return int(free_b.value)
                except OSError:
                    continue
        except Exception:
            pass
        return None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


class DominoesBrowserExample(_WorldBrowserBase):
    """PEEL Dominos rings/spiral (dominoes.py) in Bullet 4's Example Browser (scales up to 20x20 rings)."""

    def __init__(self, default_grid=1, default_rings=16):
        self._default_grid = int(default_grid)
        self._default_rings = int(default_rings)

    def define_params(self, params):
        params.add_int("Grid X", self._default_grid, 1, 20, True, "Ring copies along X (10x10x16 = 512k, 20x20x16 = 2.05M)")
        params.add_int("Grid Z", self._default_grid, 1, 20, True, "Ring copies along Z (ground plane)")
        params.add_int("Rings", self._default_rings, 1, 20, True, "Concentric domino rings per cell (16 = 5,120)")
        params.add_bool("Close-up Camera", True, True, "Frame foreground/center ring up close on multi-ring grids")
        params.add_bool("Spiral (PEEL)", False, True, "Use PEEL's inward spiral instead of rings")
        params.add_float("Friction", 0.1, 0.05, 1.0, True, "Pair friction (0.1 = PEEL low, 1.0 = high)")
        params.add_bool("Push Every Ring", True, True, "Push the first domino of every ring")
        params.add_button("Load 1x1 (5.1k)", "Single 16-ring layout (5,120 dominoes)")
        params.add_button("Load 10x10 (512k)", "10x10 grid of 16 rings (512,000 dominoes)")
        params.add_button("Load 20x20 (2.05M)", "20x20 grid of 16 rings (2,048,000 dominoes)")

    def setup(self, ctx):
        import dominoes

        nx = ctx.params.get_int("Grid X", self._default_grid)
        nz = ctx.params.get_int("Grid Z", self._default_grid)
        rounds = ctx.params.get_int("Rings", self._default_rings)
        spiral = ctx.params.get_bool("Spiral (PEEL)", False)
        if spiral:
            rounds = min(rounds, dominoes.SPIRAL_MAX_ROUNDS)
        outer_radius = (
            dominoes.SPIRAL_RADIUS if spiral else dominoes.INNER_RADIUS + (rounds - 1) * dominoes.RING_GAP
        )
        on_cpu = _use_cpu(ctx)

        # Pre-flight memory guard so dialing Grid X/Z up to 20x20 never aborts on OOM.
        # Measured on CUDA: ~3.7 KB/body physics + ~0.4 KB/body GL VBO/TLAS -> budget 4.2 KB/body.
        per_cell = rounds * 200 if spiral else sum(
            max(3, int(round(2.0 * math.pi * (dominoes.INNER_RADIUS + r * dominoes.RING_GAP) / dominoes.SPACING)))
            for r in range(rounds)
        )
        req_nx, req_nz = nx, nz
        clamped_msg = ""
        free_bytes = _available_memory_bytes(on_cpu)
        if free_bytes is not None and per_cell > 0:
            budget_bytes = int(free_bytes * 0.72)
            max_bodies_fit = max(per_cell, budget_bytes // 4200)
            while nx * nz * per_cell > max_bodies_fit and (nx > 1 or nz > 1):
                if nx >= nz:
                    nx -= 1
                else:
                    nz -= 1
            if (nx, nz) != (req_nx, req_nz):
                clamped_msg = (
                    f" [clamped {req_nx}x{req_nz}->{nx}x{nz} to fit "
                    f"{free_bytes / (1024 ** 3):.1f} GB free {'RAM' if on_cpu else 'VRAM'}]"
                )

        bp = _solver_broadphase(ctx)
        args = types.SimpleNamespace(
            num_x=nx,
            num_z=nz,
            rounds=rounds,
            spiral=spiral,
            friction=ctx.params.get_float("Friction", 0.1),
            push_line=ctx.params.get_bool("Push Every Ring", True),
            scale=1.0,
            solver_iterations=4,
            solver_substeps=4,
            push_iterations=1,
            relax_iterations=1,
            pgs_classic=False,
            nesterov=False,
            outer_radius=outer_radius,
            gpus="cpu" if on_cpu else "0",
            no_p2p=False,
            broadphase=bp,
            closeup=ctx.params.get_bool("Close-up Camera", True),
            camera_view="auto",
            camera_distance=None,
            camera_pitch=None,
            camera_yaw=None,
        )
        self.world, positions, orientations, colors, ground_half = dominoes.build_world_arrays(args)
        self.num_dominoes = len(positions)
        self._grid_label = f"{nx}x{nz}"
        self._clamped_msg = clamped_msg
        self._step_i = 0
        self._cached_contacts = 0

        if hasattr(ctx.scene, "reserve_instances"):
            ctx.scene.reserve_instances(self.world.num_bodies + 16)

        cube_shape = ctx.scene.register_box(1.0, 1.0, 1.0)
        marble_tex = ctx.scene.register_marble_texture(512)
        floor_shape = (
            ctx.scene.register_textured_box(1.0, 1.0, 1.0, marble_tex, max(1.0, (2.0 * ground_half) / 6.0))
            if marble_tex >= 0
            else cube_shape
        )
        ctx.scene.set_shape_coat(floor_shape, 0.22, 0.015, 0.65)
        domino_shape = ctx.scene.register_box(*dominoes.HALF)

        g_inst = ctx.scene.add_instance(
            floor_shape,
            b4.Vec3(0.0, -1.0, 0.0),
            b4.Quat(),
            b4.Vec3(0.76, 0.80, 0.86),
            b4.Vec3(ground_half, 1.0, ground_half),
        )
        if hasattr(ctx.scene, "add_instances") and hasattr(ctx.scene, "bind_body_instances"):
            dom_insts = ctx.scene.add_instances(domino_shape, positions, orientations, colors)
            inst_ids = np.empty(self.num_dominoes + 1, dtype=np.int32)
            inst_ids[0] = g_inst
            inst_ids[1:] = dom_insts
            body_ids = np.arange(self.num_dominoes + 1, dtype=np.int32)
            self._body_ids = body_ids
            self._inst_ids = inst_ids
            ctx.scene.bind_body_instances(body_ids, inst_ids)
        else:
            pairs = [(0, g_inst)]
            for i, (xyz, q, rgb) in enumerate(zip(positions.tolist(), orientations.tolist(), colors.tolist()), 1):
                inst = ctx.scene.add_instance(
                    domino_shape,
                    b4.Vec3(xyz[0], xyz[1], xyz[2]),
                    b4.Quat(q[0], q[1], q[2], q[3]),
                    b4.Vec3(rgb[0], rgb[1], rgb[2]),
                )
                pairs.append((i, inst))
            self._bind_bodies(ctx.scene, pairs)

        self._sync_transforms(ctx.scene)

        target, (yaw, pitch, dist) = dominoes.camera_framing(args, 16.0 / 9.0)
        near_plane = 0.25 if ground_half > 250.0 else 0.1
        far_plane = max(1000.0, float(dist) * 4.0 + float(ground_half) * 3.0)
        ctx.scene.set_camera(
            b4.Vec3(float(target[0]), float(target[1]), float(target[2])),
            float(dist),
            float(yaw),
            float(pitch),
            1,
            near_plane,
            far_plane,
        )
        ctx.scene.set_shadow_map_world_size(max(30.0, min(float(ground_half) * 1.5, float(outer_radius) * 3.0)))
        ctx.body_count = self.world.num_bodies

    def step(self, ctx, dt):
        if ctx.params.consume_button("Load 1x1 (5.1k)"):
            ctx.params.set_int("Grid X", 1)
            ctx.params.set_int("Grid Z", 1)
            ctx.params.set_int("Rings", 16)
            ctx.request_restart = True
            return
        if ctx.params.consume_button("Load 10x10 (512k)"):
            ctx.params.set_int("Grid X", 10)
            ctx.params.set_int("Grid Z", 10)
            ctx.params.set_int("Rings", 16)
            ctx.params.set_bool("Spiral (PEEL)", False)
            ctx.request_restart = True
            return
        if ctx.params.consume_button("Load 20x20 (2.05M)"):
            ctx.params.set_int("Grid X", 20)
            ctx.params.set_int("Grid Z", 20)
            ctx.params.set_int("Rings", 16)
            ctx.params.set_bool("Spiral (PEEL)", False)
            ctx.request_restart = True
            return
        self.world.step(1.0 / 60.0)
        self._sync_transforms(ctx.scene)
        self._step_i += 1
        ctx.body_count = self.world.num_bodies
        # Avoid per-frame GPU->host sync just to show the contact count at 100k+ bodies.
        if self.num_dominoes < 100000 or (self._step_i % 15 == 1):
            self._cached_contacts = self.world.num_contacts
        ctx.contact_count = self._cached_contacts
        ctx.status_text = (
            f"PEEL Dominoes ({self._grid_label}, {self.world.broadphase}): "
            f"{self.num_dominoes:,} dominoes, {self._cached_contacts:,} contacts{self._clamped_msg}"
        )

    def help_text(self):
        return (
            "dominoes.py: PEEL concentric rings / spiral domino cascade (up to 20x20 rings). "
            "Right-drag to pull a domino."
        )


class SdfDcdBrowserExample(_WorldBrowserBase):
    """CUDA SDF collision scenes (sdf_dcd.py) in Bullet 4's Example Browser."""

    def define_params(self, params):
        import sdf_dcd

        params.add_combo("Scene", list(sdf_dcd.SCENES), sdf_dcd.SCENES.index("gears"), True, "SDF-DCD scene")
        params.add_int("Copies X", 2, 1, 10, True, "Scene copies along X")
        params.add_int("Copies Z", 2, 1, 10, True, "Scene copies along Z")

    def setup(self, ctx):
        import sdf_dcd

        scene_name = sdf_dcd.SCENES[ctx.params.get_int("Scene", sdf_dcd.SCENES.index("gears"))]
        nx = ctx.params.get_int("Copies X", 2)
        nz = ctx.params.get_int("Copies Z", 2)
        self.sdf_scene = sdf_dcd.build_scene(
            scene_name,
            scale=1.0,
            num_x=nx,
            num_z=nz,
            device="cpu" if _use_cpu(ctx) else 0,
            broadphase=_solver_broadphase(ctx),
        )
        self.world = self.sdf_scene.world

        shape_cache = {}
        pairs = []
        for body_idx, (name, size, center, color) in enumerate(self.sdf_scene.visuals):
            if name == "ground":
                if "ground" not in shape_cache:
                    hx, hy, hz = self.sdf_scene.ground_half_extents
                    mtex = ctx.scene.register_marble_texture(512)
                    shape_cache["ground"] = (
                        ctx.scene.register_textured_box(hx, hy, hz, mtex, max(1.0, (2.0 * max(hx, hz)) / 4.0))
                        if mtex >= 0
                        else ctx.scene.register_box(hx, hy, hz)
                    )
                    ctx.scene.set_shape_coat(shape_cache["ground"], 0.22, 0.015, 0.65)
                inst = ctx.scene.add_instance(shape_cache["ground"], b4.Vec3(), b4.Quat(), b4.Vec3(0.76, 0.80, 0.86))
            else:
                if name not in shape_cache:
                    data = self.sdf_scene.assets[name]
                    verts = data["vertices"] - center
                    packed = np.zeros((len(verts), 9), dtype=np.float32)
                    packed[:, :3] = verts
                    packed[:, 4:7] = data["normals"]
                    shape_cache[name] = ctx.scene.register_mesh(packed, data["indices"])
                s = float(size)
                inst = ctx.scene.add_instance(
                    shape_cache[name], b4.Vec3(), b4.Quat(), b4.Vec3(*color), b4.Vec3(s, s, s)
                )
            pairs.append((body_idx, inst))

        self._bind_bodies(ctx.scene, pairs)
        self._sync_transforms(ctx.scene)

        dist = float(self.sdf_scene.distance)
        ctx.scene.set_camera(b4.Vec3(*self.sdf_scene.target), dist, 34.0, -22.0, 1, 0.05, max(500.0, dist * 5.0))
        ctx.scene.set_shadow_map_world_size(max(16.0, dist * 1.2))
        ctx.body_count = self.world.num_bodies

    def step(self, ctx, dt):
        for _ in range(4):
            self.sdf_scene.step(1.0 / 240.0)
        self._sync_transforms(ctx.scene)
        ctx.body_count = self.world.num_bodies
        ctx.contact_count = self.sdf_scene.contacts
        ctx.status_text = f"SDF-DCD: {self.world.num_bodies - 1} concave bodies, {self.sdf_scene.contacts} manifolds"

    def teardown(self, ctx):
        self.sdf_scene = None
        super().teardown(ctx)

    def help_text(self):
        return "sdf_dcd.py: concave voxel-SDF collision detection with temporal caching and PGS contacts."


class MimicKitDeepMimicBrowserExample:
    """MimicKit DeepMimic spin kick (MMP_MimicKit/example_browser.py + side_by_side white reference sticks)."""

    _GRIDS = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    def define_params(self, params):
        params.add_combo(
            "Humanoids",
            [f"{n} x {n}" for n in self._GRIDS],
            0,
            True,
            "All of them are simulated and path traced (1 x 1 matches side_by_side.mp4)",
        )
        params.add_bool(
            "Reference motion",
            True,
            True,
            "The clip the policy is rewarded for following, as white stick figures",
        )
        params.add_bool("Follow", True, False, "The camera goes along with the motion; orbit and zoom freely")
        params.add_float("Speed", 1.0, 0.1, 2.0, False, "Playback speed (the physics stays at 240 Hz)")
        params.add_float(
            "Drag force",
            1500.0,
            100.0,
            4000.0,
            False,
            "The most the right mouse button pulls with, in newtons (a humanoid weighs 490 N)",
        )
        params.add_button("Start over", "A new episode")

    @staticmethod
    def _find_mimickit_dir():
        import os

        for cand in (
            os.environ.get("MMP_MIMICKIT_DIR", ""),
            os.path.expanduser("~/dev/MMP_MimicKit"),
            str(_PYTHON_DIR.parent.parent / "MMP_MimicKit"),
        ):
            if cand and Path(cand, "example_browser.py").is_file():
                return Path(cand)
        return None

    def setup(self, ctx):
        import ctypes as C
        import importlib.util

        root = self._find_mimickit_dir()
        if root is None:
            raise RuntimeError("MMP_MimicKit not found (set MMP_MIMICKIT_DIR or place at ~/dev/MMP_MimicKit)")
        for p in (str(root), str(root / "tools")):
            if p not in sys.path:
                sys.path.insert(0, p)

        spec = importlib.util.spec_from_file_location("_mmp_mimickit_eb", str(root / "example_browser.py"))
        eb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eb)
        import mesh

        self._eb = eb
        self._cu = C.CDLL("libcuda.so.1")
        if hasattr(ctx, "set_vsync"):
            ctx.set_vsync(True)

        side = self._GRIDS[ctx.params.get_int("Humanoids", 0)]
        key = (eb.POLICY, side)
        self.sim = sim = eb.LIVE.get(key) or eb.LIVE.setdefault(key, eb.Live(*key))
        self.side = side
        self.k = sim.k
        self.sticks = ctx.params.get_bool("Reference motion", True)
        self._use_3d_rods = self.sticks and side >= 8
        self._bone_lens = np.asarray(mesh.bone_lengths(), dtype=np.float32)

        s = ctx.scene
        q0, z0 = b4.Quat(), b4.Vec3(0.0, 0.0, 0.0)
        self.count = self.k * (eb.PARTS + (eb.BONES if self._use_3d_rods else 0))
        getattr(s, "reserve_instances", lambda n: None)(self.count + 2)

        shapes_list = [(s.register_mesh(v, i), eb.METAL, 1.0) for v, i in mesh.parts()]
        for h, _, _ in shapes_list:
            s.set_shape_material(h, b4.MaterialType.METAL, 0.10)
        if self._use_3d_rods:
            rod = s.register_mesh(*mesh.rod(0.009))
            shapes_list += [(rod, eb.WHITE, float(l)) for l in self._bone_lens]

        b = 0
        for shape, color, length in shapes_list:
            c, z = b4.Vec3(*color), b4.Vec3(1.0, 1.0, length)
            for _ in range(self.k):
                s.bind_body_instance(b, s.add_instance(shape, z0, q0, c, z))
                b += 1

        extent = eb.SPACING * side
        s.add_marble_floor(max(200.0, 8.0 * math.ceil((extent / 2.0 + 300.0) / 8.0)), 4.0, 0.5, 2)
        s.set_background_color(0.74, 0.83, 0.93)

        sim.start()
        self.acc = 0.0
        self.steps = 0
        self.v = np.array([*sim.T._t["delta"][:2], 0.0], dtype=np.float64) * (
            30.0 * 2.0 * int(sim.T._t["nsub"]) / int(sim.T._t["nbin"])
        )
        sim.step()
        sim.draw(0.0, self.sticks, 1)
        sim.T.sync()
        self._sync(ctx)

        self.center = np.array([*(((side // 2) - (side - 1) / 2.0) * eb.SPACING,) * 2, 1.0], dtype=np.float64)
        self.cam = self._eye().copy()
        dist = 5.05 if side == 1 else 3.6 + 4.8 * (min(side, 16) ** 0.5)
        pitch = -11.42 if side == 1 else (-14.0 if side < 4 else -20.0)
        s.set_camera(b4.Vec3(*self.cam), dist, -45.0, pitch, 2, 0.05, max(500.0, 3.0 * extent))
        if hasattr(s, "set_camera_fov"):
            s.set_camera_fov(45.0)
        s.set_shadow_map_world_size(min(8.0 + 3.0 * side, 100.0))
        ctx.body_count = 15 * self.k

    def _sync(self, ctx):
        import ctypes as C

        s = ctx.scene
        if hasattr(s, "clear_overlay_sticks"):
            s.clear_overlay_sticks()
            if self.sticks:
                eb = self._eb
                self.sim.T.sync()
                if self.side <= 4:
                    width = 3.5 if self.side == 1 else (2.6 if self.side == 2 else 1.9)
                    buf = np.zeros((eb.BONES, self.k, 20), dtype=np.float32)
                    base_off = eb.PARTS * self.k * 80
                    self._cu.cuMemcpyDtoH_v2(
                        C.c_void_p(buf.ctypes.data), C.c_uint64(self.sim.bodies + base_off), C.c_size_t(buf.nbytes)
                    )
                    for w in range(self.k):
                        for b_idx in range(eb.BONES):
                            row = buf[b_idx, w]
                            pos = row[0:3]
                            q = row[4:8]
                            half = _quat_rotate_batch(
                                q[None, :], np.array([[0.0, 0.0, 0.5 * self._bone_lens[b_idx]]], np.float32)
                            )[0]
                            pa, pb = pos - half, pos + half
                            s.add_overlay_stick(
                                b4.Vec3(float(pa[0]), float(pa[1]), float(pa[2])),
                                b4.Vec3(float(pb[0]), float(pb[1]), float(pb[2])),
                                b4.Vec3(1.0, 1.0, 1.0),
                                width,
                                2.05 * width,
                                0.36,
                            )
                else:
                    row = np.zeros(20, dtype=np.float32)
                    w = self.sim.focus
                    for b_idx in range(eb.BONES):
                        off = ((eb.PARTS + b_idx) * self.k + w) * 80
                        self._cu.cuMemcpyDtoH_v2(
                            C.c_void_p(row.ctypes.data), C.c_uint64(self.sim.bodies + off), C.c_size_t(80)
                        )
                        pos, q = row[0:3], row[4:8]
                        half = _quat_rotate_batch(
                            q[None, :], np.array([[0.0, 0.0, 0.5 * self._bone_lens[b_idx]]], np.float32)
                        )[0]
                        pa, pb = pos - half, pos + half
                        s.add_overlay_stick(
                            b4.Vec3(float(pa[0]), float(pa[1]), float(pa[2])),
                            b4.Vec3(float(pb[0]), float(pb[1]), float(pb[2])),
                            b4.Vec3(1.0, 1.0, 1.0),
                            2.2,
                            4.5,
                            0.36,
                        )
        s.sync_bodies_from_gpu(self.sim.bodies, self.count, self.sim.stream)

    def _eye(self):
        return (
            np.array([*self.sim.focus_at[:2], 1.0], dtype=np.float64)
            if self.side < 4
            else self.center + self.v * (self.steps / 30.0)
        )

    def step(self, ctx, dt):
        sim, p = self.sim, ctx.params
        if p.consume_button("Start over") or self.steps > 30 * 480:
            ctx.request_restart = True
            return
        self.acc += min(dt, 0.1) * p.get_float("Speed", 1.0) * 30.0
        n = 0
        while self.acc >= 1.0:
            self.acc -= 1.0
            self.steps += 1
            n += 1
            sim.step(p.get_float("Drag force", 1500.0))
        sim.draw(self.acc, self.sticks, n)
        self._sync(ctx)
        if sim.held >= 0:
            ctx.scene.draw_line(
                b4.Vec3(*sim.grabbed), b4.Vec3(*map(float, sim.target)), b4.Vec3(0.95, 0.15, 0.10), 3.0
            )
        elif p.get_bool("Follow", True):
            d = (self._eye() - self.cam) * (1.0 - math.exp(-8.0 * min(dt, 0.1)))
            self.cam = self.cam + d
            ctx.scene.shift_camera_target(b4.Vec3(*map(float, d)))
        ctx.status_text = (
            f"{sim.k:,} humanoid{'s' if sim.k != 1 else ''} | policy [1024, 512] trained in 22.9 s | "
            f"{self.steps / 30.0:.1f} s simulated | mean distance to the reference {100.0 * sim.error:.1f} cm"
        )

    def on_pick(self, ctx, ro, rd):
        return self.sim.pick((ro.x, ro.y, ro.z), (rd.x, rd.y, rd.z))

    def on_drag(self, ctx, ro, rd, hit):
        if self.sim.held >= 0:
            d = np.array([rd.x, rd.y, rd.z], dtype=np.float64)
            self.sim.target[:] = np.array([ro.x, ro.y, ro.z], dtype=np.float64) + hit * d / np.linalg.norm(d)

    def on_release(self, ctx):
        self.sim.release()

    def teardown(self, ctx):
        if hasattr(ctx.scene, "clear_overlay_sticks"):
            ctx.scene.clear_overlay_sticks()
        if getattr(self, "sim", None) is not None:
            self.sim.release()

    def help_text(self):
        return (
            "MimicKit's DeepMimic spin kick: PPO policy trained by mmp_ppo in 22.9 s in one CUDA graph with "
            "240 Hz contact physics. White stick figures: the reference motion. Right mouse: grab and drag."
        )


class WujiHandBrowserExample:
    """Wuji Hand 2 in-hand cube reorientation with pre-trained RL policy (wuji_hand.py) in Example Browser."""

    _ENV_CHOICES = [64, 256, 1024, 4096, 16384, 32768]
    _RENDER_CHOICES = [1, 4, 16, 64, 256]

    def define_params(self, params):
        params.add_combo("Simulated Envs", [str(n) for n in self._ENV_CHOICES], 3, True, "Parallel GPU environments")
        params.add_combo("Rendered Hands", [str(n) for n in self._RENDER_CHOICES], 3, True, "Hands drawn in viewport")
        params.add_bool("Close-up Camera", True, True, "Frame a central hand up close on multi-hand grids")
        params.add_combo("Policy Precision", ["BF16 (Tensor Cores)", "TF32"], 0, True, "Actor inference precision")
        params.add_combo("Task Config", ["Play (clean)", "Train (DR + pushes)"], 0, True, "Evaluation config")
        params.add_button("Reset Episode", "Reset all parallel hands with a new seed")

    def setup(self, ctx):
        import ctypes
        import json
        from PIL import Image
        import wuji_hand

        if hasattr(ctx, "set_vsync"):
            ctx.set_vsync(True)

        self._wuji_mod = wuji_hand
        num_envs = self._ENV_CHOICES[ctx.params.get_int("Simulated Envs", 3)]
        render_n = min(num_envs, self._RENDER_CHOICES[ctx.params.get_int("Rendered Hands", 3)])
        self.num_envs = num_envs
        self.render_n = render_n
        self.grid_cols = math.ceil(math.sqrt(render_n))
        self.grid_rows = math.ceil(render_n / self.grid_cols)
        self._seed = getattr(self, "_seed", 2027)

        self._sim_args = types.SimpleNamespace(
            num_envs=num_envs,
            seed=self._seed,
            bf16=ctx.params.get_int("Policy Precision", 0) == 0,
            train_config=ctx.params.get_int("Task Config", 0) == 1,
            lib=None,
        )
        self.sim = wuji_hand.WujiSim(self._sim_args, device=0)
        self.sim_steps = 0
        self._last_stats = None

        meta = json.loads((wuji_hand.WUJI_ASSETS / "meshes.json").read_text())
        raw = (wuji_hand.WUJI_ASSETS / "meshes.bin").read_bytes()
        rows = np.frombuffer(raw, dtype=np.float32, count=meta["numVertices"] * 9).reshape(-1, 9)
        indices = np.frombuffer(raw, dtype=np.uint32, count=meta["numIndices"], offset=meta["indexByteOffset"])
        indices_i32 = np.ascontiguousarray(indices, dtype=np.int32)

        link_meshes = [m for m in meta["meshes"] if m["name"] != "die"]
        die_mesh = next(m for m in meta["meshes"] if m["name"] == "die")
        self.link_ids = [int(m["link"]) for m in link_meshes]
        self.link_ids_c = (ctypes.c_int * len(self.link_ids))(*self.link_ids)

        def reg_tex(path):
            arr = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
            return ctx.scene.register_texture(arr, True) if hasattr(ctx.scene, "register_texture") else -1

        red_tex = reg_tex(wuji_hand.WUJI_ASSETS / "die_red.png")
        blue_tex = reg_tex(wuji_hand.WUJI_ASSETS / "die_blue.png")

        # Studio floor (matches docs/wuji/wuji_scene.js)
        floor_hx = max(2.0, self.grid_cols * wuji_hand.SPACING_X * 0.5 + 1.5)
        floor_hy = max(2.0, self.grid_rows * wuji_hand.SPACING_Y * 0.5 + 1.5)
        floor_shape = ctx.scene.register_box(floor_hx, floor_hy, 0.01)
        ctx.scene.add_instance(floor_shape, b4.Vec3(-0.05, 0.0, 0.405), b4.Quat(), b4.Vec3(0.95, 0.95, 0.95))

        def reg_mesh(m, tex=-1):
            v = np.ascontiguousarray(rows[m["vertexOffset"] : m["vertexOffset"] + m["vertexCount"]], dtype=np.float32)
            i = np.ascontiguousarray(indices_i32[m["indexOffset"] : m["indexOffset"] + m["indexCount"]], dtype=np.int32)
            return ctx.scene.register_mesh(v, i, tex, False)

        inst_ids = []
        for m in link_meshes:
            shape = reg_mesh(m)
            mat = b4.MaterialType.METAL if m["material"] == "metal" else b4.MaterialType.LAMBERTIAN
            ctx.scene.set_shape_material(shape, mat, float(m.get("fuzz", 0.0)))
            col = b4.Vec3(*(wuji_hand.linear_to_srgb(c) for c in m["color"]))
            for _ in range(render_n):
                inst_ids.append(ctx.scene.add_instance(shape, b4.Vec3(), b4.Quat(), col))

        cube_half = float(meta["cubeHalf"])
        goal_half = float(meta["goalScale"]) * cube_half
        cube_shape = reg_mesh(die_mesh, red_tex)
        cube_col = b4.Vec3(1.0, 1.0, 1.0) if red_tex >= 0 else b4.Vec3(0.85, 0.18, 0.15)
        for _ in range(render_n):
            inst_ids.append(
                ctx.scene.add_instance(cube_shape, b4.Vec3(), b4.Quat(), cube_col, b4.Vec3(cube_half, cube_half, cube_half))
            )
        goal_shape = reg_mesh(die_mesh, blue_tex)
        goal_col = b4.Vec3(1.0, 1.0, 1.0) if blue_tex >= 0 else b4.Vec3(0.16, 0.40, 0.88)
        for _ in range(render_n):
            inst_ids.append(
                ctx.scene.add_instance(goal_shape, b4.Vec3(), b4.Quat(), goal_col, b4.Vec3(goal_half, goal_half, goal_half))
            )

        self._inst_ids = np.asarray(inst_ids, dtype=np.int32)
        total = len(self._inst_ids)
        self._pos_buf = np.zeros((total, 3), dtype=np.float32)
        self._orn_buf = np.zeros((total, 4), dtype=np.float32)
        self._sync_visuals(ctx.scene)

        mount = meta["mountPos"]
        single = render_n == 1
        closeup = single or ctx.params.get_bool("Close-up Camera", True)
        focus_x = (self.grid_cols // 2 - 0.5 * (self.grid_cols - 1)) * wuji_hand.SPACING_X if closeup else 0.0
        focus_y = (self.grid_rows // 2 - 0.5 * (self.grid_rows - 1)) * wuji_hand.SPACING_Y if closeup else 0.0
        ctx.scene.set_background_color(0.94, 0.94, 0.945)
        if closeup:
            ctx.scene.set_camera(
                b4.Vec3(mount[0] - 0.07 + focus_x, mount[1] + focus_y, mount[2] + 0.06),
                0.22, 215.0, -22.0, 2, 0.01, 200.0,
            )
            ctx.scene.set_shadow_map_world_size(0.75)
        else:
            g = max(self.grid_cols, self.grid_rows)
            ctx.scene.set_camera(
                b4.Vec3(mount[0] - 0.03, mount[1], mount[2] + 0.01),
                0.21 * (1.0 + 1.1 * (g - 1)), 215.0, -38.0, 2, 0.01, 200.0,
            )
            ctx.scene.set_shadow_map_world_size(max(0.8, math.hypot(floor_hx, floor_hy) * 1.2))
        ctx.body_count = num_envs * 35

    def _sync_visuals(self, scene):
        self.sim.read_transforms(
            self.render_n, self.grid_cols, self.grid_rows,
            self.link_ids_c, len(self.link_ids), self._pos_buf, self._orn_buf,
        )
        scene.set_transforms(self._inst_ids, self._pos_buf, self._orn_buf)
        scene.commit_transforms()

    def step(self, ctx, dt):
        if ctx.params.consume_button("Reset Episode"):
            self._seed += 1
            self._sim_args.seed = self._seed
            self.sim.close()
            self.sim = self._wuji_mod.WujiSim(self._sim_args, device=0)
            self.sim_steps = 0
            self._last_stats = None
        self.sim.step(1)
        self.sim_steps += 1
        self._sync_visuals(ctx.scene)
        if self.sim_steps % 25 == 0 or self._last_stats is None:
            self._last_stats = self.sim.stats()
        st = self._last_stats
        ctx.body_count = self.num_envs * 35
        ctx.status_text = (
            f"Wuji Hand 2: {self.num_envs:,} envs ({self.render_n} drawn) | "
            f"{st['goals_per_min']:.1f} goals/min | drop {100 * st['drop_rate']:.1f}%"
        )

    def teardown(self, ctx):
        if getattr(self, "sim", None) is not None:
            self.sim.close()
            self.sim = None

    def help_text(self):
        return (
            "wuji_hand.py: pre-trained RL policy (CUTLASS BF16 + baked TDS + convex-hull SAT, single CUDA graph) "
            "reorienting a cube in-hand across up to 32,768 parallel GPU hands."
        )


class NvidiaDexBrowserExample:
    """NVIDIA Dex (Rizon 4s + Sharpa Wave) dexterous FMB peg insertion RL policy in Example Browser."""

    _ENV_CHOICES = [64, 256, 1024, 4096, 8192]
    _RENDER_CHOICES = [1, 4, 9, 16, 25]
    _POLICY_MODES = ["randomized", "upright"]

    def define_params(self, params):
        params.add_combo(
            "Policy",
            ["Randomized 3D Pose (Guarded LSTM)", "Upright Assisted (MLP)"],
            0, True, "Full randomized 3D peg orientation + full DR (default) vs upright-only",
        )
        params.add_combo("Simulated Envs", [str(n) for n in self._ENV_CHOICES], 2, True, "Parallel GPU environments")
        params.add_combo("Rendered Robots", [str(n) for n in self._RENDER_CHOICES], 3, True, "Rizon-Sharpa stations drawn")
        params.add_bool("Close-up Camera", True, True, "Frame central robot cell up close with grid behind it")
        params.add_button("Reset Episode", "Reset all parallel Rizon-Sharpa robots with a new randomized seed")

    def setup(self, ctx):
        import nvidia_dex

        if hasattr(ctx, "set_vsync"):
            ctx.set_vsync(True)

        self._dex_mod = nvidia_dex
        self._policy_mode = self._POLICY_MODES[ctx.params.get_int("Policy", 0)]
        num_envs = self._ENV_CHOICES[ctx.params.get_int("Simulated Envs", 2)]
        render_n = min(num_envs, self._RENDER_CHOICES[ctx.params.get_int("Rendered Robots", 3)])
        self.num_envs = num_envs
        self.render_n = render_n
        self.cols, self.rows, self.order, self.xy = nvidia_dex.grid_offsets(render_n)
        default_seed = (
            nvidia_dex.DEFAULT_SEED_RANDOMIZED
            if self._policy_mode == "randomized"
            else nvidia_dex.DEFAULT_SEED_UPRIGHT
        )
        if getattr(self, "_seed_mode", None) != self._policy_mode:
            self._seed = default_seed
            self._seed_mode = self._policy_mode

        self.sim = nvidia_dex.DexSim(
            num_envs,
            policy_mode=self._policy_mode,
            seed=self._seed,
            bf16=True,
        )
        self.sim_steps = 0
        self._last_stats = None

        assets = nvidia_dex.load_dex_visual_assets(self.sim.dex_root, self.sim.robot_link_names)
        parts = assets["robot_parts"]

        # Bright mirror-polished Microduck light-blue marble floor
        floor_hx = max(12.0, self.cols * nvidia_dex.SPACING_X * 0.8 + 8.0)
        floor_hy = max(12.0, self.rows * nvidia_dex.SPACING_Y * 0.8 + 8.0)
        marble_tex = ctx.scene.register_marble_texture(512)
        floor_shape = (
            ctx.scene.register_textured_box(floor_hx, floor_hy, 0.05, marble_tex, max(10.0, (2.0 * floor_hx) / 2.2))
            if marble_tex >= 0
            else ctx.scene.register_box(floor_hx, floor_hy, 0.05)
        )
        ctx.scene.set_shape_coat(floor_shape, 0.22, 0.015, 0.65)
        ctx.scene.add_instance(
            floor_shape,
            b4.Vec3(0.0, 0.0, nvidia_dex.FLOOR_Z - 0.05),
            b4.Quat(),
            b4.Vec3(0.76, 0.80, 0.86) if marble_tex >= 0 else b4.Vec3(0.56, 0.60, 0.66),
        )

        # Static pedestals & cyan accent bands
        base_sh = ctx.scene.register_box(0.58, 0.68, 0.037)
        ctx.scene.set_shape_material(base_sh, b4.MaterialType.METAL, 0.25)
        leg_hz = max(0.05, (-0.074 - nvidia_dex.FLOOR_Z) * 0.5)
        leg_sh = ctx.scene.register_box(0.54, 0.64, leg_hz)
        trim_sh = ctx.scene.register_box(0.585, 0.685, 0.004)
        ctx.scene.set_shape_material(trim_sh, b4.MaterialType.EMISSIVE, 1.0)

        for w in range(render_n):
            ox, oy = float(self.xy[w, 0]), float(self.xy[w, 1])
            ctx.scene.add_instance(base_sh, b4.Vec3(ox + 0.30, oy, -0.037), b4.Quat(), b4.Vec3(0.24, 0.28, 0.33))
            ctx.scene.add_instance(
                leg_sh, b4.Vec3(ox + 0.30, oy, (nvidia_dex.FLOOR_Z - 0.074) * 0.5), b4.Quat(), b4.Vec3(0.16, 0.19, 0.23)
            )
            ctx.scene.add_instance(trim_sh, b4.Vec3(ox + 0.30, oy, -0.068), b4.Quat(), b4.Vec3(0.07, 0.72, 0.88))

        def reg_mesh_part(m):
            sh = ctx.scene.register_mesh(m["verts"], m["indices"], -1, False)
            if m.get("material") == "emissive":
                ctx.scene.set_shape_material(sh, b4.MaterialType.EMISSIVE, 1.2)
            elif m.get("material") == "metal":
                ctx.scene.set_shape_material(sh, b4.MaterialType.METAL, float(m.get("fuzz", 0.2)))
            else:
                ctx.scene.set_shape_material(sh, b4.MaterialType.LAMBERTIAN, 0.0)
                if m.get("coat", 0.0) > 0.0:
                    ctx.scene.set_shape_coat(sh, float(m["coat"]), 0.10, 0.55)
            return sh

        self._part_link_idx = np.array([m["link_idx"] for m in parts], dtype=np.int32)
        self._n_parts = len(parts)
        inst_ids = []
        for m in parts:
            sh = reg_mesh_part(m)
            col = b4.Vec3(*m["color"])
            for _ in range(render_n):
                inst_ids.append(ctx.scene.add_instance(sh, b4.Vec3(), b4.Quat(), col))

        peg_sh = reg_mesh_part(assets["peg"])
        peg_col = b4.Vec3(*assets["peg"]["color"])
        for _ in range(render_n):
            inst_ids.append(ctx.scene.add_instance(peg_sh, b4.Vec3(), b4.Quat(), peg_col))

        board_sh = reg_mesh_part(assets["board"])
        board_col = b4.Vec3(*assets["board"]["color"])
        for _ in range(render_n):
            inst_ids.append(ctx.scene.add_instance(board_sh, b4.Vec3(), b4.Quat(), board_col))

        wt_rgb = nvidia_dex.make_worktop_rgb(512)
        wt_tex = ctx.scene.register_texture(wt_rgb, False) if hasattr(ctx.scene, "register_texture") else -1
        wt_sh = (
            ctx.scene.register_textured_box(0.368, 0.610, 0.012, wt_tex, 2.0)
            if wt_tex >= 0
            else ctx.scene.register_box(0.368, 0.610, 0.012)
        )
        ctx.scene.set_shape_coat(wt_sh, 0.08, 0.12, 0.5)
        for _ in range(render_n):
            inst_ids.append(ctx.scene.add_instance(wt_sh, b4.Vec3(), b4.Quat(), b4.Vec3(0.46, 0.52, 0.58)))

        riser_sh = ctx.scene.register_box(0.340, 0.580, 0.110)
        ctx.scene.set_shape_material(riser_sh, b4.MaterialType.METAL, 0.30)
        for _ in range(render_n):
            inst_ids.append(ctx.scene.add_instance(riser_sh, b4.Vec3(), b4.Quat(), b4.Vec3(0.22, 0.26, 0.30)))

        self._inst_ids = np.asarray(inst_ids, dtype=np.int32)
        total = len(self._inst_ids)
        self._pos_buf = np.zeros((total, 3), dtype=np.float32)
        self._orn_buf = np.zeros((total, 4), dtype=np.float32)
        self._orn_buf[:, 3] = 1.0
        self._sync_visuals(ctx.scene)

        single = render_n == 1
        closeup = single or ctx.params.get_bool("Close-up Camera", True)
        ctx.scene.set_background_color(0.74, 0.83, 0.93)
        if closeup:
            ctx.scene.set_camera(b4.Vec3(0.48, -0.04, 0.34), 1.18, 38.0, -22.0, 2, 0.02, 200.0)
            ctx.scene.set_shadow_map_world_size(2.4)
        else:
            g = max(self.cols, self.rows)
            ctx.scene.set_camera(b4.Vec3(0.35, 0.0, 0.25), 1.85 + 1.35 * (g - 1), 42.0, -34.0, 2, 0.02, 200.0)
            ctx.scene.set_shadow_map_world_size(max(4.0, math.hypot(self.cols * nvidia_dex.SPACING_X, self.rows * nvidia_dex.SPACING_Y) * 1.1))
        ctx.body_count = num_envs * 53

    def _sync_visuals(self, scene):
        links, table_pose, board_pos = self.sim.read_render_slice(self.render_n)
        rn = self.render_n
        ox = self.xy[:, 0]
        oy = self.xy[:, 1]

        part_poses = np.transpose(links[:, self._part_link_idx, :], (1, 0, 2))
        n_robot = self._n_parts * rn
        p_flat = part_poses[:, :, :3].copy()
        p_flat[:, :, 0] += ox[None, :]
        p_flat[:, :, 1] += oy[None, :]
        self._pos_buf[:n_robot] = p_flat.reshape(n_robot, 3)
        self._orn_buf[:n_robot] = part_poses[:, :, 3:7].reshape(n_robot, 4)

        s = n_robot
        peg_p = links[:, 52, :3].copy()
        peg_p[:, 0] += ox
        peg_p[:, 1] += oy
        self._pos_buf[s : s + rn] = peg_p
        self._orn_buf[s : s + rn] = links[:, 52, 3:7]

        s += rn
        bp = board_pos.copy()
        bp[:, 0] += ox
        bp[:, 1] += oy
        self._pos_buf[s : s + rn] = bp
        self._orn_buf[s : s + rn] = (0.0, 0.0, 1.0, 0.0)

        tz = table_pose[:, 0]
        cx = table_pose[:, 1]
        cy = table_pose[:, 2]
        half_yaw = 0.5 * np.arctan2(table_pose[:, 4], table_pose[:, 3])
        tq = np.zeros((rn, 4), dtype=np.float32)
        tq[:, 2] = np.sin(half_yaw)
        tq[:, 3] = np.cos(half_yaw)

        s += rn
        self._pos_buf[s : s + rn, 0] = ox + cx
        self._pos_buf[s : s + rn, 1] = oy + cy
        self._pos_buf[s : s + rn, 2] = tz - 0.012
        self._orn_buf[s : s + rn] = tq

        s += rn
        self._pos_buf[s : s + rn, 0] = ox + cx
        self._pos_buf[s : s + rn, 1] = oy + cy
        self._pos_buf[s : s + rn, 2] = tz - 0.024 - 0.110
        self._orn_buf[s : s + rn] = tq

        scene.set_transforms(self._inst_ids, self._pos_buf, self._orn_buf)
        scene.commit_transforms()

    def step(self, ctx, dt):
        if ctx.params.consume_button("Reset Episode"):
            self._seed += 1
            self.sim.close()
            self.sim = self._dex_mod.DexSim(
                self.num_envs,
                policy_mode=self._policy_mode,
                seed=self._seed,
                bf16=True,
            )
            self.sim_steps = 0
            self._last_stats = None
        self.sim.step(1)
        self.sim_steps += 1
        self._sync_visuals(ctx.scene)
        seg = self.sim.get_pick_segment()
        if seg is not None:
            wa, wt = seg
            ctx.scene.draw_line(
                b4.Vec3(float(wa[0]), float(wa[1]), float(wa[2])),
                b4.Vec3(float(wt[0]), float(wt[1]), float(wt[2])),
                b4.Vec3(0.2, 0.95, 0.45),
                3.0,
            )
        if self.sim_steps % 20 == 0 or self._last_stats is None:
            self._last_stats = self.sim.stats()
        st = self._last_stats
        ctx.body_count = self.num_envs * 53
        if self._policy_mode == "randomized":
            ctx.status_text = (
                f"NVIDIA Dex (3D-Rand LSTM): {self.num_envs:,} envs ({self.render_n} drawn) | "
                f"socket {100 * st['success_rate']:.1f}% | 2s holds {100 * st['holds_rate']:.1f}%"
            )
        else:
            ctx.status_text = (
                f"NVIDIA Dex (Upright MLP): {self.num_envs:,} envs ({self.render_n} drawn) | "
                f"pickup {100 * st['pickup_rate']:.1f}% | seated {100 * st['seated_rate']:.1f}% | "
                f"cleared {100 * st['cleared_rate']:.1f}%"
            )

    def on_pick(self, ctx, ro, rd):
        if getattr(self, "sim", None) is None:
            return None
        return self.sim.start_pick(
            np.array([ro.x, ro.y, ro.z], np.float32),
            np.array([rd.x, rd.y, rd.z], np.float32),
            self.xy,
        )

    def on_drag(self, ctx, ro, rd, hit_dist):
        if getattr(self, "sim", None) is not None:
            self.sim.drag_pick(
                np.array([ro.x, ro.y, ro.z], np.float32),
                np.array([rd.x, rd.y, rd.z], np.float32),
                float(hit_dist),
            )

    def on_release(self, ctx):
        if getattr(self, "sim", None) is not None:
            self.sim.stop_pick()

    def teardown(self, ctx):
        self.on_release(ctx)
        if getattr(self, "sim", None) is not None:
            self.sim.close()
            self.sim = None

    def help_text(self):
        return (
            "nvidia_dex.py: Metamorphysics-trained NVIDIA Dex unassisted guarded C+ LSTM policy "
            "(Rizon 4s 7-DoF arm + Sharpa Wave 22-DoF hand, BF16 Tensor Cores + baked TDS + guarded DaT) "
            "grasping randomly dropped & oriented FMB peg 93, reorienting in-hand, and inserting into board 571."
        )


def _find_visir_parkour_root():
    import os

    candidates = []
    env = os.environ.get("MMP_VISIR_PARKOUR_ROOT")
    if env:
        candidates.append(Path(env))
    repo = Path(__file__).resolve().parents[3]
    candidates.extend([
        repo.parent / "mmp_visir_parkour",
        Path.home() / "dev" / "mmp_visir_parkour",
    ])
    for p in candidates:
        if p and (p / "parkour.py").is_file():
            return p.resolve()
    raise FileNotFoundError(
        "Could not locate mmp_visir_parkour (set MMP_VISIR_PARKOUR_ROOT or place at ~/dev/mmp_visir_parkour)."
    )


class VisirParkourBrowserExample:
    """Unitree A2 Quadruped ViSiR-Parkour 34 m obstacle course with MMP-trained depth-vision RL policy."""

    _VIEWS = [
        ("Three-Quarter", -60.0, -30.0, 2.0),
        ("Side", 30.0, -12.0, 2.2),
        ("Front", 120.0, -18.0, 2.2),
        ("Above", -60.0, -78.0, 3.0),
        ("Close-Up", -25.0, -14.0, 1.1),
        ("Course", -60.0, -32.0, 9.0),
    ]
    _ENGINES = ["metamorphysics", "mujoco"]
    _POLICIES = ["onnx", "torch"]

    def define_params(self, params):
        params.add_combo(
            "Physics Engine",
            ["Metamorphysics (CUDA TGS)", "MuJoCo"],
            0, True, "Physics engine stepping the A2 quadruped on the 34 m course",
        )
        params.add_combo(
            "Policy Runtime",
            ["ONNX (CPU)", "PyTorch (CUDA)"],
            0, True, "MMP-trained recurrent depth-vision student policy runtime",
        )
        params.add_bool("Auto-Walk", True, False, "Continuously command 0.8 m/s forward velocity (or hold W/Up)")
        params.add_combo(
            "Camera View",
            [v[0] for v in self._VIEWS],
            0, False, "Camera preset when Follow Robot is enabled",
        )
        params.add_bool(
            "Follow Robot", True, False,
            "Smoothly track A2's position (0.75/0.25 EMA, same as tiny_viewer.py) while orbiting/zooming freely",
        )
        params.add_bool("Show Depth Frustum", False, False, "Visualize the dual forward/down D435 depth cameras")
        params.add_button("Reset Course", "Reset the Unitree A2 quadruped back to the start of the course")

    def setup(self, ctx):
        import mujoco

        if hasattr(ctx, "set_vsync"):
            ctx.set_vsync(True)
        if hasattr(ctx, "capture_wasd"):
            ctx.capture_wasd = True
        if hasattr(ctx, "default_fly_camera"):
            ctx.default_fly_camera = False

        root = _find_visir_parkour_root()
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        import cuda_textures
        import materials
        import parkour
        import tiny_viewer as tv

        self._parkour = parkour
        self._tv = tv
        self._mujoco = mujoco

        eng_name = self._ENGINES[ctx.params.get_int("Physics Engine", 0)]
        pol_name = self._POLICIES[ctx.params.get_int("Policy Runtime", 0)]
        mmp_opts = dict(pgs=parkour.MMP_TGS) if eng_name == "metamorphysics" else {}

        self.sim = parkour.ParkourSim(
            str(root / "data"),
            engine=eng_name,
            policy=pol_name,
            mmp_device=0,
            **mmp_opts,
        )
        self.course = parkour.load_course(str(root / "data"))
        self._sim_accum = 0.0
        self._fall_timer = 0.0
        self._finish_timer = 0.0
        self._keys_down = set()
        self._picking = False
        self._pick_target = None

        m = self.sim.model
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        G = mujoco.mjtGeom

        # Generate all procedural CUDA textures once via cuda_textures.TextureMaker
        textures = {}
        maker = cuda_textures.TextureMaker(device=0)

        def get_tex(name):
            if name not in textures:
                rgb = maker.image(name)
                textures[name] = ctx.scene.register_texture(np.ascontiguousarray(rgb, dtype=np.uint8), False)
            return textures[name]

        def reg_shape(rows, look, indices=None):
            tex_name, _tile, _tint, mat_kind, fuzz = look
            rows_f = np.ascontiguousarray(rows, dtype=np.float32).reshape(-1, 9)
            n = len(rows_f)
            idx = np.arange(n, dtype=np.int32) if indices is None else np.ascontiguousarray(indices, dtype=np.int32)
            if n % 4:
                rows_f = np.ascontiguousarray(np.vstack((rows_f, rows_f[: (-n) % 4])), dtype=np.float32)
            sh = ctx.scene.register_mesh(rows_f, idx, get_tex(tex_name), True)
            if mat_kind == "metal":
                ctx.scene.set_shape_material(sh, b4.MaterialType.METAL, float(fuzz))
            else:
                ctx.scene.set_shape_material(sh, b4.MaterialType.LAMBERTIAN, 0.0)
            return sh

        def mat_quat(mat9):
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(mat9, float))
            return tv.xyzw(q)

        def geom_rows(g, tile, chamfer=0.006):
            t, size = m.geom_type[g], m.geom_size[g]
            if t == G.mjGEOM_BOX:
                return materials.chamfered_box(size, chamfer, tile)
            if t == G.mjGEOM_CYLINDER:
                return materials.cylinder(size[0], size[1], tile, chamfer=chamfer)
            if t == G.mjGEOM_MESH:
                return materials.mesh(*tv.mesh_corners(m, m.geom_dataid[g]), tile, flat=True, along=True, frame=d.geom_xmat[g])
            return None

        # 1. Static 34 m parkour course geometry (boxes, cartons, crates, drums, barrier, ladder, rocks)
        statics = []
        meshes_seen = 0
        carton_rng = np.random.default_rng(7)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != 0 or m.geom_group[g] not in (0, 1, 2, 5):
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            look = tv.course_look(name, tv.colour(m, g), m.geom_type[g])
            if m.geom_type[g] == G.mjGEOM_PLANE:
                z = float(d.geom_xpos[g][2])
                rows = materials.chamfered_box((22.0, 5.0, 0.05), 0.0, look[1])
                statics.append((reg_shape(rows, look), (17.5, 0.0, z - 0.05), (0.0, 0.0, 0.0, 1.0), look[2]))
                continue
            if (name or "").startswith(("stone", "line")) and m.geom_type[g] == G.mjGEOM_BOX:
                hx, hy, hz = [float(x) for x in m.geom_size[g]]
                count = max(1, int(round(2 * hz / 0.42)))
                hb = hz / count
                R = d.geom_xmat[g].reshape(3, 3)
                q0 = mat_quat(d.geom_xmat[g])
                for b_i in range(count):
                    top_box = b_i == count - 1
                    jx, jy = (0.0, 0.0) if top_box else carton_rng.normal(0.0, 0.006, 2)
                    yaw = 0.0 if top_box else carton_rng.normal(0.0, 0.03)
                    sides = list(carton_rng.permutation([1, 2, 3, 1]))
                    faces = {(2, 1): 0, (2, -1): 0, (0, 1): sides[0], (0, -1): sides[1], (1, 1): sides[2], (1, -1): sides[3]}
                    inset = 0.0 if top_box else 0.004
                    rows = materials.atlas_box((hx - inset, hy - inset, hb - 0.0015), 0.006, faces)
                    tone = float(carton_rng.uniform(0.90, 1.04))
                    at = d.geom_xpos[g] + R @ np.array([jx, jy, -hz + hb * (2 * b_i + 1)])
                    q = tv.quat_mul(q0, np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]))
                    statics.append((reg_shape(rows, ("carton", 1.0, (tone,) * 3, "lambertian", 0.0)), at, q, (tone,) * 3))
                continue
            if name in ("climb_box", "drop_tower") and m.geom_type[g] == G.mjGEOM_BOX:
                faces = {(2, 1): 0, (2, -1): 3, (0, 1): 1, (0, -1): 2, (1, 1): 1, (1, -1): 2}
                rows = materials.atlas_box(m.geom_size[g], 0.008, faces)
                statics.append((reg_shape(rows, ("crate", 1.0, (1.0, 1.0, 1.0), "lambertian", 0.0)), d.geom_xpos[g], mat_quat(d.geom_xmat[g]), (1.0, 1.0, 1.0)))
                continue
            if (name or "").startswith("line") and m.geom_type[g] == G.mjGEOM_CYLINDER:
                wall, lids = materials.drum(m.geom_size[g][0], m.geom_size[g][1])
                yaw = float(carton_rng.uniform(0.0, 2 * math.pi))
                q = tv.quat_mul(mat_quat(d.geom_xmat[g]), np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]))
                tone = float(carton_rng.uniform(0.92, 1.04))
                statics.append((reg_shape(wall, ("drum", 1.0, (tone,) * 3, "lambertian", 0.0)), d.geom_xpos[g], q, (tone,) * 3))
                lid = ("brushed", 0.3, (0.74, 0.75, 0.77), "metal", 0.35)
                statics.append((reg_shape(lids, lid), d.geom_xpos[g], q, lid[2]))
                continue
            if name == "hurdle" and m.geom_type[g] == G.mjGEOM_BOX:
                body, caps = materials.barrier(m.geom_size[g])
                R = d.geom_xmat[g].reshape(3, 3)
                q = mat_quat(d.geom_xmat[g])
                statics.append((reg_shape(body, ("barrier", 1.0, (1.0, 1.0, 1.0), "lambertian", 0.0)), d.geom_xpos[g], q, (1.0, 1.0, 1.0)))
                cap_look = ("rubber", 0.05, (0.55, 0.55, 0.55), "metal", 0.35)
                cap_sh = reg_shape(materials.cylinder(0.034, 0.007, 0.05, chamfer=0.003), cap_look)
                for c in caps:
                    statics.append((cap_sh, d.geom_xpos[g] + R @ (c + [0.0, 0.0, 0.002]), q, cap_look[2]))
                continue
            rows = geom_rows(g, look[1], 0.012 if (name or "").startswith("floor") else 0.006)
            if rows is None:
                continue
            at = np.array(d.geom_xpos[g], float)
            if m.geom_type[g] == G.mjGEOM_MESH:
                meshes_seen += 1
                at[2] += 0.0003 * (meshes_seen % 4)
            statics.append((reg_shape(rows, look), at, mat_quat(d.geom_xmat[g]), look[2]))

        # Start-area scale props: Euro pallet, shipping cartons, blue ceramic coffee mug
        pallet = ("wood", 0.8, (0.80, 0.72, 0.62), "lambertian", 0.0)
        props = [((0.6, 0.06, 0.011), (0.0, y, 0.133), 0.0, pallet) for y in (-0.34, -0.17, 0.0, 0.17, 0.34)]
        props += [((0.0725, 0.05, 0.039), (x, y, 0.061), 0.0, pallet) for x in (-0.525, 0.0, 0.525) for y in (-0.34, 0.0, 0.34)]
        props += [((0.6, 0.05, 0.011), (0.0, y, 0.011), 0.0, pallet) for y in (-0.34, 0.0, 0.34)]
        origin = np.array([0.95, 1.05, 0.0])
        for half, at, yaw, look in props:
            rows = materials.chamfered_box(half, 0.004, look[1])
            statics.append((reg_shape(rows, look), origin + np.array(at), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), look[2]))
        for half, at, yaw, tone, faces in [
            ((0.3, 0.2, 0.2), (-0.2, 0.05, 0.344), 0.0, 1.0, {(0, -1): 2, (1, -1): 3, (0, 1): 1, (1, 1): 3}),
            ((0.2, 0.15, 0.15), (0.32, -0.05, 0.294), 0.2, 0.94, {(0, -1): 3, (1, -1): 2, (0, 1): 2, (1, 1): 1}),
            ((0.15, 0.125, 0.1), (-0.22, 0.03, 0.644), -0.14, 1.03, {(0, -1): 1, (1, -1): 2, (0, 1): 3, (1, 1): 2}),
        ]:
            faces.update({(2, 1): 0, (2, -1): 0})
            rows = materials.atlas_box(half, 0.004, faces)
            statics.append((reg_shape(rows, ("carton", 1.0, (tone,) * 3, "lambertian", 0.0)), origin + np.array(at), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), (tone,) * 3))
        mug = ("ceramic", 0.2, (0.16, 0.30, 0.66), "lambertian", 0.0)
        mug_at = np.array([1.55, -0.72, 0.048])
        statics.append((reg_shape(materials.cylinder(0.042, 0.048, 0.2, chamfer=0.003), mug), mug_at, (0.0, 0.0, 0.0, 1.0), mug[2]))
        statics.append((reg_shape(materials.torus_arc(0.026, 0.0065, -1.35, 1.35, 0.2), mug), mug_at + np.array([0.042, 0.0, 0.004]), (0.0, 0.0, 0.0, 1.0), mug[2]))

        for sh, at, quat, tint in statics:
            ctx.scene.add_instance(
                sh,
                b4.Vec3(float(at[0]), float(at[1]), float(at[2])),
                b4.Quat(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                b4.Vec3(float(tint[0]), float(tint[1]), float(tint[2])),
            )

        # 2. Unitree A2 quadruped visual meshes
        robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and m.geom_group[g] in (1, 4)]
        robot_shapes = {}
        for g in robot_geoms:
            k = m.geom_dataid[g]
            if m.geom_type[g] == G.mjGEOM_MESH and k not in robot_shapes:
                look = tv.robot_look(tv.colour(m, g), m.mesh_facenum[k])
                va = m.mesh_vertadr[k]
                rows, indices = materials.indexed_mesh(
                    m.mesh_vert[va : va + m.mesh_vertnum[k]],
                    m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]],
                    m.mesh_normal[m.mesh_normaladr[k] : m.mesh_normaladr[k] + m.mesh_normalnum[k]],
                    look[1],
                )
                robot_shapes[k] = (reg_shape(rows, look, indices), look[2])

        self._robot_parts = []
        inst_ids = []
        for g in robot_geoms:
            if m.geom_dataid[g] not in robot_shapes:
                continue
            sh, tint = robot_shapes[m.geom_dataid[g]]
            inst = ctx.scene.add_instance(sh, b4.Vec3(), b4.Quat(), b4.Vec3(*tint))
            self._robot_parts.append((m.geom_bodyid[g], np.array(m.geom_pos[g], float), tv.xyzw(m.geom_quat[g])))
            inst_ids.append(inst)
        maker.close()

        self._robot_inst_ids = np.asarray(inst_ids, dtype=np.int32)
        self._pos_buf = np.zeros((len(inst_ids), 3), dtype=np.float32)
        self._orn_buf = np.zeros((len(inst_ids), 4), dtype=np.float32)
        self._orn_buf[:, 3] = 1.0

        art = getattr(self.sim.engine, "art", None)
        self._link_of_body = (
            {b_id: art.link_names.index(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id)) for b_id, _, _ in self._robot_parts}
            if art is not None
            else None
        )

        self._sync_robot(ctx.scene)
        self._cam_target = self.sim.base_pos()
        self._applied_view = -1
        ctx.scene.set_background_color(0.78, 0.85, 0.93)
        ctx.scene.set_shadow_map_world_size(8.0)
        self._apply_camera_preset(ctx)
        ctx.body_count = len(statics) + len(self._robot_parts)

    def _sync_robot(self, scene):
        tv = self._tv
        engine = self.sim.engine
        if self._link_of_body is not None:
            poses = engine.art.link_poses(engine.q)
            body_pose = {b_id: (poses[l_idx, :3], poses[l_idx, 3:]) for b_id, l_idx in self._link_of_body.items()}
        else:
            d = self.sim.data
            body_pose = {b_id: (d.xpos[b_id].copy(), tv.xyzw(d.xquat[b_id])) for b_id, _, _ in self._robot_parts}

        for i, (b_id, lpos, lquat) in enumerate(self._robot_parts):
            bp, bq = body_pose[b_id]
            self._pos_buf[i] = bp + tv.quat_rotate(bq, lpos)
            self._orn_buf[i] = tv.quat_mul(bq, lquat)
        scene.set_transforms(self._robot_inst_ids, self._pos_buf, self._orn_buf)
        scene.commit_transforms()

    def _apply_camera_preset(self, ctx):
        view_idx = min(ctx.params.get_int("Camera View", 0), len(self._VIEWS) - 1)
        self._applied_view = view_idx
        _, yaw, pitch, dist = self._VIEWS[view_idx]
        t = self._cam_target
        ctx.scene.set_camera(b4.Vec3(float(t[0]), float(t[1]), float(t[2])), dist, yaw, pitch, 2, 0.02, 200.0)

    def _draw_depth_frustums(self, scene):
        d = self.sim.data
        b = self.sim.base_id
        R = d.xmat[b].reshape(3, 3)
        p = d.xpos[b]
        cols = [b4.Vec3(0.15, 0.85, 0.98), b4.Vec3(0.98, 0.72, 0.18)]
        for cam, col in zip(self.sim.cameras, cols):
            o = p + R @ cam.pos_b
            Rc = R @ cam.R_bc
            corners = [
                cam.dirs[0],
                cam.dirs[self._parkour.DEPTH_W - 1],
                cam.dirs[-1],
                cam.dirs[-self._parkour.DEPTH_W],
            ]
            pts = [o + (Rc @ c) * 1.4 for c in corners]
            oa = b4.Vec3(float(o[0]), float(o[1]), float(o[2]))
            for k in range(4):
                a = pts[k]
                q = pts[(k + 1) % 4]
                scene.draw_line(oa, b4.Vec3(float(a[0]), float(a[1]), float(a[2])), col, 1.5)
                scene.draw_line(
                    b4.Vec3(float(a[0]), float(a[1]), float(a[2])),
                    b4.Vec3(float(q[0]), float(q[1]), float(q[2])),
                    col, 1.5,
                )

    def step(self, ctx, dt):
        pk = self._parkour
        if ctx.params.consume_button("Reset Course"):
            self.sim.reset()
            self._fall_timer = 0.0
            self._finish_timer = 0.0
            self._cam_target = self.sim.base_pos()
            self._apply_camera_preset(ctx)

        # Walk & heading controls
        autowalk = ctx.params.get_bool("Auto-Walk", True)
        walk = autowalk or ("w" in self._keys_down)
        self.sim.cmd_vx = pk.CMD_VX if walk else 0.0
        turn = (1.0 if "a" in self._keys_down else 0.0) - (1.0 if "d" in self._keys_down else 0.0)
        if turn != 0.0:
            self.sim.heading_target = pk.wrap_angle(self.sim.heading_target + turn * pk.TURN_RATE * min(dt, 0.05))
            lead = pk.wrap_angle(self.sim.heading_target - self.sim.heading())
            if abs(lead) > pk.HEADING_LEAD_MAX:
                self.sim.heading_target = pk.wrap_angle(self.sim.heading() + math.copysign(pk.HEADING_LEAD_MAX, lead))

        # Step at exact 50 Hz policy cadence
        self._sim_accum += min(float(dt), 0.05)
        steps_run = 0
        while self._sim_accum >= pk.CONTROL_DT and steps_run < 2:
            self.sim.step()
            self._sim_accum -= pk.CONTROL_DT
            steps_run += 1

        bp = self.sim.base_pos()
        if self.sim.fallen():
            self._fall_timer += float(dt)
            if self._fall_timer >= pk.FALL_RESTART_DELAY:
                self.sim.reset()
                self._fall_timer = 0.0
                bp = self.sim.base_pos()
                self._cam_target = bp.copy()
        else:
            self._fall_timer = 0.0

        finish_x = float(self.course.get("finish_x", 32.5))
        if bp[0] >= finish_x:
            self._finish_timer += float(dt)
            if self._finish_timer >= pk.FINISH_RESTART_DELAY:
                self.sim.reset()
                self._finish_timer = 0.0
                bp = self.sim.base_pos()
                self._cam_target = bp.copy()
        else:
            self._finish_timer = 0.0

        self._sync_robot(ctx.scene)
        view_idx = min(ctx.params.get_int("Camera View", 0), len(self._VIEWS) - 1)
        if view_idx != self._applied_view:
            self._cam_target = bp.copy()
            self._apply_camera_preset(ctx)
        elif ctx.params.get_bool("Follow Robot", True):
            # Exact position tracking from mmp_visir_parkour/tiny_viewer.py:
            # smooth 0.75/0.25 EMA on target only, keeping user orbit (left-drag) & zoom (wheel/right-drag) free.
            self._cam_target = 0.75 * self._cam_target + 0.25 * bp
            if hasattr(ctx.scene, "set_camera_target"):
                ctx.scene.set_camera_target(
                    b4.Vec3(float(self._cam_target[0]), float(self._cam_target[1]), float(self._cam_target[2]))
                )

        if ctx.params.get_bool("Show Depth Frustum", False):
            self._draw_depth_frustums(ctx.scene)

        if self._picking and self._pick_target is not None:
            ctx.scene.draw_line(
                b4.Vec3(float(bp[0]), float(bp[1]), float(bp[2])),
                b4.Vec3(float(self._pick_target[0]), float(self._pick_target[1]), float(bp[2])),
                b4.Vec3(0.2, 0.95, 0.45),
                3.0,
            )

        sec = pk.section_label(self.course, float(bp[0]))
        ctx.status_text = (
            f"ViSiR-Parkour A2 ({self.sim.engine.name}): x={bp[0]:.2f}m / {finish_x:.0f}m | {sec}\n"
            f"Right-drag robot to push | A/D steer | W walk"
        )

    def on_pick(self, ctx, ro, rd):
        if getattr(self, "sim", None) is None:
            return None
        origin = np.array([ro.x, ro.y, ro.z], dtype=np.float64)
        direction = np.array([rd.x, rd.y, rd.z], dtype=np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        bp = self.sim.base_pos().astype(np.float64)
        oc = bp - origin
        proj = float(np.dot(oc, direction))
        if proj <= 0.0:
            return None
        d2 = float(np.dot(oc, oc) - proj * proj)
        radius = 0.48
        if d2 > radius * radius:
            return None
        hit_dist = max(0.1, proj - math.sqrt(max(0.0, radius * radius - d2)))
        target = origin + direction * hit_dist
        self._picking = True
        self._pick_target = target
        self.sim.set_push(target)
        return float(hit_dist)

    def on_drag(self, ctx, ro, rd, hit_dist):
        if not self._picking or getattr(self, "sim", None) is None:
            return
        origin = np.array([ro.x, ro.y, ro.z], dtype=np.float64)
        direction = np.array([rd.x, rd.y, rd.z], dtype=np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        target = origin + direction * float(hit_dist)
        self._pick_target = target
        self.sim.set_push(target)

    def on_release(self, ctx):
        self._picking = False
        self._pick_target = None
        if getattr(self, "sim", None) is not None:
            self.sim.set_push(None)

    def on_key(self, ctx, key, down):
        ch = chr(key).lower() if 0 <= key < 256 else ""
        if ch in ("w", "a", "d"):
            if down:
                self._keys_down.add(ch)
            else:
                self._keys_down.discard(ch)
        elif ch == "r" and down and getattr(self, "sim", None) is not None:
            self.sim.reset()
            self._cam_target = self.sim.base_pos()

    def teardown(self, ctx):
        self.on_release(ctx)
        self.sim = None

    def help_text(self):
        return (
            "mmp_visir_parkour: Unitree A2 quadruped traversing a 34 m obstacle course (ramps, gaps, beams, "
            "stepping stones, climb box, and step ladder) with a depth-vision recurrent RL policy trained from "
            "scratch in Metamorphysics. Right-drag the robot to push it, A/D to steer, W to walk."
        )


def register_dashboard_examples(browser):
    """Register all 10 Metamorphysics dashboard examples into a b4_browser.ExampleBrowser."""
    category = "Metamorphysics Dashboard"
    entries = [
        (
            "Falling Box Stack",
            "render_boxes.py: rigid box stack collapsing onto a ground plane",
            RenderBoxesBrowserExample,
        ),
        (
            "Piper Pick and Hold",
            "piper_imgui.py: AgileX Piper state machine & textured 2 cm cube grasp",
            PiperPickBrowserExample,
        ),
        (
            "Stone Cairns",
            "cairn.py: 45 convex hull stones per cairn stacked on a plane",
            CairnBrowserExample,
        ),
        (
            "Terrain Mesh",
            "terrain.py: boxes and spheres settling on a static heightfield triangle mesh",
            TerrainBrowserExample,
        ),
        (
            "PEEL Dominoes",
            "dominoes.py: concentric rings / spiral domino cascade (configurable up to 10x10 = 512k)",
            DominoesBrowserExample,
        ),
        (
            "PEEL Dominoes 10x10 (512k)",
            "dominoes.py: 10x10 grid of 16-ring PEEL dominoes (512,000 rigid bodies)",
            lambda: DominoesBrowserExample(default_grid=10, default_rings=16),
        ),
        (
            "SDF Gear Stacks",
            "sdf_dcd.py: concave voxel-SDF collision detection with PGS contacts",
            SdfDcdBrowserExample,
        ),
        (
            "MimicKit DeepMimic (RL Policy)",
            "MMP_MimicKit: DeepMimic humanoid spin kick trained in 22.9 s with white stick-figure reference pose",
            MimicKitDeepMimicBrowserExample,
        ),
        (
            "Wuji Hand 2 (RL Policy)",
            "wuji_hand.py: pre-trained RL policy reorienting a cube in-hand (up to 32k parallel CUDA hands)",
            WujiHandBrowserExample,
        ),
        (
            "NVIDIA Dex (RL Policy)",
            "nvidia_dex.py: Rizon 4s + Sharpa Wave pre-trained RL policy inserting FMB peg 93 into board 571",
            NvidiaDexBrowserExample,
        ),
        (
            "ViSiR-Parkour A2 (RL Policy)",
            "mmp_visir_parkour: Unitree A2 quadruped walking a 34 m obstacle course with MMP depth-vision RL policy",
            VisirParkourBrowserExample,
        ),
    ]
    for name, desc, cls in entries:
        browser.add_example(category, name, desc, cls)
