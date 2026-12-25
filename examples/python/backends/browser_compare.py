"""Optional multi-engine Physics Stage Labs & Side-by-Side Comparison examples for Bullet 4's Example Browser.

Enabled ONLY when `--compare` (or `--backends`) is passed to `example_browser_demo.py`.
Supports Bullet 4 (PGS / Primal Newton, SAP / LBVH), Newton Physics (STEEL Colored/Serial, SAP / NxN),
MuJoCo-Warp, and zero-copy GPU Mixed Pipelines (e.g. Bullet 4 Collision -> Newton STEEL Solver).
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

import b4_browser as b4

from . import available_backends, create_backend, has_mujoco_warp, has_newton
from .bridge_gpu import MixedPipeline
from .protocol import SceneSpec


# ---------------------------------------------------------------------------
# Procedural convex geometry & SceneSpec builders (shared across all engines)
# ---------------------------------------------------------------------------

def _make_icosahedron(radius: float = 0.48) -> tuple[np.ndarray, np.ndarray]:
    """Return outward-facing (vertices (12,3), indices (60,)) of a regular icosahedron."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True) * float(radius)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )
    return verts, faces.ravel()


def _verts9_from_mesh(verts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build flat-shaded (M, 9) float32 vertex buffer + sequential int32 indices for ExampleScene.register_mesh."""
    tris = indices.reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    lens = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    nrm = nrm / lens
    out_v = np.empty((len(tris) * 3, 9), dtype=np.float32)
    out_v[0::3, 0:3] = v0
    out_v[1::3, 0:3] = v1
    out_v[2::3, 0:3] = v2
    out_v[0::3, 3:6] = nrm
    out_v[1::3, 3:6] = nrm
    out_v[2::3, 3:6] = nrm
    out_v[:, 6:9] = 0.0
    out_i = np.arange(len(out_v), dtype=np.int32)
    return out_v, out_i


def _build_scene_spec(scenario: str, scale: int = 0) -> tuple[SceneSpec, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Construct a deterministic robotics benchmark SceneSpec.

    Returns (spec, hull_meshes) where hull_meshes maps shape_id -> (verts, indices) for rendering.
    """
    spec = SceneSpec(up_axis=1, gravity=(0.0, -9.81, 0.0), ground_plane=True, ground_friction=0.65)
    hull_meshes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(42)

    if scenario == "Box Stack":
        dims = [(4, 4, 4), (5, 5, 5), (6, 6, 6)][min(scale, 2)]
        nx, ny, nz = dims
        s_box = spec.register_box(0.45, 0.45, 0.45)
        pos = []
        cols = []
        for iy in range(ny):
            u = iy / max(1, ny - 1)
            for ix in range(nx):
                for iz in range(nz):
                    pos.append(((ix - 0.5 * (nx - 1)) * 0.96, 0.48 + iy * 0.94, (iz - 0.5 * (nz - 1)) * 0.96))
                    cols.append((0.28 + 0.45 * u, 0.60 + 0.18 * (1.0 - u), 0.90 - 0.35 * u))
        spec.add_bodies(s_box, 1.0, np.array(pos, np.float32), frictions=0.65, colors=np.array(cols, np.float32))

    elif scenario == "Tower":
        layers = [8, 12, 16][min(scale, 2)]
        s_long = spec.register_box(1.1, 0.28, 0.32)
        pos, orn, cols = [], [], []
        q90 = np.array([0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)], dtype=np.float32)
        qid = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        for iy in range(layers):
            y = 0.29 + iy * 0.57
            u = iy / max(1, layers - 1)
            for k in (-0.72, 0.0, 0.72):
                if iy % 2 == 0:
                    pos.append((0.0, y, k))
                    orn.append(qid)
                else:
                    pos.append((k, y, 0.0))
                    orn.append(q90)
                cols.append((0.86 - 0.30 * u, 0.52 + 0.28 * u, 0.26 + 0.50 * u))
        spec.add_bodies(
            s_long, 1.0, np.array(pos, np.float32), orientations=np.array(orn, np.float32),
            frictions=0.7, colors=np.array(cols, np.float32),
        )

    elif scenario == "Mixed Primitives":
        count = [64, 128, 192][min(scale, 2)]
        s_box = spec.register_box(0.40, 0.40, 0.40)
        s_sph = spec.register_sphere(0.42)
        s_cap = spec.register_capsule(0.28, 0.35)
        verts, idx = _make_icosahedron(0.44)
        s_hull = spec.register_convex_hull(verts, idx)
        hull_meshes[s_hull] = (verts, idx)

        shapes = [s_box, s_sph, s_cap, s_hull]
        palette = [
            (0.26, 0.64, 0.92),
            (0.92, 0.48, 0.24),
            (0.32, 0.80, 0.52),
            (0.76, 0.46, 0.92),
        ]
        for k, sid in enumerate(shapes):
            n_k = count // 4
            ix = np.arange(n_k) % 4
            iz = (np.arange(n_k) // 4) % 4
            iy = np.arange(n_k) // 16
            jitter = rng.uniform(-0.12, 0.12, size=(n_k, 3)).astype(np.float32)
            p = np.stack(
                [
                    (ix - 1.5) * 1.1 + jitter[:, 0],
                    0.7 + (iy * 4 + k) * 0.95 + jitter[:, 1] * 0.3,
                    (iz - 1.5) * 1.1 + jitter[:, 2],
                ],
                axis=1,
            ).astype(np.float32)
            spec.add_bodies(sid, 1.0, p, frictions=0.6, colors=np.array(palette[k], np.float32))

    elif scenario == "Dominoes":
        n_dom = [48, 80, 120][min(scale, 2)]
        s_dom = spec.register_box(0.10, 0.65, 0.35)
        pos, orn, lv, cols = [], [], [], []
        for i in range(n_dom):
            t = i / max(1, n_dom - 1)
            ang = 0.22 * i
            rad = 2.0 + 0.055 * i
            x = rad * math.cos(ang)
            z = rad * math.sin(ang)
            # Tangent heading along spiral
            yaw = -(ang + math.pi * 0.5)
            q = [0.0, math.sin(yaw * 0.5), 0.0, math.cos(yaw * 0.5)]
            pos.append((x, 0.66, z))
            orn.append(q)
            if i == 0:
                tx, tz = -math.sin(ang), math.cos(ang)
                lv.append((tx * 3.8, 0.0, tz * 3.8))
            else:
                lv.append((0.0, 0.0, 0.0))
            cols.append((0.25 + 0.65 * t, 0.72 - 0.32 * t, 0.90 - 0.55 * t))
        spec.add_bodies(
            s_dom, 1.0, np.array(pos, np.float32), orientations=np.array(orn, np.float32),
            lin_vels=np.array(lv, np.float32), frictions=0.65, colors=np.array(cols, np.float32),
        )

    elif scenario == "Convex Pile":
        count = [64, 128, 192][min(scale, 2)]
        verts, idx = _make_icosahedron(0.45)
        s_hull = spec.register_convex_hull(verts, idx)
        hull_meshes[s_hull] = (verts, idx)
        pos, cols = [], []
        for i in range(count):
            ix = i % 4
            iz = (i // 4) % 4
            iy = i // 16
            jx, jz = rng.uniform(-0.14, 0.14, size=2)
            pos.append(((ix - 1.5) * 1.05 + jx, 0.55 + iy * 0.98, (iz - 1.5) * 1.05 + jz))
            u = iy / max(1, count // 16)
            cols.append((0.88 - 0.45 * u, 0.44 + 0.40 * u, 0.34 + 0.56 * u))
        spec.add_bodies(s_hull, 1.0, np.array(pos, np.float32), frictions=0.65, colors=np.array(cols, np.float32))

    else:  # "Box Cloud" (for Broadphase / Ray Query labs)
        count = [128, 256, 512][min(scale, 2)]
        s_box = spec.register_box(0.42, 0.42, 0.42)
        s_sph = spec.register_sphere(0.45)
        n_b = count // 2
        n_s = count - n_b
        spread = 3.2 + 0.008 * count
        p_b = np.stack(
            [
                rng.uniform(-spread, spread, n_b),
                rng.uniform(0.6, spread * 1.6, n_b),
                rng.uniform(-spread, spread, n_b),
            ],
            axis=1,
        ).astype(np.float32)
        p_s = np.stack(
            [
                rng.uniform(-spread, spread, n_s),
                rng.uniform(0.6, spread * 1.6, n_s),
                rng.uniform(-spread, spread, n_s),
            ],
            axis=1,
        ).astype(np.float32)
        spec.add_bodies(s_box, 1.0, p_b, frictions=0.5, colors=np.array([0.30, 0.68, 0.92], np.float32))
        spec.add_bodies(s_sph, 1.0, p_s, frictions=0.5, colors=np.array([0.92, 0.55, 0.28], np.float32))

    return spec.finalize(), hull_meshes


def _register_scene_visuals(
    scene: b4.ExampleScene,
    spec: SceneSpec,
    hull_meshes: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    offset_x: float = 0.0,
    tint: Optional[tuple[float, float, float]] = None,
    add_floor: bool = True,
    floor_color: tuple[float, float, float] = (0.76, 0.80, 0.86),
    floor_half: float = 40.0,
    use_marble: bool = True,
) -> np.ndarray:
    """Register visual shapes & instances matching `spec` in `ExampleScene`.

    Returns int32 array of instance IDs matching `spec` dynamic body order (length = spec.num_dynamic).
    """
    if add_floor:
        marble_tex = scene.register_marble_texture(512) if use_marble else -1
        if marble_tex >= 0:
            tex_scale = max(1.0, (2.0 * floor_half) / 4.0)
            fl = scene.register_textured_box(floor_half, 0.5, floor_half, marble_tex, tex_scale)
            scene.set_shape_material(fl, b4.MaterialType.LAMBERTIAN, 0.25)
            scene.add_instance(fl, b4.Vec3(offset_x, -0.5, 0.0), b4.Quat(), b4.Vec3(*floor_color))
        else:
            fl = scene.register_box(floor_half, 0.5, floor_half)
            scene.set_shape_material(fl, b4.MaterialType.LAMBERTIAN, 0.85)
            scene.add_instance(fl, b4.Vec3(offset_x, -0.5, 0.0), b4.Quat(), b4.Vec3(*floor_color))

    vis_shapes = []
    for idx, s in enumerate(spec.shapes):
        if s.kind == "box":
            hx, hy, hz = s.params["half"]
            vs = scene.register_box(hx, hy, hz)
        elif s.kind == "sphere":
            vs = scene.register_sphere(s.params["radius"])
        elif s.kind == "capsule":
            vs = scene.register_capsule(s.params["radius"], s.params["half_height"], 2)
        elif s.kind == "convex_hull":
            verts, tris = hull_meshes[idx]
            v9, ti = _verts9_from_mesh(verts, tris)
            vs = scene.register_mesh(v9, ti, -1, False)
        elif s.kind == "triangle_mesh":
            v9, ti = _verts9_from_mesh(s.params["vertices"], s.params["indices"])
            vs = scene.register_mesh(v9, ti, -1, True)
        else:
            vs = scene.register_box(0.4, 0.4, 0.4)
        scene.set_shape_material(vs, b4.MaterialType.LAMBERTIAN, 0.35)
        vis_shapes.append(vs)

    inst_ids = np.empty(spec.num_dynamic, dtype=np.int32)
    for i in range(spec.num_dynamic):
        p = spec.positions[i]
        q = spec.orientations[i]
        c = tint if tint is not None else tuple(float(v) for v in spec.colors[i])
        inst_ids[i] = scene.add_instance(
            vis_shapes[int(spec.shape_ids[i])],
            b4.Vec3(float(p[0]) + offset_x, float(p[1]), float(p[2])),
            b4.Quat(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            b4.Vec3(*c),
        )
    return inst_ids


def _sync_visuals(
    scene: b4.ExampleScene,
    inst_ids: np.ndarray,
    spec: SceneSpec,
    pos: np.ndarray,
    orn: np.ndarray,
    offset_x: float = 0.0,
) -> None:
    off = 1 if spec.ground_plane else 0
    dp = np.ascontiguousarray(pos[off : off + spec.num_dynamic], dtype=np.float32)
    if offset_x != 0.0:
        dp = dp.copy()
        dp[:, 0] += offset_x
    dq = np.ascontiguousarray(orn[off : off + spec.num_dynamic], dtype=np.float32)
    scene.set_transforms(inst_ids, dp, dq)


def _draw_contacts(
    scene: b4.ExampleScene,
    pts: np.ndarray,
    nrm: np.ndarray,
    dep: np.ndarray,
    *,
    offset_x: float = 0.0,
    max_draw: int = 400,
    scale: float = 0.35,
) -> None:
    n = min(len(pts), max_draw)
    if n <= 0:
        return
    stride = max(1, len(pts) // max_draw)
    tick = 0.045
    for i in range(0, len(pts), stride):
        p = pts[i]
        nv = nrm[i]
        d = float(dep[i])
        # Deep penetration -> red, grazing -> green/yellow
        pen = min(1.0, max(0.0, -d * 25.0))
        col = b4.Vec3(0.2 + 0.8 * pen, 0.95 - 0.7 * pen, 0.15)
        px, py, pz = float(p[0]) + offset_x, float(p[1]), float(p[2])
        a = b4.Vec3(px, py, pz)
        b = b4.Vec3(px + float(nv[0]) * scale, py + float(nv[1]) * scale, pz + float(nv[2]) * scale)
        scene.draw_line(a, b, col, 2.5)
        scene.draw_line(b4.Vec3(px - tick, py, pz), b4.Vec3(px + tick, py, pz), col, 2.0)
        scene.draw_line(b4.Vec3(px, py, pz - tick), b4.Vec3(px, py, pz + tick), col, 2.0)


# ---------------------------------------------------------------------------
# Engine option builders (dynamically filtered to installed optional packages)
# ---------------------------------------------------------------------------

def _engine_presets() -> list[tuple[str, str, dict]]:
    """Return list of (display_label, kind, kwargs) for all available single & mixed engines."""
    opts: list[tuple[str, str, dict]] = [
        ("Bullet 4 PGS (SAP)", "backend", dict(name="bullet4_pgs", broadphase="sap")),
        ("Bullet 4 PGS (LBVH)", "backend", dict(name="bullet4_pgs", broadphase="lbvh")),
        ("Bullet 4 Primal Newton", "backend", dict(name="bullet4_primal_newton", broadphase="sap")),
    ]
    if has_newton():
        opts.append(("Newton STEEL (Colored)", "backend", dict(name="newton_steel", steel_mode="colored", broadphase="sap")))
        opts.append(("Newton STEEL (Serial)", "backend", dict(name="newton_steel", steel_mode="serial", broadphase="sap")))
    if has_mujoco_warp():
        opts.append(("MuJoCo-Warp (Newton)", "backend", dict(name="mujoco_warp", broadphase="sap")))
    if has_newton():
        opts.append(("Mix: B4 Col -> STEEL", "mixed", dict(collision_engine="bullet4", solver_engine="newton_steel")))
        opts.append(("Mix: NW Col -> B4 PGS", "mixed", dict(collision_engine="newton", solver_engine="bullet4_pgs")))
    return opts


def _instantiate_preset(spec: SceneSpec, kind: str, kwargs: dict):
    if kind == "backend":
        name = kwargs["name"]
        kw = {k: v for k, v in kwargs.items() if k != "name"}
        be = create_backend(name, **kw)
        be.build(spec)
        return be
    return MixedPipeline(spec, **kwargs)


def _draw_pick_tether(scene: b4.ExampleScene, engine, offset_x: float = 0.0) -> None:
    if engine is None or not hasattr(engine, "get_pick_segment"):
        return
    seg = engine.get_pick_segment()
    if seg is None:
        return
    wa, wt = seg
    scene.draw_line(
        b4.Vec3(float(wa[0]) + offset_x, float(wa[1]), float(wa[2])),
        b4.Vec3(float(wt[0]) + offset_x, float(wt[1]), float(wt[2])),
        b4.Vec3(0.2, 0.95, 0.45),
        3.0,
    )


class _SingleEnginePickMixin:
    """Forwards b4_browser right-drag picking to `self._pick_engine()`."""

    def _pick_engine(self):
        return getattr(self, "backend", None) or getattr(self, "pipe", None)

    def on_pick(self, ctx, ro, rd):
        eng = self._pick_engine()
        if eng is None:
            return None
        return eng.start_pick(np.array([ro.x, ro.y, ro.z], np.float32), np.array([rd.x, rd.y, rd.z], np.float32))

    def on_drag(self, ctx, ro, rd, hit_dist):
        eng = self._pick_engine()
        if eng is not None:
            eng.drag_pick(
                np.array([ro.x, ro.y, ro.z], np.float32), np.array([rd.x, rd.y, rd.z], np.float32), float(hit_dist)
            )

    def on_release(self, ctx):
        eng = self._pick_engine()
        if eng is not None:
            eng.stop_pick()


# ---------------------------------------------------------------------------
# 1. Broadphase Lab
# ---------------------------------------------------------------------------

class BroadphaseLabExample(_SingleEnginePickMixin):
    """Fine-grained Broadphase stage lab visualizing live overlapping AABB pairs."""

    def __init__(self):
        self.backend = None
        self.spec: Optional[SceneSpec] = None
        self.inst_ids = None
        self._bp_options = self._build_bp_options()

    @staticmethod
    def _build_bp_options():
        opts = [
            ("Bullet 4 SAP", "bullet4_pgs", dict(broadphase="sap")),
            ("Bullet 4 LBVH", "bullet4_pgs", dict(broadphase="lbvh")),
        ]
        if has_newton():
            opts.append(("Newton SAP", "newton_steel", dict(broadphase="sap")))
            opts.append(("Newton NxN", "newton_steel", dict(broadphase="nxn")))
        if has_mujoco_warp():
            opts.append(("MuJoCo-Warp SAP", "mujoco_warp", dict(broadphase="sap")))
        return opts

    def define_params(self, params):
        labels = [x[0] for x in self._bp_options]
        params.add_combo("Broadphase Engine", labels, 0, True, "GPU broadphase algorithm to inspect")
        params.add_combo("Scene", ["Box Cloud", "Box Stack", "Mixed Primitives"], 0, True, "Test geometry layout")
        params.add_combo("Scale", ["Small", "Medium", "Large"], 0, True, "Body count scale")
        params.add_bool("Draw Pair Lines", True, False, "Draw segments between centroids of overlapping AABB pairs")
        params.add_int("Max Pair Lines", 350, 20, 1200, False, "Maximum overlapping pair lines to render")

    def setup(self, ctx):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        bp_idx = min(ctx.params.get_int("Broadphase Engine", 0), len(self._bp_options) - 1)
        scene_name = ["Box Cloud", "Box Stack", "Mixed Primitives"][ctx.params.get_int("Scene", 0)]
        scale = ctx.params.get_int("Scale", 0)

        self.bp_label, be_name, kw = self._bp_options[bp_idx]
        self.spec, hull_meshes = _build_scene_spec(scene_name, scale)
        self.backend = create_backend(be_name, **kw)
        self.backend.build(self.spec)

        self.inst_ids = _register_scene_visuals(ctx.scene, self.spec, hull_meshes)
        ctx.scene.commit_transforms()
        ctx.scene.set_camera(b4.Vec3(0.0, 2.6, 0.0), 14.0, 36.0, -24.0, 1)
        ctx.scene.set_shadow_map_world_size(24.0)
        ctx.body_count = self.spec.num_bodies

    def step(self, ctx, dt):
        # Step dynamics so objects tumble and broadphase pairs evolve live, then time isolated broadphase()
        self.backend.step(dt)
        t0 = time.perf_counter()
        num_pairs = self.backend.broadphase()
        bp_ms = (time.perf_counter() - t0) * 1e3

        pos, orn = self.backend.get_transforms()
        _sync_visuals(ctx.scene, self.inst_ids, self.spec, pos, orn)
        ctx.scene.commit_transforms()

        if ctx.params.get_bool("Draw Pair Lines", True):
            max_lines = ctx.params.get_int("Max Pair Lines", 350)
            pairs = self.backend.get_pair_debug(max_pairs=max_lines)
            n_pos = len(pos)
            col_dyn = b4.Vec3(0.15, 0.92, 0.95)
            col_gnd = b4.Vec3(0.95, 0.72, 0.18)
            for a_id, b_id in pairs:
                ia, ib = int(a_id), int(b_id)
                if 0 <= ia < n_pos and 0 <= ib < n_pos:
                    if ia == 0 or ib == 0:
                        dyn = ib if ia == 0 else ia
                        p = pos[dyn]
                        ctx.scene.draw_line(
                            b4.Vec3(float(p[0]), float(p[1]), float(p[2])),
                            b4.Vec3(float(p[0]), 0.02, float(p[2])),
                            col_gnd,
                            1.5,
                        )
                    else:
                        pa, pb = pos[ia], pos[ib]
                        ctx.scene.draw_line(
                            b4.Vec3(float(pa[0]), float(pa[1]), float(pa[2])),
                            b4.Vec3(float(pb[0]), float(pb[1]), float(pb[2])),
                            col_dyn,
                            1.8,
                        )

        _draw_pick_tether(ctx.scene, self.backend)
        ctx.contact_count = num_pairs
        ctx.status_text = f"[{self.bp_label}] bodies={self.spec.num_dynamic} | pairs={num_pairs} | bp={bp_ms:.3f}ms"

    def help_text(self):
        return (
            "Broadphase Stage Lab: inspects overlapping AABB pairs across Bullet 4 (SAP/LBVH), "
            "Newton (SAP/NxN), and MuJoCo-Warp. Cyan = body-body pairs, Amber = ground pairs."
        )


# ---------------------------------------------------------------------------
# 2. Narrowphase & Contacts Lab
# ---------------------------------------------------------------------------

class NarrowphaseLabExample(_SingleEnginePickMixin):
    """Fine-grained Narrowphase & Contact Manifold lab with live normal/penetration overlays."""

    def __init__(self):
        self.backend = None
        self.spec: Optional[SceneSpec] = None
        self.inst_ids = None
        self._np_options = self._build_np_options()

    @staticmethod
    def _build_np_options():
        opts = [("Bullet 4 SAT+Clip", "bullet4_pgs", dict(broadphase="sap"))]
        if has_newton():
            opts.append(("Newton NarrowPhase", "newton_steel", dict(broadphase="sap")))
        if has_mujoco_warp():
            opts.append(("MuJoCo-Warp Collision", "mujoco_warp", dict(broadphase="sap")))
        return opts

    def define_params(self, params):
        labels = [x[0] for x in self._np_options]
        params.add_combo("Collision Engine", labels, 0, True, "Narrowphase / contact manifold generator")
        params.add_combo("Scene", ["Box Stack", "Mixed Primitives", "Convex Pile", "Tower"], 0, True, "Contact scenario")
        params.add_bool("Draw Normals", True, False, "Overlay contact points & normal arrows (green=grazing, red=deep)")
        params.add_float("Normal Length", 0.35, 0.1, 1.2, False, "Length of contact normal arrows")

    def setup(self, ctx):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        idx = min(ctx.params.get_int("Collision Engine", 0), len(self._np_options) - 1)
        scene_name = ["Box Stack", "Mixed Primitives", "Convex Pile", "Tower"][ctx.params.get_int("Scene", 0)]
        self.np_label, be_name, kw = self._np_options[idx]

        self.spec, hull_meshes = _build_scene_spec(scene_name, 0)
        self.backend = create_backend(be_name, **kw)
        self.backend.build(self.spec)

        self.inst_ids = _register_scene_visuals(ctx.scene, self.spec, hull_meshes)
        ctx.scene.commit_transforms()
        ctx.scene.set_camera(b4.Vec3(0.0, 2.0, 0.0), 10.5, 38.0, -24.0, 1)
        ctx.scene.set_shadow_map_world_size(18.0)
        ctx.body_count = self.spec.num_bodies

    def step(self, ctx, dt):
        timings = self.backend.step(dt)
        pos, orn = self.backend.get_transforms()
        _sync_visuals(ctx.scene, self.inst_ids, self.spec, pos, orn)
        ctx.scene.commit_transforms()

        pts, nrm, dep = self.backend.get_contact_debug(max_contacts=1024)
        if ctx.params.get_bool("Draw Normals", True):
            _draw_contacts(
                ctx.scene, pts, nrm, dep, max_draw=450, scale=ctx.params.get_float("Normal Length", 0.35)
            )
        _draw_pick_tether(ctx.scene, self.backend)
        max_pen = float(-dep.min()) if len(dep) > 0 else 0.0
        ctx.contact_count = len(pts)
        ctx.status_text = (
            f"[{self.np_label}] contacts={len(pts)} | max_pen={max_pen * 1e3:.2f}mm | "
            f"col={timings.narrowphase_ms:.3f}ms | step={timings.total_ms:.3f}ms"
        )

    def help_text(self):
        return (
            "Narrowphase & Contacts Lab: compare contact manifold count, normal directions, and penetration "
            "depth across Bullet 4 SAT+Clip, Newton NarrowPhase, and MuJoCo-Warp."
        )


# ---------------------------------------------------------------------------
# 3. Ray Query Lab (Batched GPU LiDAR / Heightfield Scanner)
# ---------------------------------------------------------------------------

class RayQueryLabExample(_SingleEnginePickMixin):
    """Batched GPU raycast lab comparing Mrays/s across Bullet 4, Newton, and MuJoCo-Warp."""

    def __init__(self):
        self.backend = None
        self.spec: Optional[SceneSpec] = None
        self.inst_ids = None
        self.sensor_inst = -1
        self._ray_options = self._build_ray_options()

    @staticmethod
    def _build_ray_options():
        opts = [("Bullet 4 GPU Raycast", "bullet4_pgs")]
        if has_newton():
            opts.append(("Newton intersect_ray", "newton_steel"))
        if has_mujoco_warp():
            opts.append(("MuJoCo-Warp rays", "mujoco_warp"))
        return opts

    def define_params(self, params):
        labels = [x[0] for x in self._ray_options]
        params.add_combo("Ray Engine", labels, 0, True, "GPU raycast backend")
        params.add_combo("Ray Count", ["1,024", "4,096", "16,384", "65,536"], 1, True, "Rays cast per frame in batch")
        params.add_combo("Pattern", ["LiDAR Fan (Orbiting)", "Overhead Depth Grid"], 0, False, "Ray emission pattern")
        params.add_bool("Step Physics", True, False, "Simulate falling bodies while raycasting")
        params.add_bool("Draw Sampled Rays", True, False, "Visualize hit rays & surface normals")

    def setup(self, ctx):
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        idx = min(ctx.params.get_int("Ray Engine", 0), len(self._ray_options) - 1)
        self.ray_label, be_name = self._ray_options[idx]
        self.num_rays = [1024, 4096, 16384, 65536][ctx.params.get_int("Ray Count", 1)]

        self.spec, hull_meshes = _build_scene_spec("Mixed Primitives", 1)
        self.backend = create_backend(be_name)
        self.backend.build(self.spec)

        self.inst_ids = _register_scene_visuals(ctx.scene, self.spec, hull_meshes)
        # Small glowing sensor marker
        s_sensor = ctx.scene.register_sphere(0.22)
        ctx.scene.set_shape_material(s_sensor, b4.MaterialType.METAL, 0.1)
        self.sensor_inst = ctx.scene.add_instance(s_sensor, b4.Vec3(0.0, 5.0, 0.0), b4.Quat(), b4.Vec3(1.0, 0.85, 0.15))

        ctx.scene.commit_transforms()
        ctx.scene.set_camera(b4.Vec3(0.0, 2.2, 0.0), 14.5, 40.0, -26.0, 1)
        ctx.scene.set_shadow_map_world_size(22.0)
        ctx.body_count = self.spec.num_bodies

    def _build_rays(self, sim_time: float, pattern: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
        m = self.num_rays
        if pattern == 0:
            # Orbiting 3D LiDAR scanner looking inward at the pile
            ang = sim_time * 0.65
            sx, sy, sz = 6.8 * math.cos(ang), 4.2 + 0.8 * math.sin(sim_time * 1.1), 6.8 * math.sin(ang)
            target = np.array([0.0, 1.8, 0.0], dtype=np.float32)
            origin = np.array([sx, sy, sz], dtype=np.float32)
            fwd = target - origin
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            up_cam = np.cross(right, fwd)

            side = int(math.sqrt(m))
            u = np.linspace(-0.62, 0.62, side, dtype=np.float32)
            v = np.linspace(-0.42, 0.42, m // side, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            dirs = (
                fwd[None, :]
                + uu.ravel()[:, None] * right[None, :]
                + vv.ravel()[:, None] * up_cam[None, :]
            ).astype(np.float32)
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
            origs = np.broadcast_to(origin[None, :], dirs.shape).copy()
            return origs, dirs, (sx, sy, sz)

        # Overhead depth camera / heightfield scan
        side = int(math.sqrt(m))
        xs = np.linspace(-4.5, 4.5, side, dtype=np.float32)
        zs = np.linspace(-4.5, 4.5, m // side, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs)
        origs = np.stack([xx.ravel(), np.full(xx.size, 10.0, np.float32), zz.ravel()], axis=1)
        dirs = np.tile(np.array([0.0, -1.0, 0.0], np.float32), (len(origs), 1))
        return origs, dirs, (0.0, 10.0, 0.0)

    def step(self, ctx, dt):
        if ctx.params.get_bool("Step Physics", True):
            self.backend.step(dt)
        pos, orn = self.backend.get_transforms()
        _sync_visuals(ctx.scene, self.inst_ids, self.spec, pos, orn)

        pattern = ctx.params.get_int("Pattern", 0)
        origs, dirs, spos = self._build_rays(ctx.sim_time, pattern)
        ctx.scene.set_transform(self.sensor_inst, b4.Vec3(*spos), b4.Quat())
        ctx.scene.commit_transforms()

        t0 = time.perf_counter()
        dist, nrm, hit_id = self.backend.raycast_batch(origs, dirs, max_dist=30.0)
        ray_ms = (time.perf_counter() - t0) * 1e3

        hits = int(np.sum(hit_id >= 0))
        mrays_s = (len(origs) / max(ray_ms * 1e-3, 1e-6)) / 1e6

        if ctx.params.get_bool("Draw Sampled Rays", True):
            stride = max(1, len(origs) // 160)
            col_hit = b4.Vec3(0.15, 0.90, 0.95)
            col_nrm = b4.Vec3(1.0, 0.92, 0.20)
            col_miss = b4.Vec3(0.32, 0.34, 0.38)
            for i in range(0, len(origs), stride):
                o = origs[i]
                d = dirs[i]
                oa = b4.Vec3(float(o[0]), float(o[1]), float(o[2]))
                if hit_id[i] >= 0:
                    hp = o + d * float(dist[i])
                    hb = b4.Vec3(float(hp[0]), float(hp[1]), float(hp[2]))
                    ctx.scene.draw_line(oa, hb, col_hit, 1.5)
                    nv = nrm[i]
                    nb = b4.Vec3(float(hp[0] + nv[0] * 0.35), float(hp[1] + nv[1] * 0.35), float(hp[2] + nv[2] * 0.35))
                    ctx.scene.draw_line(hb, nb, col_nrm, 2.5)
                else:
                    ep = o + d * 12.0
                    ctx.scene.draw_line(oa, b4.Vec3(float(ep[0]), float(ep[1]), float(ep[2])), col_miss, 1.0)

        _draw_pick_tether(ctx.scene, self.backend)
        ctx.contact_count = hits
        ctx.status_text = (
            f"{self.ray_label}: {ray_ms:.3f}ms ({mrays_s:.1f} Mrays/s)\n"
            f"rays={len(origs):,} | hits={hits:,}"
        )

    def help_text(self):
        return (
            "Ray Query Lab: casts up to 65k batched GPU rays per frame from an orbiting LiDAR fan or overhead "
            "depth grid across Bullet 4, Newton intersect_ray, and MuJoCo-Warp rays."
        )


# ---------------------------------------------------------------------------
# 4. Mixed Pipeline Lab (Zero-Copy GPU Collision + Solver Mixing)
# ---------------------------------------------------------------------------

class MixedPipelineLabExample(_SingleEnginePickMixin):
    """Mix any Collision Engine with any Solver Engine directly on GPU via zero-copy Warp bridge kernels."""

    def __init__(self):
        self.pipe: Optional[MixedPipeline] = None
        self.spec: Optional[SceneSpec] = None
        self.inst_ids = None
        self._col_opts = self._build_col_options()
        self._sol_opts = self._build_sol_options()

    @staticmethod
    def _build_col_options():
        opts = [
            ("Bullet 4 SAT+Clip (SAP)", "bullet4", "sap"),
            ("Bullet 4 SAT+Clip (LBVH)", "bullet4", "lbvh"),
        ]
        if has_newton():
            opts.append(("Newton Collision (SAP)", "newton", "sap"))
            opts.append(("Newton Collision (NxN)", "newton", "nxn"))
        return opts

    @staticmethod
    def _build_sol_options():
        opts = [
            ("Bullet 4 PGS", "bullet4_pgs", "colored"),
            ("Bullet 4 Primal Newton", "bullet4_primal_newton", "colored"),
        ]
        if has_newton():
            opts.append(("Newton STEEL (Colored)", "newton_steel", "colored"))
            opts.append(("Newton STEEL (Serial)", "newton_steel", "serial"))
        if has_mujoco_warp():
            opts.append(("MuJoCo-Warp (Native)", "mujoco_warp", "colored"))
        return opts

    def define_params(self, params):
        col_labels = [x[0] for x in self._col_opts]
        sol_labels = [x[0] for x in self._sol_opts]
        # Default to cross-engine GPU mix (Bullet 4 Collision -> Newton STEEL) when Newton is available!
        default_sol = 2 if has_newton() else 0
        params.add_combo("Collision Engine", col_labels, 0, True, "Broadphase + Narrowphase engine")
        params.add_combo("Solver Engine", sol_labels, default_sol, True, "Constraint solver engine (zero-copy GPU bridge)")
        params.add_combo("Scene", ["Box Stack", "Tower", "Mixed Primitives", "Dominoes"], 0, True, "Robotics benchmark scene")
        params.add_bool("Draw Contacts", True, False, "Visualize contact points & normals passed across the GPU bridge")

    def setup(self, ctx):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        c_idx = min(ctx.params.get_int("Collision Engine", 0), len(self._col_opts) - 1)
        s_idx = min(ctx.params.get_int("Solver Engine", 0), len(self._sol_opts) - 1)
        scene_name = ["Box Stack", "Tower", "Mixed Primitives", "Dominoes"][ctx.params.get_int("Scene", 0)]

        self.col_label, col_eng, col_bp = self._col_opts[c_idx]
        self.sol_label, sol_eng, steel_mode = self._sol_opts[s_idx]

        self.spec, hull_meshes = _build_scene_spec(scene_name, 0)
        self.pipe = MixedPipeline(
            self.spec,
            collision_engine=col_eng,
            solver_engine=sol_eng,
            b4_broadphase=col_bp if col_eng == "bullet4" else "sap",
            newton_broadphase=col_bp if col_eng == "newton" else "sap",
            steel_mode=steel_mode,
        )

        self.inst_ids = _register_scene_visuals(ctx.scene, self.spec, hull_meshes)
        ctx.scene.commit_transforms()
        ctx.scene.set_camera(b4.Vec3(0.0, 2.2, 0.0), 11.5, 38.0, -24.0, 1)
        ctx.scene.set_shadow_map_world_size(20.0)
        ctx.body_count = self.spec.num_bodies

    def step(self, ctx, dt):
        t = self.pipe.step(dt)
        pos, orn = self.pipe.get_transforms()
        _sync_visuals(ctx.scene, self.inst_ids, self.spec, pos, orn)
        ctx.scene.commit_transforms()

        if ctx.params.get_bool("Draw Contacts", True):
            pts, nrm, dep = self.pipe.get_contact_debug(max_contacts=600)
            _draw_contacts(ctx.scene, pts, nrm, dep, max_draw=320, scale=0.32)

        _draw_pick_tether(ctx.scene, self.pipe)
        ctx.contact_count = t.num_contacts
        mix_tag = "GPU-MIX" if t.bridge_ms > 0.0 else "NATIVE"
        ctx.status_text = (
            f"{mix_tag}: col={t.narrowphase_ms:.2f}ms br={t.bridge_ms:.2f}ms sol={t.solve_ms:.2f}ms\n"
            f"total={t.total_ms:.2f}ms | contacts={t.num_contacts}"
        )

    def help_text(self):
        return (
            "Mixed Pipeline Lab: mix Bullet 4 Collision with Newton STEEL Solver (or Newton Collision with "
            "Bullet 4 PGS / Primal Newton) directly on GPU using zero-copy Warp bridge kernels."
        )


# ---------------------------------------------------------------------------
# 5. Side-by-Side Engine Comparison (PEEL-style)
# ---------------------------------------------------------------------------

class SideBySideCompareExample:
    """Simultaneously runs Engine A and Engine B on the exact same SceneSpec for side-by-side comparison."""

    def __init__(self):
        self.engine_a = None
        self.engine_b = None
        self.spec: Optional[SceneSpec] = None
        self.inst_a = None
        self.inst_b = None
        self._presets = _engine_presets()
        self._ema_a = 0.0
        self._ema_b = 0.0
        self._picked_side = None  # "a" or "b"

    def define_params(self, params):
        labels = [p[0] for p in self._presets]
        default_b = 3 if has_newton() else (1 if len(labels) > 1 else 0)
        params.add_combo("Engine A (Blue / Left)", labels, 0, True, "First physics engine (rendered in cool blue)")
        params.add_combo("Engine B (Orange / Right)", labels, default_b, True, "Second physics engine (rendered in warm orange)")
        params.add_combo("Scenario", ["Box Stack", "Tower", "Mixed Primitives", "Dominoes", "Convex Pile"], 0, True, "Identical initial scene")
        params.add_combo("Layout", ["Side-by-Side", "Overlay (Diff)"], 0, True, "Split pads or superimposed diff view")
        params.add_combo("Scale", ["Small", "Medium"], 0, True, "Scene complexity")
        params.add_bool("Draw Contacts", False, False, "Overlay contact normals on both engines")

    def setup(self, ctx):
        if self.engine_a is not None:
            self.engine_a.close()
            self.engine_a = None
        if self.engine_b is not None:
            self.engine_b.close()
            self.engine_b = None

        ia = min(ctx.params.get_int("Engine A (Blue / Left)", 0), len(self._presets) - 1)
        ib = min(ctx.params.get_int("Engine B (Orange / Right)", 0), len(self._presets) - 1)
        scenario = ["Box Stack", "Tower", "Mixed Primitives", "Dominoes", "Convex Pile"][ctx.params.get_int("Scenario", 0)]
        layout = ctx.params.get_int("Layout", 0)
        scale = ctx.params.get_int("Scale", 0)

        self.label_a, kind_a, kw_a = self._presets[ia]
        self.label_b, kind_b, kw_b = self._presets[ib]
        self.offset_x = 0.0 if layout == 1 else (7.0 if scenario == "Dominoes" else 4.2)

        self.spec, hull_meshes = _build_scene_spec(scenario, scale)
        self.engine_a = _instantiate_preset(self.spec, kind_a, kw_a)
        self.engine_b = _instantiate_preset(self.spec, kind_b, kw_b)
        self._ema_a = 0.0
        self._ema_b = 0.0
        self._picked_side = None  # "a" or "b"

        if layout == 0:
            # Shared Microduck light-blue marble floor under both engines
            ctx.scene.add_marble_floor(45.0, 4.0, 0.5, 1)
            self.inst_a = _register_scene_visuals(
                ctx.scene, self.spec, hull_meshes,
                offset_x=-self.offset_x, tint=(0.20, 0.54, 0.90),
                add_floor=False,
            )
            self.inst_b = _register_scene_visuals(
                ctx.scene, self.spec, hull_meshes,
                offset_x=+self.offset_x, tint=(0.94, 0.46, 0.18),
                add_floor=False,
            )
        else:
            ctx.scene.add_marble_floor(45.0, 4.0, 0.5, 1)
            self.inst_a = _register_scene_visuals(
                ctx.scene, self.spec, hull_meshes,
                offset_x=0.0, tint=(0.20, 0.54, 0.90),
                add_floor=False,
            )
            self.inst_b = _register_scene_visuals(
                ctx.scene, self.spec, hull_meshes,
                offset_x=0.0, tint=(0.94, 0.46, 0.18),
                add_floor=False,
            )

        ctx.scene.commit_transforms()
        cam_dist = 18.0 if layout == 0 else 12.0
        if scenario == "Dominoes":
            cam_dist *= 1.35
        ctx.scene.set_camera(b4.Vec3(0.0, 2.2, 0.0), cam_dist, 192.0 if layout == 0 else 38.0, -24.0, 1)
        ctx.scene.set_shadow_map_world_size(28.0 if layout == 0 else 18.0)
        ctx.body_count = self.spec.num_dynamic * 2

    def step(self, ctx, dt):
        ta = self.engine_a.step(dt)
        tb = self.engine_b.step(dt)
        self._ema_a = ta.total_ms if self._ema_a == 0.0 else 0.85 * self._ema_a + 0.15 * ta.total_ms
        self._ema_b = tb.total_ms if self._ema_b == 0.0 else 0.85 * self._ema_b + 0.15 * tb.total_ms

        pos_a, orn_a = self.engine_a.get_transforms()
        pos_b, orn_b = self.engine_b.get_transforms()
        _sync_visuals(ctx.scene, self.inst_a, self.spec, pos_a, orn_a, offset_x=-self.offset_x)
        _sync_visuals(ctx.scene, self.inst_b, self.spec, pos_b, orn_b, offset_x=+self.offset_x)
        ctx.scene.commit_transforms()

        if ctx.params.get_bool("Draw Contacts", False):
            pa, na, da = self.engine_a.get_contact_debug(max_contacts=300)
            pb, nb, db = self.engine_b.get_contact_debug(max_contacts=300)
            _draw_contacts(ctx.scene, pa, na, da, offset_x=-self.offset_x, max_draw=180, scale=0.30)
            _draw_contacts(ctx.scene, pb, nb, db, offset_x=+self.offset_x, max_draw=180, scale=0.30)

        _draw_pick_tether(ctx.scene, self.engine_a, offset_x=-self.offset_x)
        _draw_pick_tether(ctx.scene, self.engine_b, offset_x=+self.offset_x)
        off = 1 if self.spec.ground_plane else 0
        diff = np.linalg.norm(pos_a[off:] - pos_b[off:], axis=1)
        mean_diff = float(np.mean(diff)) if len(diff) > 0 else 0.0
        max_diff = float(np.max(diff)) if len(diff) > 0 else 0.0
        ctx.contact_count = ta.num_contacts + tb.num_contacts
        ctx.status_text = (
            f"A(Blue): {self._ema_a:.2f}ms | B(Orange): {self._ema_b:.2f}ms\n"
            f"pos_diff mean={mean_diff:.3f}m | max={max_diff:.3f}m"
        )

    def on_pick(self, ctx, ro, rd):
        self.on_release(ctx)
        rd_v = np.array([rd.x, rd.y, rd.z], dtype=np.float32)
        ro_a = np.array([ro.x + self.offset_x, ro.y, ro.z], dtype=np.float32)
        ro_b = np.array([ro.x - self.offset_x, ro.y, ro.z], dtype=np.float32)
        da = self.engine_a.start_pick(ro_a, rd_v) if self.engine_a is not None else None
        db = self.engine_b.start_pick(ro_b, rd_v) if self.engine_b is not None else None
        if da is None and db is None:
            return None
        if da is not None and (db is None or da <= db):
            if db is not None:
                self.engine_b.stop_pick()
            self._picked_side = "a"
            return float(da)
        if da is not None:
            self.engine_a.stop_pick()
        self._picked_side = "b"
        return float(db)

    def on_drag(self, ctx, ro, rd, hit_dist):
        rd_v = np.array([rd.x, rd.y, rd.z], dtype=np.float32)
        if self._picked_side == "a" and self.engine_a is not None:
            self.engine_a.drag_pick(np.array([ro.x + self.offset_x, ro.y, ro.z], np.float32), rd_v, float(hit_dist))
        elif self._picked_side == "b" and self.engine_b is not None:
            self.engine_b.drag_pick(np.array([ro.x - self.offset_x, ro.y, ro.z], np.float32), rd_v, float(hit_dist))

    def on_release(self, ctx):
        if self.engine_a is not None:
            self.engine_a.stop_pick()
        if self.engine_b is not None:
            self.engine_b.stop_pick()
        self._picked_side = None

    def help_text(self):
        return (
            "PEEL-style Side-by-Side Comparison: runs two GPU physics engines simultaneously on the exact same "
            "SceneSpec (Blue = Engine A, Orange = Engine B), measuring step time and trajectory drift live."
        )


class PhysicsBackendsPlugin:
    """Optional BrowserPlugin registering Newton STEEL, MuJoCo-Warp, Stage Labs, and PEEL Side-by-Side Comparison."""

    name = "Physics Backends (STEEL / MuJoCo-Warp)"
    description = "Multi-engine GPU physics stage labs, zero-copy GPU bridge, and side-by-side comparison."

    def on_register(self, browser: b4.ExampleBrowser) -> None:
        register_comparison_examples(browser)

    def status_text(self) -> str:
        backends = ", ".join(available_backends())
        bridge = "GPU zero-copy (Warp)" if has_newton() else "Bullet 4 only"
        return f"Backends: {backends}\nBridge: {bridge}"


def register_comparison_examples(browser: b4.ExampleBrowser) -> None:
    """Register optional Physics Stage Labs and Side-by-Side Comparison examples into `browser`."""
    avail = ", ".join(available_backends())
    browser.add_example(
        "Physics Stage Labs",
        "Mixed Pipeline Lab (GPU Bridge)",
        f"Mix Bullet 4 / Newton Collision & Solvers directly on GPU ({avail})",
        MixedPipelineLabExample,
    )
    browser.add_example(
        "Physics Stage Labs",
        "Broadphase Lab",
        "Compare GPU Broadphase (Bullet 4 SAP/LBVH, Newton SAP/NxN, MuJoCo-Warp) with live pair overlays",
        BroadphaseLabExample,
    )
    browser.add_example(
        "Physics Stage Labs",
        "Narrowphase & Contacts Lab",
        "Inspect contact manifolds, normals, and penetration across Bullet 4, Newton, and MuJoCo-Warp",
        NarrowphaseLabExample,
    )
    browser.add_example(
        "Physics Stage Labs",
        "Ray Query Lab (GPU Batch)",
        "Benchmark & visualize batched GPU raycasts (up to 65k rays/frame) across engines",
        RayQueryLabExample,
    )
    browser.add_example(
        "Engine Comparison (PEEL)",
        "Side-by-Side Comparison",
        "Run two GPU physics engines simultaneously on identical scenes (Side-by-Side or Overlay Diff)",
        SideBySideCompareExample,
    )
