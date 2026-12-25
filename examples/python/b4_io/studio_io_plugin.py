"""Metamorphysics Studio File I/O Plugin — Open / Import / Save / Export (.b4, MuJoCo .xml, URDF, LeRobot v3).

Wires into Bullet 4's Studio Browser (`File -> Open / Import...` and `File -> Save / Export As...`):
  - Open `.b4`                  -> physics-free mmap Dump / Replay Viewer (C++ zero-physics)
  - Open MuJoCo `.xml` / URL    -> live MuJoCo / MuJoCo-Warp / Newton STEEL articulated viewer on Microduck marble floor
  - Open `.urdf`                -> live Bullet 4 / Newton STEEL / MuJoCo-Warp multi-body viewer
  - Save / Export As            -> `.b4` snapshot, `.b4` 120-frame episode replay, MuJoCo `.xml`, `.urdf`, or LeRobot v3.0
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

import b4_browser as b4

from .importers import (
    _mat3_to_quat_xyzw,
    export_mujoco_xml,
    export_urdf,
    extract_mujoco_scene_dict,
    import_urdf,
    resolve_source_path,
)
from .lerobot_export import export_lerobot_v3
from .scene_io import save_b4


def _verts9_from_tris(verts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tris = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    out = np.zeros((len(tris) * 3, 9), dtype=np.float32)
    out[0::3, 0:3] = v0
    out[1::3, 0:3] = v1
    out[2::3, 0:3] = v2
    out[:, 3] = 1.0
    out[0::3, 4:7] = nrm
    out[1::3, 4:7] = nrm
    out[2::3, 4:7] = nrm
    return out, np.arange(len(out), dtype=np.int32)


def _register_shapes_and_instances(scene: b4.ExampleScene, sc: dict[str, Any]) -> np.ndarray:
    """Register textures, PBR materials, shapes, and instances from a canonical scene dict onto ExampleScene."""
    if sc.get("marble_floor", True):
        scene.add_marble_floor(40.0, 4.0, 0.5, int(sc.get("up_axis", 1)))

    gpu_tex: list[int] = []
    for t in sc.get("textures", []):
        tid = -1
        if t.get("codec") == "marble":
            tid = scene.register_marble_texture(int(t.get("width", 512)))
        elif t.get("pixels") is not None and int(t.get("width", 0)) > 0 and int(t.get("height", 0)) > 0:
            w, h, ch = int(t["width"]), int(t["height"]), int(t.get("channels", 3))
            arr = np.asarray(t["pixels"], dtype=np.uint8).reshape(h, w, ch)
            if ch == 4:
                arr = np.ascontiguousarray(arr[:, :, :3])
            tid = scene.register_texture(arr, bool(t.get("flip_y", False)))
        gpu_tex.append(tid)

    mats = sc.get("materials", [])
    vis_shapes = []
    for s in sc["shapes"]:
        mi = int(s.get("material_index", -1))
        mat = mats[mi] if 0 <= mi < len(mats) else None
        tid = gpu_tex[int(mat["texture_index"])] if (mat and 0 <= int(mat.get("texture_index", -1)) < len(gpu_tex)) else -1
        tscale = float(mat.get("texture_scale", 1.0)) if mat else 1.0

        kind = s["kind"]
        if kind == "box":
            vs = scene.register_textured_box(*s["half"], tid, tscale) if tid >= 0 else scene.register_box(*s["half"])
        elif kind == "sphere":
            vs = scene.register_sphere(s["radius"])
        elif kind == "capsule":
            vs = scene.register_capsule(s["radius"], s["half_height"], int(s.get("up_axis", 2)))
        elif kind == "cylinder":
            vs = scene.register_cylinder(s["radius"], s["half_height"], int(s.get("up_axis", 2)))
        elif kind in ("convex_hull", "triangle_mesh") and s.get("vertices") is not None and s.get("indices") is not None:
            v9, idx = _verts9_from_tris(np.asarray(s["vertices"], np.float32), np.asarray(s["indices"], np.int32))
            if s.get("uvs") is not None:
                uvs = np.asarray(s["uvs"], np.float32).reshape(-1, 2)
                tris = np.asarray(s["indices"], np.int32).reshape(-1, 3)
                if len(uvs) >= int(tris.max()) + 1:
                    v9[0::3, 7:9] = uvs[tris[:, 0]] * tscale
                    v9[1::3, 7:9] = uvs[tris[:, 1]] * tscale
                    v9[2::3, 7:9] = uvs[tris[:, 2]] * tscale
            vs = scene.register_mesh(v9, idx, tid, bool(s.get("double_sided", False)))
        else:
            vs = scene.register_box(0.25, 0.25, 0.25)

        mtype = b4.MaterialType.METAL if (mat and (mat.get("kind") == "metal" or float(mat.get("metallic", 0.0)) > 0.5)) else b4.MaterialType.LAMBERTIAN
        rough = float(mat.get("roughness", 0.30)) if mat else 0.30
        scene.set_shape_material(vs, mtype, rough)
        vis_shapes.append(vs)

    pos = np.asarray(sc["positions"], np.float32).reshape(-1, 3)
    orn = np.asarray(sc["orientations"], np.float32).reshape(-1, 4)
    sids = np.asarray(sc["shape_ids"], np.int32)
    cols = np.asarray(sc["colors"], np.float32).reshape(-1, 3)
    inst_ids = np.empty(len(pos), dtype=np.int32)
    for i in range(len(pos)):
        p, q, c = pos[i], orn[i], cols[i]
        inst_ids[i] = scene.add_instance(
            vis_shapes[int(sids[i])],
            b4.Vec3(float(p[0]), float(p[1]), float(p[2])),
            b4.Quat(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            b4.Vec3(float(c[0]), float(c[1]), float(c[2])),
        )
    return inst_ids


class MjcfLiveExample:
    """Simulates any imported MuJoCo XML (.xml / github:...xml) live inside Metamorphysics Studio."""

    def __init__(self, xml_path: Path, plugin: "StudioFileIOPlugin"):
        self.xml_path = xml_path
        self.plugin = plugin
        self.mjm = None
        self.mjd = None
        self.mjw_m = None
        self.mjw_d = None
        self.use_warp = False
        self.scene_dict: Optional[dict[str, Any]] = None
        self.inst_ids: Optional[np.ndarray] = None
        self.geom_indices: list[int] = []
        self._recorded_frames: list[dict[str, Any]] = []

    def define_params(self, params):
        engines = ["MuJoCo CPU (Exact)"]
        try:
            import mujoco_warp  # noqa: F401

            engines.append("MuJoCo-Warp (GPU)")
        except Exception:
            pass
        params.add_combo("Sim Engine", engines, 0, True, "Run imported MJCF on MuJoCo CPU or MuJoCo-Warp GPU")
        params.add_bool("Draw Contacts", False, False, "Overlay live MuJoCo contact normals")
        params.add_button("Record 120f -> .b4", "Record 120 frames to <model>_replay.b4")

    def setup(self, ctx):
        import mujoco

        self.plugin.active_example = self
        self._recorded_frames.clear()
        self.mjm = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        mujoco.mj_forward(self.mjm, self.mjd)

        self.use_warp = ctx.params.get_int("Sim Engine", 0) == 1
        self.mjw_m = None
        self.mjw_d = None
        if self.use_warp:
            try:
                import mujoco_warp as mjw
                import warp as wp

                with wp.ScopedDevice("cuda:0"):
                    self.mjw_m = mjw.put_model(self.mjm)
                    if hasattr(self.mjw_m.opt, "warn_overflow"):
                        self.mjw_m.opt.warn_overflow = 0
                    self.mjw_d = mjw.put_data(self.mjm, self.mjd, nworld=1)
            except Exception as exc:
                self.use_warp = False
                ctx.status_text = f"MuJoCo-Warp fallback to CPU: {exc}"

        self.scene_dict = extract_mujoco_scene_dict(self.mjm, self.mjd, name=self.xml_path.stem)
        self.geom_indices = self.scene_dict["geom_indices"]
        self.inst_ids = _register_shapes_and_instances(ctx.scene, self.scene_dict)
        ctx.scene.commit_transforms()

        # Frame camera cleanly around the imported model's bounding box
        pos = self.scene_dict["positions"]
        if len(pos) > 0:
            center = np.mean(pos, axis=0)
            span = max(1.2, float(np.max(np.linalg.norm(pos - center[None, :], axis=1))) * 2.4)
        else:
            center = np.array([0.0, 0.0, 1.0], np.float32)
            span = 4.0
        ctx.scene.set_camera(b4.Vec3(float(center[0]), float(center[1]), float(center[2])), span * 1.4, 38.0, -22.0, 2)
        ctx.scene.set_light_position(b4.Vec3(12.0, -14.0, 26.0))
        ctx.scene.set_shadow_map_world_size(max(6.0, span * 3.0))
        ctx.body_count = int(self.mjm.nbody)

    def _current_geom_poses(self) -> tuple[np.ndarray, np.ndarray]:
        if self.use_warp and self.mjw_d is not None:
            gpos = self.mjw_d.geom_xpos.numpy()[0]
            gmat = self.mjw_d.geom_xmat.numpy()[0]
        else:
            gpos = self.mjd.geom_xpos
            gmat = self.mjd.geom_xmat
        n = len(self.geom_indices)
        pos = np.empty((n, 3), dtype=np.float32)
        orn = np.empty((n, 4), dtype=np.float32)
        for i, g in enumerate(self.geom_indices):
            pos[i] = gpos[g]
            orn[i] = _mat3_to_quat_xyzw(gmat[g].reshape(3, 3))
        return pos, orn

    def _step_once(self, dt: float) -> float:
        import mujoco

        t0 = time.perf_counter()
        n_sub = max(1, int(round(dt / max(float(self.mjm.opt.timestep), 1e-4))))
        if self.use_warp and self.mjw_d is not None:
            import mujoco_warp as mjw
            import warp as wp

            with wp.ScopedDevice("cuda:0"):
                for _ in range(n_sub):
                    mjw.step(self.mjw_m, self.mjw_d)
                wp.synchronize()
        else:
            for _ in range(n_sub):
                mujoco.mj_step(self.mjm, self.mjd)
        return (time.perf_counter() - t0) * 1e3

    def step(self, ctx, dt):
        ms = self._step_once(dt)
        pos, orn = self._current_geom_poses()
        ctx.scene.set_transforms(self.inst_ids, pos, orn)
        ctx.scene.commit_transforms()

        ncon = 0
        if not self.use_warp and self.mjd is not None:
            ncon = int(self.mjd.ncon)
            if ncon > 0 and ctx.params.get_bool("Draw Contacts", False):
                for i in range(min(ncon, 300)):
                    c = self.mjd.contact[i]
                    p = c.pos
                    nv = c.frame[:3]
                    ctx.scene.draw_line(
                        b4.Vec3(float(p[0]), float(p[1]), float(p[2])),
                        b4.Vec3(float(p[0] + nv[0] * 0.25), float(p[1] + nv[1] * 0.25), float(p[2] + nv[2] * 0.25)),
                        b4.Vec3(0.15, 0.92, 0.25),
                        2.5,
                    )
        elif self.use_warp and self.mjw_d is not None:
            ncon = int(self.mjw_d.nacon.numpy()[0])

        if ctx.params.consume_button("Record 120f -> .b4"):
            out_path = Path(f"{self.xml_path.stem}_replay.b4")
            msg = self.export_to(str(out_path), "b4_replay")
            ctx.status_text = msg
            return

        ctx.contact_count = ncon
        eng = "MuJoCo-Warp GPU" if self.use_warp else "MuJoCo CPU"
        ctx.status_text = f"MJCF [{eng}]: {self.xml_path.name}\nstep={ms:.2f}ms | bodies={self.mjm.nbody} | joints={self.mjm.njnt}"

    def export_to(self, path: str, fmt: str) -> str:
        """Save/export the current imported MJCF scene to .b4 snapshot, .b4 replay, .xml, .urdf, or LeRobot v3."""
        pos, orn = self._current_geom_poses()
        sc = dict(self.scene_dict)
        sc["positions"] = pos
        sc["orientations"] = orn

        if fmt == "mujoco_xml":
            export_mujoco_xml(path, sc)
            return f"Exported MuJoCo XML: {path}"
        if fmt == "urdf":
            export_urdf(path, sc)
            return f"Exported URDF: {path}"
        if fmt == "b4_snapshot":
            save_b4(
                path,
                name=sc["name"],
                description=f"Snapshot of {self.xml_path.name}",
                source_engine="mujoco_warp" if self.use_warp else "mujoco",
                up_axis=2,
                gravity=sc["gravity"],
                marble_floor=True,
                textures=sc.get("textures"),
                materials=sc.get("materials"),
                lights=sc.get("lights"),
                sky=sc.get("sky"),
                shapes=sc["shapes"],
                positions=pos,
                orientations=orn,
                masses=sc["masses"],
                shape_ids=sc["shape_ids"],
                frictions=sc["frictions"],
                colors=sc["colors"],
                embed_dna=True,
            )
            return f"Saved .b4 snapshot: {path}"

        # b4_replay or lerobot_v3: record 120 live frames
        frames = []
        dt = 1.0 / 60.0
        for k in range(120):
            self._step_once(dt)
            fp, fq = self._current_geom_poses()
            if not self.use_warp:
                obs = np.concatenate([self.mjd.qpos.astype(np.float32), self.mjd.qvel.astype(np.float32)])
                act = self.mjd.ctrl.astype(np.float32) if self.mjm.nu > 0 else np.zeros(1, np.float32)
            else:
                obs = np.concatenate([fp.ravel(), fq.ravel()]).astype(np.float32)
                act = np.zeros(max(1, self.mjm.nu), np.float32)
            frames.append(
                {
                    "sim_time": (k + 1) * dt,
                    "step_index": k + 1,
                    "positions": fp,
                    "orientations": fq,
                    "obs_state": obs,
                    "action": act,
                    "reward": 0.0,
                }
            )
        b4_target = Path(path) if fmt == "b4_replay" else (Path(path) / "_tmp_ep.b4")
        save_b4(
            b4_target,
            name=sc["name"],
            description=f"120-frame episode from {self.xml_path.name}",
            source_engine="mujoco_warp" if self.use_warp else "mujoco",
            up_axis=2,
            gravity=sc["gravity"],
            marble_floor=True,
            shapes=sc["shapes"],
            positions=sc["positions"],
            orientations=sc["orientations"],
            masses=sc["masses"],
            shape_ids=sc["shape_ids"],
            frictions=sc["frictions"],
            colors=sc["colors"],
            frames=frames,
            fps=60.0,
            task_description=f"Simulated {self.xml_path.stem}",
            robot_type=self.xml_path.stem,
            embed_dna=True,
        )
        if fmt == "lerobot_v3":
            ds = export_lerobot_v3([b4_target], path, dataset_name=self.xml_path.stem)
            b4_target.unlink(missing_ok=True)
            return f"Exported LeRobot v3 dataset: {ds}"
        return f"Saved 120-frame .b4 replay: {b4_target}"

    def help_text(self):
        return f"Imported MuJoCo XML ({self.xml_path.name}). Use File -> Save / Export As to dump .b4 / LeRobot v3."


class UrdfLiveExample:
    """Simulates any imported URDF (.urdf) multi-body scene in Bullet 4, Newton STEEL, or MuJoCo-Warp."""

    def __init__(self, urdf_path: Path, plugin: "StudioFileIOPlugin"):
        self.urdf_path = urdf_path
        self.plugin = plugin
        self.backend = None
        self.spec = None
        self.scene_dict: Optional[dict[str, Any]] = None
        self.inst_ids: Optional[np.ndarray] = None

    def define_params(self, params):
        from backends import available_backends

        self._avail = available_backends()
        params.add_combo("Physics Engine", self._avail, 0, True, "Simulate imported URDF bodies in chosen GPU engine")

    def setup(self, ctx):
        from backends import create_backend
        from backends.protocol import SceneSpec

        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.plugin.active_example = self

        _, sc = import_urdf(str(self.urdf_path))
        self.scene_dict = sc
        spec = SceneSpec(up_axis=2, gravity=(0.0, 0.0, -9.81), ground_plane=True, ground_friction=0.65)
        for s in sc["shapes"]:
            if s["kind"] == "box":
                spec.register_box(*s["half"])
            elif s["kind"] == "sphere":
                spec.register_sphere(s["radius"])
            elif s["kind"] in ("capsule", "cylinder"):
                spec.register_capsule(s["radius"], s["half_height"])
            elif s["kind"] == "triangle_mesh":
                spec.register_convex_hull(s["vertices"], s["indices"])
            else:
                spec.register_box(0.2, 0.2, 0.2)
        if len(sc["positions"]) > 0:
            spec.add_bodies(
                sc["shape_ids"],
                sc["masses"],
                sc["positions"],
                orientations=sc["orientations"],
                frictions=sc["frictions"],
                colors=sc["colors"],
            )
        self.spec = spec.finalize()
        be_name = self._avail[min(ctx.params.get_int("Physics Engine", 0), len(self._avail) - 1)]
        self.backend = create_backend(be_name)
        self.backend.build(self.spec)

        self.inst_ids = _register_shapes_and_instances(ctx.scene, sc)
        ctx.scene.commit_transforms()
        pos = sc["positions"]
        center = np.mean(pos, axis=0) if len(pos) > 0 else np.array([0.0, 0.0, 1.0])
        ctx.scene.set_camera(b4.Vec3(float(center[0]), float(center[1]), float(center[2])), 4.5, 38.0, -20.0, 2)
        ctx.scene.set_light_position(b4.Vec3(12.0, -14.0, 26.0))
        ctx.scene.set_shadow_map_world_size(12.0)
        ctx.body_count = self.spec.num_bodies

    def step(self, ctx, dt):
        t = self.backend.step(dt)
        pos, orn = self.backend.get_transforms()
        off = 1 if self.spec.ground_plane else 0
        ctx.scene.set_transforms(self.inst_ids, pos[off:], orn[off:])
        ctx.scene.commit_transforms()
        ctx.contact_count = t.num_contacts
        ctx.status_text = f"URDF [{self.backend.name}]: {self.urdf_path.name}\nstep={t.total_ms:.2f}ms | links={self.spec.num_dynamic}"

    def export_to(self, path: str, fmt: str) -> str:
        pos, orn = self.backend.get_transforms()
        off = 1 if self.spec.ground_plane else 0
        sc = dict(self.scene_dict)
        sc["positions"] = pos[off:]
        sc["orientations"] = orn[off:]
        if fmt == "mujoco_xml":
            export_mujoco_xml(path, sc)
            return f"Exported MuJoCo XML: {path}"
        if fmt == "urdf":
            export_urdf(path, sc)
            return f"Exported URDF: {path}"
        if fmt == "b4_snapshot":
            save_b4(
                path,
                name=sc["name"],
                description=f"Imported from {self.urdf_path.name}",
                source_engine=self.backend.name,
                up_axis=2,
                gravity=(0.0, 0.0, -9.81),
                marble_floor=True,
                textures=sc.get("textures"),
                materials=sc.get("materials"),
                lights=sc.get("lights"),
                sky=sc.get("sky"),
                shapes=sc["shapes"],
                positions=sc["positions"],
                orientations=sc["orientations"],
                masses=sc["masses"],
                shape_ids=sc["shape_ids"],
                frictions=sc["frictions"],
                colors=sc["colors"],
                embed_dna=True,
            )
            return f"Saved .b4 snapshot: {path}"
        # 120-frame replay / LeRobot v3
        frames = []
        dt = 1.0 / 60.0
        for k in range(120):
            self.backend.step(dt)
            p, q = self.backend.get_transforms()
            dp, dq = p[off:].copy(), q[off:].copy()
            frames.append({"sim_time": (k + 1) * dt, "step_index": k + 1, "positions": dp, "orientations": dq})
        b4_target = Path(path) if fmt == "b4_replay" else (Path(path) / "_tmp_ep.b4")
        save_b4(
            b4_target,
            name=sc["name"],
            source_engine=self.backend.name,
            up_axis=2,
            gravity=(0.0, 0.0, -9.81),
            marble_floor=True,
            shapes=sc["shapes"],
            positions=sc["positions"],
            orientations=sc["orientations"],
            masses=sc["masses"],
            shape_ids=sc["shape_ids"],
            frictions=sc["frictions"],
            colors=sc["colors"],
            frames=frames,
            fps=60.0,
            robot_type=self.urdf_path.stem,
            embed_dna=True,
        )
        if fmt == "lerobot_v3":
            ds = export_lerobot_v3([b4_target], path, dataset_name=self.urdf_path.stem)
            b4_target.unlink(missing_ok=True)
            return f"Exported LeRobot v3 dataset: {ds}"
        return f"Saved 120-frame .b4 replay: {b4_target}"

    def help_text(self):
        return f"Imported URDF ({self.urdf_path.name}). Use File -> Save / Export As to dump .b4, .xml, or LeRobot v3."


class StudioFileIOPlugin:
    """BrowserPlugin enabling File -> Open/Import (.b4, .xml, .urdf, github:...) & Save/Export in Studio."""

    name = "File I/O (.b4 / MJCF / URDF / LeRobot)"
    description = "Import/Export MuJoCo XML, URDF, native .b4 FlatBuffers dumps, and LeRobot v3.0 datasets."

    def __init__(self):
        self.browser: Optional[b4.ExampleBrowser] = None
        self.active_example: Any = None
        self.last_status: str = "Ready: File -> Open / Import (.b4, .xml, .urdf, github:...)"

    def on_register(self, browser: b4.ExampleBrowser) -> None:
        self.browser = browser
        browser.set_file_open_handler(self.handle_open)
        browser.set_file_save_handler(self.handle_save)

    def handle_open(self, path_or_url: str) -> str:
        try:
            local = resolve_source_path(path_or_url)
        except Exception as exc:
            self.last_status = f"Open error: {exc}"
            return self.last_status

        ext = local.suffix.lower()
        if ext == ".b4":
            self.browser.open_b4_file(str(local))
            self.last_status = f"Opened .b4 (zero-physics mmap): {local.name}"
            return ""
        if ext == ".xml":
            idx = self.browser.add_example(
                "Imported Scenes",
                local.name,
                f"Imported MuJoCo XML: {local}",
                lambda p=local: MjcfLiveExample(p, self),
            )
            self.browser.select_example(idx)
            self.last_status = f"Imported MuJoCo XML: {local.name}"
            return ""
        if ext == ".urdf":
            idx = self.browser.add_example(
                "Imported Scenes",
                local.name,
                f"Imported URDF: {local}",
                lambda p=local: UrdfLiveExample(p, self),
            )
            self.browser.select_example(idx)
            self.last_status = f"Imported URDF: {local.name}"
            return ""
        self.last_status = f"Unsupported file type: {ext} (supported: .b4, .xml, .urdf)"
        return self.last_status

    def handle_save(self, path: str, fmt: str) -> str:
        try:
            if self.active_example is not None and hasattr(self.active_example, "export_to"):
                msg = self.active_example.export_to(path, fmt)
                self.last_status = msg
                return msg
            # Default fallback: export a fresh 4x4x4 Box Stack demo scene if current example is C++ built-in
            from backends import create_backend
            from backends.browser_compare import _build_scene_spec

            spec, hulls = _build_scene_spec("Box Stack", 0)
            sc = {
                "name": "bullet4_box_stack",
                "up_axis": spec.up_axis,
                "gravity": spec.gravity,
                "marble_floor": True,
                "shapes": [{"kind": s.kind, **s.params} for s in spec.shapes],
                "positions": spec.positions,
                "orientations": spec.orientations,
                "masses": spec.masses,
                "shape_ids": spec.shape_ids,
                "frictions": spec.frictions,
                "colors": spec.colors,
            }
            if fmt == "mujoco_xml":
                export_mujoco_xml(path, sc)
                self.last_status = f"Exported MuJoCo XML: {path}"
            elif fmt == "urdf":
                export_urdf(path, sc)
                self.last_status = f"Exported URDF: {path}"
            elif fmt == "b4_snapshot":
                save_b4(path, **{k: v for k, v in sc.items()}, embed_dna=True)
                self.last_status = f"Saved .b4 snapshot: {path}"
            else:
                from .scene_io import record_episode_to_b4

                be = create_backend("bullet4_pgs")
                be.build(spec)
                b4_out = Path(path) if fmt == "b4_replay" else (Path(path) / "_tmp_ep.b4")
                record_episode_to_b4(be, spec, hulls, b4_out, num_steps=120, name="Box Stack Replay")
                be.close()
                if fmt == "lerobot_v3":
                    ds = export_lerobot_v3([b4_out], path, dataset_name="bullet4_box_stack")
                    b4_out.unlink(missing_ok=True)
                    self.last_status = f"Exported LeRobot v3 dataset: {ds}"
                else:
                    self.last_status = f"Saved 120-frame .b4 replay: {b4_out}"
            return self.last_status
        except Exception as exc:
            self.last_status = f"Export error: {exc}"
            return self.last_status

    def status_text(self) -> str:
        return self.last_status
