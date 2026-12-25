"""Native MuJoCo-Warp batched & staged GPU physics backend.

Drives `mujoco` + `mujoco_warp` directly (no version lock to Newton's SolverMuJoCo),
supporting Y-up and Z-up scenes, batched MJCF construction, fine-grained collision /
raycast / solve stages, and contact debug visualization.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .protocol import PhysicsBackend, SceneSpec, StageTimings


class MuJoCoWarpBackend(PhysicsBackend):
    """Direct MuJoCo-Warp GPU backend with fine-grained collision, raycast, and solve stages."""

    capabilities = {
        "gpu": True,
        "broadphase": True,
        "narrowphase": True,
        "raycast": True,
        "external_contacts": False,
        "gpu_interop": False,
    }

    def __init__(
        self,
        *,
        iterations: int = 20,
        ls_iterations: int = 30,
        substeps: int = 1,
        broadphase: str = "sap",
        device: str = "cuda:0",
    ):
        self.iterations = int(iterations)
        self.ls_iterations = int(ls_iterations)
        self.substeps = max(1, int(substeps))
        self.broadphase_mode = broadphase
        self.device = device
        self.name = "mujoco_warp"

        self.spec: Optional[SceneSpec] = None
        self.mjm = None
        self.mjd = None
        self.m = None
        self.d = None
        self._num_contacts = 0
        self._num_pairs = 0
        self._dyn_body_indices: list[int] = []

    def build(self, spec: SceneSpec) -> None:
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        spec.finalize()
        self.spec = spec
        gx, gy, gz = spec.gravity

        mj_spec = mujoco.MjSpec()
        mj_spec.option.gravity = [float(gx), float(gy), float(gz)]
        mj_spec.option.timestep = 1.0 / 60.0 / self.substeps
        mj_spec.option.iterations = self.iterations
        mj_spec.option.ls_iterations = self.ls_iterations
        mj_spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON

        # Register mesh assets once for convex hulls / triangle meshes
        mesh_names: dict[int, str] = {}
        for idx, s in enumerate(spec.shapes):
            if s.kind == "convex_hull":
                name = f"hull_{idx}"
                m = mj_spec.add_mesh()
                m.name = name
                m.uservert = s.params["vertices"].astype(np.float32).ravel()
                mesh_names[idx] = name
            elif s.kind == "triangle_mesh":
                name = f"mesh_{idx}"
                m = mj_spec.add_mesh()
                m.name = name
                m.uservert = s.params["vertices"].astype(np.float32).ravel()
                m.userface = s.params["indices"].astype(np.int32).ravel()
                mesh_names[idx] = name

        wb = mj_spec.worldbody
        if spec.ground_plane:
            g = wb.add_geom()
            g.name = "ground"
            g.type = mujoco.mjtGeom.mjGEOM_PLANE
            g.size = [spec.ground_half_extent, spec.ground_half_extent, 0.1]
            if spec.up_axis == 1:
                # Rotate Z-up plane normal (0,0,1) -> Y-up (0,1,0): -90 deg about X => wxyz (cos(-45), sin(-45), 0, 0)
                c = float(np.sqrt(0.5))
                g.quat = [c, -c, 0.0, 0.0]
            g.friction = [float(spec.ground_friction), 0.005, 0.0001]

        self._dyn_body_indices = []
        n = spec.num_dynamic
        for i in range(n):
            p = spec.positions[i]
            q = spec.orientations[i]  # xyzw -> MuJoCo wxyz
            qwxyz = [float(q[3]), float(q[0]), float(q[1]), float(q[2])]
            mass = float(spec.masses[i])
            s = spec.shapes[int(spec.shape_ids[i])]

            if mass <= 0.0:
                geom = wb.add_geom()
                geom.pos = [float(p[0]), float(p[1]), float(p[2])]
                geom.quat = qwxyz
                self._dyn_body_indices.append(-1)
            else:
                body = wb.add_body()
                body.name = f"b_{i}"
                body.pos = [float(p[0]), float(p[1]), float(p[2])]
                body.quat = qwxyz
                j = body.add_joint()
                j.type = mujoco.mjtJoint.mjJNT_FREE
                geom = body.add_geom()
                geom.mass = mass
                self._dyn_body_indices.append(i)

            geom.friction = [float(spec.frictions[i]), 0.005, 0.0001]
            if s.kind == "box":
                geom.type = mujoco.mjtGeom.mjGEOM_BOX
                geom.size = list(s.params["half"])
            elif s.kind == "sphere":
                geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
                geom.size = [s.params["radius"], 0.0, 0.0]
            elif s.kind == "capsule":
                geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                geom.size = [s.params["radius"], s.params["half_height"], 0.0]
            elif s.kind in ("convex_hull", "triangle_mesh"):
                geom.type = mujoco.mjtGeom.mjGEOM_MESH
                geom.meshname = mesh_names[int(spec.shape_ids[i])]
            else:
                raise ValueError(f"Unsupported shape kind for MuJoCo-Warp: {s.kind}")

        self.mjm = mj_spec.compile()
        self.mjd = mujoco.MjData(self.mjm)

        # Set initial velocities on free joints
        if n > 0 and (np.any(spec.lin_vels != 0.0) or np.any(spec.ang_vels != 0.0)):
            dof = 0
            for i in range(n):
                if spec.masses[i] > 0.0:
                    self.mjd.qvel[dof : dof + 3] = spec.lin_vels[i]
                    self.mjd.qvel[dof + 3 : dof + 6] = spec.ang_vels[i]
                    dof += 6

        mujoco.mj_forward(self.mjm, self.mjd)
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(self.mjm)
            if hasattr(self.m.opt, "warn_overflow"):
                self.m.opt.warn_overflow = 0
            if self.broadphase_mode == "sap":
                self.m.opt.broadphase = int(mjw.BroadphaseType.SAP_SEGMENTED)
            else:
                self.m.opt.broadphase = int(mjw.BroadphaseType.NXN)
            nconmax = max(256, n * 12)
            njmax = max(512, n * 24)
            self.d = mjw.put_data(self.mjm, self.mjd, nworld=1, nconmax=nconmax, njmax=njmax)

    def broadphase(self) -> int:
        import mujoco_warp as mjw
        import warp as wp

        with wp.ScopedDevice(self.device):
            mjw.kinematics(self.m, self.d)
            mjw.collision(self.m, self.d)
        self._num_contacts = int(self.d.nacon.numpy()[0])
        self._num_pairs = int(self.d.ncollision.numpy()[0]) if hasattr(self.d, "ncollision") else self._num_contacts
        return self._num_pairs

    def narrowphase(self) -> int:
        return self._num_contacts

    def solve(self, dt: float) -> None:
        import mujoco_warp as mjw
        import warp as wp

        sub_dt = float(dt) / self.substeps
        with wp.ScopedDevice(self.device):
            self.m.opt.timestep.fill_(sub_dt)
            for _ in range(self.substeps):
                if self._pick_body >= 0:
                    self._apply_pick_forces()
                mjw.step(self.m, self.d)

    def step(self, dt: float) -> StageTimings:
        import mujoco_warp as mjw
        import warp as wp

        sub_dt = float(dt) / self.substeps
        with wp.ScopedDevice(self.device):
            self.m.opt.timestep.fill_(sub_dt)
            wp.synchronize()
            t0 = time.perf_counter()
            for _ in range(self.substeps):
                if self._pick_body >= 0:
                    self._apply_pick_forces()
                mjw.step(self.m, self.d)
            wp.synchronize()
            t1 = time.perf_counter()
        self._num_contacts = int(self.d.nacon.numpy()[0])
        self._num_pairs = int(self.d.ncollision.numpy()[0]) if hasattr(self.d, "ncollision") else 0
        ms = (t1 - t0) * 1e3
        return StageTimings(
            solve_ms=ms,
            total_ms=ms,
            num_pairs=self._num_pairs,
            num_contacts=self._num_contacts,
        )

    def raycast_batch(
        self, origins: np.ndarray, directions: np.ndarray, max_dist: float = 200.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import mujoco_warp as mjw
        import warp as wp

        orig = np.ascontiguousarray(origins, dtype=np.float32).reshape(1, -1, 3)
        dirs = np.ascontiguousarray(directions, dtype=np.float32).reshape(1, -1, 3)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=2, keepdims=True), 1e-9)
        m = orig.shape[1]
        with wp.ScopedDevice(self.device):
            mjw.kinematics(self.m, self.d)
            pnt = wp.array(orig, dtype=wp.vec3f, device=self.device)
            vec = wp.array(dirs, dtype=wp.vec3f, device=self.device)
            dist = wp.empty((1, m), dtype=wp.float32, device=self.device)
            geomid = wp.empty((1, m), dtype=wp.int32, device=self.device)
            normal = wp.empty((1, m), dtype=wp.vec3f, device=self.device)
            bodyexclude = wp.full((m,), -1, dtype=wp.int32, device=self.device)
            geomgroup = mjw._src.types.vec6f(-1.0, -1.0, -1.0, -1.0, -1.0, -1.0)
            mjw.rays(self.m, self.d, pnt, vec, geomgroup, True, bodyexclude, dist, geomid, normal)
            wp.synchronize()
            d_np = dist.numpy()[0]
            g_np = geomid.numpy()[0]
            n_np = normal.numpy()[0]
        miss = (g_np < 0) | (d_np > max_dist) | (d_np < 0.0)
        d_np[miss] = -1.0
        g_np[miss] = -1
        n_np[miss] = 0.0
        return d_np, n_np, g_np

    def get_transforms(self) -> tuple[np.ndarray, np.ndarray]:
        xpos = self.d.xpos.numpy()[0]    # (nbody, 3), index 0 is worldbody
        xquat = self.d.xquat.numpy()[0]  # (nbody, 4) wxyz
        n_total = self.spec.num_bodies
        pos = np.zeros((n_total, 3), dtype=np.float32)
        orn = np.zeros((n_total, 4), dtype=np.float32)
        orn[:, 3] = 1.0
        off = 1 if self.spec.ground_plane else 0
        if self.spec.ground_plane:
            pos[0] = (0.0, 0.0, -1.0) if self.spec.up_axis == 2 else (0.0, -1.0, 0.0)
        mj_body = 1
        for i in range(self.spec.num_dynamic):
            if self.spec.masses[i] > 0.0:
                pos[off + i] = xpos[mj_body]
                w, x, y, z = xquat[mj_body]
                orn[off + i] = (x, y, z, w)
                mj_body += 1
            else:
                pos[off + i] = self.spec.positions[i]
                orn[off + i] = self.spec.orientations[i]
        return pos, orn

    def get_contact_debug(self, max_contacts: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = min(int(self.d.nacon.numpy()[0]), max_contacts)
        if n <= 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        pts = self.d.contact.pos.numpy()[:n].astype(np.float32)
        # contact.frame is (ncon, 3, 3), row 0 is the contact normal
        nrm = self.d.contact.frame.numpy()[:n, 0, :].astype(np.float32)
        dist = self.d.contact.dist.numpy()[:n].astype(np.float32)
        return pts, nrm, dist

    def get_pair_debug(self, max_pairs: int = 4096) -> np.ndarray:
        n = min(int(self.d.nacon.numpy()[0]), max_pairs)
        if n <= 0 or not hasattr(self.d.contact, "geom"):
            return np.zeros((0, 2), np.int32)
        geoms = self.d.contact.geom.numpy()[:n].astype(np.int32)
        if len(geoms) == 0:
            return np.zeros((0, 2), np.int32)
        return np.unique(geoms, axis=0)

    # MuJoCo-native perturbation picking via d.xfrc_applied (6-DoF spatial wrench: force, torque)
    def _ray_to_pick_body(self, hit_id: int) -> int:
        if self.mjm is None or hit_id < 0 or hit_id >= self.mjm.ngeom:
            return -1
        bid = int(self.mjm.geom_bodyid[hit_id])
        return bid if bid > 0 else -1  # body 0 is static worldbody

    def get_body_kinematics(self, body_id: int):
        if self.mjm is None or self.d is None or body_id <= 0 or body_id >= self.mjm.nbody:
            return None
        pos = self.d.xpos.numpy()[0, body_id]
        w, x, y, z = self.d.xquat.numpy()[0, body_id]
        orn = np.array([x, y, z, w], dtype=np.float32)
        dof = int(self.mjm.body_dofadr[body_id])
        qvel = self.d.qvel.numpy()[0]
        lv = qvel[dof : dof + 3].copy() if dof >= 0 else np.zeros(3, np.float32)
        av_local = qvel[dof + 3 : dof + 6].copy() if dof >= 0 else np.zeros(3, np.float32)
        av = self._qrot(orn.astype(np.float64), av_local.astype(np.float64)).astype(np.float32)
        mass = float(self.mjm.body_mass[body_id])
        return pos.copy(), orn, lv, av, mass

    def set_external_wrench(self, body_id: int, force: np.ndarray, torque: np.ndarray) -> None:
        if self.mjm is None or self.d is None:
            return
        import warp as wp

        xf = np.zeros((1, self.mjm.nbody, 6), dtype=np.float32)
        xf[0, body_id, 0:3] = force
        xf[0, body_id, 3:6] = torque
        wp.copy(self.d.xfrc_applied, wp.array(xf, dtype=wp.spatial_vector, device=self.device))

    def clear_external_wrenches(self) -> None:
        if self.d is not None:
            self.d.xfrc_applied.zero_()

    def close(self) -> None:
        self.stop_pick()
        self.d = None
        self.m = None
        self.mjd = None
        self.mjm = None
