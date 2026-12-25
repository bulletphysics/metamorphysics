"""Newton Physics (SolverSteel + MuJoCo-Warp) batched & staged physics backend.

Lazily imported only when `newton_steel` or `mujoco_warp` is requested.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .protocol import PhysicsBackend, SceneSpec, StageTimings


class NewtonBackend(PhysicsBackend):
    """Newton Physics GPU backend supporting STEEL (`SolverSteel`) and MuJoCo-Warp (`SolverMuJoCo`)."""

    capabilities = {
        "gpu": True,
        "broadphase": True,
        "narrowphase": True,
        "raycast": True,
        "external_contacts": True,
        "gpu_interop": False,
    }

    def __init__(
        self,
        *,
        solver: str = "steel",
        broadphase: str = "sap",
        iterations: int = 12,
        substeps: int = 1,
        steel_mode: str = "colored",
        contact_warmstart: bool = False,
        use_mujoco_contacts: bool = True,
        device: str = "cuda:0",
    ):
        self.solver_kind = solver  # "steel" or "mujoco_warp"
        self.broadphase_mode = broadphase  # "sap" or "nxn"
        self.iterations = int(iterations)
        self.substeps = max(1, int(substeps))
        self.steel_mode = steel_mode
        self.contact_warmstart = bool(contact_warmstart)
        self.use_mujoco_contacts = bool(use_mujoco_contacts)
        self.device = device
        self.name = "newton_steel" if solver == "steel" else "mujoco_warp"

        self.spec: Optional[SceneSpec] = None
        self.model = None
        self.state_in = None
        self.state_out = None
        self.control = None
        self.collision_pipeline = None
        self.contacts = None
        self.solver = None
        self._num_pairs = 0
        self._num_contacts = 0

    def build(self, spec: SceneSpec) -> None:
        import newton
        import warp as wp
        from newton.solvers import SolverMuJoCo, SolverSteel

        spec.finalize()
        self.spec = spec
        axis = newton.Axis.Z if spec.up_axis == 2 else newton.Axis.Y
        builder = newton.ModelBuilder(up_axis=axis, gravity=tuple(float(v) for v in spec.gravity))

        if spec.ground_plane:
            cfg = newton.ModelBuilder.ShapeConfig(mu=float(spec.ground_friction))
            builder.add_ground_plane(cfg=cfg)

        # Pre-build reusable newton.Mesh objects for convex hulls & triangle meshes
        mesh_cache = {}
        for idx, s in enumerate(spec.shapes):
            if s.kind == "convex_hull":
                verts = s.params["vertices"]
                tris = s.params.get("indices")
                if tris is None or len(tris) == 0:
                    from scipy.spatial import ConvexHull

                    tris = ConvexHull(verts).simplices.astype(np.int32).ravel()
                mesh_cache[idx] = newton.Mesh(verts, tris)
            elif s.kind == "triangle_mesh":
                mesh_cache[idx] = newton.Mesh(s.params["vertices"], s.params["indices"])

        n = spec.num_dynamic
        for i in range(n):
            p = spec.positions[i]
            q = spec.orientations[i]
            mass = float(spec.masses[i])
            s = spec.shapes[int(spec.shape_ids[i])]
            cfg = newton.ModelBuilder.ShapeConfig(mu=float(spec.frictions[i]))

            if mass <= 0.0:
                body = -1
                xform = wp.transform((float(p[0]), float(p[1]), float(p[2])),
                                     wp.quat(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
            else:
                body = builder.add_body(
                    xform=wp.transform((float(p[0]), float(p[1]), float(p[2])),
                                       wp.quat(float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
                    mass=mass,
                )
                xform = wp.transform_identity()

            if s.kind == "box":
                hx, hy, hz = s.params["half"]
                builder.add_shape_box(body, xform=xform, hx=hx, hy=hy, hz=hz, cfg=cfg)
            elif s.kind == "sphere":
                builder.add_shape_sphere(body, xform=xform, radius=s.params["radius"], cfg=cfg)
            elif s.kind == "capsule":
                builder.add_shape_capsule(
                    body, xform=xform, radius=s.params["radius"], half_height=s.params["half_height"], cfg=cfg
                )
            elif s.kind == "convex_hull":
                builder.add_shape_convex_hull(body, xform=xform, mesh=mesh_cache[int(spec.shape_ids[i])], cfg=cfg)
            elif s.kind == "triangle_mesh":
                builder.add_shape_mesh(body, xform=xform, mesh=mesh_cache[int(spec.shape_ids[i])], cfg=cfg)
            else:
                raise ValueError(f"Unsupported shape kind for Newton: {s.kind}")

        self.model = builder.finalize(device=self.device)
        self.state_in = self.model.state()
        self.state_out = self.model.state()
        self.control = self.model.control()

        # Upload initial linear/angular velocities in one batched transfer if nonzero
        if n > 0 and (np.any(spec.lin_vels != 0.0) or np.any(spec.ang_vels != 0.0)):
            dyn_mask = spec.masses > 0.0
            qd = np.zeros((self.model.body_count, 6), dtype=np.float32)
            # Newton spatial_vector order: (vx, vy, vz, wx, wy, wz)
            qd[:, 0:3] = spec.lin_vels[dyn_mask]
            qd[:, 3:6] = spec.ang_vels[dyn_mask]
            wp.copy(self.state_in.body_qd, wp.array(qd, dtype=wp.spatial_vector, device=self.device))

        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase=self.broadphase_mode,
            rigid_contact_max=max(4096, n * 16),
            contact_matching="latest" if self.contact_warmstart else "disabled",
        )
        self.contacts = self.collision_pipeline.contacts()

        if self.solver_kind == "steel":
            fb_max = min(32768, max(2048, n * 64))
            if self.steel_mode == "colored":
                self.solver = SolverSteel(
                    self.model,
                    solve_mode="colored",
                    articulated_contact_response="propagation",
                    free_body_constraint_max=fb_max,
                    iterations=self.iterations,
                    contact_warmstart=self.contact_warmstart,
                )
            else:
                self.solver = SolverSteel(
                    self.model,
                    solve_mode="serial",
                    free_body_constraint_max=fb_max,
                    iterations=self.iterations,
                    contact_warmstart=self.contact_warmstart,
                )
        elif self.solver_kind == "mujoco_warp":
            self.solver = SolverMuJoCo(
                self.model,
                use_mujoco_cpu=False,
                use_mujoco_contacts=self.use_mujoco_contacts,
                iterations=self.iterations,
                nconmax=max(256, n * 12),
                njmax=max(512, n * 24),
            )
        else:
            raise ValueError(f"Unknown Newton solver kind: {self.solver_kind!r}")

    def collide(self) -> tuple[int, int]:
        """Run Newton CollisionPipeline (broadphase + narrowphase) into self.contacts."""
        self.collision_pipeline.collide(self.state_in, self.contacts)
        self._num_pairs = int(self.collision_pipeline.broad_phase_pair_count.numpy()[0])
        self._num_contacts = int(self.contacts.rigid_contact_count.numpy()[0])
        return self._num_pairs, self._num_contacts

    def broadphase(self) -> int:
        pairs, _ = self.collide()
        return pairs

    def narrowphase(self) -> int:
        return self._num_contacts

    def solve(self, dt: float, contacts=None) -> None:
        sub_dt = float(dt) / self.substeps
        use_contacts = self.contacts if contacts is None else contacts
        for k in range(self.substeps):
            if self._pick_body >= 0:
                self._apply_pick_forces()
            if k > 0 and contacts is None and not (self.solver_kind == "mujoco_warp" and self.use_mujoco_contacts):
                self.collision_pipeline.collide(self.state_in, self.contacts)
            self.solver.step(
                self.state_in,
                self.state_out,
                self.control,
                None if (self.solver_kind == "mujoco_warp" and self.use_mujoco_contacts and contacts is None) else use_contacts,
                sub_dt,
            )
            self.state_in, self.state_out = self.state_out, self.state_in

    def step(self, dt: float) -> StageTimings:
        import warp as wp

        wp.synchronize()
        t0 = time.perf_counter()
        if self.solver_kind == "mujoco_warp" and self.use_mujoco_contacts:
            self.solve(dt)
            wp.synchronize()
            t1 = time.perf_counter()
            return StageTimings(solve_ms=(t1 - t0) * 1e3, total_ms=(t1 - t0) * 1e3)

        self.collision_pipeline.collide(self.state_in, self.contacts)
        wp.synchronize()
        t1 = time.perf_counter()
        self._num_pairs = int(self.collision_pipeline.broad_phase_pair_count.numpy()[0])
        self._num_contacts = int(self.contacts.rigid_contact_count.numpy()[0])

        self.solve(dt)
        wp.synchronize()
        t2 = time.perf_counter()
        return StageTimings(
            broadphase_ms=0.0,
            narrowphase_ms=(t1 - t0) * 1e3,
            solve_ms=(t2 - t1) * 1e3,
            total_ms=(t2 - t0) * 1e3,
            num_pairs=self._num_pairs,
            num_contacts=self._num_contacts,
        )

    def raycast_batch(
        self, origins: np.ndarray, directions: np.ndarray, max_dist: float = 200.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import newton
        import warp as wp

        orig = np.ascontiguousarray(origins, dtype=np.float32).reshape(-1, 3)
        dirs = np.ascontiguousarray(directions, dtype=np.float32).reshape(-1, 3)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        m = len(orig)
        wp_o = wp.array(orig, dtype=wp.vec3, device=self.device)
        wp_d = wp.array(dirs, dtype=wp.vec3, device=self.device)
        wp_w = wp.zeros(m, dtype=wp.int32, device=self.device)
        out_dist = wp.empty(m, dtype=wp.float32, device=self.device)
        out_sid = wp.empty(m, dtype=wp.int32, device=self.device)
        out_nrm = wp.empty(m, dtype=wp.vec3, device=self.device)
        # Refit Newton's shape BVH to the current simulated body transforms
        self.model.bvh_refit_shapes(self.state_in)
        newton.intersect_ray(
            self.model,
            ray_origins=wp_o,
            ray_directions=wp_d,
            ray_worlds=wp_w,
            out_dist=out_dist,
            out_shape_id=out_sid,
            out_normal=out_nrm,
        )
        wp.synchronize()
        dist = out_dist.numpy()
        sid = out_sid.numpy()
        nrm = out_nrm.numpy()
        miss = (sid < 0) | (dist > max_dist) | (dist < 0.0)
        dist[miss] = -1.0
        sid[miss] = -1
        nrm[miss] = 0.0
        return dist, nrm, sid

    def get_transforms(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.state_in.body_q.numpy()  # (body_count, 7): px, py, pz, qx, qy, qz, qw
        n_total = self.spec.num_bodies
        pos = np.zeros((n_total, 3), dtype=np.float32)
        orn = np.zeros((n_total, 4), dtype=np.float32)
        orn[:, 3] = 1.0
        off = 1 if self.spec.ground_plane else 0
        if self.spec.ground_plane:
            if self.spec.up_axis == 2:
                pos[0] = (0.0, 0.0, -1.0)
            else:
                pos[0] = (0.0, -1.0, 0.0)
        dyn_idx = 0
        for i in range(self.spec.num_dynamic):
            if self.spec.masses[i] > 0.0:
                pos[off + i] = q[dyn_idx, 0:3]
                orn[off + i] = q[dyn_idx, 3:7]
                dyn_idx += 1
            else:
                pos[off + i] = self.spec.positions[i]
                orn[off + i] = self.spec.orientations[i]
        return pos, orn

    def get_contact_debug(self, max_contacts: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = min(int(self.contacts.rigid_contact_count.numpy()[0]), max_contacts)
        if n <= 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        s0 = self.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = self.contacts.rigid_contact_shape1.numpy()[:n]
        p0 = self.contacts.rigid_contact_point0.numpy()[:n]
        p1 = self.contacts.rigid_contact_point1.numpy()[:n]
        nrm = self.contacts.rigid_contact_normal.numpy()[:n]
        sb = self.model.shape_body.numpy()
        bq = self.state_in.body_q.numpy()

        def to_world(shapes, pts):
            out = pts.copy()
            bodies = sb[shapes]
            dyn = bodies >= 0
            if np.any(dyn):
                b = bodies[dyn]
                bp = bq[b, :3]
                q = bq[b, 3:7]
                u = q[:, :3]
                w = q[:, 3:4]
                v = pts[dyn]
                t = 2.0 * np.cross(u, v)
                out[dyn] = bp + v + w * t + np.cross(u, t)
            return out

        wp0 = to_world(s0, p0)
        wp1 = to_world(s1, p1)
        depths = np.einsum("ij,ij->i", wp1 - wp0, nrm).astype(np.float32)
        return wp0.astype(np.float32), nrm.astype(np.float32), depths

    def get_pair_debug(self, max_pairs: int = 4096) -> np.ndarray:
        n = min(int(self.collision_pipeline.broad_phase_pair_count.numpy()[0]), max_pairs)
        if n <= 0:
            return np.zeros((0, 2), np.int32)
        return self.collision_pipeline.broad_phase_shape_pairs.numpy()[:n].astype(np.int32, copy=True)

    # Soft external-force picking via Newton's native state.body_f (wp.spatial_vector: force, torque)
    def _ray_to_pick_body(self, hit_id: int) -> int:
        if self.model is None or hit_id < 0:
            return -1
        sb = self.model.shape_body.numpy()
        if hit_id >= len(sb):
            return -1
        bid = int(sb[hit_id])
        return bid if bid >= 0 else -1

    def get_body_kinematics(self, body_id: int):
        if self.model is None or self.state_in is None or body_id < 0 or body_id >= self.model.body_count:
            return None
        q = self.state_in.body_q.numpy()[body_id]
        qd = self.state_in.body_qd.numpy()[body_id]
        mass = float(self.model.body_mass.numpy()[body_id])
        return q[0:3].copy(), q[3:7].copy(), qd[0:3].copy(), qd[3:6].copy(), mass

    def set_external_wrench(self, body_id: int, force: np.ndarray, torque: np.ndarray) -> None:
        if self.model is None or self.state_in is None:
            return
        import warp as wp

        f = np.zeros((self.model.body_count, 6), dtype=np.float32)
        f[body_id, 0:3] = force
        f[body_id, 3:6] = torque
        wp.copy(self.state_in.body_f, wp.array(f, dtype=wp.spatial_vector, device=self.device))

    def clear_external_wrenches(self) -> None:
        if self.state_in is not None:
            self.state_in.body_f.zero_()
        if self.state_out is not None:
            self.state_out.body_f.zero_()

    def close(self) -> None:
        self.stop_pick()
        self.solver = None
        self.collision_pipeline = None
        self.contacts = None
        self.model = None
