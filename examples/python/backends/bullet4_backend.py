"""Bullet 4 / Metamorphysics batched & stage-decomposable physics backend."""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

import metamorphysics as mmp

from .protocol import PhysicsBackend, SceneSpec, StageTimings


class Bullet4Backend(PhysicsBackend):
    """Bullet 4 CUDA backend exposing independent broadphase, narrowphase, raycast, and solve stages."""

    capabilities = {
        "gpu": True,
        "broadphase": True,
        "narrowphase": True,
        "raycast": True,
        "external_contacts": True,
        "gpu_interop": True,
    }

    def __init__(
        self,
        *,
        solver: str = "pgs",
        broadphase: str = "sap",
        substeps: int = 4,
        push_iterations: int = 1,
        relax_iterations: int = 1,
        device: int = 0,
    ):
        self.solver_name = solver
        self.broadphase_name = broadphase
        self.substeps = int(substeps)
        self.push_iterations = int(push_iterations)
        self.relax_iterations = int(relax_iterations)
        self.device = int(device)
        self.name = f"bullet4_{solver}"
        self.world = None
        self.spec: Optional[SceneSpec] = None
        self._num_pairs = 0
        self._num_contacts = 0
        self._ground_half = 150.0

    def build(self, spec: SceneSpec) -> None:
        spec.finalize()
        self.spec = spec
        total_verts = sum(len(s.params["vertices"]) for s in spec.shapes if s.kind in ("convex_hull", "triangle_mesh"))
        total_tris = sum(
            len(s.params["indices"]) // 3 for s in spec.shapes if s.kind == "triangle_mesh"
        ) + sum(len(s.params["vertices"]) * 2 for s in spec.shapes if s.kind == "convex_hull")

        w = mmp.World(
            device=self.device,
            max_bodies=max(64, spec.num_bodies + 16),
            max_pairs_per_body=128,
            max_mesh_vertices=max(16384, total_verts + 64),
            max_mesh_triangles=max(32768, total_tris + 64),
            broadphase=self.broadphase_name,
        )
        w.set_solver(self.solver_name)
        w.set_inertia_model("shape")
        w.set_gravity(list(spec.gravity))
        w.set_pgs(
            substeps=self.substeps,
            push_iterations=self.push_iterations,
            relax_iterations=self.relax_iterations,
            linear_slop=0.002,
            warm_start_tolerance=0.02,
        )

        if spec.ground_plane:
            gh = float(spec.ground_half_extent)
            self._ground_half = gh
            if spec.up_axis == 2:
                gshape = w.register_box_shape(gh, gh, 1.0)
                gpos = [0.0, 0.0, -1.0]
            else:
                gshape = w.register_box_shape(gh, 1.0, gh)
                gpos = [0.0, -1.0, 0.0]
            w.add_body(0.0, gpos, [0.0, 0.0, 0.0, 1.0], gshape, friction=math.sqrt(max(0.0, spec.ground_friction)))

        b4_shapes = []
        for s in spec.shapes:
            if s.kind == "box":
                b4_shapes.append(w.register_box_shape(*s.params["half"]))
            elif s.kind == "sphere":
                b4_shapes.append(w.register_sphere_shape(s.params["radius"]))
            elif s.kind == "capsule":
                # Z-axis capsule convex-hull proxy matching Newton & MuJoCo-Warp local Z-axis convention.
                r, hh = s.params["radius"], s.params["half_height"]
                angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
                pts = []
                for sgn in (-1.0, 1.0):
                    for a in angles:
                        pts.append([r * np.cos(a), r * np.sin(a), sgn * hh])
                    pts.append([0.0, 0.0, sgn * (hh + r)])
                b4_shapes.append(w.register_convex_hull_shape(np.asarray(pts, dtype=np.float32).ravel().tolist()))
            elif s.kind == "convex_hull":
                b4_shapes.append(w.register_convex_hull_shape(s.params["vertices"].ravel().tolist()))
            elif s.kind == "triangle_mesh":
                b4_shapes.append(
                    w.register_concave_mesh_shape(
                        s.params["vertices"].astype(np.float32),
                        s.params["indices"].astype(np.int32),
                        identify_edges=True,
                    )
                )
            else:
                raise ValueError(f"Unsupported shape kind for Bullet 4: {s.kind}")

        n = spec.num_dynamic
        if n > 0:
            shape_arr = np.asarray([b4_shapes[i] for i in spec.shape_ids], dtype=np.int32)
            # Bullet multiplies pair friction coefficients, so store sqrt(mu) to match pair mu.
            fric_arr = np.sqrt(np.maximum(0.0, spec.frictions)).astype(np.float32)
            moving = bool(np.any(spec.lin_vels != 0.0) or np.any(spec.ang_vels != 0.0))
            if not moving:
                w.add_bodies(
                    spec.masses.astype(np.float32),
                    spec.positions.astype(np.float64),
                    spec.orientations.astype(np.float32),
                    shape_arr,
                    fric_arr,
                )
            else:
                for i in range(n):
                    w.add_body(
                        float(spec.masses[i]),
                        spec.positions[i].tolist(),
                        spec.orientations[i].tolist(),
                        int(shape_arr[i]),
                        friction=float(fric_arr[i]),
                        linear_velocity=spec.lin_vels[i].tolist(),
                        angular_velocity=spec.ang_vels[i].tolist(),
                    )
        w.finalize()
        self.world = w

    def broadphase(self) -> int:
        self.world.compute_aabbs()
        self._num_pairs = int(self.world.compute_overlapping_pairs())
        return self._num_pairs

    def narrowphase(self) -> int:
        self._num_contacts = int(self.world.compute_contacts(0, self._num_pairs))
        return self._num_contacts

    def solve(self, dt: float, num_contacts: Optional[int] = None, contacts_ptr: int = 0) -> None:
        nc = self._num_contacts if num_contacts is None else int(num_contacts)
        self.world.solve_and_integrate(nc, int(contacts_ptr), float(dt))

    def step(self, dt: float) -> StageTimings:
        w = self.world
        w.synchronize()
        t0 = time.perf_counter()
        self.broadphase()
        w.synchronize()
        t1 = time.perf_counter()
        self.narrowphase()
        w.synchronize()
        t2 = time.perf_counter()
        self.solve(dt)
        w.synchronize()
        t3 = time.perf_counter()
        return StageTimings(
            broadphase_ms=(t1 - t0) * 1e3,
            narrowphase_ms=(t2 - t1) * 1e3,
            solve_ms=(t3 - t2) * 1e3,
            total_ms=(t3 - t0) * 1e3,
            num_pairs=self._num_pairs,
            num_contacts=self._num_contacts,
        )

    def raycast_batch(
        self, origins: np.ndarray, directions: np.ndarray, max_dist: float = 200.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        orig = np.ascontiguousarray(origins, dtype=np.float32).reshape(-1, 3)
        dirs = np.ascontiguousarray(directions, dtype=np.float32).reshape(-1, 3)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        ends = (orig + dirs * float(max_dist)).astype(np.float32)
        bodies, fractions, _points, normals = self.world.raycast_batch(orig, ends)
        dist = np.where(bodies >= 0, fractions * float(max_dist), -1.0).astype(np.float32)
        return dist, np.asarray(normals, dtype=np.float32), np.asarray(bodies, dtype=np.int32)

    def get_transforms(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(self.world.get_positions(), dtype=np.float32).reshape(-1, 3)
        orn = np.asarray(self.world.get_orientations(), dtype=np.float32).reshape(-1, 4)
        return pos, orn

    def get_contact_debug(self, max_contacts: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._num_contacts <= 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        layout = mmp.struct_layout["MMP_Contact4"]
        n_read = min(self._num_contacts, max_contacts)
        raw = mmp.download_device(self.world.contacts_ptr, n_read * layout["size"])
        floats = np.frombuffer(raw, dtype=np.float32).reshape(n_read, layout["size"] // 4)
        n_off = layout["worldNormalOnB"] // 4
        pts, norms, depths = [], [], []
        for row in floats:
            npts = int(row[n_off + 3])
            if npts <= 0:
                continue
            nrm = row[n_off : n_off + 3]
            for k in range(min(npts, 4)):
                pts.append(row[4 * k : 4 * k + 3])
                norms.append(nrm)
                depths.append(row[4 * k + 3])
        if not pts:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        return (
            np.asarray(pts, dtype=np.float32),
            np.asarray(norms, dtype=np.float32),
            np.asarray(depths, dtype=np.float32),
        )

    def get_pair_debug(self, max_pairs: int = 4096) -> np.ndarray:
        if self._num_pairs <= 0 or not hasattr(self.world, "pairs_ptr"):
            return np.zeros((0, 2), np.int32)
        n_read = min(self._num_pairs, max_pairs)
        raw = mmp.download_device(self.world.pairs_ptr, n_read * 16)
        ints = np.frombuffer(raw, dtype=np.int32).reshape(n_read, 4)
        return ints[:, :2].copy()

    # Native constraint-based picking (Bullet 4 P2P constraint, preferred over soft external forces)
    def start_pick(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray, max_dist: float = 2000.0
    ) -> Optional[float]:
        if self.world is None:
            return None
        ro = [float(v) for v in np.asarray(ray_origin, dtype=np.float32).reshape(3)]
        rd = np.asarray(ray_dir, dtype=np.float32).reshape(3)
        rd = (rd / max(float(np.linalg.norm(rd)), 1e-9)).tolist()
        anchor = 0 if (self.spec is not None and self.spec.ground_plane) else -1
        return self.world.start_pick(ro, rd, float(max_dist), anchor)

    def drag_pick(self, ray_origin: np.ndarray, ray_dir: np.ndarray, hit_dist: float) -> None:
        if self.world is None:
            return
        ro = [float(v) for v in np.asarray(ray_origin, dtype=np.float32).reshape(3)]
        rd = np.asarray(ray_dir, dtype=np.float32).reshape(3)
        rd = (rd / max(float(np.linalg.norm(rd)), 1e-9)).tolist()
        self.world.drag_pick(ro, rd, float(hit_dist))

    def stop_pick(self) -> None:
        if self.world is not None:
            self.world.stop_pick()

    def get_pick_segment(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self.world is None:
            return None
        seg = self.world.get_pick_segment()
        if seg is None:
            return None
        return np.asarray(seg[0], dtype=np.float32), np.asarray(seg[1], dtype=np.float32)

    def close(self) -> None:
        self.stop_pick()
        self.world = None
