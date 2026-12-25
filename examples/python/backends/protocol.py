"""Batched, staged physics backend protocol for multi-engine comparison & mixing.

Designed for GPU-first robotics engines (Bullet 4 / Metamorphysics, Newton STEEL,
MuJoCo-Warp). Every construction, query, and transform API operates on contiguous
batched arrays or GPU device pointers — never per-body Python loops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class ShapeSpec:
    """Reusable collision/visual geometry registered once and instanced across bodies."""

    kind: str  # "box", "sphere", "capsule", "convex_hull", "triangle_mesh"
    params: dict[str, Any]


@dataclass
class StageTimings:
    """Per-stage GPU-synchronized wall-clock timings (milliseconds)."""

    broadphase_ms: float = 0.0
    narrowphase_ms: float = 0.0
    solve_ms: float = 0.0
    bridge_ms: float = 0.0
    total_ms: float = 0.0
    num_pairs: int = 0
    num_contacts: int = 0


@dataclass
class SceneSpec:
    """Batched declarative rigid-body scene consumable by any PhysicsBackend.

    Body index convention (1:1 across all backends):
      - When `ground_plane` is True, body 0 is the static ground plane (at y=0 for Y-up, z=0 for Z-up).
      - Dynamic (and additional static) bodies occupy indices 1..N (or 0..N-1 if no ground plane).
    """

    up_axis: int = 1  # 1 = Y-up, 2 = Z-up
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    ground_plane: bool = True
    ground_friction: float = 0.7
    ground_half_extent: float = 150.0

    shapes: list[ShapeSpec] = field(default_factory=list)
    _shape_ids: list[np.ndarray] = field(default_factory=list)
    _masses: list[np.ndarray] = field(default_factory=list)
    _positions: list[np.ndarray] = field(default_factory=list)
    _orientations: list[np.ndarray] = field(default_factory=list)
    _lin_vels: list[np.ndarray] = field(default_factory=list)
    _ang_vels: list[np.ndarray] = field(default_factory=list)
    _frictions: list[np.ndarray] = field(default_factory=list)
    _colors: list[np.ndarray] = field(default_factory=list)

    # Finalized contiguous arrays (populated by finalize())
    shape_ids: Optional[np.ndarray] = None
    masses: Optional[np.ndarray] = None
    positions: Optional[np.ndarray] = None
    orientations: Optional[np.ndarray] = None
    lin_vels: Optional[np.ndarray] = None
    ang_vels: Optional[np.ndarray] = None
    frictions: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None

    def register_box(self, hx: float, hy: float, hz: float) -> int:
        self.shapes.append(ShapeSpec("box", dict(half=(float(hx), float(hy), float(hz)))))
        return len(self.shapes) - 1

    def register_sphere(self, radius: float) -> int:
        self.shapes.append(ShapeSpec("sphere", dict(radius=float(radius))))
        return len(self.shapes) - 1

    def register_capsule(self, radius: float, half_height: float) -> int:
        self.shapes.append(ShapeSpec("capsule", dict(radius=float(radius), half_height=float(half_height))))
        return len(self.shapes) - 1

    def register_convex_hull(self, vertices: np.ndarray, indices: Optional[np.ndarray] = None) -> int:
        verts = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
        params = dict(vertices=verts)
        if indices is not None:
            params["indices"] = np.ascontiguousarray(indices, dtype=np.int32).reshape(-1)
        self.shapes.append(ShapeSpec("convex_hull", params))
        return len(self.shapes) - 1

    def register_triangle_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> int:
        verts = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
        idx = np.ascontiguousarray(indices, dtype=np.int32).reshape(-1)
        self.shapes.append(ShapeSpec("triangle_mesh", dict(vertices=verts, indices=idx)))
        return len(self.shapes) - 1

    def add_bodies(
        self,
        shape_id: int | np.ndarray,
        masses: float | np.ndarray,
        positions: np.ndarray,
        orientations: Optional[np.ndarray] = None,
        lin_vels: Optional[np.ndarray] = None,
        ang_vels: Optional[np.ndarray] = None,
        frictions: float | np.ndarray = 0.7,
        colors: Optional[np.ndarray] = None,
    ) -> None:
        pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        n = len(pos)
        if n == 0:
            return
        sid = np.full(n, int(shape_id), dtype=np.int32) if np.ndim(shape_id) == 0 else np.asarray(shape_id, dtype=np.int32)
        m = np.full(n, float(masses), dtype=np.float32) if np.ndim(masses) == 0 else np.asarray(masses, dtype=np.float32)
        if orientations is None:
            orn = np.zeros((n, 4), dtype=np.float32)
            orn[:, 3] = 1.0
        else:
            orn = np.ascontiguousarray(orientations, dtype=np.float32).reshape(n, 4)
        lv = np.zeros((n, 3), dtype=np.float32) if lin_vels is None else np.ascontiguousarray(lin_vels, dtype=np.float32).reshape(n, 3)
        av = np.zeros((n, 3), dtype=np.float32) if ang_vels is None else np.ascontiguousarray(ang_vels, dtype=np.float32).reshape(n, 3)
        fr = np.full(n, float(frictions), dtype=np.float32) if np.ndim(frictions) == 0 else np.asarray(frictions, dtype=np.float32)
        if colors is None:
            col = np.tile(np.array([0.45, 0.72, 0.92], dtype=np.float32), (n, 1))
        elif np.asarray(colors).ndim == 1:
            col = np.tile(np.asarray(colors, dtype=np.float32).reshape(1, 3), (n, 1))
        else:
            col = np.ascontiguousarray(colors, dtype=np.float32).reshape(n, 3)

        self._shape_ids.append(sid)
        self._masses.append(m)
        self._positions.append(pos)
        self._orientations.append(orn)
        self._lin_vels.append(lv)
        self._ang_vels.append(av)
        self._frictions.append(fr)
        self._colors.append(col)

    def finalize(self) -> "SceneSpec":
        if self._positions:
            self.shape_ids = np.concatenate(self._shape_ids)
            self.masses = np.concatenate(self._masses)
            self.positions = np.concatenate(self._positions)
            self.orientations = np.concatenate(self._orientations)
            self.lin_vels = np.concatenate(self._lin_vels)
            self.ang_vels = np.concatenate(self._ang_vels)
            self.frictions = np.concatenate(self._frictions)
            self.colors = np.concatenate(self._colors)
        else:
            self.shape_ids = np.zeros(0, dtype=np.int32)
            self.masses = np.zeros(0, dtype=np.float32)
            self.positions = np.zeros((0, 3), dtype=np.float32)
            self.orientations = np.zeros((0, 4), dtype=np.float32)
            self.lin_vels = np.zeros((0, 3), dtype=np.float32)
            self.ang_vels = np.zeros((0, 3), dtype=np.float32)
            self.frictions = np.zeros(0, dtype=np.float32)
            self.colors = np.zeros((0, 3), dtype=np.float32)
        return self

    @property
    def num_dynamic(self) -> int:
        if self.positions is None:
            self.finalize()
        return len(self.positions)

    @property
    def num_bodies(self) -> int:
        return self.num_dynamic + (1 if self.ground_plane else 0)


class PhysicsBackend:
    """Batched, stage-decomposable physics backend interface."""

    name: str = "base"
    capabilities: dict[str, bool] = {}

    def build(self, spec: SceneSpec) -> None:
        raise NotImplementedError

    def broadphase(self) -> int:
        raise NotImplementedError

    def narrowphase(self) -> int:
        raise NotImplementedError

    def solve(self, dt: float) -> None:
        raise NotImplementedError

    def step(self, dt: float) -> StageTimings:
        raise NotImplementedError

    def raycast_batch(
        self, origins: np.ndarray, directions: np.ndarray, max_dist: float = 200.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cast M rays in batch. Returns (hit_dist (M,), hit_normal (M,3), hit_body (M,)) with -1 on miss."""
        raise NotImplementedError

    def get_transforms(self) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous (positions (num_bodies, 3), orientations (num_bodies, 4) xyzw) in spec body order."""
        raise NotImplementedError

    def get_contact_debug(self, max_contacts: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (points (K,3), normals (K,3), depths (K,)) for contact visualization."""
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)

    def get_pair_debug(self, max_pairs: int = 4096) -> np.ndarray:
        """Return (M, 2) int32 overlapping body pairs for broadphase visualization."""
        return np.zeros((0, 2), np.int32)

    # ------------------------------------------------------------------
    # Unified per-engine mouse picking API:
    #   start_pick / drag_pick / stop_pick / get_pick_segment
    #
    # Default implementation uses soft external forces (damped spring
    # wrench applied via set_external_wrench / clear_external_wrenches).
    # Engines with native constraint or perturbation picking (Bullet 4
    # P2P constraints, MuJoCo-Warp xfrc_applied) override accordingly.
    # ------------------------------------------------------------------

    _pick_body: int = -1
    _pick_local_a: Optional[np.ndarray] = None
    _pick_target: Optional[np.ndarray] = None
    _pick_omega: float = 28.0   # rad/s natural frequency (~4.5 Hz soft spring)
    _pick_zeta: float = 0.85    # damping ratio

    def _ray_to_pick_body(self, hit_id: int) -> int:
        """Map raycast hit ID (shape/geom/body) to engine dynamic body ID, or -1 if static/unpickable."""
        return int(hit_id)

    def get_body_kinematics(self, body_id: int) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Return (pos (3,), quat_xyzw (4,), lin_vel (3,), ang_vel (3,), mass) for `body_id`, or None."""
        return None

    def set_external_wrench(self, body_id: int, force: np.ndarray, torque: np.ndarray) -> None:
        """Apply world-space external force (3,) and torque (3,) at CoM on `body_id`."""
        pass

    def clear_external_wrenches(self) -> None:
        """Clear any previously applied picking external wrenches."""
        pass

    @staticmethod
    def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = q[:3]
        w = float(q[3])
        t = 2.0 * np.cross(u, v)
        return v + w * t + np.cross(u, t)

    @staticmethod
    def _qrot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        u = -q[:3]
        w = float(q[3])
        t = 2.0 * np.cross(u, v)
        return v + w * t + np.cross(u, t)

    def start_pick(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray, max_dist: float = 2000.0
    ) -> Optional[float]:
        """Cast a ray and grab the hit dynamic body. Returns hit distance (>0) or None."""
        self.stop_pick()
        ro = np.asarray(ray_origin, dtype=np.float32).reshape(1, 3)
        rd = np.asarray(ray_dir, dtype=np.float32).reshape(1, 3)
        rd = rd / max(float(np.linalg.norm(rd)), 1e-9)
        dist, _nrm, hit_ids = self.raycast_batch(ro, rd, max_dist=max_dist)
        if len(hit_ids) == 0 or int(hit_ids[0]) < 0 or float(dist[0]) <= 0.0:
            return None
        body_id = self._ray_to_pick_body(int(hit_ids[0]))
        if body_id < 0:
            return None
        kin = self.get_body_kinematics(body_id)
        if kin is None:
            return None
        pos, orn, _lv, _av, mass = kin
        if mass <= 0.0:
            return None
        hit_d = float(dist[0])
        hit_pt = (ro[0] + rd[0] * hit_d).astype(np.float64)
        self._pick_body = body_id
        self._pick_local_a = self._qrot_inv(orn.astype(np.float64), hit_pt - pos.astype(np.float64))
        self._pick_target = hit_pt
        return hit_d

    def drag_pick(self, ray_origin: np.ndarray, ray_dir: np.ndarray, hit_dist: float) -> None:
        """Move the active pick target along the cursor ray."""
        if self._pick_body < 0:
            return
        ro = np.asarray(ray_origin, dtype=np.float64).reshape(3)
        rd = np.asarray(ray_dir, dtype=np.float64).reshape(3)
        rd = rd / max(float(np.linalg.norm(rd)), 1e-9)
        self._pick_target = ro + rd * float(hit_dist)

    def stop_pick(self) -> None:
        """Release any active pick and clear external forces."""
        if self._pick_body >= 0:
            self.clear_external_wrenches()
        self._pick_body = -1
        self._pick_local_a = None
        self._pick_target = None

    def get_pick_segment(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Return (world_point_on_body, target_point) for tether visualization, or None."""
        if self._pick_body < 0 or self._pick_local_a is None or self._pick_target is None:
            return None
        kin = self.get_body_kinematics(self._pick_body)
        if kin is None:
            return None
        pos, orn, _lv, _av, _mass = kin
        world_a = pos.astype(np.float64) + self._qrot(orn.astype(np.float64), self._pick_local_a)
        return world_a.astype(np.float32), self._pick_target.astype(np.float32)

    def _apply_pick_forces(self) -> None:
        """Apply soft damped-spring external wrench to the currently picked body (default fallback)."""
        if self._pick_body < 0 or self._pick_local_a is None or self._pick_target is None:
            return
        kin = self.get_body_kinematics(self._pick_body)
        if kin is None:
            return
        pos, orn, lv, av, mass = kin
        if mass <= 0.0:
            return
        r = self._qrot(orn.astype(np.float64), self._pick_local_a)
        world_a = pos.astype(np.float64) + r
        vel_a = lv.astype(np.float64) + np.cross(av.astype(np.float64), r)
        w = self._pick_omega
        kp = mass * (w * w)
        kd = 2.0 * self._pick_zeta * mass * w
        force = kp * (self._pick_target - world_a) - kd * vel_a
        # Clamp peak acceleration to keep soft picking stable on large mouse jumps
        max_f = mass * 300.0
        fn = float(np.linalg.norm(force))
        if fn > max_f:
            force *= max_f / fn
        torque = np.cross(r, force) - (0.15 * mass * w) * av.astype(np.float64)
        self.set_external_wrench(self._pick_body, force.astype(np.float32), torque.astype(np.float32))

    def close(self) -> None:
        self.stop_pick()
