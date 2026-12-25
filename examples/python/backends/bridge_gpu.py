"""Zero-copy GPU Warp kernels bridging Bullet 4 CUDA and Newton Physics (STEEL / MuJoCo-Warp).

Enables true mixed-engine pipelines directly on the GPU without host readbacks:
  - Bullet 4 Broadphase + Narrowphase (SAT/Clip) -> Newton STEEL or MuJoCo-Warp Solver
  - Newton Broadphase + Narrowphase (SAP/NxN)    -> Bullet 4 PGS Solver
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .protocol import SceneSpec, StageTimings

_KERNELS = None


def _get_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import warp as wp

    @wp.kernel
    def b4_state_to_newton(
        b4_bodies: wp.array(dtype=wp.float32),
        body_stride: int,
        has_ground: int,
        body_q: wp.array(dtype=wp.transform),
        body_qd: wp.array(dtype=wp.spatial_vector),
    ):
        i = wp.tid()
        base = (i + has_ground) * body_stride
        p = wp.vec3(b4_bodies[base + 0], b4_bodies[base + 1], b4_bodies[base + 2])
        q = wp.quat(b4_bodies[base + 4], b4_bodies[base + 5], b4_bodies[base + 6], b4_bodies[base + 7])
        lv = wp.vec3(b4_bodies[base + 8], b4_bodies[base + 9], b4_bodies[base + 10])
        av = wp.vec3(b4_bodies[base + 12], b4_bodies[base + 13], b4_bodies[base + 14])
        body_q[i] = wp.transform(p, q)
        body_qd[i] = wp.spatial_vector(lv[0], lv[1], lv[2], av[0], av[1], av[2])

    @wp.kernel
    def newton_state_to_b4(
        body_q: wp.array(dtype=wp.transform),
        body_qd: wp.array(dtype=wp.spatial_vector),
        has_ground: int,
        body_stride: int,
        b4_bodies: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        base = (i + has_ground) * body_stride
        xf = body_q[i]
        p = wp.transform_get_translation(xf)
        q = wp.transform_get_rotation(xf)
        qd = body_qd[i]
        b4_bodies[base + 0] = p[0]
        b4_bodies[base + 1] = p[1]
        b4_bodies[base + 2] = p[2]
        b4_bodies[base + 4] = q[0]
        b4_bodies[base + 5] = q[1]
        b4_bodies[base + 6] = q[2]
        b4_bodies[base + 7] = q[3]
        b4_bodies[base + 8] = qd[0]
        b4_bodies[base + 9] = qd[1]
        b4_bodies[base + 10] = qd[2]
        b4_bodies[base + 12] = qd[3]
        b4_bodies[base + 13] = qd[4]
        b4_bodies[base + 14] = qd[5]

    @wp.kernel
    def b4_contacts_to_newton(
        b4_floats: wp.array(dtype=wp.float32),
        b4_ints: wp.array(dtype=wp.int32),
        stride: int,
        num_manifolds: int,
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=wp.int32),
        max_out: int,
        out_shape0: wp.array(dtype=wp.int32),
        out_shape1: wp.array(dtype=wp.int32),
        out_p0: wp.array(dtype=wp.vec3),
        out_p1: wp.array(dtype=wp.vec3),
        out_normal: wp.array(dtype=wp.vec3),
        out_offset0: wp.array(dtype=wp.vec3),
        out_offset1: wp.array(dtype=wp.vec3),
        out_margin0: wp.array(dtype=wp.float32),
        out_margin1: wp.array(dtype=wp.float32),
        out_count: wp.array(dtype=wp.int32),
    ):
        m = wp.tid()
        if m >= num_manifolds:
            return
        base = m * stride
        npts = wp.int32(b4_floats[base + 19])
        if npts <= 0:
            return
        if npts > 4:
            npts = 4
        body_a = wp.abs(b4_ints[base + 22])
        body_b = wp.abs(b4_ints[base + 23])
        # Bullet 4 normal points B -> A; Newton normal points shape0 -> shape1 => shape0=B, shape1=A.
        s0 = body_b
        s1 = body_a
        n = wp.vec3(b4_floats[base + 16], b4_floats[base + 17], b4_floats[base + 18])
        b0 = shape_body[s0]
        b1 = shape_body[s1]
        inv0 = wp.transform_inverse(body_q[b0]) if b0 >= 0 else wp.transform_identity()
        inv1 = wp.transform_inverse(body_q[b1]) if b1 >= 0 else wp.transform_identity()

        slot0 = wp.atomic_add(out_count, 0, npts)
        for k in range(npts):
            idx = slot0 + k
            if idx >= max_out:
                return
            pb = wp.vec3(b4_floats[base + 4 * k], b4_floats[base + 4 * k + 1], b4_floats[base + 4 * k + 2])
            depth = b4_floats[base + 4 * k + 3]
            pa = pb + depth * n
            out_shape0[idx] = s0
            out_shape1[idx] = s1
            out_p0[idx] = wp.transform_point(inv0, pb)
            out_p1[idx] = wp.transform_point(inv1, pa)
            out_normal[idx] = n
            out_offset0[idx] = wp.vec3(0.0, 0.0, 0.0)
            out_offset1[idx] = wp.vec3(0.0, 0.0, 0.0)
            out_margin0[idx] = 0.0
            out_margin1[idx] = 0.0

    @wp.kernel
    def newton_contacts_to_b4(
        in_shape0: wp.array(dtype=wp.int32),
        in_shape1: wp.array(dtype=wp.int32),
        in_p0: wp.array(dtype=wp.vec3),
        in_p1: wp.array(dtype=wp.vec3),
        in_normal: wp.array(dtype=wp.vec3),
        in_count: wp.array(dtype=wp.int32),
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=wp.int32),
        stride: int,
        friction_cmp: wp.int32,
        max_out: int,
        out_floats: wp.array(dtype=wp.float32),
        out_ints: wp.array(dtype=wp.int32),
    ):
        c = wp.tid()
        cnt = in_count[0]
        if c >= cnt or c >= max_out:
            return
        s0 = in_shape0[c]
        s1 = in_shape1[c]
        b0 = shape_body[s0]
        b1 = shape_body[s1]
        wp0 = wp.transform_point(body_q[b0], in_p0[c]) if b0 >= 0 else in_p0[c]
        wp1 = wp.transform_point(body_q[b1], in_p1[c]) if b1 >= 0 else in_p1[c]
        n = in_normal[c]  # shape0 -> shape1 == B -> A
        depth = wp.dot(wp1 - wp0, n)

        base = c * stride
        out_floats[base + 0] = wp0[0]
        out_floats[base + 1] = wp0[1]
        out_floats[base + 2] = wp0[2]
        out_floats[base + 3] = depth
        for k in range(4, 16):
            out_floats[base + k] = 0.0
        out_floats[base + 16] = n[0]
        out_floats[base + 17] = n[1]
        out_floats[base + 18] = n[2]
        out_floats[base + 19] = 1.0  # 1 contact point per Newton row
        out_ints[base + 20] = friction_cmp  # restitution=0 (low 16), friction (high 16)
        out_ints[base + 21] = -1  # batchIdx
        out_ints[base + 22] = s1  # bodyA = shape1
        out_ints[base + 23] = s0  # bodyB = shape0
        out_ints[base + 24] = -1  # childIndexA
        out_ints[base + 25] = -1  # childIndexB
        out_ints[base + 26] = 0
        out_ints[base + 27] = 0

    _KERNELS = (b4_state_to_newton, newton_state_to_b4, b4_contacts_to_newton, newton_contacts_to_b4)
    return _KERNELS


class MixedPipeline:
    """Mixes any Collision Engine (`bullet4` or `newton`) with any Solver Engine (`bullet4_pgs`, `newton_steel`, `mujoco_warp`)
    directly on the GPU using zero-copy Warp bridge kernels."""

    def __init__(
        self,
        spec: SceneSpec,
        *,
        collision_engine: str = "bullet4",
        solver_engine: str = "newton_steel",
        device: int = 0,
        b4_broadphase: str = "sap",
        newton_broadphase: str = "sap",
        steel_mode: str = "colored",
        iterations: int = 12,
    ):
        import metamorphysics as mmp
        import warp as wp
        from .bullet4_backend import Bullet4Backend
        from .mujoco_warp_backend import MuJoCoWarpBackend
        from .newton_backend import NewtonBackend

        self.spec = spec.finalize()
        self.collision_engine = collision_engine
        self.solver_engine = solver_engine
        self.device_str = f"cuda:{device}"
        self.has_ground = 1 if self.spec.ground_plane else 0
        self.body_stride = mmp.struct_layout["MMP_RigidBodyData"]["size"] // 4
        self.contact_stride = mmp.struct_layout["MMP_Contact4"]["size"] // 4

        self.b4: Optional[Bullet4Backend] = None
        self.nw: Optional[NewtonBackend] = None
        self.mjw: Optional[MuJoCoWarpBackend] = None

        if solver_engine == "mujoco_warp":
            self.collision_engine = "mujoco_warp"
            self.mjw = MuJoCoWarpBackend(
                broadphase=newton_broadphase,
                iterations=max(iterations, 20),
                device=self.device_str,
            )
            self.mjw.build(self.spec)
            self._b4_ext_contacts = None
            return

        need_b4 = collision_engine == "bullet4" or solver_engine.startswith("bullet4")
        need_newton = collision_engine == "newton" or solver_engine == "newton_steel"

        if need_b4:
            b4_solver = "primal_newton" if solver_engine == "bullet4_primal_newton" else "pgs"
            self.b4 = Bullet4Backend(solver=b4_solver, broadphase=b4_broadphase, device=device)
            self.b4.build(self.spec)

        if need_newton:
            self.nw = NewtonBackend(
                solver="steel",
                broadphase=newton_broadphase,
                iterations=iterations,
                steel_mode=steel_mode,
                device=self.device_str,
            )
            self.nw.build(self.spec)

        # Preallocate GPU scratch buffer for Newton -> Bullet 4 contact conversion
        self._b4_ext_contacts = None
        if collision_engine == "newton" and solver_engine.startswith("bullet4"):
            max_c = self.nw.contacts.rigid_contact_max
            self._b4_ext_contacts = wp.zeros(max_c * self.contact_stride, dtype=wp.float32, device=self.device_str)
            self._b4_ext_contacts_i = wp.array(
                ptr=self._b4_ext_contacts.ptr, shape=(max_c * self.contact_stride,), dtype=wp.int32, device=self.device_str
            )

    def _b4_body_view(self):
        import warp as wp

        n = self.b4.world.num_bodies
        return wp.array(
            ptr=self.b4.world.bodies_ptr, shape=(n * self.body_stride,), dtype=wp.float32, device=self.device_str
        )

    def step(self, dt: float) -> StageTimings:
        import warp as wp

        # Fast unmixed paths
        if self.mjw is not None:
            return self.mjw.step(dt)
        if self.collision_engine == "bullet4" and self.solver_engine.startswith("bullet4"):
            return self.b4.step(dt)
        if self.collision_engine == "newton" and self.solver_engine == "newton_steel":
            return self.nw.step(dt)

        k_b4_to_nw, k_nw_to_b4, k_b4c_to_nw, k_nwc_to_b4 = _get_kernels()
        wp.synchronize()
        t0 = time.perf_counter()

        if self.collision_engine == "bullet4" and self.solver_engine in ("newton_steel", "mujoco_warp"):
            # 1. Sync Newton state -> Bullet 4 GPU bodies, run Bullet 4 broadphase + narrowphase
            b4_bodies = self._b4_body_view()
            wp.launch(
                k_nw_to_b4,
                dim=self.nw.model.body_count,
                inputs=[self.nw.state_in.body_q, self.nw.state_in.body_qd, self.has_ground, self.body_stride, b4_bodies],
                device=self.device_str,
            )
            wp.synchronize()
            t_sync = time.perf_counter()

            num_pairs = self.b4.broadphase()
            num_manifolds = self.b4.narrowphase()
            self.b4.world.synchronize()
            t_col = time.perf_counter()

            # 2. Convert Bullet 4 contacts -> Newton Contacts directly on GPU
            c = self.nw.contacts
            c.rigid_contact_count.zero_()
            if num_manifolds > 0:
                c_f = wp.array(
                    ptr=self.b4.world.contacts_ptr,
                    shape=(num_manifolds * self.contact_stride,),
                    dtype=wp.float32,
                    device=self.device_str,
                )
                c_i = wp.array(
                    ptr=self.b4.world.contacts_ptr,
                    shape=(num_manifolds * self.contact_stride,),
                    dtype=wp.int32,
                    device=self.device_str,
                )
                wp.launch(
                    k_b4c_to_nw,
                    dim=num_manifolds,
                    inputs=[
                        c_f, c_i, self.contact_stride, num_manifolds,
                        self.nw.state_in.body_q, self.nw.model.shape_body, c.rigid_contact_max,
                        c.rigid_contact_shape0, c.rigid_contact_shape1,
                        c.rigid_contact_point0, c.rigid_contact_point1,
                        c.rigid_contact_normal, c.rigid_contact_offset0, c.rigid_contact_offset1,
                        c.rigid_contact_margin0, c.rigid_contact_margin1, c.rigid_contact_count,
                    ],
                    device=self.device_str,
                )
            wp.synchronize()
            t_br = time.perf_counter()
            num_pts = int(c.rigid_contact_count.numpy()[0])

            # 3. Solve with Newton STEEL or MuJoCo-Warp using Bullet 4's contacts!
            self.nw.solve(dt, contacts=c)
            wp.synchronize()
            t_end = time.perf_counter()
            return StageTimings(
                narrowphase_ms=(t_col - t_sync) * 1e3,
                bridge_ms=((t_sync - t0) + (t_br - t_col)) * 1e3,
                solve_ms=(t_end - t_br) * 1e3,
                total_ms=(t_end - t0) * 1e3,
                num_pairs=num_pairs,
                num_contacts=num_pts,
            )

        # Collision = Newton, Solver = Bullet 4 PGS / Primal Newton!
        b4_bodies = self._b4_body_view()
        wp.launch(
            k_b4_to_nw,
            dim=self.nw.model.body_count,
            inputs=[b4_bodies, self.body_stride, self.has_ground, self.nw.state_in.body_q, self.nw.state_in.body_qd],
            device=self.device_str,
        )
        wp.synchronize()
        t_sync = time.perf_counter()

        num_pairs, num_contacts = self.nw.collide()
        wp.synchronize()
        t_col = time.perf_counter()

        max_c = self.nw.contacts.rigid_contact_max
        nc = min(num_contacts, max_c)
        if nc > 0:
            mu_u16 = min(65535, max(0, int(round(self.spec.ground_friction * 65535.0))))
            fric_cmp = int(np.uint32(mu_u16 << 16).view(np.int32))
            c = self.nw.contacts
            wp.launch(
                k_nwc_to_b4,
                dim=nc,
                inputs=[
                    c.rigid_contact_shape0, c.rigid_contact_shape1,
                    c.rigid_contact_point0, c.rigid_contact_point1,
                    c.rigid_contact_normal, c.rigid_contact_count,
                    self.nw.state_in.body_q, self.nw.model.shape_body,
                    self.contact_stride, int(fric_cmp), max_c,
                    self._b4_ext_contacts, self._b4_ext_contacts_i,
                ],
                device=self.device_str,
            )
        wp.synchronize()
        t_br = time.perf_counter()

        self.b4.solve(dt, num_contacts=nc, contacts_ptr=int(self._b4_ext_contacts.ptr) if nc > 0 else 0)
        self.b4.world.synchronize()
        t_end = time.perf_counter()
        return StageTimings(
            narrowphase_ms=(t_col - t_sync) * 1e3,
            bridge_ms=((t_sync - t0) + (t_br - t_col)) * 1e3,
            solve_ms=(t_end - t_br) * 1e3,
            total_ms=(t_end - t0) * 1e3,
            num_pairs=num_pairs,
            num_contacts=nc,
        )

    def get_transforms(self) -> tuple[np.ndarray, np.ndarray]:
        if self.mjw is not None:
            return self.mjw.get_transforms()
        if self.solver_engine.startswith("bullet4"):
            return self.b4.get_transforms()
        return self.nw.get_transforms()

    def get_contact_debug(self, max_contacts: int = 2048):
        if self.mjw is not None:
            return self.mjw.get_contact_debug(max_contacts)
        if self.collision_engine == "bullet4":
            return self.b4.get_contact_debug(max_contacts)
        return self.nw.get_contact_debug(max_contacts)

    def get_pair_debug(self, max_pairs: int = 4096):
        if self.mjw is not None:
            return self.mjw.get_pair_debug(max_pairs)
        if self.collision_engine == "bullet4":
            return self.b4.get_pair_debug(max_pairs)
        return self.nw.get_pair_debug(max_pairs)

    def _solver_backend(self):
        if self.mjw is not None:
            return self.mjw
        if self.solver_engine.startswith("bullet4"):
            return self.b4
        return self.nw

    def start_pick(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray, max_dist: float = 2000.0
    ) -> Optional[float]:
        return self._solver_backend().start_pick(ray_origin, ray_dir, max_dist=max_dist)

    def drag_pick(self, ray_origin: np.ndarray, ray_dir: np.ndarray, hit_dist: float) -> None:
        self._solver_backend().drag_pick(ray_origin, ray_dir, hit_dist)

    def stop_pick(self) -> None:
        self._solver_backend().stop_pick()

    def get_pick_segment(self):
        return self._solver_backend().get_pick_segment()

    def close(self) -> None:
        if self.b4:
            self.b4.close()
        if self.nw:
            self.nw.close()
        if self.mjw:
            self.mjw.close()
