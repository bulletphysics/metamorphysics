"""Tables of the cooperative engine (one warp of 32 threads per world) from a MuJoCo model.

The engine simulates one articulated tree on a ground plane with MuJoCo's definitions (see tds_bake/coop/__init__.py):
the tables below are everything the generated CUDA kernel needs. Bodies without joints are merged into their nearest
moving ancestor (a rigid attachment: the same dynamics with fewer bodies), so that every moving body is one lane.

Supported: one free joint at the root or a fixed base, hinge, slide and ball joints (several on a body are links of their own), position / motor actuators on joints
(fixed gain, affine bias, force and control ranges), joint limits, armature, damping, a plane, and sphere, capsule and box
geoms that collide with the plane (condim 3, pyramidal friction cone). Contacts between the bodies are not simulated.

A ball joint has a quaternion (w, x, y, z) in qpos and its angular velocity in the body's frame in qvel. Up to three
actuators drive it, each along one axis of that frame (MuJoCo's gear "1 0 0", "0 1 0", "0 0 1"): the position a position
actuator controls is that component of the joint's rotation vector (axis times angle).
"""

from __future__ import annotations

import numpy as np

FREE, BALL, SLIDE, HINGE = 0, 1, 2, 3


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def _mat_to_quat(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd)."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = np.array([s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _skew2(v):
    """|v|^2 E - v v^T: the inertia of a unit point mass at offset v."""
    return np.dot(v, v) * np.eye(3) - np.outer(v, v)


class CoopModel:
    """The tables (numpy arrays) and sizes of a model; ``from_mujoco`` builds one."""

    def summary(self):
        return (f"coop model: {self.nb} moving bodies, nv {self.nv}, nq {self.nq}, {self.nu} actuators, {self.nl + self.nbl} limited joints, "
                f"{self.nc} contact candidates, M nnz {self.nm}, longest dof chain {self.maxd}, tree depth {self.maxdepth}")


def from_mujoco(m, max_contacts=None, actuators=None):
    """CoopModel of a compiled mujoco.MjModel (float64 tables; the kernel rounds them to float32).

    actuators: the indices of the actuators to simulate, at most one per dof; ctrl has one row for each (default: all).
    Newton's MuJoCo models, for example, have a position actuator and a motor on every dof."""
    import mujoco

    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    c = CoopModel()
    c.mj = m
    # ---- links: bodies with joints, in MuJoCo's (topological) order. A body with several joints is a chain of links with one
    #      joint each, massless but for the last one, which is the body
    links = [(b, j) for b in range(1, m.nbody) for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
    idx = {b: i for i, (b, _) in enumerate(links)}
    first = [i == 0 or links[i - 1][0] != b for i, (b, _) in enumerate(links)]
    anc = np.full(m.nbody, -1)  # nearest moving ancestor-or-self of every body (-1: the world)
    for b in range(1, m.nbody):
        anc[b] = b if b in idx else anc[m.body_parentid[b]]

    def rel(b, a):
        """(R, p) of body b's frame in body a's frame at qpos0 (a = -1: the world)."""
        Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        if a < 0:
            return Rb.copy(), pb.copy()
        Ra, pa = d.xmat[a].reshape(3, 3), d.xpos[a]
        return Ra.T @ Rb, Ra.T @ (pb - pa)

    nb = len(links)
    assert 1 <= nb <= 64, f"coop engine: {nb} joints, 1 to 64"
    c.nb = nb
    c.body_parent = np.array([i - 1 if not first[i] else idx.get(anc[m.body_parentid[b]], -1) for i, (b, _) in enumerate(links)], np.int32)
    c.body_depth = np.zeros(nb, np.int32)
    for i in range(nb):
        c.body_depth[i] = 0 if c.body_parent[i] < 0 else c.body_depth[c.body_parent[i]] + 1
    c.maxdepth = int(c.body_depth.max())
    # the body's frame in its moving parent's frame at qpos0 with its own joints at zero: MuJoCo's body_pos and body_quat
    # composed over the merged bodies between them (the frames of joint-free bodies are rigid)
    c.body_pos = np.zeros((nb, 3))
    c.body_quat = np.tile([1.0, 0, 0, 0], (nb, 1))
    for i, (b, _) in enumerate(links):
        if not first[i]:
            continue
        # chain of bodies from the moving parent (exclusive) to b (inclusive)
        R, p = np.eye(3), np.zeros(3)
        chain = []
        x = b
        while x != (links[c.body_parent[i]][0] if c.body_parent[i] >= 0 else 0) and x != 0:
            chain.append(x)
            x = m.body_parentid[x]
        for x in reversed(chain):
            Rx = _quat_to_mat(m.body_quat[x])
            p = p + R @ m.body_pos[x]
            R = R @ Rx
        c.body_pos[i], c.body_quat[i] = p, _mat_to_quat(R)
    # ---- joints: one per link
    c.jnt_type = np.zeros(nb, np.int32)
    c.jnt_axis = np.zeros((nb, 3))
    c.jnt_pos = np.zeros((nb, 3))
    c.body_qposadr = np.zeros(nb, np.int32)
    c.body_dofadr = np.zeros(nb, np.int32)
    c.body_dofnum = np.zeros(nb, np.int32)
    for i, (b, j) in enumerate(links):
        t = int(m.jnt_type[j])
        assert t != FREE or c.body_parent[i] < 0, "coop engine: a free joint only at the root"
        zero = [1, 0, 0, 0] if t == BALL else [0]
        assert t == FREE or np.allclose(m.qpos0[m.jnt_qposadr[j]:][:len(zero)], zero, atol=1e-12), "coop engine: qpos0 of the joints must be 0"
        c.jnt_type[i], c.jnt_axis[i], c.jnt_pos[i] = t, m.jnt_axis[j], m.jnt_pos[j]
        c.body_qposadr[i], c.body_dofadr[i], c.body_dofnum[i] = m.jnt_qposadr[j], m.jnt_dofadr[j], {FREE: 6, BALL: 3}.get(t, 1)
    c.nv, c.nq = int(m.nv), int(m.nq)
    c.free = bool(c.jnt_type[0] == FREE)
    # ---- inertia of every moving body with the bodies merged into it, in its frame
    c.body_mass = np.zeros(nb)
    c.body_ipos = np.zeros((nb, 3))
    c.body_inertia = np.zeros((nb, 6))  # xx yy zz xy xz yz about the center of mass, body frame
    for b, i in idx.items():
        parts = [x for x in range(1, m.nbody) if anc[x] == b]
        mass, cs, Is = [], [], []
        for x in parts:
            R, p = rel(x, b)
            Ri = R @ _quat_to_mat(m.body_iquat[x])
            mass.append(m.body_mass[x])
            cs.append(p + R @ m.body_ipos[x])
            Is.append(Ri @ np.diag(m.body_inertia[x]) @ Ri.T)
        M = sum(mass)
        C = sum(mi * ci for mi, ci in zip(mass, cs)) / max(M, 1e-30)
        I = sum(Ii + mi * _skew2(ci - C) for mi, ci, Ii in zip(mass, cs, Is))
        c.body_mass[i], c.body_ipos[i] = M, C
        c.body_inertia[i] = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    # ---- degrees of freedom: MuJoCo's order (parents first)
    nv = c.nv
    c.dof_body = np.repeat(np.arange(nb, dtype=np.int32), c.body_dofnum)
    c.dof_parent = m.dof_parentid.astype(np.int32).copy()
    assert not m.jnt_stiffness.any() and not m.dof_frictionloss.any(), "coop engine: no joint springs, no dry friction"
    c.dof_armature, c.dof_damping, c.dof_invweight0 = m.dof_armature.copy(), m.dof_damping.copy(), m.dof_invweight0.copy()
    c.dof_depth = np.zeros(nv, np.int32)
    for k in range(nv):
        c.dof_depth[k] = 0 if c.dof_parent[k] < 0 else c.dof_depth[c.dof_parent[k]] + 1
    c.maxd = int(c.dof_depth.max()) + 1
    c.dof_chain = np.full((nv, c.maxd), -1, np.int32)  # ancestors-or-self of each dof, root first: dof_chain[k][dof_depth[a]] = a
    for k in range(nv):
        x = k
        while x >= 0:
            c.dof_chain[k, c.dof_depth[x]] = x
            x = c.dof_parent[x]
    # tree-sparse lower triangle of M: row k holds (k, k), (k, parent), (k, grandparent), ... at m_adr[k] + (depth k - depth j)
    c.m_adr = np.zeros(nv, np.int32)
    n = 0
    for k in range(nv):
        c.m_adr[k] = n
        n += c.dof_depth[k] + 1
    c.nm = n
    c.m_row = np.zeros(c.nm, np.int32)
    c.m_col = np.zeros(c.nm, np.int32)
    for k in range(nv):
        for t in range(c.dof_depth[k] + 1):
            c.m_row[c.m_adr[k] + t] = k
            c.m_col[c.m_adr[k] + t] = c.dof_chain[k, c.dof_depth[k] - t]
    # entries (k, j) with k a strict descendant of j, grouped by the column j (for M x and its transpose part)
    cols = [[e for e in range(c.nm) if c.m_col[e] == j and c.m_row[e] != j] for j in range(nv)]
    c.mcol_adr = np.cumsum([0] + [len(x) for x in cols]).astype(np.int32)
    c.mcol_ent = np.array([e for x in cols for e in x] or [0], np.int32)
    # the dofs that move each body (its chain, root first) and their bit mask
    c.body_last = np.array([c.body_dofadr[i] + c.body_dofnum[i] - 1 for i in range(nb)], np.int32)
    c.body_mask = np.zeros(nb, np.uint64)
    for i in range(nb):
        mask = 0
        for t in range(c.dof_depth[c.body_last[i]] + 1):
            mask |= 1 << int(c.dof_chain[c.body_last[i], t])
        c.body_mask[i] = mask
    assert nv <= 64, "coop engine: at most 64 dofs (one 64-bit mask per chain)"
    # ---- actuators on joints: force = gain ctrl + b0 + b1 q + b2 qd (MuJoCo's fixed gain and affine bias), times the gear;
    #      on a ball joint q is the component of its rotation vector along the actuator's axis
    used = range(m.nu) if actuators is None else list(actuators)
    c.nu = len(used)
    c.act_dof = np.zeros(c.nu, np.int32)
    c.act_qpos = np.zeros(c.nu, np.int32)
    c.act_gear, c.act_gain = np.zeros(c.nu), np.zeros(c.nu)
    c.act_bias = np.zeros((c.nu, 3))
    c.act_ctrlrange = np.tile([-np.inf, np.inf], (c.nu, 1))
    c.act_forcerange = np.tile([-np.inf, np.inf], (c.nu, 1))
    for a, u in enumerate(used):
        assert m.actuator_trntype[u] == 0 and m.actuator_dyntype[u] == 0 and m.actuator_gaintype[u] == 0, "coop engine: joint actuators, no dynamics, fixed gain"
        assert m.actuator_biastype[u] in (0, 1), "coop engine: no or affine bias"
        j = m.actuator_trnid[u, 0]
        assert m.jnt_type[j] != FREE, "coop engine: an actuator on a free joint"
        axis = 0
        if m.jnt_type[j] == BALL:
            axes = np.flatnonzero(m.actuator_gear[u, :3])
            assert len(axes) == 1, "coop engine: an actuator of a ball joint acts along one of its axes (gear)"
            axis = int(axes[0])
        c.act_dof[a], c.act_qpos[a] = m.jnt_dofadr[j] + axis, m.jnt_qposadr[j]
        c.act_gear[a], c.act_gain[a] = m.actuator_gear[u, axis], m.actuator_gainprm[u, 0]
        if m.actuator_biastype[u] == 1:
            c.act_bias[a] = m.actuator_biasprm[u, :3]
        if m.actuator_ctrllimited[u]:
            c.act_ctrlrange[a] = m.actuator_ctrlrange[u]
        if m.actuator_forcelimited[u]:
            c.act_forcerange[a] = m.actuator_forcerange[u]
        if m.jnt_type[j] != BALL and m.jnt_actfrclimited[j]:  # the joint's clamp: its only actuator's
            r = np.sort(m.jnt_actfrcrange[j] / c.act_gear[a])
            assert not m.actuator_forcelimited[u] or np.allclose(r, c.act_forcerange[a]), "coop engine: jnt_actfrcrange differs from forcerange"
            c.act_forcerange[a] = r
    # ---- joint limits (hinge and slide)
    lim = [j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] in (HINGE, SLIDE)]
    c.nl = len(lim)
    c.lim_qpos = np.array([m.jnt_qposadr[j] for j in lim] or [0], np.int32)
    c.lim_dof = np.array([m.jnt_dofadr[j] for j in lim] or [0], np.int32)
    c.lim_range = np.array([m.jnt_range[j] for j in lim] or [[0, 0]])
    c.lim_margin = np.array([m.jnt_margin[j] for j in lim] or [0.0])
    c.lim_solref = np.array([m.jnt_solref[j] for j in lim] or [[0.02, 1]])
    c.lim_solimp = np.array([m.jnt_solimp[j] for j in lim] or [[0.9, 0.95, 0.001, 0.5, 2]])
    # ---- limits of ball joints: on the angle, one range for all axes
    ball = [j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] == BALL]
    c.nbl = len(ball)
    c.blim_body = np.array([links.index((m.jnt_bodyid[j], j)) for j in ball] or [0], np.int32)
    c.blim_range = np.array([m.jnt_range[j].max() for j in ball] or [0.0])
    c.blim_margin = np.array([m.jnt_margin[j] for j in ball] or [0.0])
    c.blim_solref = np.array([m.jnt_solref[j] for j in ball] or [[0.02, 1]])
    c.blim_solimp = np.array([m.jnt_solimp[j] for j in ball] or [[0.9, 0.95, 0.001, 0.5, 2]])
    # ---- the plane and the contact candidates against it: every sphere, both end spheres of every capsule, and the corners
    #      of every box (spheres of radius 0)
    planes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    assert len(planes) == 1, "coop engine: exactly one plane"
    pg = planes[0]
    c.plane_normal, c.plane_pos = d.geom_xmat[pg].reshape(3, 3)[:, 2].copy(), d.geom_xpos[pg].copy()
    cand = []
    for g in range(m.ngeom):
        if g == pg or not ((m.geom_contype[g] & m.geom_conaffinity[pg]) or (m.geom_contype[pg] & m.geom_conaffinity[g])):
            continue
        b = m.geom_bodyid[g]
        if anc[b] < 0:
            continue  # a geom of the world or of a body welded to it
        t = int(m.geom_type[g])
        assert t in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_BOX), \
            f"coop engine: geom {g} ({mujoco.mjtGeom(t).name}) collides with the plane: only spheres, capsules and boxes"
        R, p = rel(b, anc[b])
        gp = p + R @ m.geom_pos[g]
        gR = R @ _quat_to_mat(m.geom_quat[g])
        # the pair's parameters (MuJoCo's mixing for equal priorities)
        assert m.geom_priority[g] == m.geom_priority[pg], "coop engine: equal geom priorities"
        assert max(m.geom_condim[g], m.geom_condim[pg]) == 3, "coop engine: condim 3"
        if hasattr(m, "geom_solmix"):  # MuJoCo 3: weights of the average; a contact acts at dist < margin - gap
            s1, s2 = m.geom_solmix[g], m.geom_solmix[pg]
            mix = 0.5 if (s1 < 1e-15 and s2 < 1e-15) else (s1 / (s1 + s2) if s1 >= 1e-15 and s2 >= 1e-15 else (0.0 if s1 < 1e-15 else 1.0))
            margin, gap = max(m.geom_margin[g], m.geom_margin[pg]), max(m.geom_gap[g], m.geom_gap[pg])
        else:  # MuJoCo 4: the plain average; a contact acts at dist < margin, the gap only reports contacts earlier
            mix, margin, gap = 0.5, m.geom_margin[g] + m.geom_margin[pg], 0.0
        solref = mix * m.geom_solref[g] + (1 - mix) * m.geom_solref[pg]
        solimp = mix * m.geom_solimp[g] + (1 - mix) * m.geom_solimp[pg]
        fric = max(m.geom_friction[g][0], m.geom_friction[pg][0])
        iw = m.body_invweight0[b][0] + m.body_invweight0[m.geom_bodyid[pg]][0]
        r = m.geom_size[g][0]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            ends = [(gp, 0)]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            r = 0.0
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            ends = [(gp + gR @ (s * m.geom_size[g]), 0) for s in corners]
        else:
            ax = gR[:, 2] * m.geom_size[g][1]
            ends = [(gp + ax, 1), (gp - ax, 1)]
        for e, kind in ends:
            cand.append(dict(body=idx[anc[b]], pos=e, radius=r, kind=kind, axis=gR[:, 2].copy(), invweight=iw, friction=fric,
                             margin=margin, gap=gap, solref=solref, solimp=solimp, geom=g))
    c.nc = len(cand)
    c.cand = cand
    c.max_contacts = int(max_contacts or c.nc)
    # ---- options
    o = m.opt
    assert o.cone == 0, "coop engine: pyramidal friction cones"
    assert o.integrator in (0, 3), "coop engine: Euler or implicitfast"
    assert getattr(o, "solmix", 0) == 0, "coop engine: solver parameters of a pair are averaged"
    harmless = ("FILTERPARENT", "MIDPHASE", "NATIVECCD", "MULTICCD", "ISLAND", "SENSOR", "AUTORESET")  # no effect on this model
    flags = int(o.disableflags) & ~sum(int(getattr(mujoco.mjtDisableBit, "mjDSBL_" + f, 0)) for f in harmless)
    assert o.noslip_iterations == 0 and flags == 0, "coop engine: no noslip, default flags"
    c.timestep, c.gravity = float(o.timestep), o.gravity.copy()
    c.iterations, c.impratio = int(o.iterations), float(o.impratio)
    c.tolerance = max(float(o.tolerance), 1e-6)  # float32 does not resolve less, the iterations would be wasted (as in MuJoCo-Warp)
    c.implicit = o.integrator == 3
    return c
