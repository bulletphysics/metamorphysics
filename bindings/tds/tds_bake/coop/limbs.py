"""The kernel text of src/newton/limb_kernel.h for a model: a trunk with limbs, one limb (or several short ones) a GPU thread.

``layout`` cuts the robot into the trunk (the root and every body with several children, with all bodies between them) and
chains, and deals the chains out to the lanes. The links a lane holds at a level must have the same type of joint in all lanes;
a lane that has no such link gets a massless one on a locked joint.
"""

import numpy as np

from .codegen import WORDS, _f, read_kernel

FREE, BALL, SLIDE, HINGE = range(4)
MIXED = -2  # the parent of a level's links differs between the lanes
LOCKED = 1e10  # the armature of a joint that is not there


def layout(c, lanes=None):
    """(slots, levels, trunk): slots[lane][slot] is a body of the CoopModel or -1; the last len(trunk) slots are the trunk's."""
    children = [[k for k in range(c.nb) if c.body_parent[k] == b] for b in range(c.nb)]
    trunk = {0}
    for b in range(c.nb):
        if len(children[b]) > 1:
            while b > 0:
                trunk.add(b)
                b = c.body_parent[b]
    trunk = sorted(trunk)
    chains = []
    for b in range(c.nb):
        if b not in trunk and c.body_parent[b] in trunk:
            chain = [b]
            while children[chain[-1]]:
                chain += children[chain[-1]]
            chains.append(chain)
    chains.sort(key=len, reverse=True)  # (stable: the model's order among equals)
    assert chains, "limb engine: a robot with at least one limb"
    longest = len(chains[0])
    for n in ([lanes] if lanes else [1, 2, 4, 8]):  # the fewest lanes that need no more levels than the longest chain
        own = [[] for _ in range(n)]
        for chain in chains:
            min(own, key=lambda x: (len(x) + len(chain) > longest, len(x))).extend(chain)
        if max(map(len, own)) == longest or n == (lanes or 8):
            break
    # one sequence of joint types that holds every lane's as a subsequence
    types = []
    for bodies in sorted(own, key=len, reverse=True):
        at = 0
        for b in bodies:
            while at < len(types) and types[at] != c.jnt_type[b]:
                at += 1
            if at == len(types):
                types.append(c.jnt_type[b])
            at += 1
    slots = []
    for bodies in own:
        row, at = [], 0
        for b in bodies:
            while types[at] != c.jnt_type[b]:
                row.append(-1)
                at += 1
            row.append(b)
            at += 1
        slots.append(row + [-1] * (len(types) - len(row)) + trunk)
    return slots, len(types), trunk


def _mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axes(c, b):
    """The link's axes in the body's frame: z along a hinge."""
    if c.jnt_type[b] != HINGE:
        return np.eye(3)
    z = c.jnt_axis[b] / np.linalg.norm(c.jnt_axis[b])
    x = np.eye(3)[(np.abs(z).argmax() + 1) % 3]
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def _anchor(c, b):
    return np.zeros(3) if c.jnt_type[b] == FREE else c.jnt_pos[b]


def _soft(c, solref, solimp):
    """Stiffness, damping, dmin, dmax - dmin, 1 / width: what nw_kbimp computes from solref and solimp, as far as it is constant."""
    dmin, dmax = np.clip(solimp[:2], 1e-4, 0.9999)
    tc, dr = max(solref[0], 2 * c.timestep), solref[1]
    k = -solref[0] / dmax**2 if solref[0] <= 0 else 1 / (dmax * tc * dr)**2
    b = -solref[1] / dmax if solref[1] <= 0 else 2 / (dmax * tc)
    assert solimp[2] > 0, "limb engine: solimp with a width"
    return [k, b, dmin, dmax - dmin, 1 / solimp[2]]


def source(c, lanes=None, forces=False):
    """The kernel text for CoopModel c, a file of its own for CUDA or, with lanes=1, for a C++ compiler as well.
    forces: it takes forces on the dofs from outside."""
    assert c.free, "limb engine: a free root"
    assert all(t in (FREE, BALL, HINGE) for t in c.jnt_type), "limb engine: hinges and ball joints"
    assert c.nbl == 0, "limb engine: no limits of ball joints"
    assert np.allclose(c.plane_normal, [0, 0, 1]), "limb engine: a horizontal plane"
    slots, levels, trunk = layout(c, lanes)
    n, ns = len(slots), levels + len(trunk)
    actuator = {int(d): a for a, d in enumerate(c.act_dof)}
    assert len(actuator) == c.nu, "limb engine: one actuator per dof"
    limit = {int(d): i for i, d in enumerate(c.lim_dof[:c.nl])}
    kind = [next(int(c.jnt_type[row[s]]) for row in slots if row[s] >= 0) for s in range(ns)]

    points = [[[] for _ in range(ns)] for _ in range(n)]  # (lane, slot): contact candidates; the trunk's are shared out
    for s in range(ns):
        for k in range(n):
            mine = [x for x in c.cand if x["body"] == slots[k][s]]
            points[k][s] = mine if s < levels else mine[k::n]
    count = [max(len(points[k][s]) for k in range(n)) for s in range(ns)]
    assert max(count) <= 16, "limb engine: at most 16 contact points a link"
    solimp = [x["solimp"] for x in c.cand] + [c.lim_solimp[i] for i in range(c.nl)]
    mid, power = solimp[0][3:5] if solimp else (0.5, 2.0)
    assert np.allclose([x[3:5] for x in solimp], [mid, power]), "limb engine: one midpoint and power for all solimp"

    K = {name: np.zeros((n, ns, *shape), typ) for name, typ, shape in (
        ("PARENT", int, ()), ("QPOS", int, ()), ("QVEL", int, ()), ("CTRL", int, (3,)), ("RANGE", float, (3, 2)), ("DRIVE", float, (3, 9)),
        ("FRAME", float, (12,)), ("BODY", float, (10,)), ("ARMATURE", float, ()), ("LIMIT", float, (9,)), ("SOFT", float, (5,)),
        ("FRICTION", float, ()), ("REACH", float, ()), ("POINT", float, (max(max(count), 1), 5)), ("AXIS", float, (max(max(count), 1), 3)))}
    K["QPOS"][:] = K["QVEL"][:] = K["CTRL"][:] = -1
    K["ARMATURE"][:] = LOCKED
    K["FRAME"][:] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    K["REACH"][:] = -1e30
    K["POINT"][:] = [0, 0, 0, -1e6, 1]  # never below the plane
    K["SOFT"][:] = K["LIMIT"][..., :6] = 1
    K["LIMIT"][..., 6:] = [-1e6, 1e6, 0]
    K["FRICTION"][:] = 1
    for k, row in enumerate(slots):
        for s, b in enumerate(row):
            if b < 0:
                K["PARENT"][k, s] = s - 1 if s > 0 and any(x >= 0 for x in row[:s]) else levels
                continue
            p, dof, ball = int(c.body_parent[b]), int(c.body_dofadr[b]), c.jnt_type[b] == BALL
            above = next((x for x in reversed(row[:min(s, levels)]) if x >= 0), -1)  # (over locked joints)
            K["PARENT"][k, s] = -1 if p < 0 else s - 1 if s < levels and above == p else levels + trunk.index(p)
            K["QPOS"][k, s], K["QVEL"][k, s] = c.body_qposadr[b], dof
            axes, R = _axes(c, b), _mat(c.body_quat[b])
            if p >= 0:
                P = _axes(c, p)
                r = c.body_pos[b] + R @ _anchor(c, b) - _anchor(c, p)
                K["FRAME"][k, s] = [*(P.T @ R @ axes).T.ravel(), *(P.T @ r)]
                arm = c.dof_armature[dof:dof + (3 if ball else 1)]
                assert np.allclose(arm, arm[0]), "limb engine: one armature for the 3 axes of a ball joint"
                K["ARMATURE"][k, s] = arm[0]
            com = c.body_ipos[b] - _anchor(c, b)
            xx, yy, zz, xy, xz, yz = c.body_inertia[b]
            J = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) + c.body_mass[b] * (com @ com * np.eye(3) - np.outer(com, com))
            J, com = axes.T @ J @ axes, axes.T @ com
            K["BODY"][k, s] = [c.body_mass[b], *(c.body_mass[b] * com), J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]]
            for i in range(0 if p < 0 else 3 if ball else 1):
                a = actuator.get(dof + i)
                K["DRIVE"][k, s, i, 7] = c.dof_damping[dof + i]
                if a is not None:
                    turn = 2 * np.pi * abs(c.act_gear[a]) if ball and c.act_gain[a] == -c.act_bias[a][1] else 0
                    K["DRIVE"][k, s, i] = [c.act_gain[a], *c.act_bias[a], c.act_gear[a], *c.act_forcerange[a], c.dof_damping[dof + i], turn]
                    K["CTRL"][k, s, i], K["RANGE"][k, s, i] = a, c.act_ctrlrange[a]
            if dof in limit:
                i = limit[dof]
                K["LIMIT"][k, s] = [*_soft(c, c.lim_solref[i], c.lim_solimp[i]), c.dof_invweight0[dof], *c.lim_range[i], c.lim_margin[i]]
            for i, x in enumerate(points[k][s]):
                assert x["margin"] == x["gap"] == 0, "limb engine: contacts without margin and gap"
                at = axes.T @ (x["pos"] - _anchor(c, b))
                K["POINT"][k, s, i] = [*at, x["radius"], x["invweight"] / c.impratio]
                K["AXIS"][k, s, i] = axes.T @ x["axis"] if x["kind"] == 1 else np.zeros(3)
                K["REACH"][k, s] = max(K["REACH"][k, s], np.linalg.norm(at) + x["radius"])
                soft = _soft(c, x["solref"], x["solimp"])
                assert i == 0 or np.allclose(K["SOFT"][k, s], soft) and K["FRICTION"][k, s] == x["friction"], "limb engine: one contact material a link"
                K["SOFT"][k, s], K["FRICTION"][k, s] = soft, x["friction"]

    parents = [set(K["PARENT"][:, s]) for s in range(ns)]
    loaded = [any(levels + t in x for x in parents[:levels]) or count[levels + t] > 0 for t in range(len(trunk))]
    limited = [any(row[s] >= 0 and int(c.body_dofadr[row[s]]) in limit for row in slots) for s in range(ns)]
    values = dict(LANES=n, LEVELS=levels, TRUNK=len(trunk), MIXED=MIXED, ITERATIONS=c.iterations)
    flags = dict(CAPSULES=any(x["kind"] == 1 for x in c.cand), IMPLICIT=bool(c.implicit), FORCES=forces)
    reals = dict(DT=c.timestep, PLANE_Z=c.plane_pos[2], GRAVITY_X=c.gravity[0], GRAVITY_Y=c.gravity[1], GRAVITY_Z=c.gravity[2], SOLIMP_MID=mid,
                 SOLIMP_POWER=power, SOLIMP_LOW=mid**(1 - power), SOLIMP_HIGH=(1 - mid)**(1 - power))
    lists = dict(BALL=("bool", [t != HINGE for t in kind]), PARENT=("int", [x.pop() if len(x) == 1 else MIXED for x in parents]),
                 POINTS=("int", count), LIMITED=("bool", limited), LOADED=("bool", loaded))
    text = [f"constexpr int {a} = {b};" for a, b in values.items()] + [f"constexpr bool {a} = {int(b)};" for a, b in flags.items()]
    text += [f"constexpr float {a} = {_f(b)};" for a, b in reals.items()]
    text += [f"constexpr {t} {a}[] = {{{', '.join(str(int(x)) for x in v)}}};" for a, (t, v) in lists.items()]
    for name, v in K.items():
        typ, entry = ("int", str) if v.dtype.kind == "i" else ("float", _f)
        text.append(f"__constant__ const {typ} K_{name}{''.join(f'[{d}]' for d in v.shape)} = {{{', '.join(entry(x) for x in v.ravel())}}};")
    return WORDS + "\n".join(text) + "\n" + read_kernel("limb_kernel.h")
