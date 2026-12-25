"""Newton's model -> the tables of Metamorphysics' engines, by way of the MuJoCo model that Newton's SolverMuJoCo makes of it:
so gains, limits, friction and contact stiffness mean the same to both solvers."""

import mujoco
import newton
import numpy as np
from newton import JointType

try:
    from metamorphysics.tds_bake.coop.model import from_mujoco
except ModuleNotFoundError:  # a checkout, with bindings/tds in PYTHONPATH
    from tds_bake.coop.model import from_mujoco

TARGET_Q, TARGET_QD, TARGET_BOTH, TARGET_BALL, CTRL = range(5)  # where an actuator's control comes from
JOINTS = (JointType.PRISMATIC, JointType.REVOLUTE, JointType.BALL, JointType.FIXED, JointType.FREE, JointType.D6)
SAME = """joint_type joint_X_c joint_dof_dim joint_axis joint_armature joint_friction joint_damping joint_target_ke joint_target_kd
  joint_target_mode joint_effort_limit joint_limit_lower joint_limit_upper joint_limit_ke joint_limit_kd body_mass body_com body_inertia"""
SAME_SHAPES = "shape_type shape_transform shape_scale shape_material_mu"  # the kernel holds one robot: these must not differ


def worlds_of(model):
    return max(model.world_count, 1)


def robot(model, ground_only=False):
    """The robot of every world (a CoopModel), and where its joints and actuators are in Newton's arrays (two dicts of numpy arrays).

    ground_only: leave out contacts with anything but the ground plane, instead of refusing the model."""
    _refuse(_different_worlds(model) + ["particles"] * bool(model.particle_count)
            + ["kinematic bodies"] * bool((model.body_flags.numpy() & newton.BodyFlags.KINEMATIC).any()))  # fmt: skip
    # (only converts the model: no room for contacts, no welds for roots that may become kinematic)
    source = newton.solvers.SolverMuJoCo(model, njmax=1, nconmax=1, kinematic_switchable_roots=False)
    _refuse(_unsupported(source.mj_model, ground_only))
    try:
        tables = from_mujoco(source.mj_model)
    except AssertionError as e:
        raise NotImplementedError(f"SolverMetamorphysics: {e}") from e
    return tables, _joints(model, source), _actuators(model, source)


def _refuse(problems):
    if problems:
        raise NotImplementedError("SolverMetamorphysics does not simulate " + ", ".join(problems))


def _different_worlds(model):
    n = worlds_of(model)
    if model.joint_count % n or model.body_count % n:
        return ["worlds with different robots"]
    owned = model.shape_world.numpy() >= 0
    values = {name: getattr(model, name, None) for name in (SAME + " " + SAME_SHAPES).split()}
    values = {name: x.numpy() for name, x in values.items() if x is not None and len(x)}
    values = {name: x[owned] if name in SAME_SHAPES.split() else x for name, x in values.items()}
    return [f"worlds that differ in {name}" for name, x in values.items() if len(x) % n or not (x.reshape(n, -1) == x.reshape(n, -1)[0]).all()]


def _unsupported(m, ground_only):
    o = m.opt
    found = {
        "closed loops and other equality constraints": m.neq,
        "tendons": m.ntendon,
        "gravity compensation": m.body_gravcomp.any(),
        "air drag and wind": o.density or o.viscosity or o.wind.any(),
        "actuator dynamics": m.na,
    }
    found = [name for name, there in found.items() if there]
    pairs = [] if ground_only else _other_contacts(m)
    if pairs:
        a, b = (m.geom(g).name for g in pairs[0])
        found.append(f"contacts between anything but a robot and the ground plane ({len(pairs)} pairs of shapes could touch, such as {a!r} and {b!r}; "
                     "ground_only=True leaves them out)")  # fmt: skip
    return found


def _other_contacts(m):
    """The pairs of shapes that MuJoCo would let collide, without those of the ground plane."""
    body, weld, plane = m.geom_bodyid, m.body_weldid, m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    a, b = np.triu_indices(m.ngeom, 1)
    wa, wb = weld[body[a]], weld[body[b]]
    may = (m.geom_contype[a] & m.geom_conaffinity[b]) | (m.geom_contype[b] & m.geom_conaffinity[a])
    may = (may != 0) & (wa != wb) & ~plane[a] & ~plane[b]
    if not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT:
        above = weld[m.body_parentid[weld]]
        may &= ~(((above[wa] == wb) & (wb != 0)) | ((above[wb] == wa) & (wa != 0)))
    low, high = np.minimum(body[a], body[b]), np.maximum(body[a], body[b])
    may &= ~np.isin((low << 16) + high, m.exclude_signature)
    explicit = [(x, y) for x, y in zip(m.pair_geom1, m.pair_geom2) if not (plane[x] or plane[y])]
    return list(zip(a[may], b[may])) + explicit


def _joints(model, source):
    """Per joint of a world: its type, its places in Newton's arrays and in the engine's (row, dof; -1: none), its bodies, its axes."""
    m, count = source.mj_model, model.joint_count // worlds_of(model)
    first = {}  # the first MuJoCo joint of a Newton joint
    for i, j in enumerate(source.mjc_jnt_to_newton_jnt.numpy()[0]):
        first.setdefault(int(j), i)

    def newton_table(name):
        return getattr(model, name).numpy()[:count].astype(np.int32)

    def engine_table(addresses):
        return np.array([addresses[first[j]] if j in first else -1 for j in range(count)], np.int32)

    types, axes = newton_table("joint_type"), newton_table("joint_dof_dim").reshape(count, 2)
    _refuse([f"{JointType(t).name} joints" for t in sorted(set(types.tolist())) if t not in JOINTS])
    return dict(type=types, q=newton_table("joint_q_start"), qd=newton_table("joint_qd_start"), row=engine_table(m.jnt_qposadr),
                dof=engine_table(m.jnt_dofadr), linear=axes[:, 0].copy(), angular=axes[:, 1].copy(), child=newton_table("joint_child"),
                parent=newton_table("joint_parent"))  # fmt: skip


def _actuators(model, source):
    """Per actuator: the kind of its control, the index of that in the first world, and what turns a target into the control."""
    m = source.mj_model

    def table(name):
        x = getattr(source, "mjc_actuator_" + name)
        return np.zeros(m.nu, np.int32) if x is None else x.numpy()

    origin, index, target = table("ctrl_source"), table("to_newton_idx"), table("to_newton_target_q_idx")
    axis, ball, direct = table("to_target_q_axis_idx"), table("to_newton_ball_jnt"), source.mjc_actuator_to_newton_actuator
    out = {name: np.zeros(m.nu, np.int32) for name in ("kind", "index", "dof", "axis", "joint")}
    out |= {name: np.zeros(m.nu, np.float32) for name in ("ke", "kd")}
    for a in range(m.nu):  # (the encoding of these tables: SolverMuJoCo)
        if origin[a] != 0:
            row = dict(kind=CTRL, index=direct.numpy()[0, a])
        elif index[a] <= -2:
            _refuse(["velocity targets of ball joints"] * bool(axis[a] >= 0))
            row = dict(kind=TARGET_QD, dof=-(index[a] + 2))
        elif index[a] == -1:
            _refuse(["an actuator without a target"])
        elif axis[a] >= 0:
            row = dict(kind=TARGET_BALL, index=target[a], axis=axis[a], joint=ball[a])
        else:
            ke, kd = -m.actuator_biasprm[a, 1:3]
            row = dict(kind=TARGET_BOTH if axis[a] == -2 else TARGET_Q, index=target[a], dof=index[a], ke=ke, kd=kd)
        for name, x in row.items():
            out[name][a] = x
    return out
