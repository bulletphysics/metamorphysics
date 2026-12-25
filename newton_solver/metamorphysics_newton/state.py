"""Newton's state and control <-> the engine's arrays (MuJoCo's conventions, of shape (rows, worlds)), as Warp kernels.

                Newton                                                  the engine
free joint      the joint's frame seen from its parent's; the           the body's frame in the world; the origin's velocity;
                center of mass's velocity; angular velocity, both       angular velocity in the body's frame
                in the parent's frame
ball joint      rotation, angular velocity in the parent's frame        ... in the body's frame
quaternions     x y z w                                                 w x y z
"""

import warp as wp
from newton import JointType

from .model import CTRL, TARGET_BALL, TARGET_BOTH, TARGET_Q, TARGET_QD

FREE, BALL = int(JointType.FREE), int(JointType.BALL)


@wp.struct
class Joints:  # of one world (model.py: _joints), but for the frames
    type: wp.array[int]
    q: wp.array[int]
    qd: wp.array[int]
    row: wp.array[int]
    dof: wp.array[int]
    linear: wp.array[int]
    angular: wp.array[int]
    child: wp.array[int]
    parent: wp.array[int]
    axis: wp.array[wp.vec3]
    X_p: wp.array[wp.transform]  # of all worlds
    X_c: wp.array[wp.transform]
    com: wp.array[wp.vec3]  # of the bodies
    count: int
    bodies: int
    coords: int
    dofs: int


@wp.struct
class Actuators:  # of one world (model.py: _actuators)
    kind: wp.array[int]
    index: wp.array[int]
    dof: wp.array[int]
    axis: wp.array[int]
    joint: wp.array[int]
    ke: wp.array[float]
    kd: wp.array[float]


@wp.func
def vec_at(a: wp.array[float], i: int):
    return wp.vec3(a[i], a[i + 1], a[i + 2])


@wp.func
def quat_at(a: wp.array[float], i: int):
    return wp.normalize(wp.quat(a[i], a[i + 1], a[i + 2], a[i + 3]))


@wp.func
def vec_row(a: wp.array2d[float], i: int, w: int):
    return wp.vec3(a[i, w], a[i + 1, w], a[i + 2, w])


@wp.func
def quat_row(a: wp.array2d[float], i: int, w: int):
    return wp.normalize(wp.quat(a[i + 1, w], a[i + 2, w], a[i + 3, w], a[i, w]))


@wp.func
def set_vec(a: wp.array[float], i: int, v: wp.vec3):
    for k in range(3):
        a[i + k] = v[k]


@wp.func
def set_quat(a: wp.array[float], i: int, q: wp.quat):
    for k in range(4):
        a[i + k] = q[k]


@wp.func
def set_vec_row(a: wp.array2d[float], i: int, w: int, v: wp.vec3):
    for k in range(3):
        a[i + k, w] = v[k]


@wp.func
def set_quat_row(a: wp.array2d[float], i: int, w: int, q: wp.quat):
    a[i, w] = q[3]
    for k in range(3):
        a[i + 1 + k, w] = q[k]


@wp.func
def ball_to_body(joint_q: wp.array[float], i: int, X_c: wp.quat):
    """From the ball joint's frame on the parent to the frame of its body."""
    return X_c * wp.quat_inverse(quat_at(joint_q, i))


@wp.kernel(enable_backward=False)
def load(J: Joints, joint_q: wp.array[float], joint_qd: wp.array[float], qpos: wp.array2d[float], qvel: wp.array2d[float]):
    j, w = wp.tid()
    row, dof = J.row[j], J.dof[j]
    if row < 0:
        return
    q, qd = w * J.coords + J.q[j], w * J.dofs + J.qd[j]
    X_p, X_c = J.X_p[w * J.count + j], J.X_c[w * J.count + j]
    if J.type[j] == FREE:
        X = X_p * wp.transform(vec_at(joint_q, q), quat_at(joint_q, q + 3)) * wp.transform_inverse(X_c)
        omega = wp.quat_rotate(X_p.q, vec_at(joint_qd, qd + 3))
        com = wp.quat_rotate(X.q, J.com[w * J.bodies + J.child[j]])
        set_vec_row(qpos, row, w, X.p)
        set_quat_row(qpos, row + 3, w, X.q)
        set_vec_row(qvel, dof, w, wp.quat_rotate(X_p.q, vec_at(joint_qd, qd)) - wp.cross(omega, com))
        set_vec_row(qvel, dof + 3, w, wp.quat_rotate_inv(X.q, omega))
    elif J.type[j] == BALL:
        set_quat_row(qpos, row, w, X_c.q * quat_at(joint_q, q) * wp.quat_inverse(X_c.q))
        set_vec_row(qvel, dof, w, wp.quat_rotate(ball_to_body(joint_q, q, X_c.q), vec_at(joint_qd, qd)))
    else:
        for i in range(J.linear[j] + J.angular[j]):
            qpos[row + i, w] = joint_q[q + i]
            qvel[dof + i, w] = joint_qd[qd + i]


@wp.kernel(enable_backward=False)
def store(J: Joints, qpos: wp.array2d[float], qvel: wp.array2d[float], joint_q: wp.array[float], joint_qd: wp.array[float]):
    j, w = wp.tid()
    row, dof = J.row[j], J.dof[j]
    if row < 0:
        return
    q, qd = w * J.coords + J.q[j], w * J.dofs + J.qd[j]
    X_p, X_c = J.X_p[w * J.count + j], J.X_c[w * J.count + j]
    if J.type[j] == FREE:
        X = wp.transform(vec_row(qpos, row, w), quat_row(qpos, row + 3, w))
        local = wp.transform_inverse(X_p) * X * X_c
        omega = wp.quat_rotate(X.q, vec_row(qvel, dof + 3, w))
        com = wp.quat_rotate(X.q, J.com[w * J.bodies + J.child[j]])
        set_vec(joint_q, q, local.p)
        set_quat(joint_q, q + 3, local.q)
        set_vec(joint_qd, qd, wp.quat_rotate_inv(X_p.q, vec_row(qvel, dof, w) + wp.cross(omega, com)))
        set_vec(joint_qd, qd + 3, wp.quat_rotate_inv(X_p.q, omega))
    elif J.type[j] == BALL:
        set_quat(joint_q, q, wp.quat_inverse(X_c.q) * quat_row(qpos, row, w) * X_c.q)
        set_vec(joint_qd, qd, wp.quat_rotate_inv(ball_to_body(joint_q, q, X_c.q), vec_row(qvel, dof, w)))
    else:
        for i in range(J.linear[j] + J.angular[j]):
            joint_q[q + i] = qpos[row + i, w]
            joint_qd[qd + i] = qvel[dof + i, w]


@wp.kernel(enable_backward=False)
def load_control(A: Actuators, J: Joints, targets: int, controls: int, target_q: wp.array[float], target_qd: wp.array[float],
                 mujoco_ctrl: wp.array[float], ctrl: wp.array2d[float]):  # fmt: skip
    """targets, controls: the lengths of target_q and mujoco_ctrl of a world."""
    a, w = wp.tid()
    kind, q, qd = A.kind[a], w * targets + A.index[a], w * J.dofs + A.dof[a]
    if kind == TARGET_Q:
        ctrl[a, w] = target_q[q]
    elif kind == TARGET_QD:
        ctrl[a, w] = target_qd[qd]
    elif kind == TARGET_BOTH:
        ctrl[a, w] = A.ke[a] * target_q[q] + A.kd[a] * target_qd[qd]
    elif kind == TARGET_BALL:  # the rotation vector of the target
        r = quat_at(target_q, q)
        v = wp.vec3(r[0], r[1], r[2]) * wp.where(r[3] < 0.0, -1.0, 1.0)
        s = wp.length(v)
        v = v * wp.where(s > 1.0e-9, 2.0 * wp.atan2(s, wp.abs(r[3])) / wp.max(s, 1.0e-9), 2.0)
        ctrl[a, w] = wp.quat_rotate(J.X_c[w * J.count + A.joint[a]].q, v)[A.axis[a]]
    elif kind == CTRL:
        ctrl[a, w] = mujoco_ctrl[w * controls + A.index[a]]


@wp.kernel(enable_backward=False)
def load_forces(J: Joints, joint_q: wp.array[float], joint_f: wp.array[float], body_q: wp.array[wp.transform], body_f: wp.array[wp.spatial_vector],
                below: wp.array2d[wp.spatial_vector], force: wp.array2d[float]):  # fmt: skip
    """The dofs' forces: joint_f, and what the bodies' wrenches (at their centers of mass, in the world's axes) do to the joints.

    below (bodies, worlds): scratch, the wrench on everything that hangs on a body, seen from the first body."""
    w = wp.tid()
    b0, j0, q0, qd0 = w * J.bodies, w * J.count, w * J.coords, w * J.dofs
    center = wp.transform_get_translation(body_q[b0])
    for b in range(J.bodies):
        push = wp.spatial_top(body_f[b0 + b])
        com = wp.transform_point(body_q[b0 + b], J.com[b0 + b]) - center
        below[b, w] = wp.spatial_vector(push, wp.spatial_bottom(body_f[b0 + b]) + wp.cross(com, push))
    for i in range(J.count):
        j = J.count - 1 - i  # the last joints first: a joint comes after its parent's
        child, parent, dof, qd = J.child[j], J.parent[j], J.dof[j], qd0 + J.qd[j]
        W = below[child, w]
        q_p = J.X_p[j0 + j].q  # the joint's axes
        if parent >= 0:
            below[parent, w] = below[parent, w] + W
            q_p = body_q[b0 + parent].q * q_p
        if dof < 0:
            continue
        X = body_q[b0 + child]
        X_c = J.X_c[j0 + j]
        f = wp.spatial_top(W)
        if J.type[j] == FREE:  # joint_f: a wrench at the center of mass, in the world's axes; the engine's: at the origin
            g = vec_at(joint_f, qd)
            torque = wp.spatial_bottom(W) - wp.cross(X.p - center, f) + wp.cross(wp.quat_rotate(X.q, J.com[b0 + child]), g)
            set_vec_row(force, dof, w, f + g)
            set_vec_row(force, dof + 3, w, wp.quat_rotate_inv(X.q, torque + vec_at(joint_f, qd + 3)))
            continue
        torque = wp.spatial_bottom(W) - wp.cross(wp.transform_point(X, X_c.p) - center, f)
        if J.type[j] == BALL:
            own = wp.quat_rotate(ball_to_body(joint_q, q0 + J.q[j], X_c.q), vec_at(joint_f, qd))
            set_vec_row(force, dof, w, wp.quat_rotate_inv(X.q, torque) + own)
        else:
            for k in range(J.linear[j] + J.angular[j]):
                axis = J.axis[J.qd[j] + k]
                if k < J.linear[j]:
                    force[dof + k, w] = wp.dot(wp.quat_rotate(q_p, axis), f) + joint_f[qd + k]
                else:  # every angle turns the axes after it
                    force[dof + k, w] = wp.dot(wp.quat_rotate(q_p, axis), torque) + joint_f[qd + k]
                    q_p = q_p * wp.quat_from_axis_angle(axis, joint_q[q0 + J.q[j] + k])


@wp.kernel(enable_backward=False)
def reset_rows(mask: wp.array[wp.bool], per_world: int, start: wp.array[float], state: wp.array[float]):
    i, w = wp.tid()
    if not mask or mask[w]:
        state[w * per_world + i] = start[w * per_world + i]


@wp.kernel(enable_backward=False)
def clear(mask: wp.array[wp.bool], a: wp.array2d[float]):
    i, w = wp.tid()
    if not mask or mask[w]:
        a[i, w] = 0.0
