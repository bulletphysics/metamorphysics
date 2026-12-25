"""Coupled Articulated + Rigid-Body Primal Newton Demo (CPU & CUDA, zero TDS required).

Demonstrates Bullet 4's native B4_SOLVER_PRIMAL_NEWTON solving a floating articulated robot
and a stacked dynamic rigid box simultaneously over Bullet 4 contact manifolds.
"""
import argparse
import numpy as np
import metamorphysics as mmp


def run(device: str, steps: int):
    w = mmp.World(device=device, max_bodies=16, max_pairs_per_body=32)
    w.set_solver("primal_newton")
    w.set_primal_newton(iterations=12, cg_iterations=32, tolerance=1e-6)
    w.set_gravity([0.0, 0.0, -9.81])

    w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0), friction=0.8)
    base_body = w.add_body(4.0, [0.0, 0.0, 0.105], shape=w.register_box_shape(0.25, 0.25, 0.10), friction=0.8)
    arm_body = w.add_body(1.0, [0.35, 0.0, 0.105], shape=w.register_box_shape(0.10, 0.03, 0.03), friction=0.8)
    block_body = w.add_body(3.0, [0.0, 0.0, 0.32], shape=w.register_box_shape(0.10, 0.10, 0.10), friction=0.8)

    model = w.add_robot_model(
        floating=True,
        parent=[-1, 0],
        joint=[0, 1],
        rotation=[[0, 0, 0, 1], [0, 0, 0, 1]],
        translation=[[0, 0, 0], [0.28, 0, 0]],
        axis=[[0, 0, 1], [0, 0, 1]],
        armature=[0.0, 0.01],
        effort_limit=[-1.0, 50.0],
        damping=[0.0, 0.2],
        mass=[4.0, 1.0],
        com=[[0, 0, 0], [0.08, 0, 0]],
        inertia=[[0.06, 0.06, 0.06, 0, 0, 0], [0.01, 0.02, 0.02, 0, 0, 0]],
        link_body=[0, 1],
        link_rotation=[[0, 0, 0, 1], [0, 0, 0, 1]],
        link_translation=[[0, 0, 0], [0.08, 0, 0]],
    )
    group = w.add_robot_group(model, [base_body, arm_body], [0], [[0.0, 0.0, 0.0]])
    w.set_robot_array(group, "q", np.array([[0.0, 0.0, 0.105, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32))
    w.set_robot_array(group, "control", np.array([[0.0, 20.0, 2.0, 0.0]], dtype=np.float32))
    w.finalize()

    for _ in range(steps):
        w.step(1.0 / 240.0)
    states = np.asarray(w.get_body_states())
    print(
        f"[{device}/primal_newton] robot base_z={states[base_body, 2]:.5f} m (exp ~0.10), "
        f"stacked block_z={states[block_body, 2]:.5f} m (exp ~0.30)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--steps", type=int, default=360)
    args = ap.parse_args()
    run(args.device, args.steps)
