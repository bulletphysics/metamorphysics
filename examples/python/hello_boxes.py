"""Hello Boxes: minimal Bullet 4 / Metamorphysics demo comparing CPU, CUDA, PGS, and Primal Newton."""
import argparse
import time
import numpy as np
import metamorphysics as mmp


def run(device: str, solver: str, nx: int, ny: int, nz: int, steps: int):
    n_boxes = nx * ny * nz
    w = mmp.World(device=device, max_bodies=n_boxes + 8, max_pairs_per_body=64)
    w.set_solver(solver)
    w.set_gravity([0.0, 0.0, -9.81])
    w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0), friction=0.7)
    box = w.register_box_shape(0.05, 0.05, 0.05)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                x = (i - 0.5 * (nx - 1)) * 0.12
                y = (j - 0.5 * (ny - 1)) * 0.12
                z = 0.055 + k * 0.11
                w.add_body(1.0, [x, y, z], shape=box, friction=0.7)
    w.finalize()

    dt = 1.0 / 240.0
    t0 = time.perf_counter()
    for _ in range(steps):
        w.step(dt)
    w.synchronize()
    wall = time.perf_counter() - t0
    states = np.asarray(w.get_body_states())
    zs = states[1:, 2]
    print(
        f"[{device}/{solver}] {n_boxes} boxes x {steps} steps in {wall*1e3:.1f} ms "
        f"({steps/wall:.0f} Hz) | min_z={zs.min():.4f} max_z={zs.max():.4f} "
        f"| deterministic={mmp.is_cross_platform_deterministic()}"
    )


def main():
    p = argparse.ArgumentParser(description="Bullet 4 / Metamorphysics box stack example.")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--solver", default="pgs", choices=("pgs", "primal_newton"))
    p.add_argument("--grid", type=int, nargs=3, default=[3, 3, 4], metavar=("NX", "NY", "NZ"))
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()
    run(args.device, args.solver, args.grid[0], args.grid[1], args.grid[2], args.steps)


if __name__ == "__main__":
    main()
