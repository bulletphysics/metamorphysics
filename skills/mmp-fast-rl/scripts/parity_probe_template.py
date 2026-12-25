"""Reusable Stage 3 Physics Parity Probe scaffold (Source Simulator vs. Bullet 4 / TDS).

Adapt `step_source` and `step_mmp` for your robot and run BEFORE porting PPO.
Compares:
  - Probe A: Zero-action drop / stand (base z, joint angles, projected gravity, acc^2)
  - Probe B: Identical seeded N(0, 1) action sequence
"""
import argparse
import numpy as np


def summarize_probe(name: str, steps: list[int], src_hist: dict, mmp_hist: dict):
    print(f"\n=== Parity Probe: {name} ===")
    print(f"{'step':>5s} | {'z_src':>7s} {'z_mmp':>7s} | {'q_err':>8s} | {'acc2_src':>10s} {'acc2_mmp':>10s}")
    print("-" * 62)
    for t in steps:
        z_s = float(src_hist["base_z"][t].mean())
        z_m = float(mmp_hist["base_z"][t].mean())
        q_err = float(np.abs(src_hist["joint_pos"][t] - mmp_hist["joint_pos"][t]).mean())
        a_s = float(src_hist["acc2"][t].mean())
        a_m = float(mmp_hist["acc2"][t].mean())
        print(f"{t:5d} | {z_s:7.4f} {z_m:7.4f} | {q_err:8.4f} | {a_s:10.2f} {a_m:10.2f}")


def main():
    p = argparse.ArgumentParser(description="Stage 3 Physics Parity Probe Template")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(
        f"Template ready (num_envs={args.num_envs}, steps={args.steps}, seed={args.seed}).\n"
        "Wire `step_source(actions)` and `step_mmp(actions)` to log base_z, joint_pos, and acc2 "
        "(computed at the exact source cadence, e.g. 20 ms control step vs 5 ms substep)."
    )


if __name__ == "__main__":
    main()
