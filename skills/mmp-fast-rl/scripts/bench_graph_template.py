"""Reusable Stage 5 CUDA-Graph Iteration Benchmark scaffold.

Measures steady-state wall time per PPO iteration (excluding setup, graph capture, and logging),
split into collection (physics + task + inference) vs. learning (GAE + PPO minibatch updates).
"""
import statistics
import time


def benchmark_cuda_graph(replay_fn, sync_fn, warmup: int = 5, iters: int = 50, steps_per_iter: int = 0):
    for _ in range(warmup):
        replay_fn()
    sync_fn()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        replay_fn()
        sync_fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    med = statistics.median(times_ms)
    p90 = sorted(times_ms)[int(0.9 * len(times_ms))]
    result = {"median_ms": med, "p90_ms": p90, "min_ms": min(times_ms)}
    if steps_per_iter > 0:
        result["policy_steps_per_sec"] = steps_per_iter / (med / 1000.0)
    return result


if __name__ == "__main__":
    print("Import `benchmark_cuda_graph(replay_fn, sync_fn, ...)` in your env's `tools/bench.py`.")
