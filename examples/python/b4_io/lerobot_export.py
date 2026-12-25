"""Export Bullet 4 .b4 replay dumps to LeRobot Dataset v3.0 format and upload to Hugging Face Hub.

Produces a standard LeRobot v3.0 directory layout:
  out_dir/
    meta/
      info.json
      stats.json
      tasks.jsonl
      episodes/chunk-000/file-000.parquet  (or .jsonl fallback if pyarrow is absent)
    data/
      chunk-000/file-000.parquet           (or .npz fallback if pyarrow is absent)
    sim/
      scene.b4                             (exact self-describing .b4 scene + DNA for physics-free 3D replay!)
    README.md                              (HF Dataset Card)
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from .scene_io import load_b4


def _feature_stats(arr: np.ndarray) -> dict[str, list[float]]:
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "min": arr.min(axis=0).astype(float).tolist(),
        "max": arr.max(axis=0).astype(float).tolist(),
        "mean": arr.mean(axis=0).astype(float).tolist(),
        "std": arr.std(axis=0).astype(float).tolist(),
        "count": [int(len(arr))],
    }


def export_lerobot_v3(
    b4_paths: Sequence[str | os.PathLike],
    out_dir: str | os.PathLike,
    *,
    dataset_name: str = "metamorphysics_b4_episodes",
    task_override: str = "",
) -> Path:
    """Convert one or more .b4 episode dumps into a LeRobot Dataset v3.0 folder (with sim/scene.b4 bundled)."""
    if not b4_paths:
        raise ValueError("Provide at least one .b4 episode file")

    root = Path(out_dir)
    meta_dir = root / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"
    sim_dir = root / "sim"
    for d in (ep_meta_dir, data_dir, sim_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy first episode's .b4 scene into sim/scene.b4 so any Bullet 4 / WebGPU viewer can replay in 3D!
    first_b4 = Path(b4_paths[0])
    shutil.copy2(first_b4, sim_dir / "scene.b4")

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    all_ts: list[float] = []
    all_frame_idx: list[int] = []
    all_ep_idx: list[int] = []
    all_global_idx: list[int] = []
    all_task_idx: list[int] = []
    all_rew: list[float] = []
    all_body_poses: list[np.ndarray] = []

    tasks: list[str] = []
    task_to_id: dict[str, int] = {}
    ep_records: list[dict] = []

    fps = 60.0
    robot_type = "bullet4_rigid"
    global_idx = 0

    for ep_i, p in enumerate(b4_paths):
        doc = load_b4(p)
        if ep_i == 0:
            fps = float(doc.get("fps") or 60.0)
            robot_type = doc.get("robot_type") or doc.get("source_engine") or "bullet4_rigid"
        task = task_override or doc.get("task_description") or doc.get("name") or "physics_episode"
        if task not in task_to_id:
            task_to_id[task] = len(tasks)
            tasks.append(task)
        tid = task_to_id[task]

        frames = doc["frames"]
        ep_start = global_idx
        for f_i, fr in enumerate(frames):
            dp = fr["positions"]
            dq = fr["orientations"]
            poses_flat = np.concatenate([dp.ravel(), dq.ravel()]).astype(np.float32)
            obs = fr["obs_state"] if len(fr["obs_state"]) > 0 else poses_flat
            act = fr["action"] if len(fr["action"]) > 0 else np.zeros(1, dtype=np.float32)

            all_obs.append(obs.astype(np.float32))
            all_act.append(act.astype(np.float32))
            all_body_poses.append(poses_flat)
            all_ts.append(float(fr["sim_time"]))
            all_frame_idx.append(f_i)
            all_ep_idx.append(ep_i)
            all_global_idx.append(global_idx)
            all_task_idx.append(tid)
            all_rew.append(float(fr["reward"]))
            global_idx += 1

        ep_records.append(
            {
                "episode_index": ep_i,
                "tasks": [task],
                "length": len(frames),
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": ep_start,
                "dataset_to_index": global_idx,
                "source_b4": Path(p).name,
            }
        )

    obs_mat = np.stack(all_obs, axis=0)
    act_mat = np.stack(all_act, axis=0)
    pose_mat = np.stack(all_body_poses, axis=0)
    ts_arr = np.asarray(all_ts, dtype=np.float32)

    # Write tabular data chunk as Parquet (standard LeRobot v3.0) if pyarrow is available
    used_parquet = False
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(
            {
                "observation.state": pa.array(obs_mat.tolist(), type=pa.list_(pa.float32())),
                "action": pa.array(act_mat.tolist(), type=pa.list_(pa.float32())),
                "timestamp": pa.array(ts_arr, type=pa.float32()),
                "frame_index": pa.array(all_frame_idx, type=pa.int64()),
                "episode_index": pa.array(all_ep_idx, type=pa.int64()),
                "index": pa.array(all_global_idx, type=pa.int64()),
                "task_index": pa.array(all_task_idx, type=pa.int64()),
                "next.reward": pa.array(all_rew, type=pa.float32()),
                "sim.body_poses": pa.array(pose_mat.tolist(), type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, data_dir / "file-000.parquet")

        ep_table = pa.Table.from_pylist(ep_records)
        pq.write_table(ep_table, ep_meta_dir / "file-000.parquet")
        used_parquet = True
    except ImportError:
        # Clean zero-dependency fallback when pyarrow is not installed
        np.savez_compressed(
            data_dir / "file-000.npz",
            observation_state=obs_mat,
            action=act_mat,
            timestamp=ts_arr,
            frame_index=np.asarray(all_frame_idx, np.int64),
            episode_index=np.asarray(all_ep_idx, np.int64),
            index=np.asarray(all_global_idx, np.int64),
            task_index=np.asarray(all_task_idx, np.int64),
            reward=np.asarray(all_rew, np.float32),
            sim_body_poses=pose_mat,
        )
        with (ep_meta_dir / "file-000.jsonl").open("w") as f:
            for r in ep_records:
                f.write(json.dumps(r) + "\n")

    # meta/tasks.jsonl
    with (meta_dir / "tasks.jsonl").open("w") as f:
        for tid, tdesc in enumerate(tasks):
            f.write(json.dumps({"task_index": tid, "task": tdesc}) + "\n")

    # meta/stats.json
    stats = {
        "observation.state": _feature_stats(obs_mat),
        "action": _feature_stats(act_mat),
        "timestamp": _feature_stats(ts_arr),
        "sim.body_poses": _feature_stats(pose_mat),
    }
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    # meta/info.json (LeRobot v3.0 schema)
    ext = "parquet" if used_parquet else "npz"
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "total_episodes": len(ep_records),
        "total_frames": global_idx,
        "total_tasks": len(tasks),
        "chunks_size": 1000,
        "fps": int(round(fps)),
        "splits": {"train": f"0:{len(ep_records)}"},
        "data_path": f"data/chunk-{{chunk_index:03d}}/file-{{file_index:03d}}.{ext}",
        "video_path": None,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [int(obs_mat.shape[1])]},
            "action": {"dtype": "float32", "shape": [int(act_mat.shape[1])]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "sim.body_poses": {"dtype": "float32", "shape": [int(pose_mat.shape[1])]},
        },
        "metamorphysics": {
            "b4_scene": "sim/scene.b4",
            "format": "B4F0 (FlatBuffers + 64B-aligned SoA + embedded .bfbs DNA)",
            "parquet_written": used_parquet,
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    # Hugging Face Dataset Card
    readme = f"""---
tags:
- LeRobot
- Bullet4
- Metamorphysics
- robotics
task_categories:
- robotics
---

# {dataset_name}

Exported from **Bullet 4 / Metamorphysics (`.b4`)** in **LeRobot v3.0** layout (`{len(ep_records)}` episodes, `{global_idx}` frames at `{int(round(fps))} FPS`).

## Physics-Free 3D Replay & Introspection
This repository bundles `sim/scene.b4` (pure FlatBuffers `B4F0` with 64-byte-aligned SoA arrays and embedded `.bfbs` DNA):

```bash
# Inspect scene structure & embedded DNA (zero physics engine required):
b4_inspect sim/scene.b4 --dna --body 0

# Replay episode interactively in 3D (zero physics engine required):
bullet4_example_browser --b4 sim/scene.b4
```
"""
    (root / "README.md").write_text(readme)
    return root


def push_lerobot_to_hub(
    dataset_dir: str | os.PathLike,
    repo_id: str,
    *,
    private: bool = False,
    tag: str = "v3.0",
    commit_message: str = "Upload Bullet 4 LeRobot v3.0 dataset + sim/scene.b4",
) -> str:
    """Upload an exported LeRobot v3.0 dataset directory to Hugging Face Hub and tag it `v3.0`."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
    )
    if tag:
        api.create_tag(repo_id=repo_id, tag=tag, repo_type="dataset", exist_ok=True)
    return f"https://huggingface.co/datasets/{repo_id}"
