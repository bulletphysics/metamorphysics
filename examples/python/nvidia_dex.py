"""NVIDIA Dex (Rizon 4s + Sharpa Wave) dexterous peg insertion with a pre-trained RL policy (pure CUDA).

    python3 nvidia_dex.py 4096 --headless --steps 600 --check
    python3 nvidia_dex.py 8192 --headless --steps 600 --check
    python3 nvidia_dex.py 4096 --render-robots 25 --closeup --seconds 7.0 --orbit 8 --vsync

By default runs the unassisted, full-domain-randomization **guarded C+ recurrent LSTM**
policy (`MMP_Dex/runs/peg-dat/adapt-guard/C/last.npz`) with the exact same randomized
initial 3D peg orientation, peg XY, board XY, tabletop shift/yaw, and physics DR used
during RL training (60 Hz policy / 120 Hz baked TDS soft-contact dynamics + guarded DaT
contact resolution, captured into a single CUDA graph). Pass `--policy upright` to run
the earlier upright-only assisted feed-forward policy (`runs/full_peg/rank0/policy_010000.npz`).
"""
from __future__ import annotations

import argparse
import ctypes as C
import math
import os
from pathlib import Path
import sys
import time

_COMMON = str(Path(__file__).resolve().parent / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import numpy as np

from example_viewer import tiny_viewer
import viewer_options
import video_capture

REPO = Path(__file__).resolve().parents[2]
POLICY_HZ = 60.0  # 1/60 s per policy step (2 x 1/120 s physics substeps)
SPACING_X = 1.85  # metres between robot stations along X
SPACING_Y = 2.05  # metres between robot stations along Y
FLOOR_Z = -0.26   # studio marble floor elevation (robot base sits at z = 0)
DEFAULT_SEED_RANDOMIZED = 583726
DEFAULT_SEED_UPRIGHT = 5417
DEFAULT_JITTER_MM = 25.0


def find_mmp_dex_root(explicit: str | Path | None = None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("MMP_DEX_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        REPO.parent / "MMP_Dex",
        Path.home() / "dev" / "MMP_Dex",
    ])
    for path in candidates:
        if path and (path / "runtime.py").is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate MMP_Dex (set MMP_DEX_ROOT or place at ~/dev/MMP_Dex)."
    )


def find_cutlass_root() -> Path | None:
    env = os.environ.get("MMP_PPO_CUTLASS")
    if env and Path(env).is_dir():
        return Path(env)
    for path in (
        REPO.parent / "metamorphysics_external" / "cutlass",
        Path.home() / "dev" / "metamorphysics_external" / "cutlass",
        REPO / "third_party" / "cutlass",
    ):
        if (path / "include" / "cutlass").is_dir():
            return path
    return None


def _import_mmp_ppo():
    import metamorphysics as mmp

    try:
        return mmp.ppo
    except Exception:
        ppo_py = str(REPO / "mmp_ppo" / "python")
        if ppo_py not in sys.path:
            sys.path.insert(0, ppo_py)
        import mmp_ppo
        return mmp_ppo


def grid_offsets(render_n: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Return (cols, rows, world_order, xy_offsets) with world 0 placed dead-center at (0, 0)."""
    cols = max(1, math.ceil(math.sqrt(render_n)))
    rows = max(1, math.ceil(render_n / cols))
    focus_slot = (rows // 2) * cols + (cols // 2)
    if focus_slot >= render_n:
        focus_slot = 0
    order = np.arange(render_n, dtype=np.int32)
    if focus_slot != 0:
        order[0], order[focus_slot] = focus_slot, 0
    fx = focus_slot % cols
    fy = focus_slot // cols
    xy = np.zeros((render_n, 2), dtype=np.float32)
    for slot, w in enumerate(order):
        gx = slot % cols
        gy = slot // cols
        xy[w, 0] = (gx - fx) * SPACING_X
        xy[w, 1] = (gy - fy) * SPACING_Y
    return cols, rows, order, xy


def make_marble_floor_rgb(size: int = 512) -> np.ndarray:
    """Bright mirror-polished Microduck light-blue marble checker texture (H, W, 3) uint8."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    v1 = np.sin(2.0 * np.pi * (x * 2.0 + y * 1.0) + 1.4 * np.sin(2.0 * np.pi * (x * 3.0 - y * 2.0)))
    v2 = np.sin(2.0 * np.pi * (x * 4.0 - y * 3.0) + 0.9 * np.cos(2.0 * np.pi * (x * 5.0 + y * 4.0)))
    vein = np.clip(0.5 + 0.30 * v1 + 0.20 * v2, 0.0, 1.0) ** 1.8

    tx = (x * 2.0).astype(np.int32) & 1
    ty = (y * 2.0).astype(np.int32) & 1
    checker = (tx ^ ty).astype(np.float32)

    light_base = np.array([242.0, 251.0, 255.0], dtype=np.float32)
    light_vein = np.array([218.0, 234.0, 252.0], dtype=np.float32)
    cool_base = np.array([198.0, 220.0, 249.0], dtype=np.float32)
    cool_vein = np.array([170.0, 200.0, 240.0], dtype=np.float32)

    light = light_base[None, None, :] * (1.0 - 0.55 * vein[:, :, None]) + light_vein[None, None, :] * (0.55 * vein[:, :, None])
    cool = cool_base[None, None, :] * (1.0 - 0.55 * vein[:, :, None]) + cool_vein[None, None, :] * (0.55 * vein[:, :, None])
    rgb = light * (1.0 - checker[:, :, None]) + cool * checker[:, :, None]

    gx = np.minimum((x * 2.0) % 1.0, 1.0 - ((x * 2.0) % 1.0))
    gy = np.minimum((y * 2.0) % 1.0, 1.0 - ((y * 2.0) % 1.0))
    grout = ((gx < 0.006) | (gy < 0.006)).astype(np.float32)
    rgb = rgb * (1.0 - 0.08 * grout[:, :, None]) + 225.0 * (0.08 * grout[:, :, None])
    return np.ascontiguousarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8))


def make_worktop_rgb(size: int = 512) -> np.ndarray:
    """Clean etched slate worktop texture matching MMP_Dex/render.py."""
    pitch = size // 4
    xy = np.arange(size)
    d = np.abs((xy + pitch // 2) % pitch - pitch // 2)
    cross = (d < 1)[:, None] & (d < 7)[None, :]
    grid = (d < 1)[:, None] | (d < 1)[None, :]
    grain = np.random.default_rng(2026).normal(0.0, 3.0, (size, size))
    val = np.clip(218.0 + grain + 30.0 * (cross | cross.T) - 7.0 * grid, 0.0, 255.0)
    rgb = np.stack([val * 0.78, val * 0.87, val * 0.94], axis=-1)
    return np.ascontiguousarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8))


def load_dex_visual_assets(dex_root: Path, robot_link_names: list[str]) -> dict:
    """Load pre-baked smooth-normal visual meshes & PBR style specs from MMP_Dex/renders/visuals.npz."""
    vis_path = dex_root / "renders" / "visuals.npz"
    if not vis_path.is_file():
        raise FileNotFoundError(f"Missing visual mesh cache: {vis_path}")

    link_index = {name: i for i, name in enumerate(robot_link_names)}
    robot_parts = []
    peg_mesh = None
    board_mesh = None

    def pad_verts(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.ascontiguousarray(rows, dtype=np.float32)
        n = len(rows)
        indices = np.arange(n, dtype=np.int32)
        if n % 4:
            rows = np.ascontiguousarray(np.vstack((rows, rows[: (-n) % 4])), dtype=np.float32)
        return rows, indices

    with np.load(vis_path, allow_pickle=False) as data:
        for key in sorted(data.files):
            if key == "peg93":
                v, idx = pad_verts(data[key])
                peg_mesh = dict(
                    name="peg93", verts=v, indices=idx,
                    color=(0.10, 0.72, 0.40), material="lambertian", coat=0.14,
                )
            elif key == "board571":
                v, idx = pad_verts(data[key])
                board_mesh = dict(
                    name="board571", verts=v, indices=idx,
                    color=(0.94, 0.44, 0.10), material="lambertian", coat=0.12,
                )
            elif ":" in key:
                lname, mat, _ = key.split(":", 2)
                if lname not in link_index:
                    continue
                style = dict(color=(0.86, 0.88, 0.90), material="lambertian", coat=0.14, fuzz=0.0, emit=None)
                if mat == "robot":
                    style = dict(color=(0.48, 0.53, 0.58), material="lambertian", coat=0.22, fuzz=0.0, emit=None)
                elif mat == "ring":
                    style = dict(color=(0.07, 0.78, 0.96), material="emissive", coat=0.0, fuzz=0.0, emit=(0.04, 0.90, 1.40))
                elif mat == "hand":
                    if "elastomer" in lname:
                        style = dict(color=(0.13, 0.14, 0.16), material="lambertian", coat=0.02, fuzz=0.0, emit=None)
                    elif lname.endswith(("_PP", "_MP", "_MC")):
                        style = dict(color=(0.64, 0.68, 0.72), material="lambertian", coat=0.12, fuzz=0.0, emit=None)
                    elif lname.endswith(("_DP", "_VL")):
                        style = dict(color=(0.40, 0.44, 0.49), material="lambertian", coat=0.14, fuzz=0.0, emit=None)
                    else:
                        style = dict(color=(0.24, 0.27, 0.31), material="lambertian", coat=0.10, fuzz=0.0, emit=None)
                v, idx = pad_verts(data[key])
                robot_parts.append(dict(name=key, link_name=lname, link_idx=link_index[lname], verts=v, indices=idx, **style))

    assert peg_mesh is not None and board_mesh is not None and len(robot_parts) > 0
    return dict(robot_parts=robot_parts, peg=peg_mesh, board=board_mesh)


class DexSim:
    """Pure-CUDA NVIDIA Dex (Rizon 4s + Sharpa Wave) FMB peg insertion evaluator.

    `policy_mode`:
      - `"randomized"` (default): Unassisted full-DR guarded C+ recurrent LSTM policy
        (`runs/peg-dat/adapt-guard/C/last.npz`) with randomized 3D peg orientation,
        randomized peg XY, randomized board XY, and randomized tabletop shift/yaw.
      - `"upright"`: Earlier assisted upright-only feed-forward policy
        (`runs/full_peg/rank0/policy_010000.npz`) with +/- jitter_mm XY/height jitter.
    """

    def __init__(
        self,
        num_envs: int = 4096,
        *,
        policy_mode: str = "randomized",
        seed: int | None = None,
        jitter_mm: float = DEFAULT_JITTER_MM,
        bf16: bool = True,
        dex_root: str | Path | None = None,
        checkpoint: str | Path | None = None,
    ):
        self.dex_root = find_mmp_dex_root(dex_root)
        self.policy_mode = str(policy_mode)
        if self.policy_mode not in ("randomized", "upright"):
            raise ValueError(f"Unknown policy_mode={policy_mode!r}; expected 'randomized' or 'upright'")

        cutlass = find_cutlass_root()
        if bf16 and cutlass is not None and not os.environ.get("MMP_PPO_CUTLASS"):
            os.environ["MMP_PPO_CUTLASS"] = str(cutlass)
        elif bf16 and cutlass is None and self.policy_mode == "upright":
            bf16 = False

        import metamorphysics as mmp

        sys.modules["tds_bake"] = mmp.tds_bake
        dex_str = str(self.dex_root)
        if dex_str not in sys.path:
            sys.path.insert(0, dex_str)

        import runtime

        self._rt = runtime
        if self.policy_mode == "upright":
            ppo_mod = _import_mmp_ppo()
            runtime.learner_lib = lambda: ppo_mod

        # Multiple of 16 environments required by MMP_Dex kernels
        self.num_envs = max(16, ((int(num_envs) + 15) // 16) * 16)
        self.seed = int(
            seed if seed is not None else (
                DEFAULT_SEED_RANDOMIZED if self.policy_mode == "randomized" else DEFAULT_SEED_UPRIGHT
            )
        )
        self.jitter_mm = float(jitter_mm)
        self.bf16 = bool(bf16)

        if checkpoint:
            ckpt = Path(checkpoint)
        elif self.policy_mode == "randomized":
            ckpt = self.dex_root / "runs" / "peg-dat" / "adapt-guard" / "C" / "last.npz"
        else:
            ckpt = self.dex_root / "runs" / "full_peg" / "rank0" / "policy_010000.npz"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing NVIDIA Dex checkpoint: {ckpt}")
        self.checkpoint = ckpt

        if self.policy_mode == "randomized":
            with np.load(self.checkpoint, allow_pickle=False) as z:
                stage = str(z["stage"])
                opts = {key: bool(z[key]) for key in ("full_dr", "lstm", "fine_contact")}
                opts["robot_contact"] = bool(z.get("robot_contact", False))
                opts["contact_revision"] = int(z.get("contact_revision", 0)) or 6
                opts["cplus"] = bool(z.get("cplus", False))
                opts["peg_contact"] = str(z.get("peg_contact", "legacy"))
                opts["small_ffn"] = bool(z.get("small_ffn", False))
                opts["growth_width"] = int(z.get("growth_width", 0))
            self.bf16 = True  # Recurrent LSTM policy requires BF16 Tensor Cores
            self.tr = runtime.Trainer(
                self.num_envs,
                seed=self.seed,
                stage=stage,
                eval_only=True,
                peg_only=True,
                **opts,
            )
        else:
            self.tr = runtime.Trainer(
                n=self.num_envs,
                insertion=True,
                fine_alignment=True,
                release=True,
                jitter_mm=self.jitter_mm,
                seed=self.seed,
                level=0,
                advance=False,
                eval_only=True,
                horizon=4,
                bf16=self.bf16,
            )
        self.tr.load(self.checkpoint)

        self._captured = False
        self.robot_link_names = list(self.tr.baked.body("robot").links)
        self.num_links_total = len(self.robot_link_names) + 1  # 52 robot links + 1 peg (index 52)
        self._links_ptr = int(self.tr.k.device_pointer("links"))
        self._state_ptr = int(self.tr.k.device_pointer("state"))
        self._extra_ptr = int(self.tr.data["extra"].ptr)
        self._rt.rt.cudaMemcpy2D.argtypes = [
            C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
            C.c_size_t, C.c_size_t, C.c_int,
        ]
        self.steps = 0
        # Soft external-force mouse picking state for any rendered peg
        self._pick_world: int = -1
        self._pick_offset_xy: tuple[float, float] = (0.0, 0.0)
        self._pick_target_local: np.ndarray | None = None
        self._pick_peg_world: np.ndarray | None = None

    def _tick(self):
        self.tr.ppo.act(0, self.tr.stream.value)
        self.tr.simulate()

    def step(self, num_steps: int = 1):
        """Advance `num_steps` at 60 Hz (eager step 1 for cuBLASLt autotune, single CUDA graph thereafter)."""
        for _ in range(num_steps):
            if self._pick_world >= 0:
                self._apply_pick_force(1.0 / POLICY_HZ)
            if self.steps == 0:
                self._tick()
            elif not self._captured:
                self.tr.capture(self._tick)
                self._captured = True
                self.tr.replay()
            else:
                self.tr.replay()
            self.steps += 1

    # ------------------------------------------------------------------
    # Soft external-force picking on any rendered world's free peg (link 52)
    # ------------------------------------------------------------------

    def start_pick(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        xy_offsets: np.ndarray,
        max_dist: float = 200.0,
    ) -> float | None:
        """Ray-test all rendered pegs (bounding sphere around peg93) and grab the nearest hit."""
        self.stop_pick()
        rn = min(len(xy_offsets), self.num_envs)
        if rn <= 0:
            return None
        ro = np.asarray(ray_origin, dtype=np.float64).reshape(3)
        rd = np.asarray(ray_dir, dtype=np.float64).reshape(3)
        rd = rd / max(float(np.linalg.norm(rd)), 1e-9)

        links, _tp, _bp = self.read_render_slice(rn)
        peg_pos = links[:, 52, :3].astype(np.float64)
        centers = peg_pos.copy()
        centers[:, 0] += xy_offsets[:rn, 0]
        centers[:, 1] += xy_offsets[:rn, 1]

        # Generous 7.5 cm pick radius around the 10 cm two-prong peg
        radius = 0.075
        oc = centers - ro[None, :]
        proj = oc @ rd
        d2 = np.sum(oc * oc, axis=1) - proj * proj
        valid = (proj > 0.0) & (proj < max_dist) & (d2 <= radius * radius)
        if not np.any(valid):
            return None
        t_hits = np.where(valid, np.maximum(0.05, proj - np.sqrt(np.maximum(0.0, radius * radius - d2))), np.inf)
        best_w = int(np.argmin(t_hits))
        hit_dist = float(t_hits[best_w])
        if not math.isfinite(hit_dist):
            return None

        ox, oy = float(xy_offsets[best_w, 0]), float(xy_offsets[best_w, 1])
        self._pick_world = best_w
        self._pick_offset_xy = (ox, oy)
        hit_pt = ro + rd * hit_dist
        self._pick_target_local = np.array([hit_pt[0] - ox, hit_pt[1] - oy, hit_pt[2]], dtype=np.float64)
        self._pick_peg_world = centers[best_w].astype(np.float32)
        return hit_dist

    def drag_pick(self, ray_origin: np.ndarray, ray_dir: np.ndarray, hit_dist: float) -> None:
        if self._pick_world < 0:
            return
        ro = np.asarray(ray_origin, dtype=np.float64).reshape(3)
        rd = np.asarray(ray_dir, dtype=np.float64).reshape(3)
        rd = rd / max(float(np.linalg.norm(rd)), 1e-9)
        target = ro + rd * float(hit_dist)
        ox, oy = self._pick_offset_xy
        self._pick_target_local = np.array([target[0] - ox, target[1] - oy, target[2]], dtype=np.float64)

    def stop_pick(self) -> None:
        self._pick_world = -1
        self._pick_target_local = None
        self._pick_peg_world = None

    def get_pick_segment(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self._pick_world < 0 or self._pick_target_local is None:
            return None
        ox, oy = self._pick_offset_xy
        wt = np.array(
            [self._pick_target_local[0] + ox, self._pick_target_local[1] + oy, self._pick_target_local[2]],
            dtype=np.float32,
        )
        wa = self._pick_peg_world if self._pick_peg_world is not None else wt
        return wa, wt

    def _apply_pick_force(self, dt: float) -> None:
        """Apply a soft spring-damper external impulse directly to the picked world's peg GPU state."""
        w = self._pick_world
        if w < 0 or self._pick_target_local is None:
            return
        self.tr.sync()
        n = self.num_envs
        # State is SoA (71, N): rows 33..35 = peg pos, 65..67 = ang vel, 68..70 = lin vel
        def read_vec3(row0: int) -> np.ndarray:
            buf = np.empty(3, dtype=np.float32)
            for k in range(3):
                src = self._state_ptr + ((row0 + k) * n + w) * 4
                self._rt.check(self._rt.rt.cudaMemcpy(C.c_void_p(buf.ctypes.data + k * 4), C.c_void_p(src), C.c_size_t(4), 2))
            return buf.astype(np.float64)

        def write_vec3(row0: int, vec: np.ndarray) -> None:
            buf = np.ascontiguousarray(vec, dtype=np.float32)
            for k in range(3):
                dst = self._state_ptr + ((row0 + k) * n + w) * 4
                self._rt.check(self._rt.rt.cudaMemcpy(C.c_void_p(dst), C.c_void_p(buf.ctypes.data + k * 4), C.c_size_t(4), 1))

        pos = read_vec3(33)
        ang_v = read_vec3(65)
        lin_v = read_vec3(68)
        ox, oy = self._pick_offset_xy
        self._pick_peg_world = np.array([pos[0] + ox, pos[1] + oy, pos[2]], dtype=np.float32)

        # Critically damped soft external acceleration (~5 Hz) + gravity compensation
        omega = 30.0
        acc = (omega * omega) * (self._pick_target_local - pos) - (1.8 * omega) * lin_v + np.array([0.0, 0.0, 9.81])
        an = float(np.linalg.norm(acc))
        if an > 180.0:
            acc *= 180.0 / an
        new_lv = np.clip(lin_v + acc * dt, -3.0, 3.0)
        new_av = ang_v * 0.85
        write_vec3(68, new_lv)
        write_vec3(65, new_av)

    def sync(self):
        self.tr.sync()

    def read_render_slice(self, render_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast 2D-strided D2H read of only `render_n` worlds (~30 KB even at 8,192+ envs).

        Returns:
          links: (render_n, 53, 7) float32  (px, py, pz, qx, qy, qz, qw; index 52 is peg93)
          table_pose: (render_n, 5) float32 (table_z, cx, cy, cos_yaw, sin_yaw)
          board_pos: (render_n, 3) float32
        """
        rn = min(render_n, self.num_envs)
        self.tr.sync()
        raw_links = np.empty((self.num_links_total * 7, rn), dtype=np.float32)
        self._rt.check(
            self._rt.rt.cudaMemcpy2D(
                C.c_void_p(raw_links.ctypes.data),
                C.c_size_t(rn * 4),
                C.c_void_p(self._links_ptr),
                C.c_size_t(self.num_envs * 4),
                C.c_size_t(rn * 4),
                C.c_size_t(self.num_links_total * 7),
                2,
            )
        )
        links = np.ascontiguousarray(raw_links.T.reshape(rn, self.num_links_total, 7))

        raw_extra = np.empty((79, rn), dtype=np.float32)
        self._rt.check(
            self._rt.rt.cudaMemcpy2D(
                C.c_void_p(raw_extra.ctypes.data),
                C.c_size_t(rn * 4),
                C.c_void_p(self._extra_ptr),
                C.c_size_t(self.num_envs * 4),
                C.c_size_t(rn * 4),
                C.c_size_t(79),
                2,
            )
        )
        table_pose = np.ascontiguousarray(raw_extra[2:7].T, dtype=np.float32)
        board_pos = np.ascontiguousarray(raw_extra[76:79].T, dtype=np.float32)
        return links, table_pose, board_pos

    def stats(self) -> dict[str, float]:
        self.tr.sync()
        logs = self.tr.data["logs"].read()
        m = dict(zip(self.tr.metrics, logs))
        n = float(self.num_envs)
        out = dict(
            success_rate=float(np.sum(m["success"] > 0)) / n,
            holds_rate=float(np.sum(m["holds"] > 0)) / n,
            failure_rate=float(np.sum(m["failures"] > 0)) / n,
            invalid=int(np.sum(m["invalid"] > 0)),
        )
        if "pickup" in m:
            out["pickup_rate"] = float(np.sum(m["pickup"] > 0)) / n
            out["seated_rate"] = float(np.sum(m["seated"] > 0)) / n
            out["cleared_rate"] = float(np.sum(m["cleared"] > 0)) / n
        if "pinches" in m:
            out["pinch_rate"] = float(np.sum(m["pinches"] > 0)) / n
            out["lift_rate"] = float(np.sum(m["lifts"] > 0)) / n
        return out

    def close(self):
        if getattr(self, "tr", None) is not None:
            self.tr.close()
            self.tr = None


class Viewer:
    """OpenGL 3 viewer & animated preview capturer for NVIDIA Dex (parallel grid + close-up)."""

    def __init__(self, sim: DexSim, args, video=None):
        from scene_shadows import create_app

        self.sim = sim
        self.args = args
        self.video = video
        self.p = p = tiny_viewer()

        self.render_n = min(sim.num_envs, int(args.render_robots))
        self.cols, self.rows, self.order, self.xy = grid_offsets(self.render_n)
        self.assets = load_dex_visual_assets(sim.dex_root, sim.robot_link_names)

        parts = self.assets["robot_parts"]
        capacity = 1 + (3 + len(parts) + 4) * self.render_n + 64

        single = self.render_n == 1
        closeup = single or bool(args.closeup)
        window = viewer_options.window_kwargs(args, width=1280, height=800)
        shadow_center = (0.45, -0.05, 0.25)
        shadow_extent = 1.6 if closeup else max(2.2, math.hypot(self.cols * SPACING_X, self.rows * SPACING_Y) * 0.65)
        self.app = app = create_app(
            p,
            "Metamorphysics | NVIDIA Dex (Rizon 4s + Sharpa Wave)",
            maxNumObjectCapacity=capacity,
            shadow_center=shadow_center,
            shadow_extent=shadow_extent,
            **window,
        )
        app.set_background_color(0.74, 0.83, 0.93)
        app.set_up_axis(2)
        app.set_vsync(bool(args.vsync))

        cam = self.camera = p.TinyCamera()
        cam.set_camera_up_axis(2)
        if closeup:
            self.distance = 1.18
            self.pitch = -22.0
            self.yaw = 38.0
            target = (0.48, -0.04, 0.34)
        else:
            g = max(self.cols, self.rows)
            self.distance = 1.85 + 1.35 * (g - 1)
            self.pitch = -34.0
            self.yaw = 42.0
            target = (0.35, 0.0, 0.25)
        cam.set_camera_distance(self.distance)
        cam.set_camera_pitch(self.pitch)
        cam.set_camera_yaw(self.yaw)
        cam.set_camera_target_position(*target)
        app.renderer.set_camera(cam)

        marble_rgb = make_marble_floor_rgb(512)
        marble_tex = app.renderer.register_texture(
            marble_rgb.ravel().tolist(), marble_rgb.shape[1], marble_rgb.shape[0], False
        )
        worktop_rgb = make_worktop_rgb(512)
        worktop_tex = app.renderer.register_texture(
            worktop_rgb.ravel().tolist(), worktop_rgb.shape[1], worktop_rgb.shape[0], False
        )

        # Studio marble floor
        floor_hx = max(12.0, self.cols * SPACING_X * 0.8 + 8.0)
        floor_hy = max(12.0, self.rows * SPACING_Y * 0.8 + 8.0)
        floor_shape = app.register_cube_shape(1.0, 1.0, 1.0, marble_tex, max(12.0, floor_hx * 0.85))
        app.renderer.register_graphics_instances(
            floor_shape,
            [p.TinyVector3f(0.0, 0.0, FLOOR_Z - 0.05)],
            [p.TinyQuaternionf(0, 0, 0, 1)],
            [p.TinyVector3f(1.0, 1.0, 1.0)],
            [p.TinyVector3f(floor_hx, floor_hy, 0.05)],
            1.0, True,
        )

        # Static robot pedestals & cyan accent trim (1 per rendered robot cell)
        ped_shape = app.register_cube_shape(1.0, 1.0, 1.0, -1, 1.0)
        base_pos = [p.TinyVector3f(float(self.xy[w, 0] + 0.30), float(self.xy[w, 1]), -0.037) for w in range(self.render_n)]
        base_orn = [p.TinyQuaternionf(0, 0, 0, 1)] * self.render_n
        app.renderer.register_graphics_instances(
            ped_shape, base_pos, base_orn,
            [p.TinyVector3f(0.24, 0.28, 0.33)] * self.render_n,
            [p.TinyVector3f(0.58, 0.68, 0.037)] * self.render_n,
            1.0, True,
        )
        leg_pos = [p.TinyVector3f(float(self.xy[w, 0] + 0.30), float(self.xy[w, 1]), (FLOOR_Z - 0.074) * 0.5) for w in range(self.render_n)]
        leg_hz = max(0.05, (-0.074 - FLOOR_Z) * 0.5)
        app.renderer.register_graphics_instances(
            ped_shape, leg_pos, base_orn,
            [p.TinyVector3f(0.16, 0.19, 0.23)] * self.render_n,
            [p.TinyVector3f(0.54, 0.64, leg_hz)] * self.render_n,
            1.0, True,
        )
        trim_pos = [p.TinyVector3f(float(self.xy[w, 0] + 0.30), float(self.xy[w, 1]), -0.068) for w in range(self.render_n)]
        app.renderer.register_graphics_instances(
            ped_shape, trim_pos, base_orn,
            [p.TinyVector3f(0.07, 0.72, 0.88)] * self.render_n,
            [p.TinyVector3f(0.585, 0.685, 0.004)] * self.render_n,
            1.0, True,
        )

        # Dynamic instances
        zeros = [p.TinyVector3f(0, 0, 0)] * self.render_n
        ident = [p.TinyQuaternionf(0, 0, 0, 1)] * self.render_n
        ones = [p.TinyVector3f(1, 1, 1)] * self.render_n

        def reg_mesh(m):
            return app.renderer.register_shape(m["verts"].ravel().tolist(), m["indices"].tolist(), -1, False)

        self._part_link_idx = np.array([m["link_idx"] for m in parts], dtype=np.int32)
        self._dyn_ids = []
        for m in parts:
            sh = reg_mesh(m)
            col = p.TinyVector3f(*m["color"])
            ids = app.renderer.register_graphics_instances(sh, zeros, ident, [col] * self.render_n, ones, 1.0, True)
            self._dyn_ids.extend(ids)

        peg = self.assets["peg"]
        peg_sh = reg_mesh(peg)
        self._dyn_ids.extend(
            app.renderer.register_graphics_instances(
                peg_sh, zeros, ident, [p.TinyVector3f(*peg["color"])] * self.render_n, ones, 1.0, True
            )
        )

        board = self.assets["board"]
        board_sh = reg_mesh(board)
        self._dyn_ids.extend(
            app.renderer.register_graphics_instances(
                board_sh, zeros, ident, [p.TinyVector3f(*board["color"])] * self.render_n, ones, 1.0, True
            )
        )

        worktop_sh = app.register_cube_shape(1.0, 1.0, 1.0, worktop_tex, 2.0)
        self._dyn_ids.extend(
            app.renderer.register_graphics_instances(
                worktop_sh, zeros, ident,
                [p.TinyVector3f(0.46, 0.52, 0.58)] * self.render_n,
                [p.TinyVector3f(0.368, 0.610, 0.012)] * self.render_n,
                1.0, True,
            )
        )
        riser_sh = app.register_cube_shape(1.0, 1.0, 1.0, -1, 1.0)
        self._dyn_ids.extend(
            app.renderer.register_graphics_instances(
                riser_sh, zeros, ident,
                [p.TinyVector3f(0.22, 0.26, 0.30)] * self.render_n,
                [p.TinyVector3f(0.340, 0.580, 0.110)] * self.render_n,
                1.0, True,
            )
        )

        self._dyn_ids = np.asarray(self._dyn_ids, dtype=np.int32)
        self._n_parts = len(parts)
        self._pos_buf = np.zeros((len(self._dyn_ids), 3), dtype=np.float32)
        self._orn_buf = np.zeros((len(self._dyn_ids), 4), dtype=np.float32)
        self._orn_buf[:, 3] = 1.0

        self._sync_transforms()
        self.frames = 0

    def _sync_transforms(self):
        links, table_pose, board_pos = self.sim.read_render_slice(self.render_n)
        rn = self.render_n
        ox = self.xy[:, 0]
        oy = self.xy[:, 1]

        # 1. Robot link parts (shape-major)
        part_poses = np.transpose(links[:, self._part_link_idx, :], (1, 0, 2))
        n_robot = self._n_parts * rn
        p_flat = part_poses[:, :, :3].copy()
        p_flat[:, :, 0] += ox[None, :]
        p_flat[:, :, 1] += oy[None, :]
        self._pos_buf[:n_robot] = p_flat.reshape(n_robot, 3)
        self._orn_buf[:n_robot] = part_poses[:, :, 3:7].reshape(n_robot, 4)

        # 2. Peg (link index 52)
        s = n_robot
        peg_p = links[:, 52, :3].copy()
        peg_p[:, 0] += ox
        peg_p[:, 1] += oy
        self._pos_buf[s : s + rn] = peg_p
        self._orn_buf[s : s + rn] = links[:, 52, 3:7]

        # 3. Board571 (randomized XY + table Z, fixed 180 deg Z yaw -> quat (0, 0, 1, 0))
        s += rn
        bp = board_pos.copy()
        bp[:, 0] += ox
        bp[:, 1] += oy
        self._pos_buf[s : s + rn] = bp
        self._orn_buf[s : s + rn] = (0.0, 0.0, 1.0, 0.0)

        # 4. Worktop slab + riser (exact per-world randomized cx, cy, table_z, yaw)
        tz = table_pose[:, 0]
        cx = table_pose[:, 1]
        cy = table_pose[:, 2]
        half_yaw = 0.5 * np.arctan2(table_pose[:, 4], table_pose[:, 3])
        tq = np.zeros((rn, 4), dtype=np.float32)
        tq[:, 2] = np.sin(half_yaw)
        tq[:, 3] = np.cos(half_yaw)

        s += rn
        self._pos_buf[s : s + rn, 0] = ox + cx
        self._pos_buf[s : s + rn, 1] = oy + cy
        self._pos_buf[s : s + rn, 2] = tz - 0.012
        self._orn_buf[s : s + rn] = tq

        s += rn
        self._pos_buf[s : s + rn, 0] = ox + cx
        self._pos_buf[s : s + rn, 1] = oy + cy
        self._pos_buf[s : s + rn, 2] = tz - 0.024 - 0.110
        self._orn_buf[s : s + rn] = tq

        self.app.renderer.write_instance_transforms_to_cpu(self._dyn_ids, self._pos_buf, self._orn_buf)
        self.app.renderer.write_transforms()

    def draw(self) -> bool:
        app = self.app
        if app.window.requested_exit() or (self.video and self.video.finished):
            return False
        self.frames += 1
        if self.args.orbit:
            self.yaw += self.args.orbit / POLICY_HZ
            self.camera.set_camera_yaw(self.yaw)
            app.renderer.set_camera(self.camera)
        if self.args.capture and self.frames % int(self.args.capture[1]) == 0:
            os.makedirs(self.args.capture[0], exist_ok=True)
            app.dump_next_frame_to_png(os.path.join(self.args.capture[0], f"frame_{self.frames:05d}.png"))

        self._sync_transforms()
        app.renderer.update_camera(2)
        app.renderer.render_scene()
        if self.video:
            self.video.capture()
        app.swap_buffer()
        return True

    def finish(self, screenshot: Path | None = None):
        if screenshot:
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            self.draw()
            self.app.dump_next_frame_to_png(str(screenshot))
            self.draw()
        from picking import exit_now
        exit_now()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("num_envs", nargs="?", type=int, default=4096,
                    help="parallel NVIDIA Dex environments simulated on GPU (default 4096)")
    ap.add_argument("--policy", choices=("randomized", "upright"), default="randomized",
                    help="randomized: unassisted full-DR 3D-pose guarded LSTM (default); upright: earlier assisted MLP")
    ap.add_argument("--steps", type=int, default=None,
                    help="60 Hz policy steps to run (default 600 headless, or --seconds * 60)")
    ap.add_argument("--seconds", type=float, default=None, help="simulated seconds at 60 Hz policy rate")
    ap.add_argument("--headless", action="store_true", help="no window: run policy + physics and report throughput")
    ap.add_argument("--check", action="store_true", help="verify pre-trained policy solves FMB peg insertion")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--jitter-mm", type=float, default=DEFAULT_JITTER_MM,
                    help="XY & table height jitter in mm (used by --policy upright, default 25)")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="use BF16 Tensor Cores for actor inference (default: on)")
    ap.add_argument("--dex-root", type=Path, help="explicit path to MMP_Dex repository")
    ap.add_argument("--checkpoint", type=Path, help="explicit path to MMP_Dex policy .npz checkpoint")
    ap.add_argument("--render-robots", type=int, default=25,
                    help="max Rizon-Sharpa stations drawn in the viewport while all num_envs simulate on GPU (default 25)")
    ap.add_argument("--closeup", action="store_true",
                    help="frame central world 0 up close while neighboring stations remain visible behind it")
    ap.add_argument("--orbit", type=float, default=0.0, metavar="DEG_PER_SEC",
                    help="slowly orbit camera around the focused robot (degrees per simulated second)")
    ap.add_argument("--capture", nargs=2, metavar=("DIR", "EVERY"),
                    help="write every EVERY-th frame to DIR/frame_N.png")
    ap.add_argument("--screenshot", type=Path)
    vsync = ap.add_mutually_exclusive_group()
    vsync.add_argument("--vsync", dest="vsync", action="store_true", default=False)
    vsync.add_argument("--no-vsync", dest="vsync", action="store_false")
    viewer_options.add_arguments(ap, width=1280, height=800)
    video_capture.add_arguments(ap)
    args = ap.parse_args()
    video_capture.validate(args, ap, viewer=not args.headless)
    if args.num_envs < 16 or args.render_robots < 1:
        ap.error("num_envs must be >= 16 and --render-robots >= 1")
    if args.steps is not None and args.seconds is not None:
        ap.error("pass either --steps or --seconds, not both")

    forever = args.steps is None and args.seconds is None and not (
        args.headless or args.check or args.capture or args.screenshot
    )
    if args.steps is not None:
        steps = args.steps
    elif args.seconds is not None:
        steps = max(1, int(round(args.seconds * POLICY_HZ)))
    else:
        steps = 600

    sim = DexSim(
        args.num_envs,
        policy_mode=args.policy,
        seed=args.seed,
        jitter_mm=args.jitter_mm,
        bf16=args.bf16,
        dex_root=args.dex_root,
        checkpoint=args.checkpoint,
    )
    mode_desc = (
        "randomized 3D pose + full DR, guarded C+ LSTM"
        if sim.policy_mode == "randomized"
        else f"upright assisted MLP, jitter=+/-{sim.jitter_mm:.0f} mm"
    )
    print(
        f"NVIDIA Dex (Rizon 4s + Sharpa Wave): {sim.num_envs} envs "
        f"({'BF16' if sim.bf16 else 'TF32'}, {mode_desc}, 60 Hz policy / 120 Hz physics)",
        flush=True,
    )

    video = video_capture.recording(args, POLICY_HZ)
    viewer = None if args.headless else Viewer(sim, args, video)

    # Warm up step 1 + CUDA graph capture before timing headless throughput
    if viewer is None:
        sim.step(2)
        sim.sync()
        start = time.perf_counter()
        sim.step(steps)
        sim.sync()
        done = steps
    else:
        start = time.perf_counter()
        done = 0
        with video:
            while forever or done < steps:
                if video.finished:
                    break
                sim.step(1)
                done += 1
                if not viewer.draw():
                    break
        viewer.video = None
        sim.sync()
    wall = time.perf_counter() - start
    st = sim.stats()
    ms_step = 1000.0 * wall / max(done, 1)
    sps = sim.num_envs * done / max(wall, 1e-9)
    if sim.policy_mode == "randomized":
        print(
            f"{done} steps in {wall:.2f} s ({ms_step:.3f} ms/step) | {sps / 1e6:.2f}M env-steps/s | "
            f"socket={100 * st['success_rate']:.1f}% | 2s_holds={100 * st['holds_rate']:.1f}%",
            flush=True,
        )
        if args.check:
            if st["invalid"] > 0 or st["success_rate"] < 0.75 or st["holds_rate"] < 0.65:
                raise AssertionError(
                    f"NVIDIA Dex randomized policy check failed: socket={st['success_rate']:.3f}, "
                    f"holds={st['holds_rate']:.3f}, invalid={st['invalid']}"
                )
            print("PASS: NVIDIA Dex randomized-3D-pose policy picks, reorients, and inserts cleanly.", flush=True)
    else:
        print(
            f"{done} steps in {wall:.2f} s ({ms_step:.3f} ms/step) | {sps / 1e6:.2f}M env-steps/s | "
            f"pickup={100 * st['pickup_rate']:.1f}% | seated={100 * st['seated_rate']:.1f}% | "
            f"cleared={100 * st['cleared_rate']:.1f}%",
            flush=True,
        )
        if args.check:
            if st["invalid"] > 0 or st["pickup_rate"] < 0.90 or st["seated_rate"] < 0.70 or st["cleared_rate"] < 0.45:
                raise AssertionError(
                    f"NVIDIA Dex upright policy check failed: pickup={st['pickup_rate']:.3f}, "
                    f"seated={st['seated_rate']:.3f}, cleared={st['cleared_rate']:.3f}, invalid={st['invalid']}"
                )
            print("PASS: NVIDIA Dex upright policy picks, inserts, and clears cleanly.", flush=True)
    if viewer:
        viewer.finish(args.screenshot)
    sim.close()


if __name__ == "__main__":
    main()
