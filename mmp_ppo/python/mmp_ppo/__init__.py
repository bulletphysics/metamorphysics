"""Unified Python wrapper for MMP_PPO (plain-CUDA PPO with cuBLASLt / CUTLASS / NCCL).

Wraps the exact same pure C++/CUDA `libmmp_ppo.so` library used by C++ binaries (`include/mmp_ppo.h`).
Supports all modes consolidated across Go2, MicroDuck, Unitree G1, Wuji Hand 2, ViSiR-Parkour, and Dex:
  - std_mode: "scalar" (rsl_rl Gaussian), "heteroscedastic" (Wuji), "log_std" (Dex)
  - obs_norm_mode: "off" (Go2), "per_iter" (rsl_rl 5.5), "per_step" (rsl_rl 5.4)
  - asymmetric actor/critic obs & network depths, wide obs (>1024), optional obs_clip
  - TF32 / FP32 / BF16 CUTLASS fused epilogues, 3-stream concurrent actor/critic lanes
  - multi-GPU NCCL (including adaptive LR KL sync)
  - curriculum hooks: critic-only warmup (Stage B), MSE/Huber imitation (Stages A/D),
    separate critic LR, linear LR decay, action-mean L2 bounds, running value normalization.
  - ELU or ReLU hidden layers; minibatches shuffled, in rollout order, or written during the rollout ("direct");
    going on with wider networks in the middle of a training (`continue_from`).
  - adversarial motion priors (AMP, MimicKit's AMPAgent): a discriminator whose score is part of the reward, with its
    gradient penalty in the same CUDA graph (`set_amp`, ReLU + BF16 + CUTLASS; see include/mmp_ppo.h).
"""
import ctypes
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent.parent
SRC_DIR = (PKG_DIR / "src") if (PKG_DIR / "src").is_dir() else (REPO_ROOT / "src")
INC_DIR = (PKG_DIR / "include") if (PKG_DIR / "include").is_dir() else (REPO_ROOT / "include")
SOURCE = str(SRC_DIR / "MMP_PPO.cu")
CUTLASS_HEADER = str(SRC_DIR / "MMP_PPO_cutlass.cuh")
VALUE_HEADER = str(SRC_DIR / "mmp_ppo_value.cuh")
PUBLIC_HEADER = str(INC_DIR / "mmp_ppo.h")
AMP_HEADERS = [str(SRC_DIR / "mmp_ppo_amp.cuh"), str(SRC_DIR / "mmp_ppo_amp_methods.cuh")]

STD_MODES = {"scalar": 0, "heteroscedastic": 1, "log_std": 2}
OBS_NORM_MODES = {"off": 0, "per_iter": 1, "per_step": 2}
IMITATION_MODES = {"off": 0, "mse": 1, "huber": 2}
ACTIVATIONS = {"elu": "mmp_ppo", "relu": "mmp_ppo_relu"}  # each a library of its own, from the same source
SHUFFLED, ORDERED, DIRECT = 0, 1, 2  # CurriculumConfig.ordered_minibatches


class _CMmpPpoConfig(ctypes.Structure):
    _fields_ = [
        ("num_envs", ctypes.c_int),
        ("num_steps_per_env", ctypes.c_int),
        ("obs_actor_dim", ctypes.c_int),
        ("obs_critic_dim", ctypes.c_int),
        ("act_dim", ctypes.c_int),
        ("num_actor_hidden", ctypes.c_int),
        ("actor_hidden", ctypes.c_int * 7),
        ("num_critic_hidden", ctypes.c_int),
        ("critic_hidden", ctypes.c_int * 7),
        ("epochs", ctypes.c_int),
        ("minibatches", ctypes.c_int),
        ("clipped_value", ctypes.c_int),
        ("adaptive_lr", ctypes.c_int),
        ("tf32", ctypes.c_int),
        ("gemm_api", ctypes.c_int),
        ("streams", ctypes.c_int),
        ("epi", ctypes.c_int),
        ("bf16", ctypes.c_int),
        ("obs_norm_mode", ctypes.c_int),
        ("std_mode", ctypes.c_int),
        ("clip_param", ctypes.c_float),
        ("gamma", ctypes.c_float),
        ("lam", ctypes.c_float),
        ("value_loss_coef", ctypes.c_float),
        ("entropy_coef", ctypes.c_float),
        ("learning_rate", ctypes.c_float),
        ("max_grad_norm", ctypes.c_float),
        ("desired_kl", ctypes.c_float),
        ("std_min", ctypes.c_float),
        ("std_max", ctypes.c_float),
        ("obs_clip", ctypes.c_float),
        ("min_lr", ctypes.c_float),
        ("max_lr", ctypes.c_float),
    ]


class _CMmpPpoCurriculum(ctypes.Structure):
    _fields_ = [
        ("imitation_mode", ctypes.c_int),
        ("labels", ctypes.c_void_p),
        ("labels_stride", ctypes.c_int),
        ("critic_warmup_iters", ctypes.c_int),
        ("lr_decay_iters", ctypes.c_int),
        ("critic_lr", ctypes.c_float),
        ("bounds_coef", ctypes.c_float),
        ("ordered_minibatches", ctypes.c_int),
        ("value_moments", ctypes.c_void_p),
        ("bounds_limit", ctypes.c_float),
    ]


class _CMmpPpoAmpConfig(ctypes.Structure):
    _fields_ = [("obs_dim", ctypes.c_int), ("num_hidden", ctypes.c_int), ("hidden", ctypes.c_int * 7), ("minibatches", ctypes.c_int),
                ("epochs", ctypes.c_int), ("optimizer", ctypes.c_int), ("learning_rate", ctypes.c_float), ("weight_decay", ctypes.c_float),
                ("grad_penalty", ctypes.c_float), ("gp_agent", ctypes.c_int), ("logit_reg", ctypes.c_float), ("reward_scale", ctypes.c_float),
                ("task_weight", ctypes.c_float), ("disc_weight", ctypes.c_float), ("obs_clip", ctypes.c_float), ("norm_samples", ctypes.c_double),
                ("replay_size", ctypes.c_int), ("replay_samples", ctypes.c_int)]


@dataclass
class AmpConfig:
    """The AMP discriminator (defaults: MimicKit's amp_task_humanoid_agent.yaml). See MmpPpoAmpConfig in include/mmp_ppo.h."""
    hidden: tuple = (1024, 512)
    minibatches: int = 16              # a minibatch: T N / minibatches rollout rows, as many replay rows and demonstrations
    epochs: int = 2
    optimizer: str = "sgd"             # "sgd" (momentum 0.9, MimicKit) | "adam" (decoupled weight decay)
    learning_rate: float = 2.5e-4
    weight_decay: float = 1.0e-4
    grad_penalty: float = 5.0
    gp_agent: bool = True              # the penalty on the agent's rows too (MimicKit); False: demonstrations only (the AMP paper)
    logit_reg: float = 0.01
    reward_scale: float = 2.0
    task_weight: float = 0.5
    disc_weight: float = 0.5
    obs_clip: float = 10.0
    norm_samples: float = 1.0e8        # the discriminator's normalizer learns from this many rollout rows (0: always)
    replay_size: int = 200000
    replay_samples: int = 1000


@dataclass
class Config:
    """Unified PPO hyperparameters & execution settings."""
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    adaptive: bool = True
    desired_kl: float = 0.01
    init_std: float = 1.0
    std_range: tuple = (1.0e-6, 1.0e6)
    std_mode: str = "scalar"           # "scalar" | "heteroscedastic" | "log_std"
    obs_norm_mode: str = "per_iter"    # "off" | "per_iter" | "per_step"
    obs_clip: float = 0.0              # 0: disabled; >0: clamp normalized obs to [-obs_clip, +obs_clip]
    min_lr: float = 1.0e-5
    max_lr: float = 1.0e-2
    actor_hidden: tuple = (512, 256, 128)
    critic_hidden: tuple = (512, 256, 128)
    activation: str = "elu"            # "elu" | "relu"
    tf32: bool = True
    gemm_api: int = 3
    streams: int = 3
    epi: bool = True
    bf16: bool = False


@dataclass
class CurriculumConfig:
    """Optional curriculum, distillation, and regularization hooks."""
    imitation_mode: str = "off"        # "off" | "mse" | "huber"
    labels_ptr: int = 0                # device pointer (T*N, labels_stride)
    labels_stride: int = 32
    critic_warmup_iters: int = 0       # freeze actor params + actor norm for first N iters
    lr_decay_iters: int = 0            # linear LR decay over N iters
    critic_lr: float = 0.0             # separate critic LR (0: share actor LR)
    bounds_coef: float = 0.0           # L2 action-mean bound penalty
    bounds_limit: float = 0.0          # ... on the part of the means outside [-bounds_limit, bounds_limit]
    ordered_minibatches: int = SHUFFLED  # SHUFFLED | ORDERED (the rollout's order) | DIRECT (see mmp_ppo.h; needs bf16)
    value_moments_ptr: int = 0         # device pointer to 11 doubles


def cutlass_include() -> Optional[str]:
    root = os.environ.get("MMP_PPO_CUTLASS", os.path.expanduser("~/dev/metamorphysics_external/cutlass"))
    inc = os.path.join(root, "include")
    return inc if os.path.exists(os.path.join(inc, "cutlass", "cutlass.h")) else None


def _nvcc() -> str:
    for p in (os.environ.get("NVCC"), "/usr/local/cuda/bin/nvcc", "nvcc"):
        if p and (os.path.isabs(p) and os.path.exists(p) or not os.path.isabs(p)):
            return p
    return "nvcc"


def detect_gpu_arch() -> str:
    if env_arch := os.environ.get("MMP_PPO_ARCH"):
        return env_arch
    try:  # the driver knows CUDA_VISIBLE_DEVICES, nvidia-smi does not
        cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        if not (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)
                or cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)):  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, _MINOR
            return f"sm_{major.value}{minor.value}"
    except OSError:
        pass
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    if r.returncode == 0 and r.stdout.strip():
        cc = r.stdout.strip().splitlines()[0].strip().replace(".", "")
        return f"sm_{cc}"
    raise RuntimeError("MMP_PPO: could not detect CUDA GPU architecture; set MMP_PPO_ARCH=sm_XX")


def build(arch: Optional[str] = None, activation: str = "elu") -> str:
    """Return path to the library, using $MMP_PPO_LIB (ELU), CMake build/ if it is up to date, or JIT-compiling via nvcc."""
    name = ACTIVATIONS[activation]
    if (env_lib := os.environ.get("MMP_PPO_LIB")) and activation == "elu":
        if os.path.exists(env_lib):
            return env_lib
    sources = [Path(p) for p in (PUBLIC_HEADER, SOURCE, CUTLASS_HEADER, VALUE_HEADER, *AMP_HEADERS) if Path(p).exists()]
    bundled_lib = PKG_DIR / (f"{name}.dll" if os.name == "nt" else f"lib{name}.so")
    if bundled_lib.exists() and arch is None:
        return str(bundled_lib)
    cmake_lib = REPO_ROOT / "build" / f"lib{name}.so"
    if cmake_lib.exists() and arch is None and cmake_lib.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        return str(cmake_lib)
    arch = arch or detect_gpu_arch()
    src_bytes = b"".join(p.read_bytes() for p in sources)
    cut = cutlass_include()
    key = hashlib.sha1(b"unified-v1" + activation.encode() + src_bytes + arch.encode() + (cut or "").encode()).hexdigest()[:16]
    cache = os.environ.get("MMP_PPO_CACHE", os.path.expanduser("~/.cache/mmp_ppo"))
    out = os.path.join(cache, key, f"lib{name}.so")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.tmp{os.getpid()}"
        nv = _nvcc()
        cuda_lib = os.path.join(os.path.dirname(os.path.dirname(nv)), "lib64") if os.path.isabs(nv) else ""
        cmd = [
            nv, "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", "-lineinfo",
            "-diag-suppress", "20012", f"-I{INC_DIR}", SOURCE, "-o", tmp, "-lcublasLt", "-lcublas",
        ]
        if activation == "relu":
            cmd += ["-DMMP_PPO_RELU"]
        if cut:
            cmd += ["-DMMP_PPO_CUTLASS", f"-I{cut}", "--expt-relaxed-constexpr"]
        if cuda_lib:
            cmd += ["-Xlinker", f"-rpath={cuda_lib}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("MMP_PPO: nvcc failed:\n" + r.stderr)
        os.replace(tmp, out)
    return out


_libs = {}  # by activation


def lib(arch: Optional[str] = None, activation: str = "elu"):
    if activation not in _libs:
        L = ctypes.CDLL(build(arch=arch, activation=activation))
        vp, i, ll, fp = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_float)
        L.mmp_ppo_create_cfg.restype = vp
        L.mmp_ppo_create_cfg.argtypes = [ctypes.POINTER(_CMmpPpoConfig), ll, vp, vp, vp, vp, vp]
        L.mmp_ppo_destroy.argtypes = [vp]
        L.mmp_ppo_set_curriculum.restype = i
        L.mmp_ppo_set_curriculum.argtypes = [vp, ctypes.POINTER(_CMmpPpoCurriculum)]
        L.mmp_ppo_set_mode.restype = i
        L.mmp_ppo_set_mode.argtypes = [vp, i, i]
        L.mmp_ppo_dims.restype = i
        L.mmp_ppo_dims.argtypes = [vp, ctypes.POINTER(ctypes.c_int)]
        L.mmp_ppo_num_params.restype = i
        L.mmp_ppo_num_params.argtypes = [vp]
        L.mmp_ppo_layout.restype = i
        L.mmp_ppo_layout.argtypes = [vp, ctypes.POINTER(ctypes.c_longlong)]
        for name in ("mmp_ppo_set_params", "mmp_ppo_get_params"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, fp]
        for name in ("mmp_ppo_get_norm", "mmp_ppo_set_norm"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, fp, ctypes.POINTER(ctypes.c_double)]
        for name in ("mmp_ppo_get_optim", "mmp_ppo_set_optim"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, fp, fp, fp]
        L.mmp_ppo_get_moments.restype = i
        L.mmp_ppo_get_moments.argtypes = [vp, fp, fp]
        L.mmp_ppo_read.restype = i
        L.mmp_ppo_read.argtypes = [vp, fp, fp]
        L.mmp_ppo_read_buf.restype = ctypes.c_longlong
        L.mmp_ppo_read_buf.argtypes = [vp, i, fp]
        L.mmp_ppo_plans.restype = i
        L.mmp_ppo_plans.argtypes = [vp, ctypes.c_char_p, i]
        for name in ("mmp_ppo_stats_ptr", "mmp_ppo_ep_ptr"):
            getattr(L, name).restype = vp
            getattr(L, name).argtypes = [vp]
        for name in ("mmp_ppo_begin_iter", "mmp_ppo_returns", "mmp_ppo_update"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, vp]
        for name in ("mmp_ppo_act", "mmp_ppo_process"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, i, vp]
        L.mmp_ppo_nccl_unique_id.restype = i
        L.mmp_ppo_nccl_unique_id.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        L.mmp_ppo_dist_init.restype = i
        L.mmp_ppo_dist_init.argtypes = [vp, i, i, ctypes.c_char_p, ctypes.c_char_p, vp]
        if hasattr(L, "mmp_ppo_set_amp"):  # (AMP)
            L.mmp_ppo_set_amp.restype, L.mmp_ppo_set_amp.argtypes = i, [vp, ctypes.POINTER(_CMmpPpoAmpConfig), vp]
            for name in ("mmp_ppo_amp_demo_ptr", "mmp_ppo_amp_stats_ptr"):
                getattr(L, name).restype, getattr(L, name).argtypes = vp, [vp]
            L.mmp_ppo_amp_num_params.restype, L.mmp_ppo_amp_num_params.argtypes = i, [vp]
            L.mmp_ppo_amp_layout.restype, L.mmp_ppo_amp_layout.argtypes = i, [vp, ctypes.POINTER(ctypes.c_longlong)]
            for name in ("mmp_ppo_amp_get_params", "mmp_ppo_amp_set_params"):
                getattr(L, name).restype, getattr(L, name).argtypes = i, [vp, fp]
            for name in ("mmp_ppo_amp_get_optim", "mmp_ppo_amp_set_optim"):
                getattr(L, name).restype, getattr(L, name).argtypes = i, [vp, fp, fp, fp]
            for name in ("mmp_ppo_amp_get_norm", "mmp_ppo_amp_set_norm"):
                getattr(L, name).restype, getattr(L, name).argtypes = i, [vp, fp, fp, ctypes.POINTER(ctypes.c_double)]
            L.mmp_ppo_amp_copy_data.restype, L.mmp_ppo_amp_copy_data.argtypes = i, [vp, vp]
        _libs[activation] = L
    return _libs[activation]


def dims(obs_dim: int, critic_obs_dim: int, act_dim: int) -> dict:
    row = obs_dim + critic_obs_dim
    return {"obs_row": (row + 3) // 4 * 4, "act_row": 12 if act_dim <= 12 else 32}


def _fptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def nccl_lib_path() -> str:
    try:
        import nvidia.nccl
        for d in nvidia.nccl.__path__:
            p = os.path.join(d, "lib", "libnccl.so.2")
            if os.path.exists(p):
                return p
    except ImportError:
        pass
    return "libnccl.so.2"


def nccl_unique_id():
    buf = ctypes.create_string_buffer(128)
    v = lib().mmp_ppo_nccl_unique_id(nccl_lib_path().encode(), buf)
    if not v:
        raise RuntimeError("MMP_PPO: no NCCL available (see stderr)")
    return buf.raw, v


def describe() -> dict:
    """Machine-readable environment & capability report for researchers and coding agents."""
    try:
        arch = detect_gpu_arch()
    except Exception as e:
        arch = f"unavailable ({e})"
    cut = cutlass_include()
    return {
        "package": "mmp_ppo",
        "version": "1.0.0",
        "gpu_arch": arch,
        "nvcc": _nvcc(),
        "cutlass_include": cut,
        "bf16_supported": bool(cut),
        "nccl_lib": nccl_lib_path(),
        "std_modes": list(STD_MODES.keys()),
        "obs_norm_modes": list(OBS_NORM_MODES.keys()),
        "imitation_modes": list(IMITATION_MODES.keys()),
        "activations": list(ACTIVATIONS.keys()),
        "c_header": PUBLIC_HEADER,
        "cuda_sources": [SOURCE, CUTLASS_HEADER, str(SRC_DIR / "MMP_PPO_SimBa.cu")],
    }


class MMPPPO:
    """Unified CUDA PPO learner operating directly on device pointers (zero Python/PyTorch sync)."""

    BUFFERS = ("obs", "actions", "mu", "logp", "values", "rewards", "dones", "returns", "advantages", "sigma")

    def __init__(
        self,
        num_envs: int,
        obs_dim: int,
        critic_obs_dim: int,
        act_dim: int,
        cfg: Config,
        seed: int,
        obs: int,
        rewards: int,
        dones: int,
        time_outs: int,
        actions: int,
    ):
        self.cfg, self.N, self.seed = cfg, num_envs, seed
        self.Oa, self.Oc, self.Ar = obs_dim, critic_obs_dim, act_dim
        self.L = lib(activation=cfg.activation)

        cc = _CMmpPpoConfig()
        cc.num_envs = num_envs
        cc.num_steps_per_env = cfg.num_steps_per_env
        cc.obs_actor_dim = obs_dim
        cc.obs_critic_dim = critic_obs_dim
        cc.act_dim = act_dim
        cc.num_actor_hidden = len(cfg.actor_hidden)
        for idx, w in enumerate(cfg.actor_hidden):
            cc.actor_hidden[idx] = w
        cc.num_critic_hidden = len(cfg.critic_hidden)
        for idx, w in enumerate(cfg.critic_hidden):
            cc.critic_hidden[idx] = w
        cc.epochs = cfg.num_learning_epochs
        cc.minibatches = cfg.num_mini_batches
        cc.clipped_value = int(cfg.use_clipped_value_loss)
        cc.adaptive_lr = int(cfg.adaptive)
        cc.tf32 = int(cfg.tf32)
        cc.gemm_api = int(cfg.gemm_api)
        cc.streams = int(cfg.streams)
        cc.epi = int(cfg.epi)
        cc.bf16 = int(cfg.bf16)
        cc.obs_norm_mode = OBS_NORM_MODES[cfg.obs_norm_mode]
        cc.std_mode = STD_MODES[cfg.std_mode]
        cc.clip_param = cfg.clip_param
        cc.gamma = cfg.gamma
        cc.lam = cfg.lam
        cc.value_loss_coef = cfg.value_loss_coef
        cc.entropy_coef = cfg.entropy_coef
        cc.learning_rate = cfg.learning_rate
        cc.max_grad_norm = cfg.max_grad_norm
        cc.desired_kl = cfg.desired_kl
        cc.std_min = cfg.std_range[0]
        cc.std_max = cfg.std_range[1]
        cc.obs_clip = cfg.obs_clip
        cc.min_lr = cfg.min_lr
        cc.max_lr = cfg.max_lr

        self.h = self.L.mmp_ppo_create_cfg(ctypes.byref(cc), seed, obs, rewards, dones, time_outs, actions)
        if not self.h:
            raise RuntimeError("MMP_PPO: mmp_ppo_create_cfg failed (see stderr)")

        self.n_params = self.L.mmp_ppo_num_params(self.h)
        d = (ctypes.c_int * 16)()
        self.L.mmp_ppo_dims(self.h, d)
        (self.O, self.OPa, self.OPc, self.AP, ar, self.epi, self.streams, self.bf16, self.act_row, self.AO) = list(d[:10])
        assert ar == act_dim and self.O == dims(obs_dim, critic_obs_dim, act_dim)["obs_row"]

        offs = (ctypes.c_longlong * 64)()
        k = self.L.mmp_ppo_layout(self.h, offs)
        offs = list(offs[:k])
        self.actor_sizes = [self.OPa, *cfg.actor_hidden, self.AO]
        self.critic_sizes = [self.OPc, *cfg.critic_hidden, 1]
        la, lc = len(self.actor_sizes) - 1, len(self.critic_sizes) - 1
        self.actor_off = [(offs[2 * l], offs[2 * l + 1]) for l in range(la)]
        self.critic_off = [(offs[2 * la + 2 * l], offs[2 * la + 2 * l + 1]) for l in range(lc)]
        self.split = self.critic_off[0][0]
        self._init_params()

    @staticmethod
    def _check(ok):
        if not ok:
            raise RuntimeError("MMP_PPO: native call failed (see stderr)")

    def _out_cols(self, which: str):
        if which == "actor":
            return list(range(self.Ar)) + list(range(self.AP, self.AP + self.Ar))
        return [0]

    def real_sizes(self, which: str):
        if which == "actor":
            return [self.Oa, *self.cfg.actor_hidden, 2 * self.Ar]
        return [self.Oc or self.Oa, *self.cfg.critic_hidden, 1]

    def _init_params(self):
        rng = np.random.default_rng(self.seed)
        layers = {}
        for which in ("actor", "critic"):
            real = self.real_sizes(which)
            layers[which] = []
            for ri, ro in zip(real[:-1], real[1:]):
                bound = 1.0 / np.sqrt(ri)
                W = rng.uniform(-bound, bound, (ro, ri)).astype(np.float32)
                b = rng.uniform(-bound, bound, (ro,)).astype(np.float32)
                layers[which].append((W, b))
        W, b = layers["actor"][-1]
        W[self.Ar:] = 0.0
        b[self.Ar:] = float(np.log(self.cfg.init_std)) if self.cfg.std_mode == "log_std" else self.cfg.init_std
        self.set_network(layers["actor"], layers["critic"])

    def set_network(self, actor_layers, critic_layers, actor_std=None, actor_std_is_log: bool = False):
        """Set parameters from PyTorch-shaped [(W (out, in), b (out))] lists.

        For std_mode in ("scalar", "log_std"), actor_layers[-1] may either have out=2*Ar
        or out=Ar with `actor_std` passed separately (1D array of length Ar).
        If `actor_std_is_log=True`, `actor_std` is already in log-std space (converted only if
        `std_mode == "scalar"`).
        """
        if actor_std is not None:
            W_last, b_last = actor_layers[-1]
            W_last = np.asarray(W_last, np.float32)
            b_last = np.asarray(b_last, np.float32)
            s_vec = np.asarray(actor_std, np.float32)
            if self.cfg.std_mode == "log_std" and not actor_std_is_log:
                s_vec = np.log(np.maximum(s_vec, 1e-6)).astype(np.float32)
            elif self.cfg.std_mode == "scalar" and actor_std_is_log:
                s_vec = np.exp(s_vec).astype(np.float32)
            W_full = np.vstack([W_last, np.zeros_like(W_last)])
            b_full = np.concatenate([b_last, s_vec])
            actor_layers = [*actor_layers[:-1], (W_full, b_full)]

        flat = self.flatten(actor_layers, critic_layers)
        _, bo = self.actor_off[-1]  # (the std of padding columns)
        pad = np.setdiff1d(np.arange(self.AP, self.AO), self._out_cols("actor"))
        flat[bo + pad] = 0.0 if self.cfg.std_mode == "log_std" else 1.0
        self.set_params(flat)

    def flatten(self, actor_layers, critic_layers) -> np.ndarray:
        """The library's parameter vector from [(W (out, in), b (out))] lists; the inverse of `network`. Padding is zero."""
        flat = np.zeros(self.n_params, np.float32)
        for which, layers in (("actor", actor_layers), ("critic", critic_layers)):
            sizes, offs = (self.actor_sizes, self.actor_off) if which == "actor" else (self.critic_sizes, self.critic_off)
            real = self.real_sizes(which)
            assert len(layers) == len(offs), (which, len(layers), len(offs))
            for l, ((W, b), (i, o), (ri, ro), (wo, bo)) in enumerate(
                zip(layers, zip(sizes[:-1], sizes[1:]), zip(real[:-1], real[1:]), offs)
            ):
                W, b = np.asarray(W, np.float32), np.asarray(b, np.float32)
                assert W.shape == (ro, ri) and b.shape == (ro,), (which, l, W.shape, (ro, ri))
                cols = self._out_cols(which) if l == len(layers) - 1 else list(range(ro))
                M = np.zeros((i, o), np.float32)
                M[:ri, cols] = W.T
                flat[wo : wo + i * o] = M.ravel()
                flat[bo + np.asarray(cols)] = b
        return flat

    def set_params(self, flat: np.ndarray):
        flat = np.ascontiguousarray(flat, np.float32)
        assert flat.size == self.n_params
        self._check(self.L.mmp_ppo_set_params(self.h, _fptr(flat)))

    def params(self) -> np.ndarray:
        flat = np.zeros(self.n_params, np.float32)
        self._check(self.L.mmp_ppo_get_params(self.h, _fptr(flat)))
        return flat

    def network(self, flat: np.ndarray, which: str):
        """Return [(W (out, in), b (out))] in PyTorch Linear layout (unpadded)."""
        sizes, offs = (self.actor_sizes, self.actor_off) if which == "actor" else (self.critic_sizes, self.critic_off)
        real = self.real_sizes(which)
        layers = []
        for l, ((i, o), (ri, ro), (wo, bo)) in enumerate(zip(zip(sizes[:-1], sizes[1:]), zip(real[:-1], real[1:]), offs)):
            cols = self._out_cols(which) if l == len(offs) - 1 else list(range(ro))
            W = flat[wo : wo + i * o].reshape(i, o)[:ri, cols].T.copy()
            b = flat[bo : bo + o][cols].copy()
            layers.append((W, b))
        return layers

    def actor_std(self, flat: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the scalar/log_std vector as positive std values (length Ar)."""
        flat = self.params() if flat is None else flat
        _, b_last = self.network(flat, "actor")[-1]
        raw = b_last[self.Ar:]
        return np.exp(raw) if self.cfg.std_mode == "log_std" else raw

    def set_curriculum(self, cur: CurriculumConfig):
        cc = _CMmpPpoCurriculum()
        cc.imitation_mode = IMITATION_MODES[cur.imitation_mode]
        cc.labels = cur.labels_ptr
        cc.labels_stride = cur.labels_stride
        cc.critic_warmup_iters = cur.critic_warmup_iters
        cc.lr_decay_iters = cur.lr_decay_iters
        cc.critic_lr = cur.critic_lr
        cc.bounds_coef = cur.bounds_coef
        cc.bounds_limit = cur.bounds_limit
        cc.ordered_minibatches = int(cur.ordered_minibatches)
        cc.value_moments = cur.value_moments_ptr
        self._check(self.L.mmp_ppo_set_curriculum(self.h, ctypes.byref(cc)))

    def set_mode(self, deterministic: bool, update_norm: bool):
        self._check(self.L.mmp_ppo_set_mode(self.h, int(deterministic), int(update_norm)))

    def dist_init(self, rank: int, world: int, unique_id: bytes, stream: int):
        self._check(self.L.mmp_ppo_dist_init(self.h, rank, world, unique_id, nccl_lib_path().encode(), stream))

    def optim_state(self):
        m = np.zeros(self.n_params, np.float32)
        v = np.zeros(self.n_params, np.float32)
        step_lr = (ctypes.c_float * 2)()
        self._check(self.L.mmp_ppo_get_optim(self.h, _fptr(m), _fptr(v), step_lr))
        return m, v, float(step_lr[0]), float(step_lr[1])

    def set_optim_state(self, m: np.ndarray, v: np.ndarray, step: float, lr: float):
        m = np.ascontiguousarray(m, np.float32)
        v = np.ascontiguousarray(v, np.float32)
        step_lr = (ctypes.c_float * 2)(float(step), float(lr))
        self._check(self.L.mmp_ppo_set_optim(self.h, _fptr(m), _fptr(v), step_lr))

    def continue_from(self, other: "MMPPPO"):
        """Go on where `other` stopped, with the same or wider hidden layers: the same policy and value function, Adam's
        moments and step count, learning rate and normalizers (see `curriculum.grow_mlp`)."""
        from .curriculum import grow_mlp
        fresh = self.params()  # this learner's random initialization
        new = {w: self.network(fresh, w) for w in ("actor", "critic")}
        flat = other.params()
        self.set_network(*[grow_mlp(other.network(flat, w), new[w]) for w in new])
        m, v, step, lr = other.optim_state()
        m, v = [self.flatten(*[grow_mlp(other.network(x, w), new[w], moments=True) for w in new]) for x in (m, v)]
        self.set_optim_state(m, v, step, lr)
        self.set_normalizers(*other.normalizers())

    # ---- AMP: the discriminator (include/mmp_ppo.h)
    def set_amp(self, cfg: AmpConfig, obs_dim: int, disc_obs: int, seed: int = 0):
        """Turns AMP on: disc_obs, the env's device rows (num_envs, obs_dim floats) of each transition, written by its step.
        Every iteration before `returns` the env writes T * num_envs demonstration rows into `amp_demo_ptr()`. Needs
        Config(activation="relu", bf16=True) and CUTLASS. The discriminator starts as MimicKit's (torch's Linear weights, zero
        biases, logits U(-1, 1))."""
        c = _CMmpPpoAmpConfig()
        c.obs_dim, c.num_hidden = obs_dim, len(cfg.hidden)
        for k, w in enumerate(cfg.hidden):
            c.hidden[k] = w
        c.minibatches, c.epochs, c.optimizer = cfg.minibatches, cfg.epochs, {"adam": 0, "sgd": 1}[cfg.optimizer]
        c.learning_rate, c.weight_decay, c.grad_penalty, c.gp_agent = cfg.learning_rate, cfg.weight_decay, cfg.grad_penalty, int(cfg.gp_agent)
        c.logit_reg, c.reward_scale, c.task_weight, c.disc_weight = cfg.logit_reg, cfg.reward_scale, cfg.task_weight, cfg.disc_weight
        c.obs_clip, c.norm_samples, c.replay_size, c.replay_samples = cfg.obs_clip, cfg.norm_samples, cfg.replay_size, cfg.replay_samples
        self._check(self.L.mmp_ppo_set_amp(self.h, ctypes.byref(c), disc_obs))
        self.amp_obs_dim, self.amp_n = obs_dim, self.L.mmp_ppo_amp_num_params(self.h)
        offs = (ctypes.c_longlong * 32)()
        k = self.L.mmp_ppo_amp_layout(self.h, offs)
        self.amp_sizes, self.amp_off = [(obs_dim + 7) // 8 * 8, *cfg.hidden, 1], [(offs[2 * l], offs[2 * l + 1]) for l in range(k // 2)]
        r, s, net = np.random.default_rng(seed + 7), self.amp_sizes, []
        for l in range(len(s) - 1):
            W = r.uniform(-1, 1, (s[l], s[l + 1])) / np.sqrt(obs_dim if l == 0 else s[l]) if l < len(s) - 2 else r.uniform(-1, 1, (s[l], 1))
            W[obs_dim:] = 0 if l == 0 else W[obs_dim:]
            net.append((W.astype(np.float32), np.zeros(s[l + 1], np.float32)))
        self.set_amp_network(net)

    def amp_demo_ptr(self) -> int:
        return self.L.mmp_ppo_amp_demo_ptr(self.h)

    def amp_stats_ptr(self) -> int:
        return self.L.mmp_ppo_amp_stats_ptr(self.h)

    def amp_params(self) -> np.ndarray:
        out = np.zeros(self.amp_n, np.float32)
        self._check(self.L.mmp_ppo_amp_get_params(self.h, _fptr(out)))
        return out

    def amp_network(self, flat: Optional[np.ndarray] = None):
        flat = self.amp_params() if flat is None else flat
        s = self.amp_sizes
        return [(flat[w:w + s[l] * s[l + 1]].reshape(s[l], s[l + 1]).copy(), flat[b:b + s[l + 1]].copy()) for l, (w, b) in enumerate(self.amp_off)]

    def set_amp_network(self, layers):
        flat = np.zeros(self.amp_n, np.float32)
        for (W, b), (w, bo) in zip(layers, self.amp_off):
            flat[w:w + W.size], flat[bo:bo + b.size] = np.asarray(W, np.float32).ravel(), b
        self._check(self.L.mmp_ppo_amp_set_params(self.h, _fptr(flat)))

    def amp_normalizer(self):
        """The discriminator's observation normalizer: mean, std (MimicKit's Normalizer), and the rows it learned from."""
        m, s, c = np.zeros(self.amp_obs_dim, np.float32), np.zeros(self.amp_obs_dim, np.float32), ctypes.c_double()
        self._check(self.L.mmp_ppo_amp_get_norm(self.h, _fptr(m), _fptr(s), ctypes.byref(c)))
        return m, s, c.value

    def amp_continue_from(self, other: "MMPPPO"):
        """The discriminator of `other` (same or narrower), its optimizer's state, normalizer and replay buffer."""
        from .curriculum import grow_mlp
        T = lambda layers: [(W.T, b) for W, b in layers]  # (grow_mlp: torch's (out, in); ours (in, out))  # noqa: E731
        fresh = T(self.amp_network())
        self.set_amp_network(T(grow_mlp(T(other.amp_network()), fresh)))
        m, v, step = np.zeros(other.amp_n, np.float32), np.zeros(other.amp_n, np.float32), np.zeros(1, np.float32)
        self._check(self.L.mmp_ppo_amp_get_optim(other.h, _fptr(m), _fptr(v), _fptr(step)))
        M, V = np.zeros(self.amp_n, np.float32), np.zeros(self.amp_n, np.float32)
        for dst, src in ((M, m), (V, v)):
            for (W, b), (w, bo) in zip(T(grow_mlp(T(other.amp_network(src)), fresh, moments=True)), self.amp_off):
                dst[w:w + W.size], dst[bo:bo + b.size] = np.ascontiguousarray(W).ravel(), b
        self._check(self.L.mmp_ppo_amp_set_optim(self.h, _fptr(M), _fptr(V), _fptr(step)))
        self._check(self.L.mmp_ppo_amp_copy_data(self.h, other.h))

    def normalizers(self):
        host, count = (ctypes.c_float * (3 * self.O))(), ctypes.c_double()
        self._check(self.L.mmp_ppo_get_norm(self.h, host, ctypes.byref(count)))
        a = np.frombuffer(host, np.float32).reshape(3, self.O)
        coff = self.Oa if self.Oc else 0
        oc = self.Oc or self.Oa
        return (
            {
                "actor": (a[0, : self.Oa].copy(), a[2, : self.Oa].copy(), a[1, : self.Oa].copy()),
                "critic": (a[0, coff : coff + oc].copy(), a[2, coff : coff + oc].copy(), a[1, coff : coff + oc].copy()),
            },
            count.value,
        )

    def set_normalizers(self, norms: dict, count: float):
        a = np.zeros((3, self.O), np.float32)
        a[1:] = 1.0
        coff = self.Oa if self.Oc else 0
        for which, off in (("actor", 0), ("critic", coff)):
            mean, std, var = norms[which]
            a[0, off : off + len(mean)] = mean
            a[2, off : off + len(std)] = std
            a[1, off : off + len(var)] = var
        host = (ctypes.c_float * a.size)(*a.ravel())
        self._check(self.L.mmp_ppo_set_norm(self.h, host, ctypes.byref(ctypes.c_double(count))))

    def begin_iter(self, stream: int):
        self._check(self.L.mmp_ppo_begin_iter(self.h, stream))

    def act(self, t: int, stream: int):
        self._check(self.L.mmp_ppo_act(self.h, t, stream))

    def process(self, t: int, stream: int):
        self._check(self.L.mmp_ppo_process(self.h, t, stream))

    def returns(self, stream: int):
        self._check(self.L.mmp_ppo_returns(self.h, stream))

    def update(self, stream: int):
        self._check(self.L.mmp_ppo_update(self.h, stream))

    def read(self):
        st, ep = (ctypes.c_float * 16)(), (ctypes.c_float * 4)()
        self._check(self.L.mmp_ppo_read(self.h, st, ep))
        nu = self.cfg.num_learning_epochs * self.cfg.num_mini_batches
        return (
            {
                "lr": st[0],
                "surrogate": st[1] / nu,
                "value": st[2] / nu,
                "entropy": st[3] / nu,
                "step": st[4],
                "std": st[5],
                "mean_std": st[6] / nu,
                "kl": st[7] / nu,
            },
            {"return_sum": ep[0], "episodes": ep[1], "length_sum": ep[2]},
        )

    def read_buf(self, name: str) -> np.ndarray:
        T, N = self.cfg.num_steps_per_env, self.N
        width = {"obs": self.O, "actions": self.AP, "mu": self.AP, "sigma": self.AP}.get(name, 1)
        out = np.zeros(T * N * width, np.float32)
        n = self.L.mmp_ppo_read_buf(self.h, self.BUFFERS.index(name), _fptr(out))
        assert n == out.size, (name, n, out.size)
        return out.reshape(T, N, width) if width > 1 else out.reshape(T, N)

    def stats_ptr(self) -> int:
        """Device pointer of the 16 statistics, to copy inside a captured iteration."""
        return int(self.L.mmp_ppo_stats_ptr(self.h))

    def ep_ptr(self) -> int:
        """Device pointer of the episode sums since the last read (return, count, length)."""
        return int(self.L.mmp_ppo_ep_ptr(self.h))

    def plans(self) -> str:
        buf = ctypes.create_string_buffer(65536)
        self.L.mmp_ppo_plans(self.h, buf, len(buf))
        return buf.value.decode()

    # --- rsl_rl checkpoint & ONNX I/O -----------------------------------------------------------------
    def to_rsl_rl_checkpoint(self, iteration: int = 0, lr: Optional[float] = None, infos: Optional[dict] = None,
                             fmt: str = "v5", include_optimizer: bool = True) -> dict:
        from .rsl_rl import to_rsl_rl_checkpoint
        return to_rsl_rl_checkpoint(self, iteration=iteration, lr=lr, infos=infos, fmt=fmt,
                                    include_optimizer=include_optimizer)

    def save_rsl_rl(self, path, iteration: int = 0, lr: Optional[float] = None, infos: Optional[dict] = None,
                    fmt: str = "v5", include_optimizer: bool = True):
        from .rsl_rl import save_rsl_rl
        return save_rsl_rl(self, path, iteration=iteration, lr=lr, infos=infos, fmt=fmt,
                           include_optimizer=include_optimizer)

    def load_rsl_rl(self, checkpoint, load_optimizer: bool = False, load_normalizers: bool = True) -> dict:
        from .rsl_rl import load_rsl_rl
        return load_rsl_rl(self, checkpoint, load_optimizer=load_optimizer, load_normalizers=load_normalizers)

    def export_onnx(self, path, opset: int = 17, input_name: str = "obs", output_name: str = "actions",
                    verify: bool = False):
        from .rsl_rl import export_onnx
        return export_onnx(self, path, opset=opset, input_name=input_name, output_name=output_name, verify=verify)

    def __del__(self):
        if getattr(self, "h", None):
            self.L.mmp_ppo_destroy(self.h)
            self.h = None
