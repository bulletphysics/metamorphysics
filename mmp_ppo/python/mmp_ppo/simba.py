"""MMP_PPO_SimBa: PPO in plain CUDA (MMP_PPO_SimBa.cu: kernels and cuBLASLt) for the assembly policy's SimBa
actor-critic (assembly-nist, assembly_policy/rl/nets.py ActorCritic) and its trainer's PPO (assembly_policy/train.py).

The learner keeps the parameters, Adam's moments, the running normalization of the proprio and the rollout on the
device; torch is only the caller's buffer allocator here (inputs and outputs are torch tensors, read and written
through their device pointers on torch's current stream). load_model / store_model and load_adam / store_adam move the
state to and from an ActorCritic and its torch.optim.Adam, so checkpoints keep torch's layout.

Built with nvcc on first use (or when its sources change) into $MMP_PPO_CACHE (default ~/.cache/mmp_ppo), like
MMP_PPO; CUTLASS ($MMP_PPO_CUTLASS) adds the fused-epilogue GEMMs when its header is present.
"""
import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass

import numpy as np

from . import SRC_DIR, _nvcc, cutlass_include

SOURCE = str(SRC_DIR / "MMP_PPO_SimBa.cu")
CUTLASS_HEADER = str(SRC_DIR / "MMP_PPO_SimBa_cutlass.cuh")


@dataclass
class SimBaConfig:
    num_envs: int = 8192
    num_steps: int = 32
    n_pts: int = 320
    proprio_dim: int = 150
    act_dim: int = 8
    blocks: int = 2
    hidden: int = 256
    expansion: int = 1024
    enc: tuple = (256, 128)
    epochs: int = 5
    minibatches: int = 4
    micro_batch: int = 65536        # rows per forward/backward chunk (their gradients add up: the minibatch's)
    clip: float = 0.2
    gamma: float = 0.995
    lam: float = 0.95
    vf_coef: float = 1.0
    ent_coef: float = 0.005
    lr: float = 1e-4
    max_grad: float = 1.0
    desired_kl: float = 0.01
    lr_min: float = 1e-5
    lr_max: float = 1e-3
    log_std_min: float = float(np.log(np.float32(1e-3)))
    log_std_max: float = float(np.log(np.float32(2.0)))
    norm_eps: float = 1e-5
    norm_clip: float = 10.0
    betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    ln_eps: float = 1e-5
    adaptive: bool = True
    tf32: bool = True               # TF32 GEMMs on the tensor cores; False: FP32 (torch's default precision)
    gemm_api: int = 2               # 1: cuBLASLt's heuristic; 2: its candidates timed per shape; 3: all configurations
    epi: bool = True                # the CUTLASS fused-epilogue GEMMs, when built with CUTLASS
    streams: int = 3                # 3: the weight gradients on two more streams, concurrent with the input gradients


def build(arch=None):
    if arch is None:
        import torch
        major, minor = torch.cuda.get_device_capability()
        arch = "sm_%d%d" % (major, minor)
    src = open(SOURCE, "rb").read()
    if os.path.exists(CUTLASS_HEADER):
        src += open(CUTLASS_HEADER, "rb").read()
    cut = cutlass_include() if os.path.exists(CUTLASS_HEADER) else None
    key = hashlib.sha1(src + arch.encode() + (cut or "").encode()).hexdigest()[:16]
    cache = os.environ.get("MMP_PPO_CACHE", os.path.expanduser("~/.cache/mmp_ppo"))
    out = os.path.join(cache, "simba_" + key, "libmmp_ppo_simba.so")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp%d" % os.getpid()
        nvcc = _nvcc()
        cuda_lib = os.path.join(os.path.dirname(os.path.dirname(nvcc)), "lib64") if os.path.isabs(nvcc) else ""
        cmd = [nvcc, "-O3", "-std=c++17", "-arch=" + arch, "-shared", "-Xcompiler", "-fPIC", "-lineinfo", SOURCE, "-o",
               tmp, "-lcublasLt"]
        if cut:
            cmd += ["-DMMP_PPO_CUTLASS", "-I" + cut, "-I" + HERE, "--expt-relaxed-constexpr"]
        if cuda_lib:
            cmd += ["-Xlinker", "-rpath=" + cuda_lib]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("MMP_PPO_SimBa: nvcc failed:\n" + r.stderr)
        os.replace(tmp, out)
    return out


_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(build())
        vp, i, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        fp = ctypes.POINTER(ctypes.c_float)
        L.simba_create.restype = vp
        L.simba_create.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_ulonglong]
        L.simba_destroy.argtypes = [vp]
        L.simba_num_params.restype = ll
        L.simba_num_params.argtypes = [vp]
        L.simba_layout.restype = i
        L.simba_layout.argtypes = [vp, ctypes.POINTER(ll)]
        for name in ("simba_get", "simba_set"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, i, fp]
        L.simba_get_range.restype = i
        L.simba_get_range.argtypes = [vp, i, ll, i, fp]
        for name in ("simba_get_norm", "simba_set_norm"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, fp, fp, fp]
        for name in ("simba_get_stats", "simba_set_stats", "simba_get_macc"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, fp]
        L.simba_norm_update.restype = i
        L.simba_norm_update.argtypes = [vp, vp, vp, i, vp]
        L.simba_set_iter.restype = i
        L.simba_set_iter.argtypes = [vp, ctypes.c_uint]
        L.simba_act.restype = i
        L.simba_act.argtypes = [vp, i, vp, vp, vp, vp]
        L.simba_roll_mu.restype = vp
        L.simba_roll_mu.argtypes = [vp]
        L.simba_value.restype = i
        L.simba_value.argtypes = [vp, vp, vp, i, vp, vp]
        L.simba_store.restype = i
        L.simba_store.argtypes = [vp, i, vp, vp, vp, vp]
        L.simba_returns.restype = i
        L.simba_returns.argtypes = [vp, vp, vp]
        L.simba_points.restype = i
        L.simba_points.argtypes = [vp] * 7 + [i, i, i] + [vp] * 8 + [i, ctypes.c_float, vp, vp]
        L.simba_adv_stats.restype = i
        L.simba_adv_stats.argtypes = [vp, vp]
        L.simba_update.restype = i
        L.simba_update.argtypes = [vp, i, vp, vp, vp]
        L.simba_buffer.restype = vp
        L.simba_buffer.argtypes = [vp, i]
        for name in ("simba_copy_buffer", "simba_fill_buffer"):
            getattr(L, name).restype = i
            getattr(L, name).argtypes = [vp, i, vp, ll, vp]
        L.simba_loss_grad.restype = i
        L.simba_loss_grad.argtypes = [vp, i] + [vp] * 11
        L.simba_get_trace.restype = i
        L.simba_get_trace.argtypes = [vp, fp]
        L.simba_plans.restype = i
        L.simba_plans.argtypes = [vp, ctypes.c_char_p, i]
        _lib = L
    return _lib


def _fp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class SimBaPPO:
    """The learner for cfg's sizes on a CUDA device (an index). Tensors passed in are torch tensors on that device,
    float32 (uint8 masks) and contiguous; the calls enqueue on torch's current stream of the device."""

    STAT_KEYS = ("lr", "pi", "vf", "ent", "kl", "step", "ss", "bc2", "grad_norm", "minibatches")

    def __init__(self, cfg: SimBaConfig, seed=0, device=0):
        import torch
        self.torch = torch
        self.cfg, self.device = cfg, int(device)
        self.dev = torch.device("cuda", self.device)
        with torch.cuda.device(self.dev):
            L = self.L = lib()
        P = 3 * cfg.n_pts
        ints = [cfg.num_envs, cfg.num_steps, P, cfg.proprio_dim, cfg.act_dim, cfg.blocks, cfg.hidden, cfg.expansion,
                cfg.enc[0], cfg.enc[1], cfg.epochs, cfg.minibatches, cfg.micro_batch, int(cfg.tf32), cfg.gemm_api,
                int(cfg.adaptive), self.device, int(cfg.epi), cfg.streams]
        dbl = [cfg.clip, cfg.gamma, cfg.lam, cfg.vf_coef, cfg.ent_coef, cfg.lr, cfg.max_grad, cfg.desired_kl, cfg.lr_min,
               cfg.lr_max, cfg.log_std_min, cfg.log_std_max, cfg.norm_eps, cfg.norm_clip, cfg.betas[0], cfg.betas[1],
               cfg.adam_eps, cfg.ln_eps]
        self.h = L.simba_create((ctypes.c_int * len(ints))(*ints), (ctypes.c_double * len(dbl))(*dbl), seed)
        if not self.h:
            raise RuntimeError("MMP_PPO_SimBa: could not create the learner (see stderr)")
        self.n_params = L.simba_num_params(self.h)
        offs = (ctypes.c_longlong * 256)()
        k = L.simba_layout(self.h, offs)
        offs = list(offs[:k])
        self.catp = offs[-1]
        H, E, (e0, e1), D, A = cfg.hidden, cfg.expansion, cfg.enc, cfg.proprio_dim, cfg.act_dim
        # (torch name, offset, shape, row stride)
        self.layout = []
        q = 0
        for net, nout in (("actor", A), ("critic", 1)):
            shapes = [("enc.0.weight", (e0, P)), ("enc.0.bias", (e0,)), ("enc.2.weight", (e1, e0)), ("enc.2.bias", (e1,)),
                      ("inp.weight", (H, e1 + D)), ("inp.bias", (H,))]
            for b in range(cfg.blocks):
                shapes += [(f"blocks.{b}.ln.weight", (H,)), (f"blocks.{b}.ln.bias", (H,)),
                           (f"blocks.{b}.fc1.weight", (E, H)), (f"blocks.{b}.fc1.bias", (E,)),
                           (f"blocks.{b}.fc2.weight", (H, E)), (f"blocks.{b}.fc2.bias", (H,))]
            shapes += [("ln.weight", (H,)), ("ln.bias", (H,)), ("head.weight", (nout, H)), ("head.bias", (nout,))]
            for name, shape in shapes:
                ld = self.catp if name == "inp.weight" else shape[-1]
                self.layout.append((f"{net}.{name}", offs[q], shape, ld))
                q += 1
        self.layout.append(("log_std", offs[q], (A,), A))
        self.act_out = torch.zeros(cfg.num_envs, A, device=self.dev)
        self.val_out = torch.zeros(cfg.num_envs, device=self.dev)
        self.iteration = 0

    def __del__(self):
        if getattr(self, "h", None):
            self.L.simba_destroy(self.h)
            self.h = None

    def _stream(self):
        return self.torch.cuda.current_stream(self.dev).cuda_stream

    @staticmethod
    def _ptr(t):
        return ctypes.c_void_p(t.data_ptr()) if t is not None else None

    def _check(self, ok, what):
        if not ok:
            raise RuntimeError(f"MMP_PPO_SimBa: {what} failed (see stderr)")

    # ------------------------------------------------------------- state
    def _get(self, which):
        a = np.zeros(self.n_params, np.float32)
        self._check(self.L.simba_get(self.h, which, _fp(a)), "get")
        return a

    def _set(self, which, a):
        a = np.ascontiguousarray(a, np.float32)
        self._check(self.L.simba_set(self.h, which, _fp(a)), "set")

    def flat_from(self, tensors):
        """A flat array of the learner's layout from {torch name: array-like} (missing names stay zero)."""
        flat = np.zeros(self.n_params, np.float32)
        for name, off, shape, ld in self.layout:
            if name not in tensors:
                continue
            x = np.asarray(tensors[name], np.float32).reshape(shape)
            if len(shape) == 2:
                flat[off:off + shape[0] * ld].reshape(shape[0], ld)[:, :shape[1]] = x
            else:
                flat[off:off + shape[0]] = x
        return flat

    def tensors_of(self, flat):
        """{torch name: numpy array} of a flat array of the learner's layout."""
        out = {}
        for name, off, shape, ld in self.layout:
            if len(shape) == 2:
                out[name] = flat[off:off + shape[0] * ld].reshape(shape[0], ld)[:, :shape[1]].copy()
            else:
                out[name] = flat[off:off + shape[0]].copy()
        return out

    def load_model(self, model):
        """The parameters and the running normalization of an ActorCritic."""
        sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
        self._set(0, self.flat_from(sd))
        m, v, c = (np.ascontiguousarray(sd[k], np.float32).reshape(-1) for k in ("norm.mean", "norm.var", "norm.count"))
        self._check(self.L.simba_set_norm(self.h, _fp(m), _fp(v), _fp(c)), "set_norm")

    def store_model(self, model):
        """Writes the learner's parameters and normalization into an ActorCritic (in place)."""
        torch = self.torch
        t = self.tensors_of(self._get(0))
        D = self.cfg.proprio_dim
        m, v, c = np.zeros(D, np.float32), np.zeros(D, np.float32), np.zeros(1, np.float32)
        self._check(self.L.simba_get_norm(self.h, _fp(m), _fp(v), _fp(c)), "get_norm")
        t["norm.mean"], t["norm.var"], t["norm.count"] = m, v, c.reshape(())
        sd = model.state_dict()
        with torch.no_grad():
            for k, x in t.items():
                sd[k].copy_(torch.from_numpy(np.asarray(x)).reshape(sd[k].shape))

    def load_adam(self, opt, model):
        """Adam's moments and step from a torch.optim.Adam over model.parameters() (no state: zeros, step 0)."""
        names = {id(p): n for n, p in model.named_parameters()}
        ms, vs, step = {}, {}, 0.0
        for group in opt.param_groups:
            for p in group["params"]:
                st = opt.state.get(p, {})
                if "exp_avg" in st:
                    ms[names[id(p)]] = st["exp_avg"].detach().cpu().numpy()
                    vs[names[id(p)]] = st["exp_avg_sq"].detach().cpu().numpy()
                    step = float(st["step"])
        self._set(2, self.flat_from(ms))
        self._set(3, self.flat_from(vs))
        stats = self.stats_raw()
        stats[self.STAT_KEYS.index("step")] = step
        self._check(self.L.simba_set_stats(self.h, _fp(stats)), "set_stats")

    def store_adam(self, opt, model):
        """Writes Adam's moments and step into a torch.optim.Adam over model.parameters() (its state replaced)."""
        torch = self.torch
        mt, vt = self.tensors_of(self._get(2)), self.tensors_of(self._get(3))
        step = float(self.stats_raw()[self.STAT_KEYS.index("step")])
        for n, p in model.named_parameters():
            opt.state[p] = {"step": torch.tensor(step),
                            "exp_avg": torch.from_numpy(mt[n]).reshape(p.shape).to(p.device),
                            "exp_avg_sq": torch.from_numpy(vt[n]).reshape(p.shape).to(p.device)}

    def log_std(self):
        """The current log-std parameters (synchronizes)."""
        off = self.layout[-1][1]
        out = np.zeros(self.cfg.act_dim, np.float32)
        self._check(self.L.simba_get_range(self.h, 0, off, self.cfg.act_dim, _fp(out)), "get_range")
        return out

    def std(self):
        """The policy's std: exp of the log-std clamped to its bounds."""
        return np.exp(np.clip(self.log_std(), np.float32(self.cfg.log_std_min), np.float32(self.cfg.log_std_max)))

    def stats_raw(self):
        st = np.zeros(16, np.float32)
        self._check(self.L.simba_get_stats(self.h, _fp(st)), "get_stats")
        return st

    def stats(self):
        st = self.stats_raw()
        return {k: float(st[i]) for i, k in enumerate(self.STAT_KEYS)}

    def set_lr(self, lr):
        st = self.stats_raw()
        st[0] = lr
        self._check(self.L.simba_set_stats(self.h, _fp(st)), "set_stats")

    def trace(self):
        """The last update's per-minibatch (KL, learning rate after its adaptation, surrogate, value loss, gradient
        norm), as an (epochs * minibatches, 5) array."""
        n = self.cfg.epochs * self.cfg.minibatches
        out = np.zeros(n * 5, np.float32)
        self._check(self.L.simba_get_trace(self.h, _fp(out)) == n, "get_trace")
        return out.reshape(n, 5)

    def grads(self):
        return self.tensors_of(self._get(1))

    def params(self):
        return self.tensors_of(self._get(0))

    def plans(self):
        buf = ctypes.create_string_buffer(1 << 16)
        self.L.simba_plans(self.h, buf, len(buf))
        return buf.value.decode()

    # ------------------------------------------------------------- rollout
    def begin_rollout(self, iteration):
        """Keys the iteration's action noise."""
        self.iteration = int(iteration)
        self._check(self.L.simba_set_iter(self.h, self.iteration & 0xffffffff), "set_iter")

    def norm_update(self, prop, mask=None):
        """RunningNorm.update on prop's rows (where mask, a uint8/bool tensor, is set)."""
        if mask is not None:   # (a tensor or a numpy array)
            mask = self.torch.as_tensor(mask, device=self.dev).to(self.torch.uint8).contiguous()
        self._check(self.L.simba_norm_update(self.h, self._ptr(prop), self._ptr(mask), prop.shape[0], self._stream()),
                    "norm_update")

    def act(self, t, pts, prop):
        """The policy at rollout step t on the N rows of pts (N, 3 n_pts) and prop (N, D): the sampled actions (a
        tensor the learner reuses), and row t of the rollout (actions, means, log-probabilities, values)."""
        self._check(self.L.simba_act(self.h, t, self._ptr(pts), self._ptr(prop), self._ptr(self.act_out), self._stream()),
                    "act")
        return self.act_out

    def value(self, pts, prop):
        """The critic's values of pts' rows (at most N), as a new tensor."""
        n = pts.shape[0]
        out = self.torch.empty(n, device=self.dev)
        self._check(self.L.simba_value(self.h, self._ptr(pts), self._ptr(prop), n, self._ptr(out), self._stream()),
                    "value")
        return out

    def store(self, t, rew, done, valid):
        """Step t's rewards (float, with the time-out bootstraps and penalties), done (float: done or lost) and valid
        (uint8) flags, each (N,) on the device."""
        self._check(self.L.simba_store(self.h, t, self._ptr(rew), self._ptr(done), self._ptr(valid), self._stream()),
                    "store")

    def returns(self, last_v):
        self._check(self.L.simba_returns(self.h, self._ptr(last_v), self._stream()), "returns")

    def points(self, tables, ob, scale=10.0):
        """assembly-nist PointTables.__call__ in CUDA: the (rows, 3 n_pts) point clouds of the observation rows ob
        (task (int64), tcp_p, tcp_R, part_p, part_q, finger, optional fix_off and tray) from the tables' part, fix,
        fix_c, left, right and tray_frame tensors."""
        torch = self.torch
        t = tables
        rows = ob["task"].shape[0]
        n_pts = t.n_part + t.n_fix + t.n_grip // 2 * 2
        out = torch.empty(rows, 3 * n_pts, device=self.dev)
        if not hasattr(t, "_tray_u8"):
            t._tray_u8 = t.tray_frame.to(torch.uint8).contiguous()
        c = lambda k: ob[k].contiguous() if ob.get(k) is not None else None
        args = [t.part, t.fix, t.fix_c, t.left, t.right, t._tray_u8]
        obs = [c("task"), c("tcp_p"), c("tcp_R"), c("part_p"), c("part_q"), c("finger"), c("fix_off"), c("tray")]
        self._check(self.L.simba_points(self.h, *[self._ptr(x) for x in args], t.n_part, t.n_fix, t.n_grip // 2,
                                        *[self._ptr(x) for x in obs], rows, scale, self._ptr(out), self._stream()),
                    "points")
        return out

    def adv_stats(self):
        """After returns and advantages were written into the rollout (fill 8, 9; valid 10) instead of returns()."""
        self._check(self.L.simba_adv_stats(self.h, self._stream()), "adv_stats")

    def update(self, B=None, keep=None, perms=None):
        """The PPO update on the rollout: B valid rows (keep: their int32 indices into the T*N rollout, or None when all
        are valid); perms (epochs, B) int32 permutations or None (the learner's own). Returns the minibatch means of
        the losses and the KL, and the learning rate (synchronizes)."""
        cfg = self.cfg
        if B is None:
            B = cfg.num_envs * cfg.num_steps
        self._check(self.L.simba_update(self.h, int(B), self._ptr(keep), self._ptr(perms), self._stream()), "update")
        st = self.stats()
        n = cfg.epochs * cfg.minibatches
        return {"pi": st["pi"] / n, "vf": st["vf"] / n, "ent": st["ent"] / n, "kl": st["kl"] / n, "lr": st["lr"]}

    def buffer(self, which, shape, dtype=None):
        """A rollout buffer as a torch tensor (a copy): 0 pts, 1 prop, 2 act, 3 mu, 4 logp, 5 val, 6 rew, 7 done, 8 ret,
        9 adv, 10 valid."""
        torch = self.torch
        dtype = dtype or (torch.uint8 if which == 10 else torch.float32)
        out = torch.empty(shape, dtype=dtype, device=self.dev)
        self._check(self.L.simba_copy_buffer(self.h, which, self._ptr(out), out.numel() * out.element_size(),
                                             self._stream()), "copy_buffer")
        return out

    def fill(self, which, x):
        """Writes tensor x into a rollout buffer (buffer()'s numbering; x laid out as the rollout's rows)."""
        x = x.contiguous()
        self._check(self.L.simba_fill_buffer(self.h, which, self._ptr(x), x.numel() * x.element_size(), self._stream()),
                    "fill_buffer")

    # ------------------------------------------------------------- verification
    def loss_grad(self, pts, prop, act, mu, logp, val, ret, adv):
        """Forward, loss and backward on one batch of rows given directly (adv already normalized; the KL's sigma_old
        is the current std): returns (mu, v) and leaves the gradients for grads()."""
        n = pts.shape[0]
        torch = self.torch
        out_mu = torch.empty(n, self.cfg.act_dim, device=self.dev)
        out_v = torch.empty(n, device=self.dev)
        args = [pts, prop, act, mu, logp, val, ret, adv, out_mu, out_v]
        self._check(self.L.simba_loss_grad(self.h, n, *[self._ptr(x) for x in args], self._stream()), "loss_grad")
        return out_mu, out_v

    def macc(self):
        a = np.zeros(16, np.float32)
        self._check(self.L.simba_get_macc(self.h, _fp(a)), "get_macc")
        return a
