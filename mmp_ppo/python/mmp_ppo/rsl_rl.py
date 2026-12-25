"""rsl_rl checkpoint loader/exporter & standalone ONNX exporter for unified mmp_ppo.

Zero dependency on `rsl_rl` being installed (only PyTorch for `.pt` / ONNX I/O).
Supports:
  - rsl_rl 5.x (`actor_state_dict` + `critic_state_dict`, used by Isaac Lab 2.3+, mjLab,
    Wuji-Hand2, MicroDuck, Unitree G1, Go2 WalkStand) with scalar, log_std, or heteroscedastic
    std heads, optional EmpiricalNormalization buffers, and full Adam optimizer state mapping.
  - rsl_rl 2.x / 3.x legacy (`model_state_dict` with `actor.*` / `critic.*` / `std` or `log_std`
    and optional `actor_obs_normalizer_state_dict` / `critic_obs_normalizer_state_dict`).
  - Standalone ONNX export baking the running observation normalizer + optional obs_clip directly
    into the graph, with built-in numerical parity verification against `MMPPPO`.
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np


def _extract_mlp_keys(sd: dict, prefix: str):
    """Return sorted integer layer indices k for keys `<prefix><k>.weight`."""
    idxs = []
    for k in sd:
        if k.startswith(prefix) and k.endswith(".weight"):
            mid = k[len(prefix) : -len(".weight")]
            if mid.isdigit():
                idxs.append(int(mid))
    return sorted(idxs)


def _split_actor_last(ppo, flat: np.ndarray):
    """Return (actor_layers, std_vec_or_none) shaped for rsl_rl."""
    layers = ppo.network(flat, "actor")
    if ppo.cfg.std_mode == "heteroscedastic":
        return layers, None
    W_last, b_last = layers[-1]
    mean_layers = [*layers[:-1], (W_last[: ppo.Ar].copy(), b_last[: ppo.Ar].copy())]
    std_vec = b_last[ppo.Ar :].copy()
    return mean_layers, std_vec


def _build_adam_state_dict(ppo, lr: float, include_optimizer: bool, std_key_first: bool = True):
    """Build a PyTorch Adam `optimizer_state_dict` matching rsl_rl's parameter ordering."""
    import torch

    a_layers, std_vec = _split_actor_last(ppo, ppo.params())
    c_layers = ppo.network(ppo.params(), "critic")
    has_std = std_vec is not None
    n_tensors = (1 if has_std else 0) + 2 * len(a_layers) + 2 * len(c_layers)

    param_groups = [{
        "lr": float(lr),
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0,
        "amsgrad": False,
        "maximize": False,
        "foreach": None,
        "capturable": False,
        "differentiable": False,
        "fused": None,
        "decoupled_weight_decay": False,
        "params": list(range(n_tensors)),
    }]
    if not include_optimizer:
        return {"state": {}, "param_groups": param_groups}

    m_flat, v_flat, step, _ = ppo.optim_state()
    if step <= 0.0:
        return {"state": {}, "param_groups": param_groups}

    m_a, m_std = _split_actor_last(ppo, m_flat)
    v_a, v_std = _split_actor_last(ppo, v_flat)
    m_c = ppo.network(m_flat, "critic")
    v_c = ppo.network(v_flat, "critic")

    entries = []
    if has_std and std_key_first:
        entries.append((m_std, v_std))
    for (mw, mb), (vw, vb) in zip(m_a, v_a):
        entries.append((mw, vw))
        entries.append((mb, vb))
    if has_std and not std_key_first:
        entries.append((m_std, v_std))
    for (mw, mb), (vw, vb) in zip(m_c, v_c):
        entries.append((mw, vw))
        entries.append((mb, vb))

    step_t = torch.tensor(float(step), dtype=torch.float32)
    state = {
        idx: {
            "step": step_t.clone(),
            "exp_avg": torch.from_numpy(np.ascontiguousarray(mm)),
            "exp_avg_sq": torch.from_numpy(np.ascontiguousarray(vv)),
        }
        for idx, (mm, vv) in enumerate(entries)
    }
    return {"state": state, "param_groups": param_groups}


def to_rsl_rl_checkpoint(
    ppo,
    iteration: int = 0,
    lr: Optional[float] = None,
    infos: Optional[dict] = None,
    fmt: str = "v5",
    include_optimizer: bool = True,
) -> dict:
    """Serialize `MMPPPO` into an `rsl_rl` checkpoint dict (torch CPU tensors).

    Args:
        ppo: `mmp_ppo.MMPPPO` instance.
        iteration: Current PPO iteration index.
        lr: Learning rate to store (default: read from device optimizer state).
        infos: Optional metadata dict (e.g. `{"env_state": {"common_step_counter": ...}}`).
        fmt: `"v5"` (`actor_state_dict` + `critic_state_dict`, rsl_rl 5.x) or
             `"legacy"` (`model_state_dict`, rsl_rl 2.x/3.x).
        include_optimizer: If True, map flat Adam `m`/`v`/`step` into `optimizer_state_dict`.
    """
    import torch

    flat = ppo.params()
    norms, count = ppo.normalizers()
    if lr is None:
        _, _, _, lr = ppo.optim_state()

    a_layers, std_vec = _split_actor_last(ppo, flat)
    c_layers = ppo.network(flat, "critic")
    has_norm = ppo.cfg.obs_norm_mode != "off"

    if fmt == "v5":
        actor_sd, critic_sd = {}, {}
        if std_vec is not None:
            key = "distribution.log_std_param" if ppo.cfg.std_mode == "log_std" else "distribution.std_param"
            actor_sd[key] = torch.from_numpy(np.ascontiguousarray(std_vec))
        if has_norm:
            for sd, which in ((actor_sd, "actor"), (critic_sd, "critic")):
                mean, std, var = norms[which]
                sd["obs_normalizer._mean"] = torch.from_numpy(mean[None].copy())
                sd["obs_normalizer._var"] = torch.from_numpy(var[None].copy())
                sd["obs_normalizer._std"] = torch.from_numpy(std[None].copy())
                sd["obs_normalizer.count"] = torch.tensor(int(round(count)), dtype=torch.long)
        for l, (W, b) in enumerate(a_layers):
            actor_sd[f"mlp.{2 * l}.weight"] = torch.from_numpy(np.ascontiguousarray(W))
            actor_sd[f"mlp.{2 * l}.bias"] = torch.from_numpy(np.ascontiguousarray(b))
        for l, (W, b) in enumerate(c_layers):
            critic_sd[f"mlp.{2 * l}.weight"] = torch.from_numpy(np.ascontiguousarray(W))
            critic_sd[f"mlp.{2 * l}.bias"] = torch.from_numpy(np.ascontiguousarray(b))

        opt_sd = _build_adam_state_dict(ppo, lr, include_optimizer=include_optimizer, std_key_first=True)
        return {
            "actor_state_dict": actor_sd,
            "critic_state_dict": critic_sd,
            "optimizer_state_dict": opt_sd,
            "iter": int(iteration),
            "infos": dict(infos or {}, trainer="mmp_ppo", std_mode=ppo.cfg.std_mode, obs_norm_mode=ppo.cfg.obs_norm_mode),
        }

    if fmt == "legacy":
        model_sd = {}
        if std_vec is not None:
            key = "log_std" if ppo.cfg.std_mode == "log_std" else "std"
            model_sd[key] = torch.from_numpy(np.ascontiguousarray(std_vec))
        for l, (W, b) in enumerate(a_layers):
            model_sd[f"actor.{2 * l}.weight"] = torch.from_numpy(np.ascontiguousarray(W))
            model_sd[f"actor.{2 * l}.bias"] = torch.from_numpy(np.ascontiguousarray(b))
        for l, (W, b) in enumerate(c_layers):
            model_sd[f"critic.{2 * l}.weight"] = torch.from_numpy(np.ascontiguousarray(W))
            model_sd[f"critic.{2 * l}.bias"] = torch.from_numpy(np.ascontiguousarray(b))
        ck = {
            "model_state_dict": model_sd,
            "optimizer_state_dict": _build_adam_state_dict(ppo, lr, include_optimizer=include_optimizer, std_key_first=True),
            "iter": int(iteration),
            "infos": dict(infos or {}, trainer="mmp_ppo", std_mode=ppo.cfg.std_mode, obs_norm_mode=ppo.cfg.obs_norm_mode),
        }
        if has_norm:
            for key, which in (("actor_obs_normalizer_state_dict", "actor"), ("critic_obs_normalizer_state_dict", "critic")):
                mean, std, var = norms[which]
                ck[key] = {
                    "_mean": torch.from_numpy(mean[None].copy()),
                    "_var": torch.from_numpy(var[None].copy()),
                    "_std": torch.from_numpy(std[None].copy()),
                    "count": torch.tensor(int(round(count)), dtype=torch.long),
                }
        return ck

    raise ValueError(f"Unsupported checkpoint format {fmt!r}; expected 'v5' or 'legacy'")


def save_rsl_rl(
    ppo,
    path: Union[str, Path],
    iteration: int = 0,
    lr: Optional[float] = None,
    infos: Optional[dict] = None,
    fmt: str = "v5",
    include_optimizer: bool = True,
) -> Path:
    """Atomically save an `rsl_rl` checkpoint `.pt` file from `MMPPPO`."""
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    ck = to_rsl_rl_checkpoint(ppo, iteration=iteration, lr=lr, infos=infos, fmt=fmt, include_optimizer=include_optimizer)
    torch.save(ck, tmp)
    tmp.replace(out)
    return out


def _read_norm_dict(sd: dict, prefix: str = ""):
    mean_k = f"{prefix}_mean"
    if mean_k not in sd:
        return None, None
    mean = sd[mean_k].detach().cpu().numpy().reshape(-1).astype(np.float32)
    std = sd[f"{prefix}_std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
    var = sd[f"{prefix}_var"].detach().cpu().numpy().reshape(-1).astype(np.float32)
    cnt = float(sd[f"{prefix}count"]) if f"{prefix}count" in sd else 0.0
    return (mean, std, var), cnt


def load_rsl_rl(
    ppo,
    checkpoint: Union[str, Path, dict],
    load_optimizer: bool = False,
    load_normalizers: bool = True,
) -> dict:
    """Load an `rsl_rl` checkpoint (v5 `actor_state_dict`/`critic_state_dict` or legacy `model_state_dict`)
    into `MMPPPO`, auto-detecting layout, std parameterization, and normalizers.

    Returns a summary dict with `format`, `iter`, `loaded_normalizers`, `loaded_optimizer`, and `infos`.
    """
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(checkpoint, (str, Path)) else checkpoint

    if "actor_state_dict" in ck and "critic_state_dict" in ck:
        fmt = "v5"
        a_sd, c_sd = ck["actor_state_dict"], ck["critic_state_dict"]
        a_idxs = _extract_mlp_keys(a_sd, "mlp.")
        c_idxs = _extract_mlp_keys(c_sd, "mlp.")
        a_layers = [(a_sd[f"mlp.{k}.weight"].detach().cpu().numpy(), a_sd[f"mlp.{k}.bias"].detach().cpu().numpy()) for k in a_idxs]
        c_layers = [(c_sd[f"mlp.{k}.weight"].detach().cpu().numpy(), c_sd[f"mlp.{k}.bias"].detach().cpu().numpy()) for k in c_idxs]

        # Extract scalar/log_std vector if actor's final layer only outputs Ar means
        std_vec, std_is_log = None, False
        if a_layers[-1][0].shape[0] == ppo.Ar:
            if "distribution.std_param" in a_sd:
                std_vec = a_sd["distribution.std_param"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            elif "distribution.log_std_param" in a_sd:
                std_vec = a_sd["distribution.log_std_param"].detach().cpu().numpy().reshape(-1).astype(np.float32)
                std_is_log = True
            elif "std" in a_sd:
                std_vec = a_sd["std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            elif "log_std" in a_sd:
                std_vec = a_sd["log_std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
                std_is_log = True
            else:
                std_vec = np.full(ppo.Ar, ppo.cfg.init_std, np.float32)

        a_norm, a_cnt = _read_norm_dict(a_sd, "obs_normalizer.")
        c_norm, c_cnt = _read_norm_dict(c_sd, "obs_normalizer.")
        cnt = a_cnt if a_cnt is not None else (c_cnt or 0.0)
    elif "model_state_dict" in ck:
        fmt = "legacy"
        m_sd = ck["model_state_dict"]
        a_idxs = _extract_mlp_keys(m_sd, "actor.")
        c_idxs = _extract_mlp_keys(m_sd, "critic.")
        a_layers = [(m_sd[f"actor.{k}.weight"].detach().cpu().numpy(), m_sd[f"actor.{k}.bias"].detach().cpu().numpy()) for k in a_idxs]
        c_layers = [(m_sd[f"critic.{k}.weight"].detach().cpu().numpy(), m_sd[f"critic.{k}.bias"].detach().cpu().numpy()) for k in c_idxs]
        std_vec, std_is_log = None, False
        if a_layers[-1][0].shape[0] == ppo.Ar:
            if "std" in m_sd:
                std_vec = m_sd["std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            elif "log_std" in m_sd:
                std_vec = m_sd["log_std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
                std_is_log = True
            else:
                std_vec = np.full(ppo.Ar, ppo.cfg.init_std, np.float32)
        a_norm, a_cnt = _read_norm_dict(ck.get("actor_obs_normalizer_state_dict", {}))
        c_norm, c_cnt = _read_norm_dict(ck.get("critic_obs_normalizer_state_dict", {}))
        cnt = a_cnt if a_cnt is not None else (c_cnt or 0.0)
    else:
        raise ValueError("Unrecognized rsl_rl checkpoint keys: expected 'actor_state_dict'+'critic_state_dict' or 'model_state_dict'")

    if std_vec is not None and ppo.cfg.std_mode == "heteroscedastic":
        raise ValueError("Checkpoint has scalar/log_std, but MMPPPO is configured with std_mode='heteroscedastic'")

    ppo.set_network(a_layers, c_layers, actor_std=std_vec, actor_std_is_log=std_is_log)

    loaded_norms = False
    if load_normalizers and a_norm is not None:
        if c_norm is None:
            c_norm = a_norm
        ppo.set_normalizers({"actor": a_norm, "critic": c_norm}, cnt)
        loaded_norms = True

    loaded_opt = False
    if load_optimizer and "optimizer_state_dict" in ck:
        opt = ck["optimizer_state_dict"]
        state = opt.get("state", {})
        groups = opt.get("param_groups", [])
        lr = float(groups[0]["lr"]) if groups else ppo.cfg.learning_rate
        has_std = std_vec is not None
        expected = (1 if has_std else 0) + 2 * len(a_layers) + 2 * len(c_layers)
        if state and len(state) == expected:
            first_key = min(state.keys())
            step = float(state[first_key]["step"])
            m_flat = np.zeros(ppo.n_params, np.float32)
            v_flat = np.zeros(ppo.n_params, np.float32)

            def _pack_moment(moment_key: str) -> np.ndarray:
                idx = 0
                m_std = None
                if has_std:
                    m_std = state[idx][moment_key].detach().cpu().numpy().astype(np.float32)
                    idx += 1
                m_a = []
                for _ in a_layers:
                    mw = state[idx][moment_key].detach().cpu().numpy().astype(np.float32)
                    mb = state[idx + 1][moment_key].detach().cpu().numpy().astype(np.float32)
                    m_a.append((mw, mb))
                    idx += 2
                m_c = []
                for _ in c_layers:
                    mw = state[idx][moment_key].detach().cpu().numpy().astype(np.float32)
                    mb = state[idx + 1][moment_key].detach().cpu().numpy().astype(np.float32)
                    m_c.append((mw, mb))
                    idx += 2
                # Pack using the exact same layout helper without clobbering device params
                out = np.zeros(ppo.n_params, np.float32)
                if m_std is not None:
                    W_last, b_last = m_a[-1]
                    m_a[-1] = (np.vstack([W_last, np.zeros_like(W_last)]), np.concatenate([b_last, m_std]))
                for which, layers in (("actor", m_a), ("critic", m_c)):
                    sizes, offs = (ppo.actor_sizes, ppo.actor_off) if which == "actor" else (ppo.critic_sizes, ppo.critic_off)
                    real = ppo.real_sizes(which)
                    for l, ((W, b), (i, o), (ri, ro), (wo, bo)) in enumerate(
                        zip(layers, zip(sizes[:-1], sizes[1:]), zip(real[:-1], real[1:]), offs)
                    ):
                        cols = ppo._out_cols(which) if l == len(layers) - 1 else list(range(ro))
                        M = np.zeros((i, o), np.float32)
                        M[:ri, cols] = W.T
                        out[wo : wo + i * o] = M.ravel()
                        bias = np.zeros(o, np.float32)
                        bias[cols] = b
                        out[bo : bo + o] = bias
                return out

            m_flat = _pack_moment("exp_avg")
            v_flat = _pack_moment("exp_avg_sq")
            ppo.set_optim_state(m_flat, v_flat, step, lr)
            loaded_opt = True

    return {
        "format": fmt,
        "iter": int(ck.get("iter", 0)),
        "loaded_normalizers": loaded_norms,
        "loaded_optimizer": loaded_opt,
        "infos": ck.get("infos", {}),
    }


def _build_onnx_actor(ppo):
    """Build a CPU PyTorch module baking observation normalizer + obs_clip + deterministic actor MLP."""
    import torch
    import torch.nn as nn

    a_layers, _ = _split_actor_last(ppo, ppo.params())
    if ppo.cfg.std_mode == "heteroscedastic":
        W_last, b_last = a_layers[-1]
        a_layers = [*a_layers[:-1], (W_last[: ppo.Ar].copy(), b_last[: ppo.Ar].copy())]
    norms, _ = ppo.normalizers()
    mean, std, _ = norms["actor"]
    use_norm = ppo.cfg.obs_norm_mode != "off"
    obs_clip = float(ppo.cfg.obs_clip)

    class _OnnxActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_norm = use_norm
            self.obs_clip = obs_clip
            self.register_buffer("obs_mean", torch.from_numpy(mean.copy()))
            self.register_buffer("obs_std_eps", torch.from_numpy((std + 1.0e-2).astype(np.float32)))
            mods = []
            for idx, (W, b) in enumerate(a_layers):
                lin = nn.Linear(W.shape[1], W.shape[0])
                lin.weight.data.copy_(torch.from_numpy(W))
                lin.bias.data.copy_(torch.from_numpy(b))
                mods.append(lin)
                if idx < len(a_layers) - 1:
                    mods.append(nn.ReLU() if ppo.cfg.activation == "relu" else nn.ELU())
            self.mlp = nn.Sequential(*mods)

        def forward(self, obs):
            x = obs
            if self.use_norm:
                x = (x - self.obs_mean) / self.obs_std_eps
            if self.obs_clip > 0.0:
                x = torch.clamp(x, -self.obs_clip, self.obs_clip)
            return self.mlp(x)

    return _OnnxActor().eval()


def export_onnx(
    ppo,
    path: Union[str, Path],
    opset: int = 17,
    input_name: str = "obs",
    output_name: str = "actions",
    verify: bool = False,
) -> Path:
    """Export deterministic actor policy to ONNX with the observation normalizer baked in.

    Zero `rsl_rl` dependency. If `verify=True` and `onnxruntime` is installed, compares ONNX
    outputs against the PyTorch reference module (and raises if max diff > 1e-5).
    """
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = _build_onnx_actor(ppo)
    dummy = torch.zeros(1, ppo.Oa, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
        dynamo=False,
    )
    if verify:
        verify_onnx_parity(ppo, out, input_name=input_name)
    return out


def verify_onnx_parity(ppo, onnx_path: Union[str, Path], input_name: str = "obs", tol: float = 1e-5) -> float:
    """Verify exported ONNX policy matches the deterministic actor (including baked normalizer)."""
    import onnxruntime as ort
    import torch

    model = _build_onnx_actor(ppo)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, ppo.Oa)).astype(np.float32) * 3.0 + 1.0
    y_ort = sess.run(None, {input_name: x})[0]
    with torch.no_grad():
        y_ref = model(torch.from_numpy(x)).numpy()
    max_diff = float(np.abs(y_ort - y_ref).max())
    if max_diff > tol:
        raise AssertionError(f"ONNX parity mismatch: max_diff={max_diff:.2e} > tol={tol:.2e}")
    return max_diff
