"""Reusable 3-axis curriculum primitives for Metamorphysics (Physics, Neural Network, Environment).

Provides tested building blocks extracted from MicroDuck (gated physics LOD), Go2 WalkStand
(PGS -> primal Newton tail), and MMP_Dex (function-preserving MLP -> LSTM growth, modality grafting,
and Stage B critic-only warmup verification).
"""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Callable, Optional

import numpy as np


@dataclass
class GateResult:
    passed: bool
    metrics: dict = field(default_factory=dict)
    reason: str = ""


@dataclass
class StageSpec:
    """Declarative specification for one stage in a physics / network / environment curriculum."""
    name: str
    min_iters: int
    max_iters: int
    retry_step: int = 250
    physics_cfg: dict = field(default_factory=dict)
    env_cfg: dict = field(default_factory=dict)
    network_cfg: dict = field(default_factory=dict)
    gate_fn: Optional[Callable[[int], GateResult]] = None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_actor_frozen(before_params: np.ndarray, after_params: np.ndarray, split: int,
                        before_norm: Optional[tuple] = None, after_norm: Optional[tuple] = None):
    """Assert bitwise preservation of actor parameters (and optional actor normalizer) during critic warmup."""
    if not np.array_equal(before_params[:split], after_params[:split]):
        max_diff = float(np.abs(before_params[:split] - after_params[:split]).max())
        raise AssertionError(f"Actor weights changed during critic-only warmup (max_diff={max_diff})")
    if before_norm is not None and after_norm is not None:
        for idx, name in enumerate(("mean", "std", "var")):
            if not np.array_equal(before_norm[idx], after_norm[idx]):
                raise AssertionError(f"Actor normalizer '{name}' changed during critic-only warmup")


def graft_obs_weights(W_old: np.ndarray, new_in_dim: int, shared_indices=None) -> np.ndarray:
    """Function-preserving observation modality graft (e.g., proprioception -> proprioception + RGB/depth).

    Copies weights for shared input columns and zero-initializes newly added modality columns so
    that at the instant of handoff the network outputs are bit-identical while gradients flow into
    the new vision/sensor weights on the very first batch.
    """
    W_old = np.asarray(W_old, np.float32)
    out_dim, old_in = W_old.shape
    if new_in_dim < old_in:
        raise ValueError(f"new_in_dim ({new_in_dim}) must be >= old_in ({old_in})")
    W_new = np.zeros((out_dim, new_in_dim), np.float32)
    if shared_indices is None:
        W_new[:, :old_in] = W_old
    else:
        W_new[:, shared_indices] = W_old
    return W_new


def grow_mlp(old, new, moments: bool = False):
    """Function-preserving growth of an MLP's hidden layers: `old` inside `new`, both [(W (out, in), b (out))] lists.

    `new` is a freshly initialized wider network (`old`'s number of layers, inputs and outputs). Its additional units keep
    their random incoming weights, so that they learn different features, and get zero outgoing weights, so that the outputs
    do not change. With moments=True `old` holds Adam moments: those of additional weights are zero.
    """
    out = []
    for (W, b), (W_new, b_new) in zip(old, new, strict=True):
        n_out, n_in = W.shape
        if n_out > W_new.shape[0] or n_in > W_new.shape[1]:
            raise ValueError(f"cannot grow a layer from {W.shape} to {W_new.shape}")
        W_new, b_new = (np.zeros_like(W_new), np.zeros_like(b_new)) if moments else (W_new.copy(), b_new.copy())
        W_new[:, n_in:] = 0.0
        W_new[:n_out, :n_in] = W
        b_new[:n_out] = b
        out.append((W_new, b_new))
    return out


def double_lstm_gate_weights(W_old: np.ndarray, b_old: np.ndarray, ln_gamma: np.ndarray, ln_beta: np.ndarray,
                             is_params: bool = True, input_order: str = "xh"):
    """Function-preserving LSTM width doubling (h0 -> 2*h0) with exact LayerNorm preservation.

    Duplicates every cell across all 4 gates, biases, and LayerNorm gain/offset so LayerNorm
    mean/variance statistics remain exact in arithmetic, while zeroing cross-connections from
    newly added hidden cells and setting new Adam moments to zero when `is_params=False`.

    Args:
        W_old: shape (k0, 4, h0) where k0 = h0 + input_dim
        b_old: shape (8, h0) — input & hidden gate biases
        ln_gamma, ln_beta: shape (h0,) — LayerNorm scale and shift
        is_params: True when doubling weights/biases, False when expanding Adam moment buffers.
        input_order: "xh" if input rows are [x, h] (MMP_Dex lstm.cuh layout), or "hx" for [h, x].
    """
    k0, four, h0 = W_old.shape
    assert four == 4
    in_dim = k0 - h0
    h = 2 * h0
    k = h + in_dim

    W_new = np.zeros((k, 4, h), np.float32)
    if input_order == "xh":
        # Rows [0 : in_dim + h0] are [x, h_old]; rows [in_dim + h0 : in_dim + 2*h0] are h_new (zero).
        W_new[:k0, :, :h0] = W_old
        if is_params:
            W_new[:k0, :, h0:] = W_old
    elif input_order == "hx":
        # Rows [0 : h0] are h_old, [h0 : 2*h0] are h_new (zero), [2*h0 : 2*h0 + in_dim] are x.
        W_new[:h0, :, :h0] = W_old[:h0]
        W_new[h:, :, :h0] = W_old[h0:]
        if is_params:
            W_new[:h0, :, h0:] = W_old[:h0]
            W_new[h:, :, h0:] = W_old[h0:]
    else:
        raise ValueError(f"input_order must be 'xh' or 'hx', got {input_order!r}")

    b_new = np.zeros((b_old.shape[0], h), np.float32)
    b_new[:, :h0] = b_old
    if is_params:
        b_new[:, h0:] = b_old

    g_new = np.zeros(h, np.float32)
    beta_new = np.zeros(h, np.float32)
    g_new[:h0] = ln_gamma
    beta_new[:h0] = ln_beta
    if is_params:
        g_new[h0:] = ln_gamma
        beta_new[h0:] = ln_beta

    return W_new, b_new, g_new, beta_new


def expand_readout_for_growth(W_old: np.ndarray, old_h: int, new_h: int, is_params: bool = True) -> np.ndarray:
    """Expand a readout layer consuming [h_recurrent, skip_features] from old_h -> new_h (or 0 -> new_h).

    New recurrent rows [old_h : new_h] are zero-initialized so the existing distribution/value
    output is exactly preserved at the instant of conversion while gradients enter the new cells.
    """
    W_old = np.asarray(W_old, np.float32)
    n0, out_dim = W_old.shape
    skip_dim = n0 - old_h
    assert skip_dim >= 0
    W_new = np.zeros((new_h + skip_dim, out_dim), np.float32)
    if old_h > 0:
        W_new[:old_h] = W_old[:old_h]
    W_new[new_h:] = W_old[old_h:]
    return W_new
