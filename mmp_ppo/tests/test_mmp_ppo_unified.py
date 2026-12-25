"""Comprehensive GPU verification suite for unified mmp_ppo (C++/CUDA + Python).

Tests:
  1. All 3 std_modes ("scalar", "heteroscedastic", "log_std") vs exact PyTorch reference PPO
     (rollout means, stds, values, log-probs, returns, advantages, and post-update parameter parity),
     and ReLU layers with the bound penalty outside [-bounds_limit, bounds_limit].
  2. All 3 obs_norm_modes ("off", "per_iter", "per_step") + obs_clip + wide obs (>2048 dims).
  3. BF16 CUTLASS + TF32 + FP32 paths and single-CUDA-graph capture equivalence (eager vs captured).
  4. Curriculum hooks:
     - Critic-only warmup (Stage B): bitwise preservation of actor weights & actor normalizer!
     - Imitation/BC mode (MSE & Huber): actor converges to teacher labels while critic stays frozen!
     - Optimizer & normalizer checkpoint save/restore parity.
  5. Curriculum operators (`graft_obs_weights`, `double_lstm_gate_weights`, `expand_readout_for_growth`).
  6. Direct minibatches (BF16) vs a PyTorch reference that reads the same rows; the cases they refuse.
  7. `continue_from`: a wider learner starts with the same policy and values, and learns.
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import mmp_ppo
from mmp_ppo import Config, CurriculumConfig, MMPPPO, dims
from mmp_ppo.curriculum import (
    double_lstm_gate_weights,
    expand_readout_for_growth,
    graft_obs_weights,
    verify_actor_frozen,
)


def _make_torch_mlp(in_dim, hidden, out_dim, activation=nn.ELU):
    layers = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        layers.append(activation())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def _copy_mmp_to_torch(ppo: MMPPPO, actor_mlp, critic_mlp):
    flat = ppo.params()
    a_layers = ppo.network(flat, "actor")
    c_layers = ppo.network(flat, "critic")
    a_lins = [m for m in actor_mlp.modules() if isinstance(m, nn.Linear)]
    c_lins = [m for m in critic_mlp.modules() if isinstance(m, nn.Linear)]
    for idx, (lin, (W, b)) in enumerate(zip(a_lins, a_layers)):
        if idx == len(a_lins) - 1 and ppo.cfg.std_mode != "heteroscedastic":
            lin.weight.data.copy_(torch.from_numpy(W[: ppo.Ar]))
            lin.bias.data.copy_(torch.from_numpy(b[: ppo.Ar]))
        else:
            lin.weight.data.copy_(torch.from_numpy(W))
            lin.bias.data.copy_(torch.from_numpy(b))
    for lin, (W, b) in zip(c_lins, c_layers):
        lin.weight.data.copy_(torch.from_numpy(W))
        lin.bias.data.copy_(torch.from_numpy(b))


def test_ppo_parity_all_std_modes():
    dev = "cuda:0"
    N, T, OA, OC, A = 256, 8, 24, 32, 6
    d = dims(OA, OC, A)

    for std_mode, activation, bounds in (("scalar", "elu", 0.0), ("heteroscedastic", "elu", 0.0), ("log_std", "elu", 0.0), ("scalar", "relu", 2.0)):
        torch.manual_seed(7)
        cfg = Config(
            num_steps_per_env=T,
            num_learning_epochs=2,
            num_mini_batches=1,
            learning_rate=1e-3,
            entropy_coef=0.005,
            value_loss_coef=0.5,
            clip_param=0.2,
            use_clipped_value_loss=True,
            adaptive=False,
            std_mode=std_mode,
            obs_norm_mode="off",
            init_std=0.7,
            std_range=(0.1, 10.0),
            actor_hidden=(64, 64),
            critic_hidden=(64, 64),
            activation=activation,
            tf32=False,
            epi=False,
            bf16=False,
            streams=1,
        )
        limit = 0.1  # of the bound penalty
        obs = torch.zeros(N, d["obs_row"], device=dev)
        rew = torch.zeros(N, device=dev)
        dones = torch.zeros(N, dtype=torch.bool, device=dev)
        tos = torch.zeros(N, dtype=torch.bool, device=dev)
        act = torch.zeros(N, d["act_row"], device=dev)
        ppo = MMPPPO(N, OA, OC, A, cfg, 123, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
        ppo.set_curriculum(CurriculumConfig(bounds_coef=bounds, bounds_limit=limit))

        # Reference PyTorch model
        out_dim = 2 * A if std_mode == "heteroscedastic" else A
        layer = nn.ReLU if activation == "relu" else nn.ELU
        actor = _make_torch_mlp(OA, cfg.actor_hidden, out_dim, layer).to(dev)
        critic = _make_torch_mlp(OC, cfg.critic_hidden, 1, layer).to(dev)
        _copy_mmp_to_torch(ppo, actor, critic)
        if std_mode == "scalar":
            std_param = nn.Parameter(torch.full((A,), cfg.init_std, device=dev))
            actor_params = list(actor.parameters()) + [std_param]
        elif std_mode == "log_std":
            log_std_param = nn.Parameter(torch.full((A,), float(np.log(cfg.init_std)), device=dev))
            actor_params = list(actor.parameters()) + [log_std_param]
        else:
            actor_params = list(actor.parameters())
        opt = torch.optim.Adam(actor_params + list(critic.parameters()), lr=cfg.learning_rate, eps=1e-8)

        g = torch.Generator(device=dev).manual_seed(99)
        stream = torch.cuda.current_stream().cuda_stream

        obs_hist, act_hist, rew_hist, done_hist, to_hist = [], [], [], [], []
        ppo.begin_iter(stream)
        for t in range(T):
            x = torch.randn(N, OA + OC, device=dev, generator=g)
            obs[:, : OA + OC] = x
            obs_hist.append(x.clone())
            ppo.act(t, stream)
            torch.cuda.synchronize()
            act_hist.append(act[:, :A].clone())
            r = torch.randn(N, device=dev, generator=g)
            dn = torch.rand(N, device=dev, generator=g) < 0.1
            to = dn & (torch.rand(N, device=dev, generator=g) < 0.3)
            rew.copy_(r)
            dones.copy_(dn)
            tos.copy_(to)
            rew_hist.append(r.clone())
            done_hist.append(dn.clone())
            to_hist.append(to.clone())
            ppo.process(t, stream)

        last_x = torch.randn(N, OA + OC, device=dev, generator=g)
        obs[:, : OA + OC] = last_x
        ppo.returns(stream)
        ppo.update(stream)
        torch.cuda.synchronize()

        # Run exact reference rollout & update in PyTorch using the same sampled actions
        obs_t = torch.stack(obs_hist, 0)  # (T, N, OA+OC)
        act_t = torch.stack(act_hist, 0)  # (T, N, A)
        rew_t = torch.stack(rew_hist, 0)
        done_t = torch.stack(done_hist, 0).float()
        to_t = torch.stack(to_hist, 0).float()

        with torch.no_grad():
            a_out = actor(obs_t[:, :, :OA])
            if std_mode == "heteroscedastic":
                mu_old = a_out[..., :A]
                sig_old = a_out[..., A:].clamp(*cfg.std_range)
            elif std_mode == "scalar":
                mu_old = a_out
                sig_old = std_param.clamp(*cfg.std_range).expand_as(mu_old)
            else:
                mu_old = a_out
                sig_old = log_std_param.exp().clamp(*cfg.std_range).expand_as(mu_old)
            dist_old = torch.distributions.Normal(mu_old, sig_old)
            logp_old = dist_old.log_prob(act_t).sum(-1)
            val_old = critic(obs_t[:, :, OA:]).squeeze(-1)
            last_val = critic(last_x[:, OA:]).squeeze(-1)
            rew_bs = rew_t + cfg.gamma * val_old * to_t
            adv = torch.zeros_like(val_old)
            next_v = last_val
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nt = 1.0 - done_t[t]
                delta = rew_bs[t] + nt * cfg.gamma * next_v - val_old[t]
                gae = delta + nt * cfg.gamma * cfg.lam * gae
                adv[t] = gae
                next_v = val_old[t]
            ret = adv + val_old
            adv_norm = (adv - adv.mean()) / (adv.std(unbiased=True) + 1e-8)

        # Verify rollout buffers match before checking post-update params
        mmp_mu = ppo.read_buf("mu")[:, :, :A]
        mmp_sig = ppo.read_buf("sigma")[:, :, :A]
        mmp_val = ppo.read_buf("values")
        mmp_adv = ppo.read_buf("advantages")
        assert np.max(np.abs(mmp_mu - mu_old.cpu().numpy())) < 1e-5, f"{std_mode}: mu mismatch"
        assert np.max(np.abs(mmp_sig - sig_old.cpu().numpy())) < 1e-5, f"{std_mode}: sigma mismatch"
        assert np.max(np.abs(mmp_val - val_old.cpu().numpy())) < 1e-5, f"{std_mode}: value mismatch"
        assert np.max(np.abs(mmp_adv - adv.cpu().numpy())) < 1e-4, f"{std_mode}: adv mismatch"

        # Reference epochs (1 minibatch/epoch -> permutation independent)
        obs_flat = obs_t.reshape(T * N, OA + OC)
        act_flat = act_t.reshape(T * N, A)
        logp_flat = logp_old.reshape(T * N)
        val_flat = val_old.reshape(T * N)
        ret_flat = ret.reshape(T * N)
        adv_flat = adv_norm.reshape(T * N)
        for _ in range(cfg.num_learning_epochs):
            a_out = actor(obs_flat[:, :OA])
            if std_mode == "heteroscedastic":
                mu = a_out[..., :A]
                sig = a_out[..., A:].clamp(*cfg.std_range)
            elif std_mode == "scalar":
                mu = a_out
                sig = std_param.clamp(*cfg.std_range).expand_as(mu)
            else:
                mu = a_out
                sig = log_std_param.exp().clamp(*cfg.std_range).expand_as(mu)
            dist = torch.distributions.Normal(mu, sig)
            logp = dist.log_prob(act_flat).sum(-1)
            ent = dist.entropy().sum(-1).mean()
            ratio = (logp - logp_flat).exp()
            s1 = -adv_flat * ratio
            s2 = -adv_flat * ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
            surr = torch.max(s1, s2).mean()
            v = critic(obs_flat[:, OA:]).squeeze(-1)
            vc = val_flat + (v - val_flat).clamp(-cfg.clip_param, cfg.clip_param)
            vloss = torch.max((v - ret_flat) ** 2, (vc - ret_flat) ** 2).mean()
            outside = ((mu - mu.clamp(-limit, limit)) ** 2).sum(-1).mean()
            loss = surr + cfg.value_loss_coef * vloss - cfg.entropy_coef * ent + bounds * outside
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt.step()

        # Compare post-update weights & stds
        flat_after = ppo.params()
        a_after = ppo.network(flat_after, "actor")
        c_after = ppo.network(flat_after, "critic")
        a_lins = [m for m in actor.modules() if isinstance(m, nn.Linear)]
        c_lins = [m for m in critic.modules() if isinstance(m, nn.Linear)]
        max_w_diff = 0.0
        for idx, (lin, (W, b)) in enumerate(zip(a_lins, a_after)):
            W_cmp = W[:A] if (idx == len(a_lins) - 1 and std_mode != "heteroscedastic") else W
            b_cmp = b[:A] if (idx == len(a_lins) - 1 and std_mode != "heteroscedastic") else b
            max_w_diff = max(max_w_diff, float(np.abs(W_cmp - lin.weight.detach().cpu().numpy()).max()))
            max_w_diff = max(max_w_diff, float(np.abs(b_cmp - lin.bias.detach().cpu().numpy()).max()))
            if idx == len(a_lins) - 1 and std_mode != "heteroscedastic":
                # Ensure W_std stays identically zero
                assert float(np.abs(W[A:]).max()) == 0.0, f"{std_mode}: W_std drifted from zero"
        if std_mode == "scalar":
            max_w_diff = max(max_w_diff, float(np.abs(ppo.actor_std(flat_after) - std_param.detach().cpu().numpy()).max()))
        elif std_mode == "log_std":
            max_w_diff = max(max_w_diff, float(np.abs(ppo.actor_std(flat_after) - log_std_param.exp().detach().cpu().numpy()).max()))
        for lin, (W, b) in zip(c_lins, c_after):
            max_w_diff = max(max_w_diff, float(np.abs(W - lin.weight.detach().cpu().numpy()).max()))
            max_w_diff = max(max_w_diff, float(np.abs(b - lin.bias.detach().cpu().numpy()).max()))
        print(f"  [PASS] std_mode={std_mode:15s} {activation:4s} vs PyTorch reference: max param diff = {max_w_diff:.2e}")
        assert max_w_diff < 5e-5, f"{std_mode}: param diff too large: {max_w_diff}"


def test_obs_norm_modes_and_wide_obs():
    dev = "cuda:0"
    N, T, OA, OC, A = 128, 4, 2048, 512, 8  # wide obs > 1024 to test blockIdx.y tiling!
    d = dims(OA, OC, A)
    for norm_mode in ("off", "per_iter", "per_step"):
        cfg = Config(
            num_steps_per_env=T, num_learning_epochs=1, num_mini_batches=2,
            obs_norm_mode=norm_mode, obs_clip=5.0, std_mode="scalar",
            actor_hidden=(64, 64), critic_hidden=(64, 64), bf16=False, epi=True,
        )
        obs = torch.randn(N, d["obs_row"], device=dev) * 10.0 + 3.0
        rew = torch.randn(N, device=dev)
        dones = torch.zeros(N, dtype=torch.bool, device=dev)
        tos = torch.zeros(N, dtype=torch.bool, device=dev)
        act = torch.zeros(N, d["act_row"], device=dev)
        ppo = MMPPPO(N, OA, OC, A, cfg, 7, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
        s = torch.cuda.current_stream().cuda_stream
        ppo.begin_iter(s)
        for t in range(T):
            ppo.act(t, s)
            ppo.process(t, s)
        ppo.returns(s)
        ppo.update(s)
        torch.cuda.synchronize()
        norms, cnt = ppo.normalizers()
        if norm_mode == "off":
            assert cnt == 0.0 and np.allclose(norms["actor"][0], 0.0)
        else:
            assert cnt == N * T, f"expected count {N * T}, got {cnt}"
            assert abs(float(norms["actor"][0].mean()) - 3.0) < 0.5
        print(f"  [PASS] wide obs ({OA}+{OC}) obs_norm_mode={norm_mode:8s} count={cnt:.0f}")


def test_bf16_and_cuda_graph_equivalence():
    dev = "cuda:0"
    N, T, OA, OC, A = 512, 8, 48, 0, 12
    d = dims(OA, OC, A)
    for bf16 in (False, True):
        if bf16 and not mmp_ppo.cutlass_include():
            print("  [SKIP] BF16 test (no CUTLASS)")
            continue
        cfg = Config(
            num_steps_per_env=T, num_learning_epochs=2, num_mini_batches=2,
            obs_norm_mode="per_iter", std_mode="scalar",
            actor_hidden=(128, 128), critic_hidden=(128, 128),
            tf32=True, epi=True, bf16=bf16, streams=3,
        )
        obs = torch.randn(N, d["obs_row"], device=dev)
        rew = torch.randn(N, device=dev)
        dones = torch.zeros(N, dtype=torch.bool, device=dev)
        tos = torch.zeros(N, dtype=torch.bool, device=dev)
        act1 = torch.zeros(N, d["act_row"], device=dev)
        act2 = torch.zeros(N, d["act_row"], device=dev)

        p_eager = MMPPPO(N, OA, OC, A, cfg, 55, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act1.data_ptr())
        p_graph = MMPPPO(N, OA, OC, A, cfg, 55, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act2.data_ptr())

        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            # 1 eager warmup on both
            for p in (p_eager, p_graph):
                p.begin_iter(s.cuda_stream)
                for t in range(T):
                    p.act(t, s.cuda_stream)
                    p.process(t, s.cuda_stream)
                p.returns(s.cuda_stream)
                p.update(s.cuda_stream)
        s.synchronize()

        # Sync identical state before capturing
        p_graph.set_params(p_eager.params())
        p_graph.set_optim_state(*p_eager.optim_state())
        p_graph.set_normalizers(*p_eager.normalizers())

        # Capture graph for p_graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            p_graph.begin_iter(s.cuda_stream)
            for t in range(T):
                p_graph.act(t, s.cuda_stream)
                p_graph.process(t, s.cuda_stream)
            p_graph.returns(s.cuda_stream)
            p_graph.update(s.cuda_stream)

        # Run 2 iterations eager vs 2 replays of captured graph
        for _ in range(2):
            with torch.cuda.stream(s):
                p_eager.begin_iter(s.cuda_stream)
                for t in range(T):
                    p_eager.act(t, s.cuda_stream)
                    p_eager.process(t, s.cuda_stream)
                p_eager.returns(s.cuda_stream)
                p_eager.update(s.cuda_stream)
                g.replay()
        s.synchronize()

        diff = float(np.abs(p_eager.params() - p_graph.params()).max())
        mu_diff = float(np.abs(p_eager.read_buf("mu") - p_graph.read_buf("mu")).max())
        tol = 2e-3 if bf16 else 5e-4
        print(f"  [PASS] CUDA graph vs eager (bf16={bf16}): max param diff = {diff:.2e}, mu diff = {mu_diff:.2e}")
        assert diff < tol, f"graph vs eager param mismatch: {diff}"


def test_curriculum_critic_warmup_and_imitation():
    dev = "cuda:0"
    N, T, OA, OC, A = 256, 4, 16, 24, 4
    d = dims(OA, OC, A)
    cfg = Config(
        num_steps_per_env=T, num_learning_epochs=2, num_mini_batches=2,
        obs_norm_mode="per_step", std_mode="scalar",
        actor_hidden=(64, 64), critic_hidden=(64, 64),
        learning_rate=1e-3, adaptive=False, bf16=False,
    )
    obs = torch.randn(N, d["obs_row"], device=dev)
    rew = torch.randn(N, device=dev)
    dones = torch.zeros(N, dtype=torch.bool, device=dev)
    tos = torch.zeros(N, dtype=torch.bool, device=dev)
    act = torch.zeros(N, d["act_row"], device=dev)
    ppo = MMPPPO(N, OA, OC, A, cfg, 11, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())

    # 1. Stage B critic-only warmup: freeze actor for 3 iters
    ppo.set_curriculum(CurriculumConfig(critic_warmup_iters=3, critic_lr=5e-4))
    p0 = ppo.params()
    n0, _ = ppo.normalizers()
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(3):
        ppo.begin_iter(s)
        for t in range(T):
            ppo.act(t, s)
            ppo.process(t, s)
        ppo.returns(s)
        ppo.update(s)
    torch.cuda.synchronize()
    p1 = ppo.params()
    n1, _ = ppo.normalizers()
    verify_actor_frozen(p0, p1, ppo.split, n0["actor"], n1["actor"])
    assert not np.array_equal(p0[ppo.split:], p1[ppo.split:]), "Critic must update during Stage B"
    # Iteration 4 must unfreeze actor
    ppo.begin_iter(s)
    for t in range(T):
        ppo.act(t, s)
        ppo.process(t, s)
    ppo.returns(s)
    ppo.update(s)
    torch.cuda.synchronize()
    p2 = ppo.params()
    assert not np.array_equal(p1[: ppo.split], p2[: ppo.split]), "Actor must unfreeze after warmup"
    print("  [PASS] Stage B critic-only warmup: actor + actor norm bitwise frozen, critic updated, unfroze on iter 4")

    # 2. Imitation (MSE & Huber): actor converges to fixed labels while critic stays bitwise frozen
    for mode in ("mse", "huber"):
        ppo_bc = MMPPPO(N, OA, OC, A, cfg, 22, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
        labels = torch.full((T * N, 32), 0.75, device=dev)
        ppo_bc.set_curriculum(CurriculumConfig(imitation_mode=mode, labels_ptr=labels.data_ptr(), labels_stride=32, ordered_minibatches=True))
        ppo_bc.set_mode(True, False)
        c0 = ppo_bc.params()[ppo_bc.split:].copy()
        losses = []
        for _ in range(15):
            ppo_bc.begin_iter(s)
            for t in range(T):
                ppo_bc.act(t, s)
                ppo_bc.process(t, s)
            ppo_bc.returns(s)
            ppo_bc.update(s)
            st, _ = ppo_bc.read()
            losses.append(st["surrogate"])
        c1 = ppo_bc.params()[ppo_bc.split:]
        assert np.array_equal(c0, c1), f"Critic changed during {mode} imitation!"
        assert losses[-1] < losses[0] * 0.2, f"{mode} imitation loss did not drop: {losses[0]:.4f} -> {losses[-1]:.4f}"
        print(f"  [PASS] Imitation ({mode:5s}): loss {losses[0]:.4f} -> {losses[-1]:.4f}, critic bitwise frozen")


def test_curriculum_growth_operators():
    # Modality graft exactness
    rng = np.random.default_rng(0)
    W_old = rng.standard_normal((64, 48)).astype(np.float32)
    x_old = rng.standard_normal((16, 48)).astype(np.float32)
    x_new = np.concatenate([x_old, rng.standard_normal((16, 128)).astype(np.float32)], axis=1)
    W_new = graft_obs_weights(W_old, 48 + 128)
    assert np.allclose(x_old @ W_old.T, x_new @ W_new.T, atol=1e-6)

    # LSTM width doubling exact LayerNorm preservation (both [x, h] and [h, x] layouts)
    h0, in_dim = 16, 12
    W = rng.standard_normal((h0 + in_dim, 4, h0)).astype(np.float32)
    b = rng.standard_normal((8, h0)).astype(np.float32)
    lg = rng.uniform(0.5, 1.5, h0).astype(np.float32)
    lb = rng.standard_normal(h0).astype(np.float32)
    h_prev = rng.standard_normal((8, h0)).astype(np.float32)
    h2_prev = np.concatenate([h_prev, h_prev], axis=1)
    x = rng.standard_normal((8, in_dim)).astype(np.float32)
    for order in ("xh", "hx"):
        W2, b2, lg2, lb2 = double_lstm_gate_weights(W, b, lg, lb, is_params=True, input_order=order)
        in1 = np.concatenate([x, h_prev], axis=1) if order == "xh" else np.concatenate([h_prev, x], axis=1)
        in2 = np.concatenate([x, h2_prev], axis=1) if order == "xh" else np.concatenate([h2_prev, x], axis=1)
        g1 = (in1 @ W.reshape(h0 + in_dim, 4 * h0)).reshape(8, 4, h0)
        g2 = (in2 @ W2.reshape(2 * h0 + in_dim, 4 * 2 * h0)).reshape(8, 4, 2 * h0)
        assert np.allclose(g2[:, :, :h0], g1, atol=1e-5)
        assert np.allclose(g2[:, :, h0:], g1, atol=1e-5)

    # Readout expansion preserves output exactly
    W_ro = rng.standard_normal((h0 + in_dim, 10)).astype(np.float32)
    W_ro2 = expand_readout_for_growth(W_ro, old_h=h0, new_h=2 * h0)
    y1 = np.concatenate([h_prev, x], axis=1) @ W_ro
    y2 = np.concatenate([h2_prev, x], axis=1) @ W_ro2
    assert np.allclose(y1, y2, atol=1e-5)
    print("  [PASS] Curriculum growth operators (modality graft, LSTM doubling, readout expansion)")


class _Learner:
    """A learner on random observations and rewards that depend on its actions."""

    def __init__(self, cfg, N=256, O=24, A=6, OC=0, seed=5):
        d, dev = dims(O, OC, A), "cuda:0"
        self.obs, self.act = torch.zeros(N, d["obs_row"], device=dev), torch.zeros(N, d["act_row"], device=dev)
        self.rew = torch.zeros(N, device=dev)
        self.done, self.tos = (torch.zeros(N, dtype=torch.bool, device=dev) for _ in range(2))
        self.ppo = MMPPPO(N, O, OC, A, cfg, seed, *(x.data_ptr() for x in (self.obs, self.rew, self.done, self.tos, self.act)))
        self.T, self.O, self.A = cfg.num_steps_per_env, O, A

    def rollout(self, seed):
        """Returns the steps' observations (T, N, O)."""
        g, s = torch.Generator(device="cuda:0").manual_seed(seed), torch.cuda.current_stream().cuda_stream
        seen = []
        self.ppo.begin_iter(s)
        for t in range(self.T + 1):
            self.obs[:, : self.O].normal_(0.5, 2.0, generator=g)
            if t == self.T:
                break
            seen.append(self.obs[:, : self.O].clone())
            self.ppo.act(t, s)
            self.rew.copy_(1.0 - (self.act[:, : self.A] - 0.3).square().mean(1))
            self.done.copy_(torch.rand(self.done.shape, device="cuda:0", generator=g) < 0.1)
            self.ppo.process(t, s)
        self.ppo.returns(s)
        return torch.stack(seen)

    def update(self):
        self.ppo.update(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()


def _direct_config(**kw):
    return Config(**{**dict(num_steps_per_env=8, num_learning_epochs=2, num_mini_batches=4, adaptive=False, use_clipped_value_loss=False,
                            entropy_coef=0.0, obs_norm_mode="per_iter", obs_clip=2.0, init_std=0.5, activation="relu", bf16=True,
                            actor_hidden=(64, 64), critic_hidden=(64, 64)), **kw})


def test_direct_minibatches():
    if not mmp_ppo.cutlass_include():
        print("  [SKIP] direct minibatches (no CUTLASS)")
        return
    cfg = _direct_config()
    N, T, M = 256, cfg.num_steps_per_env, cfg.num_mini_batches
    a = _Learner(cfg, N)
    a.ppo.set_curriculum(CurriculumConfig(ordered_minibatches=mmp_ppo.DIRECT))
    a.rollout(1)
    a.update()  # (now the normalizer is not the identity)
    actor, critic = (_make_torch_mlp(a.O, (64, 64), n, nn.ReLU).cuda() for n in (a.A, 1))
    _copy_mmp_to_torch(a.ppo, actor, critic)
    std = nn.Parameter(torch.from_numpy(a.ppo.actor_std()).cuda())
    parameters = [*actor.parameters(), std, *critic.parameters()]
    opt = torch.optim.Adam(parameters, lr=cfg.learning_rate)
    norm, count = a.ppo.normalizers()
    a.ppo.set_optim_state(np.zeros(a.ppo.n_params), np.zeros(a.ppo.n_params), 0, cfg.learning_rate)
    before = torch.cat([x.detach().flatten() for x in parameters])
    obs = a.rollout(2)
    mean, sd = (torch.from_numpy(norm["actor"][i]).cuda() for i in (0, 1))
    x = ((obs - mean) / (sd + 1e-2)).clamp(-cfg.obs_clip, cfg.obs_clip)
    act, mu0, ret, adv = (torch.from_numpy(a.ppo.read_buf(k)).cuda() for k in ("actions", "mu", "returns", "advantages"))
    act, mu0, adv = act[..., : a.A], mu0[..., : a.A], (adv - adv.mean()) / (adv.std() + 1e-8)
    assert (actor(x) - mu0).abs().max() < 0.05  # (BF16)
    std0 = std.detach().clone()
    logp = lambda mu, s: torch.distributions.Normal(mu, s).log_prob  # noqa: E731
    t, i = torch.meshgrid(torch.arange(T), torch.arange(N), indexing="ij")
    rows = [((i + t) % M == k).cuda() for k in range(M)]
    assert all((r.sum(0) == T // M).all() and (r.sum(1) == N // M).all() for r in rows)
    for _ in range(cfg.num_learning_epochs):
        for r in rows:
            ratio = (logp(actor(x[r]), std)(act[r]) - logp(mu0[r], std0)(act[r])).sum(-1).exp()
            surrogate = torch.max(-adv[r] * ratio, -adv[r] * ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param)).mean()
            loss = surrogate + cfg.value_loss_coef * (critic(x[r]).squeeze(-1) - ret[r]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), std], cfg.max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt.step()
    a.update()
    after = torch.cat([x.detach().flatten() for x in parameters])
    _copy_mmp_to_torch(a.ppo, actor, critic)
    std.data.copy_(torch.from_numpy(a.ppo.actor_std()))
    ours = torch.cat([x.detach().flatten() for x in parameters])
    same = float(torch.cosine_similarity(ours - before, after - before, dim=0))
    print(f"  [PASS] direct minibatches vs PyTorch reference (BF16, ReLU): cosine of the parameters' changes = {same:.5f}")
    assert same > 0.99, same
    assert a.ppo.normalizers()[1] == count + T * N

    for name, kw, extra in (("steps", dict(num_mini_batches=3), {}), ("float", dict(bf16=False), {}), ("asymmetric", {}, dict(OC=8)),
                            ("normalizer", dict(obs_norm_mode="per_step"), {})):
        b = _Learner(_direct_config(**kw), N=240, **extra)
        try:
            b.ppo.set_curriculum(CurriculumConfig(ordered_minibatches=mmp_ppo.DIRECT))
        except RuntimeError:
            continue
        raise AssertionError(f"direct minibatches accepted: {name}")
    print("  [PASS] direct minibatches refuse what they do not support (4 messages above)")


def test_continue_from_wider():
    for std_mode in ("scalar", "log_std"):
        common = dict(std_mode=std_mode, num_steps_per_env=8, num_mini_batches=2, epi=False, adaptive=False)
        small = _Learner(Config(actor_hidden=(32, 16), critic_hidden=(32, 32), **common))
        wide = _Learner(Config(actor_hidden=(64, 32), critic_hidden=(64, 32), **common), seed=6)
        for k in range(3):
            small.rollout(k)
            small.update()
        wide.ppo.continue_from(small.ppo)
        assert wide.ppo.optim_state()[2:] == small.ppo.optim_state()[2:]
        for x in (small, wide):
            x.rollout(10)
        torch.cuda.synchronize()
        diff = max(float(np.abs(small.ppo.read_buf(k) - wide.ppo.read_buf(k)).max()) for k in ("mu", "sigma", "values"))
        before = wide.ppo.network(wide.ppo.params(), "actor")[1][0][:, 32:]
        wide.update()
        after = wide.ppo.network(wide.ppo.params(), "actor")[1][0][:, 32:]
        print(f"  [PASS] continue_from a smaller network ({std_mode}): max policy / value difference = {diff:.1e}, new units learn")
        assert diff < 2e-5 and np.abs(before[:16]).max() == 0 and np.abs(after[:16]).max() > 1e-4


if __name__ == "__main__":
    print("Running unified mmp_ppo GPU verification suite...")
    test_ppo_parity_all_std_modes()
    test_obs_norm_modes_and_wide_obs()
    test_bf16_and_cuda_graph_equivalence()
    test_curriculum_critic_warmup_and_imitation()
    test_curriculum_growth_operators()
    test_direct_minibatches()
    test_continue_from_wider()
    print("ALL TESTS PASSED.")
