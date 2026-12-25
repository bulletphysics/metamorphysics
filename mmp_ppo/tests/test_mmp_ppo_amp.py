"""mmp_ppo's AMP discriminator through the Python wrapper (MMPPPO.set_amp), against MimicKit's AMPAgent in PyTorch autograd:
  1. the rollout's reward: task_weight * env reward + disc_weight * reward_scale * -log(max(1 - sigmoid(D(x)), 1e-4))
  2. one training step's gradient (BCE + gradient penalty on agent and demonstration rows + logit regularization), read off
     one SGD step with learning rate 1 (the first step: no momentum yet), against torch.autograd.grad(create_graph=True)
  3. amp_continue_from: a wider discriminator scores as the narrower one did
BF16: agreement to about a percent.    python tests/test_mmp_ppo_amp.py
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from mmp_ppo import AmpConfig, Config, MMPPPO  # noqa: E402

N, T, O, A, D = 64, 8, 16, 4, 140


def learner(hidden, seed=0):
    obs, rew = torch.randn(N, O, device="cuda"), torch.zeros(N, device="cuda")
    done, tout, act = torch.zeros(N, dtype=torch.uint8, device="cuda"), torch.zeros(N, dtype=torch.uint8, device="cuda"), torch.zeros(N, 12, device="cuda")
    cfg = Config(num_steps_per_env=T, num_learning_epochs=1, num_mini_batches=1, actor_hidden=(32, 32), critic_hidden=(32, 32), activation="relu", bf16=True,
                 init_std=0.05, std_range=(0.05, 0.05 * 1.00001), entropy_coef=0.0, adaptive=False, use_clipped_value_loss=False, obs_clip=10.0)
    p = MMPPPO(N, O, 0, A, cfg, seed, obs.data_ptr(), rew.data_ptr(), done.data_ptr(), tout.data_ptr(), act.data_ptr())
    disc = torch.zeros(N, D, device="cuda")
    p.set_amp(AmpConfig(hidden=hidden, minibatches=1, epochs=1, learning_rate=1.0, weight_decay=0.0, replay_size=0), D, disc.data_ptr(), seed)
    return p, (obs, rew, done, tout, act, disc)


def iteration(p, bufs, g):
    disc, rows = bufs[-1], []
    p.begin_iter(0)
    for t in range(T):
        p.act(t, 0)
        x = 2.0 * torch.randn(N, D, device="cuda", generator=g)
        disc.copy_(x); rows.append(x.clone())
        p.process(t, 0)
    demo = torch.as_tensor(_Dev(p.amp_demo_ptr(), (T * N, D)), device="cuda")
    dx = 1.5 * torch.randn(T * N, D, device="cuda", generator=g) + 0.5
    demo.copy_(dx)
    p.returns(0)
    p.update(0)
    torch.cuda.synchronize()
    return torch.cat(rows), dx


class _Dev:  # a device pointer as a torch tensor (zero copy)
    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = dict(shape=shape, typestr="<f4", data=(ptr, False), version=3)


def bf(x):
    return x.to(torch.bfloat16).float()


def test_gradient_and_reward(hidden=(64, 32)):
    p, bufs = learner(hidden)
    net0 = [(torch.tensor(W, device="cuda"), torch.tensor(b, device="cuda")) for W, b in p.amp_network()]
    flat0 = p.amp_params()
    xa, dx = iteration(p, bufs, torch.Generator(device="cuda").manual_seed(1))
    DP = p.amp_sizes[0]
    pad = lambda x: torch.nn.functional.pad(bf(x.clamp(-10, 10)), (0, DP - D))  # noqa: E731  (the normalizer starts at mean 0, std 1)

    def disc(x, params):
        for W, b in params[:-1]:
            x = torch.relu(x @ bf(W) + b)
        return (x @ params[-1][0] + params[-1][1]).squeeze(-1)
    with torch.no_grad():
        rd = -torch.log(torch.clamp(1 - torch.sigmoid(disc(pad(xa), net0)), min=1e-4)) * 2.0
    rew = p.read_buf("rewards").ravel()
    assert np.abs(rew - 0.5 * rd.cpu().numpy()).max() < 0.02 * max(1.0, float(rd.abs().max())), "reward"
    params = [(W.clone().requires_grad_(), b.clone().requires_grad_()) for W, b in net0]
    xag = torch.cat([pad(xa), torch.zeros(T * N, DP, device="cuda")]).requires_grad_()  # (no replay rows: zeros)
    xd = pad(dx).requires_grad_()
    ya, yd = disc(xag, params), disc(xd, params)
    bce = torch.nn.BCEWithLogitsLoss()
    loss = 0.5 * (bce(ya, torch.zeros_like(ya)) + bce(yd, torch.ones_like(yd)))
    ga = torch.autograd.grad(ya, xag, torch.ones_like(ya), create_graph=True)[0].square().sum(-1)
    gd = torch.autograd.grad(yd, xd, torch.ones_like(yd), create_graph=True)[0].square().sum(-1)
    loss = loss + 5.0 * 0.5 * (gd.mean() + ga.mean()) + 0.01 * params[-1][0].square().sum()
    grads = torch.autograd.grad(loss, [t for wb in params for t in wb])
    ours = p.amp_network(flat0 - p.amp_params())  # (SGD, learning rate 1: the gradient)
    for (gw_o, gb_o), gw, gb in zip(ours, grads[0::2], grads[1::2]):
        for x, y in ((gw_o, gw), (gb_o, gb)):
            y = y.cpu().numpy()
            rel = np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-12)
            assert rel < 0.05 or np.linalg.norm(y) < 1e-6, f"gradient relative error {rel}"
    print(f"AMP reward and gradient vs autograd {hidden}: OK")


def test_continue_from():
    small, bs = learner((32, 16))
    iteration(small, bs, torch.Generator(device="cuda").manual_seed(2))
    big, _ = learner((64, 32), seed=1)
    big.amp_continue_from(small)
    x = torch.randn(256, small.amp_sizes[0], device="cuda")

    def score(p):
        h = x
        for W, b in p.amp_network()[:-1]:
            h = torch.relu(h @ torch.tensor(W, device="cuda") + torch.tensor(b, device="cuda"))
        W, b = p.amp_network()[-1]
        return (h @ torch.tensor(W, device="cuda") + torch.tensor(b, device="cuda")).squeeze(-1)
    assert torch.allclose(score(small), score(big), atol=1e-5), "amp_continue_from changed the discriminator"
    m1, s1, c1 = small.amp_normalizer()
    m2, s2, c2 = big.amp_normalizer()
    assert np.array_equal(m1, m2) and np.array_equal(s1, s2) and c1 == c2, "normalizer"
    print("AMP amp_continue_from: OK")


if __name__ == "__main__":
    test_gradient_and_reward((64, 32))
    test_gradient_and_reward((256, 128, 64))
    test_continue_from()
    print("PASS")
