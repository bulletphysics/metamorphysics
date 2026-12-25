"""GPU verification suite for mmp_ppo.rsl_rl checkpoint loader/exporter & ONNX export.

Verifies:
  1. rsl_rl v5 (`actor_state_dict` + `critic_state_dict`) round-trip across scalar,
     heteroscedastic, and log_std modes (params, normalizers, AND Adam moments m/v/step/lr).
  2. rsl_rl legacy (`model_state_dict`) round-trip with normalizers and optimizer state.
  3. Standalone ONNX export (with baked observation normalizer & obs_clip) vs live GPU
     deterministic `MMPPPO.act()` and `onnxruntime` (when installed).
  4. Real workspace checkpoints (Go2 WalkStand scalar + Wuji Hand 2 heteroscedastic) loaded
     into fresh `MMPPPO` instances and checked against PyTorch forward pass.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from mmp_ppo import Config, MMPPPO, dims
from mmp_ppo.rsl_rl import _build_onnx_actor, verify_onnx_parity


def _run_iters(ppo, obs, rew, dones, tos, iters=2):
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(iters):
        ppo.begin_iter(s)
        for t in range(ppo.cfg.num_steps_per_env):
            obs[:, : ppo.Oa + ppo.Oc].normal_()
            obs[:, : ppo.Oa + ppo.Oc].mul_(2.5).add_(0.7)
            ppo.act(t, s)
            rew.normal_()
            ppo.process(t, s)
        ppo.returns(s)
        ppo.update(s)
    torch.cuda.synchronize()


def test_rsl_rl_roundtrip_all_modes():
    dev = "cuda:0"
    N, T, OA, OC, A = 128, 4, 24, 32, 6
    d = dims(OA, OC, A)

    with tempfile.TemporaryDirectory() as td:
        for fmt in ("v5", "legacy"):
            for std_mode in ("scalar", "heteroscedastic", "log_std"):
                if fmt == "legacy" and std_mode == "heteroscedastic":
                    continue
                for norm_mode in ("per_step", "off"):
                    cfg = Config(
                        num_steps_per_env=T, num_learning_epochs=2, num_mini_batches=2,
                        std_mode=std_mode, obs_norm_mode=norm_mode, obs_clip=5.0,
                        actor_hidden=(64, 64), critic_hidden=(64, 64),
                        tf32=False, epi=False, bf16=False, streams=1,
                    )
                    obs = torch.zeros(N, d["obs_row"], device=dev)
                    rew = torch.zeros(N, device=dev)
                    dones = torch.zeros(N, dtype=torch.bool, device=dev)
                    tos = torch.zeros(N, dtype=torch.bool, device=dev)
                    act = torch.zeros(N, d["act_row"], device=dev)

                    p1 = MMPPPO(N, OA, OC, A, cfg, 10, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
                    _run_iters(p1, obs, rew, dones, tos, iters=2)

                    ck_path = Path(td) / f"ck_{fmt}_{std_mode}_{norm_mode}.pt"
                    p1.save_rsl_rl(ck_path, iteration=42, fmt=fmt, include_optimizer=True)

                    # Load into a completely fresh learner with a different seed
                    p2 = MMPPPO(N, OA, OC, A, cfg, 999, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
                    info = p2.load_rsl_rl(ck_path, load_optimizer=True, load_normalizers=True)
                    assert info["format"] == fmt and info["iter"] == 42
                    assert info["loaded_optimizer"] is True
                    assert info["loaded_normalizers"] == (norm_mode != "off")

                    # Exact parameter, normalizer, and Adam optimizer equality
                    assert np.array_equal(p1.params(), p2.params()), f"params mismatch ({fmt}, {std_mode})"
                    m1, v1, st1, lr1 = p1.optim_state()
                    m2, v2, st2, lr2 = p2.optim_state()
                    assert np.array_equal(m1, m2) and np.array_equal(v1, v2)
                    assert st1 == st2 and abs(lr1 - lr2) < 1e-12
                    if norm_mode != "off":
                        n1, c1 = p1.normalizers()
                        n2, c2 = p2.normalizers()
                        assert c1 == c2
                        for k in ("actor", "critic"):
                            for a, b in zip(n1[k], n2[k]):
                                assert np.array_equal(a, b)
                    print(f"  [PASS] round-trip fmt={fmt:6s} std={std_mode:15s} norm={norm_mode:8s} (params + norm + Adam exact)")


def test_onnx_export_and_gpu_parity():
    dev = "cuda:0"
    N, T, OA, OC, A = 64, 4, 24, 32, 6
    d = dims(OA, OC, A)
    cfg = Config(
        num_steps_per_env=T, num_learning_epochs=1, num_mini_batches=2,
        std_mode="scalar", obs_norm_mode="per_step", obs_clip=5.0,
        actor_hidden=(64, 64), critic_hidden=(64, 64),
        tf32=False, epi=False, bf16=False, streams=1,
    )
    obs = torch.zeros(N, d["obs_row"], device=dev)
    rew = torch.zeros(N, device=dev)
    dones = torch.zeros(N, dtype=torch.bool, device=dev)
    tos = torch.zeros(N, dtype=torch.bool, device=dev)
    act = torch.zeros(N, d["act_row"], device=dev)
    ppo = MMPPPO(N, OA, OC, A, cfg, 77, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
    _run_iters(ppo, obs, rew, dones, tos, iters=2)

    # Compare GPU deterministic act() vs baked CPU PyTorch module
    ppo.set_mode(True, False)
    test_obs = torch.randn(N, OA, device=dev) * 4.0 - 1.5
    obs[:, :OA] = test_obs
    s = torch.cuda.current_stream().cuda_stream
    ppo.act(0, s)
    torch.cuda.synchronize()
    gpu_act = act[:, :A].cpu().numpy()

    ref_mod = _build_onnx_actor(ppo)
    with torch.no_grad():
        cpu_act = ref_mod(test_obs.cpu()).numpy()
    gpu_diff = float(np.abs(gpu_act - cpu_act).max())
    assert gpu_diff < 1e-5, f"GPU deterministic vs baked PyTorch actor mismatch: {gpu_diff}"

    # Export ONNX (and verify with onnxruntime if available)
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "policy.onnx"
        try:
            import onnx  # noqa: F401
            has_onnx = True
        except ImportError:
            has_onnx = False
        if has_onnx:
            ppo.export_onnx(onnx_path, opset=17, verify=False)
            assert onnx_path.exists() and onnx_path.stat().st_size > 0
            try:
                import onnxruntime  # noqa: F401
                ort_diff = verify_onnx_parity(ppo, onnx_path)
                print(f"  [PASS] ONNX export + ORT parity: ort_diff={ort_diff:.2e}, gpu_diff={gpu_diff:.2e}")
            except ImportError:
                print(f"  [PASS] ONNX exported ({onnx_path.stat().st_size} B, onnxruntime not installed); gpu_diff={gpu_diff:.2e}")
        else:
            print(f"  [PASS] Baked actor parity gpu_diff={gpu_diff:.2e} (onnx package not installed in this env)")


def test_real_workspace_checkpoints():
    dev = "cuda:0"
    workspace = Path(__file__).resolve().parents[3]
    cases = [
        (
            "Go2 WalkStand (rsl_rl v5 scalar, no norm)",
            Path(os.getenv("MMP_GO2_CHECKPOINT", workspace / "isaaclab_mmp/go2_walkstand_mmp/logs/rsl_rl"
                           / "unitree_go2_flat_walk_stand_mmp/2026-12-18_16-29-05_smoke/model_59.pt")),
            48, 0, 12, (128, 128, 128), (128, 128, 128), "scalar", "off",
        ),
        (
            "Wuji Hand 2 (rsl_rl v5 heteroscedastic, per_step norm)",
            Path(os.getenv("MMP_WUJI_CHECKPOINT", workspace / "Wuji-Hand2-Metamorphysics/policies"
                           / "wuji_hand2_reorient_mmp.pt")),
            207, 413, 20, (512, 256, 128), (512, 512, 256, 128), "heteroscedastic", "per_step",
        ),
    ]
    for label, ck_path, OA, OC, A, ah, ch, std_mode, norm_mode in cases:
        if not ck_path.exists():
            print(f"  [SKIP] {label} (missing {ck_path})")
            continue
        N, T = 32, 4
        d = dims(OA, OC, A)
        cfg = Config(
            num_steps_per_env=T, num_learning_epochs=1, num_mini_batches=1,
            std_mode=std_mode, obs_norm_mode=norm_mode,
            actor_hidden=ah, critic_hidden=ch,
            tf32=False, epi=False, bf16=False, streams=1,
        )
        obs = torch.randn(N, d["obs_row"], device=dev)
        rew = torch.zeros(N, device=dev)
        dones = torch.zeros(N, dtype=torch.bool, device=dev)
        tos = torch.zeros(N, dtype=torch.bool, device=dev)
        act = torch.zeros(N, d["act_row"], device=dev)
        ppo = MMPPPO(N, OA, OC, A, cfg, 0, obs.data_ptr(), rew.data_ptr(), dones.data_ptr(), tos.data_ptr(), act.data_ptr())
        info = ppo.load_rsl_rl(ck_path, load_optimizer=False, load_normalizers=True)
        ppo.set_mode(True, False)
        s = torch.cuda.current_stream().cuda_stream
        ppo.act(0, s)
        torch.cuda.synchronize()
        gpu_act = act[:, :A].cpu().numpy()
        ref = _build_onnx_actor(ppo)
        with torch.no_grad():
            cpu_act = ref(obs[:, :OA].cpu()).numpy()
        diff = float(np.abs(gpu_act - cpu_act).max())
        rel = diff / max(float(np.abs(cpu_act).max()), 1.0)
        assert rel < 1e-5, f"{label}: diff={diff}, rel={rel}"
        print(f"  [PASS] Real checkpoint {label}: iter={info['iter']}, norm={info['loaded_normalizers']}, gpu_vs_ref={diff:.2e} (rel={rel:.2e})")


if __name__ == "__main__":
    print("Running mmp_ppo rsl_rl checkpoint & ONNX verification suite...")
    test_rsl_rl_roundtrip_all_modes()
    test_onnx_export_and_gpu_parity()
    test_real_workspace_checkpoints()
    print("ALL RSL_RL & ONNX TESTS PASSED.")
