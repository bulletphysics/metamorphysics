# MimicKit Rosetta Stone

For the current CUDA implementation, follow the
[mmp_mimickit quick start](https://github.com/metamorphysics/mmp_mimickit#quick-start).
The experiment below used an earlier research checkout with different scripts.

Can a humanoid learn a spin kick with a different simulator, then finish training
in [MimicKit](https://github.com/xbpeng/MimicKit)? In this experiment, the
exported policy scored **267.4** back in MimicKit. Its own trainer then took the
policy to **270.4** in 200 more iterations. Getting a checkpoint back into the
original task is the most useful part to reproduce.

> Read the [porting skill](../skills/mmp-fast-rl/SKILL.md) and locate
> `MMP_MimicKit` beside this checkout. Map one step of the spin kick from
> MimicKit to `train_stock.py` and `src/stock_task.cu`. Check joint order,
> quaternion conventions, action scaling and observation normalization.
> Before training, show the first mismatch on a recorded transition. Then
> run the stock path, score its checkpoint in MimicKit and report time spent
> on physics, task logic and learning separately.

## What lives where

`MMP_MimicKit` is a **separate research checkout**. Commands below run from
its root. A Metamorphysics install alone does not include the task, motion
clips, checkpoints or test harness. The results here come from that project's
`README.md`, `OPTIMIZATIONS.md` and `AMP.md`. The [paper](https://arxiv.org/abs/2612.29337)
gives the broader training and transfer methodology.

| Piece of the task | Where to look in the research checkout | What to compare |
|---|---|---|
| Compiled humanoid model | `assets/humanoid_newton.mjb`, `train_stock.py` → `physics()` | Position drives, ball joints, contact masks and limits |
| Physics | `tds_bake.coop` with `engine="limbs"` | Eight 1/240 s substeps per control step, contact velocities and free motion |
| Control, reward and reset | `src/stock_task.cu`, `src/mimic_task.h`, `src/reward.h` | Observations, reward terms, done flags and next-state ordering |
| Learner | `train_stock.py` → `learner()` and `Stage` | ReLU, fixed exploration spread, bounds cost, normalizer and actor outputs |
| Return to MimicKit | `mimic_rl.py` → `to_mimickit()`, `tools/eval_mimickit.py` | Transposed weights, observation denominator, deterministic actions and returns |

## Reproduce the stock training stage

The reported setup uses MimicKit revision `f4f3203` with a compatibility patch
for Newton 1.10, MuJoCo Warp and PyTorch. Check for `assets/humanoid_newton.mjb`
and `assets/spinkick_tables.npz` in the research checkout. Prepare MimicKit with its spin-kick
checkpoint at `~/dev/MimicKit/output/model.pt`. The converter uses it as a
template. Prepare Metamorphysics and TDS as in the
[Python Quickstart Guide](../docs/metamorphysics_quickstart_guide.md). The stock script imports
the source packages from `bindings/tds` and `mmp_ppo/python` under
`$METAMORPHYSICS` (default `~/dev/metamorphysics`).

The example environment names are `mmp` for CUDA training with MuJoCo,
NumPy and PyTorch, and `mimickit` for the original trainer. Set
`MMP_PPO_CUTLASS` to a CUTLASS 4.x checkout. The research Makefile targets
`sm_120` in its CUDA flags. Check the device and toolchain before rebuilding.

```bash
conda activate mmp
export MMP_PPO_CUTLASS="$HOME/dev/metamorphysics_external/cutlass"
mkdir -p build runs
make build/libstock_task.so
python tests/test_stock_physics.py
python tests/test_stock_task.py
python train_stock.py stock --seed 1 --iters 2000

conda activate mimickit
python tools/eval_mimickit.py runs/stock.npz
python tools/finetune_mimickit.py runs/stock.npz
```

The physics probe compares substeps to MuJoCo with matching contact settings.
The task probe compares two implementations of the same control step.
Evaluation in MimicKit then puts the policy back into the original environment,
including self-collision. This is a **sim-to-sim** test.

## How the spin kick changed

The project compared 2,000 iterations on one RTX 5090, with 131,072 transitions
per iteration (262,144,000 total). Times cover the training loop. Compilation,
startup and periodic evaluation are excluded. The original log including setup
and evaluation was 766 s.

| Training path | Worlds × steps | Training time | Relative speed | Return in MimicKit |
|---|---:|---:|---:|---:|
| MimicKit, Newton and PyTorch | 4,096 × 32 | 703.9 s | 1× | 265.9 |
| Stock TDS and PPO with one task kernel | 16,384 × 8 | 38.3 s | 18× | 267.4 (three seeds ranged from 266.5 to 267.4) |
| Specialized humanoid kernels | 16,384 × 8 | 22.9 s | 31× | 267.3 |

The sample counts match. Several algorithmic choices changed together.

1. **Learning.** The port uses Adam in place of SGD, fewer optimizer updates,
   BF16 with CUTLASS and direct minibatches. Step *t* of world *i* goes
   straight into minibatch `(i + t) % 8`. Each batch mixes rollout times.
2. **Network.** Train a 256 × 128 MLP for 1,700 iterations. Widen it to
   1,024 × 512 with `continue_from` for the final 300. Compare outputs on
   a fixed observation batch immediately before and after the switch.
3. **Physics.** Start with feet against the floor. Restore body-ground contact
   and joint limits for the last 300 iterations. The stock version omits
   self-collision throughout. The specialized kernels in `src/mimic_phys.h`
   add it in the last stage and use the project's own `ppo/` implementation.

The largest remaining opportunity in the stock version was early-stage physics
and task code (9.5 to 3.6 ms per iteration after specialization). In the compiled
version, graph capture alone changed an 8.35 ms iteration to 8.29 ms.
Some foot-to-foot contact velocities still differed from MuJoCo. The
[measurement notes](../skills/mmp-fast-rl/references/08_stock_first_then_specialize.md)
show why a new robot or motion clip needs its own comparison.

## A second test with adversarial motion priors

MimicKit's **AMP location task** asks a humanoid to reach a target while moving
like the people in 56 reference clips. It adds a discriminator that judges
motion history. Here the training graph uses Bullet 4's
[CUDA PPO discriminator](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo),
the specialized humanoid physics and the task kernels. Use the original
MimicKit motion data and pretrained `data/models/amp_location_humanoid_model.pt`
for conversion and the independent style score.

```bash
conda activate mmp
mkdir -p build runs
export MMP_PPO_CUTLASS="$HOME/dev/metamorphysics_external/cutlass"
make build/libamp.so B4PPO="$HOME/dev/bullet4/extras/mmp_ppo" CUTLASS="$MMP_PPO_CUTLASS"
conda activate mimickit
python tools/gen_amp_tables.py
conda activate mmp
python amp_rl.py amp
conda activate mimickit
python tools/eval_amp_mimickit.py runs/amp.npz --style
```

**Score motion as well as task return.** After 2,000 iterations, faster training
improved return while the original pretrained discriminator preferred the
baseline motion. Higher style scores indicate greater similarity to the clips.

| Path | Iterations | Training time | Return | Style per step |
|---|---:|---:|---:|---:|
| MimicKit | 2,000 | 1,939 s estimated | 255.0 | 2.39 |
| Fast schedule, three-seed mean | 2,000 | 69.0 s | 434.5 | 1.49 |
| Fast schedule, longer run | 17,100 | 661 s | 468.7 | 2.55 |

The fast schedule uses shorter rollouts across more worlds, Adam, fewer
discriminator updates and network growth. It restores self-collisions and joint
limits for the final 15% of training. The reported **28×** compares 69.0 s of measured training against
969.5 ms per baseline iteration multiplied by 2,000 on the same RTX 5090.
The baseline log with periodic evaluation recorded 2,390 s. Evaluation uses
4,096 episodes in MimicKit. The longer run has a different sample budget.
Inspect foot slip, falls and the motion itself before choosing a checkpoint.

[All recipes](README.md) · [Python PPO](../mmp_ppo/README.md) ·
[Prompts for your own task](../skills/prompts/researcher_prompts.md)
