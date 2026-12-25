# Metamorphysics algorithms and architecture

[Python quickstart](metamorphysics_quickstart_guide.md) · [Native quickstart](https://github.com/bulletphysics/bullet4/blob/79d773283ddd3eb10f6774543abf9f095de55102/docs/bullet4quickstart.md) · [Paper](https://arxiv.org/abs/2612.29337)

A robot controller might ask for the next state of one arm, 4,096 possible
outcomes of one grasp, or millions of training transitions. The choice of
geometry, solver and execution model depends on the question. Start with a
measurable prediction. Increase detail where it changes the answer.

## Where a step runs

| Layer | Role | Entry point |
|---|---|---|
| Python application | Construct a world, load robots, select devices, observe and control | [World frontend](../bindings/world_frontend.py), [robot helpers](../python/robots.py) |
| Python to native | Bind engine objects, validate arguments, translate errors | [World bindings](../bindings/metamorphysics_module.cpp), [TDS bindings](../bindings/tds/) |
| Bullet 4 | Detect collisions, solve constraints, integrate, answer queries | [Rigid body pipeline](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h) |
| Tiny Differentiable Simulator | Evaluate or specialize articulated dynamics, supply cooperative Newton kernels | [TDS](https://github.com/bulletphysics/tiny-differentiable-simulator), [Python baker](../bindings/tds/tds_bake/README.md) |
| Policy | Run an actor, collect transitions, train with PPO | [Native learner](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo), [Python wrapper](../mmp_ppo/README.md) |
| Visualization and replay | Draw poses, inspect contacts and replay trajectories | [Bullet 4 visualizers](https://github.com/bulletphysics/bullet4/tree/main/examples/visualizer), [Python sample](../examples/python/example_browser_demo.py), [scene I/O](../examples/python/b4_io/) |

## Follow one contact from geometry to motion

Imagine lowering a gear onto a pin. A coarse box can reproduce the weight of
the gear but fill the hole. No increase in solver iterations will open it.

1. **Represent the surfaces.** Start with primitives where possible. Convex
   pieces can preserve openings. Signed distance fields (SDFs) describe
   concavities such as tooth gaps and screw threads. With SDF discrete collision
   detection, test surface samples against the field. Check voxel resolution
   and sample coverage against the smallest clearance you care about.
2. **Find candidate pairs.** The broadphase updates world-space axis-aligned
   bounding boxes and finds overlaps. CPU dynamic BVH, linear BVH and sweep and
   prune have different update costs. Independent world IDs and collision filters
   remove unwanted interactions. A shared body can use world ID −1.
3. **Create contact manifolds.** Narrowphase tests the actual shapes. A
   separating axis can reject two convex shapes. Support-mapping methods such
   as GJK and EPA help determine distance or penetration. A manifold groups
   nearby contact points so the solver can support both force and torque.
4. **Resolve contacts and joints.** A normal impulse prevents approach. Tangential
   impulses model friction. With soft projected Gauss–Seidel (PGS), the solver
   updates constrained impulses iteratively. Substeps let it advance through a
   frame in smaller increments. A push pass corrects position error and a relax
   pass reduces unwanted velocity from that correction.
5. **Check the result.** Speculative contacts anticipate approach. For supported
   rigid geometry, an optional correction based on Divide and Truncate (DaT)
   limits motion after the solve. It samples trajectories and cannot certify
   arbitrary collision-free motion. Test thin rotating geometry separately.

The [paper, section IV](https://arxiv.org/pdf/2612.29337#page=3) derives the
contact updates. Try [SDF-DCD](../examples/python/sdf_dcd.py) or the native
[NIST nut and bolt](https://github.com/bulletphysics/bullet4/tree/main/examples/nist_nutbolt).
Record penetration and slip alongside timing.

## Choose a solver

| Question | Starting point | What to measure |
|---|---|---|
| How does a pile settle? | Manifold PGS, then vary substeps and iterations separately | Residual speed, drift, penetration, frame time |
| Does a joint chain stretch? | [DVI](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/rigidbody/dvi.md), a differential variational inequality formulation with coupled constraint impulses | Joint error and contact quality separately |
| How does a stack load a moving robot? | [Primal Newton](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/rigidbody/primal_newton.md), solving for velocities with a contact objective | Convergence, support height, runtime and limits on supported constraints |
| How fast can a fixed robot step? | TDS generated dynamics or cooperative Newton | Joint accelerations, contact response and replay agreement |

The Box3D, Jolt and PEEL comparisons expanded Bullet 4's native collision,
joint, material, event and query APIs. See the [feature map](https://github.com/bulletphysics/bullet4#physics-features-from-the-box3d-jolt-and-peel-comparisons).
Check the solver comments in the pipeline header and the Python binding for
each feature. For example, configuring a native gear joint and simulating
the gear teeth with contact geometry are two distinct experiments.

## Articulations and tds_bake

An articulated robot uses joint coordinates to describe motion along a tree.
The articulated body algorithm (ABA) exploits that tree for forward dynamics.
A contact at a fingertip can change velocities throughout the arm. Treating
each link as a moving obstacle would lose this feedback.

When thousands of worlds share a topology, specialize the repeated calculation.
**tds_bake** traces the model once and generates code for its dynamics. With
external contacts the generated stages predict motion, provide articulation
data for the contact solve and advance the state. With a standalone TDS world
the baker can include contact handling. Preserve the generated manifest with
the kernels. It describes the state layout and actuator order.

```bash
python -m metamorphysics.tds_bake schema
python -m metamorphysics.tds_bake example g1_stand
```

See [the baker guide](../bindings/tds/tds_bake/README.md) for building and
running kernels, and [the native CLI](https://github.com/bulletphysics/bullet4/tree/main/examples/tds_bake)
for C++ projects. The cooperative path in
[tds_bake.coop](../bindings/tds/tds_bake/coop/) uses TDS's general and limb
Newton kernels. Check topology support before selecting the limb engine.

**Newton** also names a separate simulation framework. The
[Metamorphysics integration](../newton_solver/README.md) uses Newton's model,
state and control interfaces. Choosing a primal Newton algorithm in Bullet 4
does not require that framework.

## Deformable materials

A tetrahedral finite element stores rest geometry. Comparing current edges
with rest edges gives a deformation gradient. A material law maps that gradient
to stress, which contributes forces to the four nodes.

- **Neo-Hookean FEM** uses a nonlinear response to stretch and volume change.
- **Corotational FEM** extracts an element rotation and measures strain in the
  rotating frame, so a rigid turn alone should not produce elastic forces.
- **Reduced deformation** evolves a smaller set of modal amplitudes. The
  [sponge task](../examples/python/sponge/) uses 24 elastic modes after removing
  six rigid modes. This can shorten repeated RL rollouts. Sharp local pinches
  can depend on modes omitted from the basis. Compare success and deformation
  against full FEM on the same grasps before increasing the batch.

The [general solver](https://github.com/bulletphysics/bullet4/tree/main/src/bullet4/deformable)
uses a linearly implicit velocity update and a mass-preconditioned conjugate
gradient solve. It colors tetrahedra so elements in a color share no nodes.
The fixed sponge uses its own integrator. Cloth uses surface geometry and
[separate contact and rendering stages](../bindings/cloth_bindings.cpp).
The [pinned tetrahedron](metamorphysics_quickstart_guide.md#deformables-and-cloth) exercises both
full material laws. Explore [the Bullet 3 demo ports](https://github.com/bulletphysics/bullet4/blob/main/examples/README.md#deformable-demos)
in the Bullet 4 Example Browser. The adjustable modal solver there is separate
from the sponge's fixed 24-mode model.

## Parallel execution and learning

The [CPU backend](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/cpu/README.md)
compiles shared kernels as C++ and schedules their work on host threads.
The [kernel switch](https://github.com/bulletphysics/bullet4/blob/main/src/bullet4/cpu/kernel_switch.md)
can run selected launches on the CPU for debugging a CUDA world.

Use independent environments for multiple attempts. Use a shared world when
robots must touch one another. Splitting one interacting scene between devices
requires exchanging boundary state. Check drift against a single-device run.
After moving a world, reacquire device pointers and rebuild dependent batches.
Use `mmp.describe()` for native layout information. A packed Python pose array
and a device body buffer have different strides.

For training, keep observations, actions and rewards on the same device. A
policy step can span many contact substeps. Sample sensors, apply resets and
compute rewards at the reference task's cadence. PPO uses collected rollouts to
estimate advantages and update actor and critic. With stable buffers and
compatible kernels, CUDA graph replay can cover physics, the environment and
learning. Measure what dominates before changing it.

A physics curriculum changes how motion is computed. A network curriculum
changes model capacity. An environment curriculum changes the task being
sampled. Measure each separately. In the [paper](https://arxiv.org/pdf/2612.29337),
MicroDuck progresses from simple feet to convex soles and then a different
solver. Its single-seed time saving did not predict every transfer result.
The [MimicKit recipe](../recipes/mimickit.md) shows how to separate speed,
return and motion quality.

## Inspect a discrepancy

> Save a deterministic input, contact counts, joint state, control targets and
> final pose. Replay with one change at a time. Find the first differing stage,
> compare units and frames, and report maximum error, tolerance and runtime.
> Preserve the failing case alongside the passing one.

Apply this procedure to [robot observations](metamorphysics_quickstart_guide.md#compare-a-prediction-with-a-measurement), a
[WebGPU translation](metamorphysics_quickstart_guide.md#run-in-a-web-browser) or a [policy port](../skills/mmp-fast-rl/SKILL.md).
