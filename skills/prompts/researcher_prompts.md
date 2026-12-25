# Prompts for physics and robotics

Start with the [Python quickstart](../../docs/metamorphysics_quickstart_guide.md). Replace the
bracketed fields with your paths and task name. Give the agent the
[project instructions](../../AGENTS.md) and the closest working example.
For learning tasks include the [mmp-fast-rl skill](../mmp-fast-rl/SKILL.md)
and the [Rosetta Stone index](../../recipes/README.md).

## Explore a scene

> Find the closest example in examples/python to [my scene]. Run it unchanged
> first. Record the backend, timestep, solver, body count and one measurable
> prediction. Make one change, repeat with the same inputs and show me how to
> reproduce the difference. Keep the headless check independent of rendering.

## Compare cameras and physics

> Start with chapter 9's cube. Keep gravity and the camera Z up. Render the
> same step with OpenGL and TinyPathTracer. Save the camera settings and pose.
> Confirm that changing renderers leaves the body state unchanged. If there
> is no display, use the headless tracer and report which checks ran.

## Test a reduced model for RL

> Use the [sponge example](../../examples/python/sponge/README.md). Replay one
> pickup with reduced, Neo-Hookean and corotational dynamics. Compare carry
> offset, volume, stripe coverage and time. Separate material time from the
> full rollout. Identify a grasp where the fast approximation needs checking.

## Port an Isaac Lab task

> Use mmp-fast-rl on [task ID] at [source checkout]. Determine whether the
> active solver is PhysX, Newton or MuJoCo Warp. Record shape geometry,
> actuator laws, sensor cadence, reset order and timeout handling in
> docs/task_spec.md. Save a seeded rollout. Choose a stock backend and compare
> zero and seeded actions. Show me the first discrepancy, especially joint
> acceleration and contact timing. Time one PPO update before specializing.

## Port an mjLab task

> Inspect [task] and the resolved MJCF model. Compare inertias, drive
> dynamics, contact parameters, self-collision, observation ordering and
> rewards. Replay a short trajectory against CPU MuJoCo and the original
> MuJoCo Warp task. Verify network inputs and normalizer state. Check ONNX
> actions and evaluate both policies in the source environment.

## Keep your original framework for evaluation

> Follow [the stock-first recipe](../mmp-fast-rl/references/08_stock_first_then_specialize.md)
> and [MimicKit](../../recipes/mimickit.md). Add a separate training path for
> [task]. Try tds_bake.coop with a compatible engine, task kernels and
> metamorphysics.ppo. Compare transitions with saved inputs. Verify the
> exported checkpoint in the original evaluator and continue training there.
> Report time by stage, scores across seeds and every change in PPO settings.
> Identify the most expensive component before writing a specialized kernel.

## Compare curricula

> Follow [the curriculum guide](../mmp-fast-rl/references/06_curriculum_design.md).
> Change only one axis at a time. Compare the fast model throughout, a staged
> transition and the final model throughout. At handoff check action outputs,
> optimizer state and normalizers. Evaluate on the same held-out starts in the
> source simulator and report failures alongside returns. Then repeat for
> network growth or task difficulty.

## Update a reward

> I changed the reward in [file]. Update the task kernel. Compare individual
> reward terms and the total on recorded states, including a timeout, a
> success and an early termination. Rerun a matched training budget and score
> the result with the source evaluator.
