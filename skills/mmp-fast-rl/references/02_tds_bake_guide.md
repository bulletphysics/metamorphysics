# Stage 2: Model Extraction & Physics Baking (`tds_bake` & Bullet 4)

With TDS enabled, the [installed Python package](../../../bindings/tds/tds_bake/README.md) exposes
`from metamorphysics.tds_bake.coop import model, runtime`. Run
`python -m metamorphysics.tds_bake schema` to check the available world options.
The examples below use measurements from specific tasks. Recheck on your model.

## Selecting the Right Physics Backend

| Backend | Best For | Speed | Contact Fidelity |
|---|---|---|---|
| **`tds_bake` (PGS / soft-step)** | Early locomotion training, simple ground contacts (spheres/capsules), fast exploration | Profile on your model | Approximate (soft contacts; watch `cfm` & contact buzz) |
| **`tds_bake.coop`, `engine="limbs"`** | Floating robots with limbs of hinge / ball joints on a plane, for the whole training | Humanoid 11 ns, Unitree G1 39 ns per substep of a world (RTX 5090) | High: MuJoCo's equations, median velocity error below 1e-5 after a substep |
| **`tds_bake.coop` (general)** | Models that `limbs` refuses: slides, a fixed root, ball-joint limits, contact margins | Humanoid 103 ns, G1 317 ns | High, the same equations |
| **`tds_bake` contact slots + custom `k_collide`** | Dexterous manipulation (convex hull vs. object SAT + clipping, e.g. Wuji Hand 2) | Very fast (~0.26 ms/step for 16k hands) | High (reduced 32-vertex convex hulls, warm-started manifolds) |
| **`tds_bake` (`solver="external"`) + Bullet 4** | Complex scenes, arbitrary meshes, full-collision replay/eval (`robots.Articulation` TGS/PGS) | Fast GPU rigid-body pipeline | Full mesh/SDF/hull contacts |

## MuJoCo Models in `tds_bake.coop`
- `CoopKernel.step` takes float32 arrays of shape (rows, worlds) from any library: PyTorch, Warp or CuPy on a GPU, and with
  `device="cpu"` NumPy, PyTorch or Warp on the CPU. It needs none of them installed but NumPy. Warp: call it inside
  `wp.ScopedCapture` and it becomes part of Warp's graph. Newton and MuJoCo-Warp store (worlds, rows): transpose into a copy.
- Someone who stays in Newton: `newton_solver/` is this engine as `SolverMetamorphysics(model)`, in place of `SolverMuJoCo(model)`,
  with Newton's USD import, state and control. Start there, and measure with its `tests/speed.py`: the gain was 8-17x for an
  ant and 1.4-2.1x for a humanoid lying on 16 contacts. Put joints inside their limits before you time or compare anything:
  Newton's `ant.usda` starts outside of them and jumps 2 m into the air, where there are no contacts to simulate.
- Only the importer: `add_usd` → `SolverMuJoCo(model, kinematic_switchable_roots=False).mj_model` → `from_mujoco`.
- `model.from_mujoco(m, actuators=[...])` reads a compiled model. Newton's export has a position actuator and a motor on every
  dof: pass the ones to simulate (`np.flatnonzero(m.actuator_biastype)` are the position actuators).
- Ball joints: quaternion (w, x, y, z) in `qpos`, body-frame angular velocity in `qvel`, one actuator per axis. MuJoCo wraps a
  position target the short way round, and so does coop.
- MuJoCo 4 differs from 3: a contact acts at dist < margin (`geom_gap` only reports it earlier), margins add up, and
  `geom_solmix` is gone. coop handles both; code that reads these fields itself must too.
- The two cooperative Newton engines here omit self-collisions. Detect them in the task kernel, or check the final policy in the original simulator.
- Check convergence against a reference before tightening the tolerance. On the MimicKit humanoid, a tolerance below 1e-6 added work without improving the measured result.
- From the Metamorphysics checkout, `(cd bindings/tds && python -m tds_bake.test_coop_ball_joints)` compares both engines with MuJoCo. The test module lives in the source tree.

## Key Engineering Rules for `*_model.py` and `*_tds.py`

1. **Prune candidate contacts aggressively:** In `tds_bake`, every candidate contact pair occupies rows in every step. Start with only the links that contact the floor or object (`collision_links=[...]`).
2. **Avoid CppADCodeGen compile blowups:** Never bake 7+ capsules per foot into one monolithic trace (compile times can exceed 20 minutes). Use 2–4 representative spheres/capsules for Stage 1 PGS, then switch to exact lowest-point hull selection + `tds_bake.coop` primal Newton in Stage 2/3.
3. **Bake inertial DR inputs once:** Use `inertia_inputs=[("trunk", "mass_scale"), ("trunk", "com_offset"), ...]` so one compiled kernel simulates per-world mass, inertia, and CoM randomization via `params` columns without rebaking.
4. **Rotate full inertia tensors properly:** When exporting URDF from MJCF, ensure off-diagonal inertia components / `inertial quat` are rotated into link frames and verified against MuJoCo `mj_kinematics` + `mj_crb`.
5. **Regularize PGS at rest:** If PGS exhibits contact buzz at rest (`acc²` exploding to 10⁶), add soft regularization (`cfm ~ 1e-2`) with warm-started impulses, and verify rest `acc²` drops to single digits.
6. **Cache management:** `tds_bake` caches compiled kernels in `~/.cache/tds_bake` (`$TDS_BAKE_CACHE`). Keep baking deterministic so repeated runs start in <1 s.
