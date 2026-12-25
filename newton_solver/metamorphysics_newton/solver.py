"""SolverMetamorphysics: Metamorphysics' engines for robots on the ground (tds_bake.coop) behind Newton's solver interface."""

import warnings

import newton
import warp as wp
from newton import ModelFlags, StateFlags

from . import model as conversion
from . import state as kernels

try:
    from metamorphysics.tds_bake.coop.runtime import CoopKernel
except ModuleNotFoundError:  # a checkout, with bindings/tds in PYTHONPATH
    from tds_bake.coop.runtime import CoopKernel

ENGINES = {"auto": ("limbs", "general"), "limbs": ("limbs",), "general": ("general",)}


class SolverMetamorphysics(newton.solvers.SolverBase):
    """Many copies of one robot on a ground plane, with MuJoCo's equations: a model moves as it does in SolverMuJoCo.

    The robot is compiled into a kernel, which runs on Warp's stream (and in its graphs) or, on Warp's CPU device, as C++. A model
    with something that the engine does not simulate raises NotImplementedError.

    Args:
        model: the worlds, all with the same robot.
        substeps: one step() takes this many steps of dt / substeps in the kernel, much faster than as many calls.
        engine: "limbs" (fast: a robot that moves freely, on hinges and ball joints), "general", or "auto": the first that can.
        forces: apply Control.joint_f and State.body_f. Without them a step is faster.
        ground_only: leave out contacts with anything but the ground plane, instead of refusing a model that has them.
        fast_math: compile the kernel with CUDA's fast math.
    """

    def __init__(self, model, *, substeps=1, engine="auto", forces=True, ground_only=False, fast_math=False):
        super().__init__(model)
        if substeps < 1 or engine not in ENGINES:
            raise ValueError(f"SolverMetamorphysics: substeps >= 1, engine one of {list(ENGINES)}")
        self.substeps, self.engine, self._ground_only = substeps, engine, ground_only
        self._choice = ENGINES[engine]
        self._options = dict(device=model.device.ordinal if model.device.is_cuda else "cpu", forces=forces, fast_math=fast_math)
        self._default_control = model.control(clone_variables=False)
        self._worlds = conversion.worlds_of(model)
        self._convert()

        def zeros(rows, dtype=float):
            return wp.zeros((rows, self._worlds), dtype=dtype, device=model.device)

        # the engine's state, of shape (rows, worlds): MuJoCo's qpos, qvel, last accelerations, ctrl and qfrc_applied
        self.qpos, self.qvel, self.qacc = zeros(self.robot.nq), zeros(self.robot.nv), zeros(self.robot.nv)
        self.ctrl = zeros(max(self.robot.nu, 1))
        self.force = zeros(self.robot.nv) if forces else None
        self._below = zeros(self._joints.bodies, wp.spatial_vector) if forces else None

    def _convert(self):
        m, n = self.model, self._worlds
        self.robot, joints, actuators = conversion.robot(m, self._ground_only)
        self._kernels, self._engines = {}, self._choice
        self._joints, self._actuators = kernels.Joints(), kernels.Actuators()
        for struct, tables in ((self._joints, joints), (self._actuators, actuators)):
            for name, x in tables.items():
                setattr(struct, name, wp.array(x, device=m.device))
        J = self._joints
        J.axis, J.X_p, J.X_c, J.com = m.joint_axis, m.joint_X_p, m.joint_X_c, m.body_com
        J.count, J.bodies, J.coords, J.dofs = m.joint_count // n, m.body_count // n, m.joint_coord_count // n, m.joint_dof_count // n

    def kernel(self, h):
        """The compiled steps of h seconds, a CoopKernel: its step() takes this solver's qpos, qvel, qacc, ctrl, or arrays of yours."""
        if h not in self._kernels:
            self.robot.timestep, reasons = h, []
            for engine in self._engines:
                try:
                    self._kernels[h] = CoopKernel(self.robot, engine=engine, **self._options)
                    break
                except AssertionError as e:
                    reasons.append(str(e))
            else:
                raise NotImplementedError("SolverMetamorphysics: " + "; ".join(reasons))
            if reasons:
                warnings.warn(f"SolverMetamorphysics takes its general engine, which is much slower ({reasons[0]})", stacklevel=3)
            self._engines, self.engine = (engine,), engine
        return self._kernels[h]

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None, state_in_flags=StateFlags.ALL, state_out_flags=StateFlags.ALL):
        """Advances the worlds by dt. contacts is not used: the kernel finds its own.

        state_in_flags, state_out_flags: as in SolverMuJoCo.step, what the step reads and what somebody reads after it. Without the
        joints' state it goes on from its own, and without the forces it applies the last ones; without the bodies' state it
        skips the forward kinematics. State.body_f acts on the bodies where state_in.body_q has them."""
        self.validate_observables(observables, contacts)
        kernel, J, n, device = self.kernel(dt / self.substeps), self._joints, self._worlds, self.device
        control = control or self._default_control
        if state_in_flags & StateFlags.JOINT:
            wp.launch(kernels.load, (J.count, n), [J, state_in.joint_q, state_in.joint_qd, self.qpos, self.qvel], device=device)
        if self.robot.nu:
            direct = getattr(getattr(control, "mujoco", None), "ctrl", None)
            lengths = [0 if x is None else len(x) // n for x in (control.joint_target_q, direct)]
            inputs = [self._actuators, J, *lengths, control.joint_target_q, control.joint_target_qd, direct, self.ctrl]
            wp.launch(kernels.load_control, (self.robot.nu, n), inputs, device=device)
        if self.force is not None and state_in_flags & StateFlags.FORCE:
            joint_f = self.model.joint_f if control.joint_f is None else control.joint_f
            inputs = [J, state_in.joint_q, joint_f, state_in.body_q, state_in.body_f, self._below, self.force]
            wp.launch(kernels.load_forces, n, inputs, device=device)
        kernel.step(self.qpos, self.qvel, self.qacc, self.ctrl, substeps=self.substeps, force=self.force)
        if state_out_flags & (StateFlags.JOINT | StateFlags.BODY):
            wp.launch(kernels.store, (J.count, n), [J, self.qpos, self.qvel, state_out.joint_q, state_out.joint_qd], device=device)
        if state_out_flags & StateFlags.BODY:
            newton.eval_fk(self.model, state_out.joint_q, state_out.joint_qd, state_out)

    def reset(self, state, world_mask=None, flags=None):
        """Puts the joints of the chosen worlds back to the model's, and forgets their last accelerations and forces."""
        mask, flags = self._normalize_reset_world_mask(world_mask), StateFlags.ALL if flags is None else flags
        for flag, name, rows in ((StateFlags.JOINT_Q, "joint_q", self._joints.coords), (StateFlags.JOINT_QD, "joint_qd", self._joints.dofs)):
            if flags & flag:
                wp.launch(kernels.reset_rows, (rows, self._worlds), [mask, rows, getattr(self.model, name), getattr(state, name)], device=self.device)
        for a in (self.qacc, self.force):
            if a is not None:
                wp.launch(kernels.clear, a.shape, [mask, a], device=self.device)

    def notify_model_changed(self, flags):
        """The model is compiled into the kernel, so a change compiles it again. Graphs from before keep the old one."""
        if flags & self._non_graphable_model_flags():
            self._convert()

    def _non_graphable_model_flags(self):
        return ~int(ModelFlags.BODY_PROPERTIES | ModelFlags.PARTICLE_PROPERTIES)
