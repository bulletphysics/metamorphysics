"""Shared scene scale and PGS options for the demos."""
import argparse
import math


def positive_scale(value):
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("scale must be finite and positive") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise argparse.ArgumentTypeError("scale must be finite and positive")
    return scale


#   configure_world() does not get the parsed arguments, so the flags' actions record the choices.
_push_pass_friction = False
_persistent_contacts = False


class _PushPassFrictionAction(argparse.BooleanOptionalAction):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        global _push_pass_friction
        _push_pass_friction = getattr(namespace, self.dest)


class _PersistentContactsAction(argparse.BooleanOptionalAction):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        global _persistent_contacts
        _persistent_contacts = getattr(namespace, self.dest)


def add_arguments(parser, push_pass_friction=False):
    global _push_pass_friction
    _push_pass_friction = push_pass_friction
    parser.add_argument("--scale", type=positive_scale, default=1.0, metavar="FACTOR",
                        help="multiply all scene lengths by FACTOR (default 1); masses and gravity stay unchanged")
    parser.add_argument("--push-pass-friction", action=_PushPassFrictionAction, default=push_pass_friction,
                        help="pgs solver: also apply friction in the push pass, not only the relax pass "
                             "(default: %s)" % ("on" if push_pass_friction else "off"))
    parser.add_argument("--persistent-contacts", action=_PersistentContactsAction, default=False,
                        help="pgs solver: Bullet's persistent manifolds instead of contact recycling (default off)")


def add_pgs_arguments(parser, *, substeps=4):
    """Contact iteration controls for demos that expose both PGS models."""
    group = parser.add_argument_group("PGS contacts")
    group.add_argument("--solver-substeps", type=int, default=substeps,
                       help=f"manifold substeps per step (default {substeps}), each with push and relax phases")
    group.add_argument("--push-iterations", type=int, default=1,
                       help="biased manifold sweeps per substep (default 1)")
    group.add_argument("--relax-iterations", type=int, default=1,
                       help="unbiased manifold sweeps per substep (default 1)")
    group.add_argument("--pgs-classic", action="store_true",
                       help="use classic batched PGS without warm starting or manifold substeps")
    group.add_argument("--solver-iterations", type=int, default=4,
                       help="sweeps per step with --pgs-classic (default 4)")
    group.add_argument("--nesterov", action="store_true",
                       help="enable momentum from sweep 3 within each phase, keeping iteration counts fixed "
                            "(try --push-iterations 8 --relax-iterations 8)")


def validate_pgs(args, parser):
    pgs = getattr(args, "solver", "pgs") == "pgs"
    if args.pgs_classic and not pgs:
        parser.error("--pgs-classic requires --solver pgs")
    if args.solver_substeps < 1 or (args.pgs_classic and args.solver_iterations < 1):
        parser.error("solver substeps and classic iterations must be positive")
    if min(args.push_iterations, args.relax_iterations) < 0:
        parser.error("push and relax iterations must be nonnegative")
    if (args.pgs_classic or not pgs) and (args.push_iterations, args.relax_iterations) != (1, 1):
        parser.error("--push-iterations and --relax-iterations require manifold PGS")
    if args.nesterov:
        if not pgs:
            parser.error("--nesterov requires --solver pgs")
        sweeps = args.solver_iterations if args.pgs_classic else max(args.push_iterations, args.relax_iterations)
        if sweeps < 3:
            parser.error("--nesterov needs at least 3 sweeps in one phase, e.g. --push-iterations 8 "
                         "or --pgs-classic --solver-iterations 8")


def configure_pgs(world, args, **settings):
    world.set_num_solver_iterations(args.solver_iterations)
    if args.nesterov:
        settings["nesterov"] = True
    if args.pgs_classic:
        world.set_pgs(manifold_model=False, **settings)
    else:
        world.set_pgs(substeps=args.solver_substeps, push_iterations=args.push_iterations,
                      relax_iterations=args.relax_iterations, **settings)


def factor(args):
    return positive_scale(getattr(args, "scale", 1.0))


def lengths(values, scale):
    return [float(v) * scale for v in values]


def configure_world(world, scale, cell_size=6.0):
    """Keep the spatial batching grid proportional to the collision shapes."""
    world.set_body_registration_margin(.01 * scale)
    world.set_batch_cell_size(cell_size * scale)
    settings = dict(linear_slop=.005 * scale, warm_start_tolerance=.05 * scale)
    if _push_pass_friction:     # only when on, so builds without the setting still run
        settings["push_pass_friction"] = True
    if _persistent_contacts:
        settings["persistent_contacts"] = True
    world.set_pgs(**settings)


def update_camera(app, up_axis, scale):
    """Scale the clipping planes as well as camera placement (including picking)."""
    app.renderer.update_camera(up_axis)
    if scale == 1:
        return
    projection = list(app.renderer.projection_matrix)
    near = projection[14] / (projection[10] - 1) * scale
    far = projection[14] / (projection[10] + 1) * scale
    projection[10] = -(far + near) / (far - near)
    projection[14] = -2 * far * near / (far - near)
    app.renderer.projection_matrix = projection
