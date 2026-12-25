"""Metamorphysics as a solver for Newton Physics:

    from metamorphysics_newton import SolverMetamorphysics
    solver = SolverMetamorphysics(model, substeps=4)
    solver.step(state_in, state_out, control, None, dt)
"""

from .solver import SolverMetamorphysics

__all__ = ["SolverMetamorphysics"]
