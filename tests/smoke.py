"""Run from outside the build tree with python -I tests/smoke.py."""
import numpy as np
import metamorphysics as mmp

world = mmp.World(device="cpu", max_bodies=4, max_pairs_per_body=16)
world.set_gravity([0., 0., -9.81])
world.add_body(0., [0., 0., 0.], shape=world.register_plane_shape(0, 0, 1, 0))
world.add_body(1., [0., 0., 1.], shape=world.register_box_shape(.05, .05, .05))
world.finalize()
for _ in range(240):
    world.step(1. / 240.)
z = np.asarray(world.get_body_states())[1, 2]
if not np.isfinite(z) or abs(z - .05) > .005:
    raise RuntimeError(f"Unexpected resting height {z} m")
print(f"{mmp.__file__}\nCPU box resting height {z:.5f} m")
