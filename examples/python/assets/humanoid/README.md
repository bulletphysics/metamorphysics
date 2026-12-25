# Humanoid

`humanoid.urdf` is dm_control's humanoid as MuJoCo Playground 0.2.0 ships it for its HumanoidWalk task
(`mujoco_playground/_src/dm_control_suite/xmls/humanoid.xml`, Google DeepMind, Apache License 2.0, see LICENSE),
converted to URDF for [humanoids_one_world.py](../../humanoids_one_world.py):

- The masses and inertias are MuJoCo's, as it compiles the model (from the shapes' densities).
- A MuJoCo body with several hinges (the lower waist, hips, ankles and shoulders) is a chain of links, one per
  hinge, the links before the last massless (1e-4 kg) and without shapes. The head and hands are fixed links.
  21 hinges in all; 16 links have shapes.
- Capsules stay capsules (`<capsule radius length>`, the length of the cylinder part, along the shape's z). The
  four foot capsules collide as spheres at their ends (heel and toe; their visuals stay capsules).
- Each hinge: `<limit lower upper>` its range; `effort` the gear of its motor, the torque at control 1 (MuJoCo's
  control range is [-1, 1]); `<dynamics damping spring_stiffness>` its damping and spring (rest angle 0;
  `spring_stiffness` is not standard URDF, other readers ignore it). The armature is 0.01 for every hinge.
- The torso starts 1.5 m above the ground.
