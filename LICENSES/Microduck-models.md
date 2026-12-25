# The Microduck 3D models

The meshes in this directory (`meshes.bin`, described by `meshes.json`) are converted from the visual meshes of the
Microduck robot by **Pollen Robotics**: `src/mjlab_microduck/robot/microduck/assets/*.stl` as
`robot_walk.xml` places them, in https://github.com/pollen-robotics/microduck_rl.

They are licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License
(CC BY-NC-SA 4.0)**: https://creativecommons.org/licenses/by-nc-sa/4.0/ (legal code:
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode), as the originals (see the repository's
LICENSE-MODELS.md).

**Modified:** the meshes were decimated (quadric edge collapse, after vertex clustering on a 0.3 mm grid where it
stalled: about 13% of the triangles kept), transformed into their links' frames and merged per link and finish, their
normals recomputed, and converted to another file format. The colors are those of the MJCF's materials; the finishes those of the repository's renderer.

Copyright Pollen Robotics.
