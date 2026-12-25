"""Robots in reduced coordinates with built-in dynamics in Metamorphysics worlds.

The articulated body algorithm runs on the GPU, one warp per robot, and the contacts of all links - with
anything in the world - are solved in the PGS solver's manifold model, each robot as one articulated body
whose response to an impulse comes from the algorithm's articulated inertias, as Bullet's btMultiBody does
(src/Metamorphysics/RigidBody/MMP_GpuArticulationsCUDA.h, kernels/MMP_RobotDynamicsCUDA.h):

    import metamorphysics as mmp
    from metamorphysics import robots

    g1 = robots.Articulation(robots.load_urdf(robots.G1_URDF), base_position=(0., 0., 0.793),
                             kp=1000., kd=10., armature=0.01)
    world = mmp.World(max_bodies=20000, max_pairs_per_body=64)
    world.set_gravity([0., 0., -9.81])
    world.add_body(0., [0, 0, 0], [0, 0, 0, 1], world.register_plane_shape(0, 0, 1, 0), friction=1.)
    coupling = robots.Coupling(world, frame_dt=1. / 60., substeps=6)
    group = coupling.add_robots(g1, num_copies=64, spacing=2.5)
    world.finalize()
    coupling.start()
    for frame in range(600):
        group.set_targets(...)              # PD targets (and set_gains) per copy
        coupling.step()                     # world.step(frame_dt)

A RobotModel (load_urdf) is the robot as its URDF describes it - links with their inertias and shapes, and
joints - independent of how it is simulated; an Articulation is its model in reduced coordinates for the
articulated body algorithm (fixed joints merged, the bodies depth first), with the links and joints in the
order of Tiny Differentiable Simulator's URDF parser (so that its tds_bake worlds compare one to one).
Other representations, such as bodies with maximal-coordinate joints, can be made from the same RobotModel.

The state of a robot: q (a floating base's position and quaternion x y z w, then the joints: one value per
revolute or prismatic joint, a quaternion x y z w per ball joint, at Articulation.position_index), qd (the base's
angular velocity and the velocity of its origin, then the degrees of freedom: one per joint, one per axis of a
ball joint - the child's angular velocity along it), both in the robot's frame, which is translated by the copy's
origin; control: per degree of freedom a PD target, kp, kd and a torque (implicit PD, see
MMP_RobotDynamicsCUDA.h; a ball axis's target is a coordinate a . log(rotation)).

Ball joints: URDF joints of type "spherical" (Bullet's extension; "ball" too), which turn freely about the joint
frame's x, y and z axes (degrees of freedom <joint>_x, _y and _z), or about the joint's <axis> elements (one to
three orthonormal axes in the joint frame, each with an optional name attribute: a ball with fewer axes, as PhysX's
spherical joints). The links collide with their URDF collision shapes, or the convex hulls of their
visual meshes (links without any).
"""
import importlib.util
import math
import os
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

# robots of the examples, in Metamorphysics' assets directory (find_file)
G1_URDF = "unitree_g1/g1_29dof_with_hand_rev_1_0.urdf"
LAIKAGO_URDF = "laikago/laikago_toes_zup.urdf"
PIPER_URDF = "piper/piper_description.urdf"

# --- data files -------------------------------------------------------------------


def data_paths(directories=()):
    """Where relative URDF paths are searched: the current directory, the given ones, MMP_ROBOT_DATA
    (separated by os.pathsep), the assets directory of the Metamorphysics checkout this file is in, and Tiny
    Differentiable Simulator's bundled or installed data, and TDS_DATA_PATH."""
    paths = [os.getcwd()] + [p for p in directories if p]
    paths += [p for p in os.environ.get("MMP_ROBOT_DATA", "").split(os.pathsep) if p]
    here = os.path.dirname(os.path.abspath(__file__))
    if not __package__:  # Legacy example scripts import robots.py directly in the checkout.
        root = os.path.abspath(os.path.join(here, "../../.."))
        if os.path.isdir(os.path.join(root, "assets")):
            paths.extend([os.path.join(root, "assets"),
                          os.path.join(root, "third_party/tiny-differentiable-simulator/data")])
    elif os.path.isdir(os.path.join(here, "pytinydiffsim_data")):
        paths.append(os.path.join(here, "pytinydiffsim_data"))
    elif not os.path.isdir(os.path.join(here, "tds_bake")):
        # The standalone wheel can use a companion data package without loading any TDS binaries.
        spec = importlib.util.find_spec("pytinydiffsim_data")
        if spec is not None:
            paths.extend(spec.submodule_search_locations or ())
    paths.extend(p for p in os.environ.get("TDS_DATA_PATH", "").split(os.pathsep) if p)
    unique = []
    for p in paths:
        p = os.path.abspath(p)
        if p not in unique:
            unique.append(p)
    return unique


def find_file(path, directories=()):
    """The absolute path of a data file such as G1_URDF, searched in data_paths(directories)."""
    if os.path.isabs(path):
        if os.path.exists(path):
            return path
        raise FileNotFoundError(path)
    for root in data_paths(directories):
        candidate = os.path.join(root, path)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("%s not found in %s (set MMP_ROBOT_DATA to add directories)" %
                            (path, ", ".join(data_paths(directories))))


# --- URDF -----------------------------------------------------------------------------


def _numbers(text, default):
    if text is None:
        return list(default)
    # Some distributed URDFs (e.g. PyBullet's Husky IMU) retain a xacro
    # optenv expression. Read just its numeric fallback, without evaluating
    # macros or consulting process environment variables.
    if text.startswith("$(optenv "):
        match = re.fullmatch(r"\$\(optenv\s+\w+\s+([^()]+)\)", text)
        if match:
            text = match.group(1)
    return [float(x) for x in text.split()]


def _shape(element, directory):
    """The geometry of a URDF visual or collision element as a dictionary: "type" (box, sphere, cylinder,
    capsule or mesh), its dimensions ("size", "radius", "length", "filename" and "scale"), and "xyz" and
    "rpy" of its origin in the link frame. None if it has no geometry."""
    geometry = element.find("geometry")
    if geometry is None or not len(geometry):
        return None
    g = geometry[0]
    origin = element.find("origin")
    shape = {
        "type": g.tag,
        "xyz": _numbers(origin.get("xyz") if origin is not None else None, (0., 0., 0.)),
        "rpy": _numbers(origin.get("rpy") if origin is not None else None, (0., 0., 0.)),
    }
    if g.tag == "box":
        shape["size"] = _numbers(g.get("size"), (1., 1., 1.))
    elif g.tag == "sphere":
        shape["radius"] = float(g.get("radius", 1.))
    elif g.tag in ("cylinder", "capsule"):
        shape["radius"] = float(g.get("radius", 1.))
        shape["length"] = float(g.get("length", 1.))
    elif g.tag == "mesh":
        filename = g.get("filename", "")
        if filename.startswith("package://"):
            filename = filename[len("package://"):]
            filename = filename.split("/", 1)[1] if "/" in filename else filename
        if not os.path.isabs(filename):
            filename = os.path.join(directory, filename)
        shape["filename"] = os.path.normpath(filename)
        shape["scale"] = _numbers(g.get("scale"), (1., 1., 1.))
    return shape


class Link:
    """A link of a RobotModel: its mass, centre of mass and rotational inertia about it (3x3) in the link's
    frame, and its collision and visual shapes (_shape's dictionaries)."""

    def __init__(self, name):
        self.name = name
        self.mass = 0.
        self.com = np.zeros(3)
        self.inertia = np.zeros((3, 3))
        self.collision_shapes = []
        self.visual_shapes = []


class Joint:
    """A joint of a RobotModel: its type ("revolute", "continuous", "prismatic", "spherical" or "fixed"), parent
    and child link, origin in the parent's frame (position, quaternion x y z w), unit axis in its own frame (a
    spherical joint's axes: [(name, unit axis)]), limits (None where the URDF has none), and mimic: (joint name,
    multiplier, offset) of a URDF <mimic> (its position the other joint's times multiplier plus offset), or None."""

    def __init__(self, name, kind, parent, child):
        self.name = name
        self.type = kind
        self.parent = parent
        self.child = child
        self.position = np.zeros(3)
        self.rotation = np.array([0., 0., 0., 1.])
        self.axis = np.array([1., 0., 0.])
        self.axes = []
        self.lower = self.upper = self.effort = self.velocity = None
        self.mimic = None

    @property
    def movable(self):
        return self.type != "fixed"


class RobotModel:
    """A robot as its URDF file describes it. links: the links, the root first and then depth first, the
    children in the order of their joints in the file (as Tiny Differentiable Simulator's URDF parser);
    joints[k - 1] is the joint of links[k]."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.directory = os.path.dirname(self.path)
        root = ET.parse(self.path).getroot()
        self.name = root.get("name", "")
        links = {}
        for element in root.findall("link"):
            link = Link(element.get("name"))
            inertial = element.find("inertial")
            if inertial is not None:
                mass = inertial.find("mass")
                link.mass = float(mass.get("value", 0.)) if mass is not None else 0.
                origin = inertial.find("origin")
                link.com = np.array(_numbers(origin.get("xyz") if origin is not None else None, (0., 0., 0.)))
                rpy = _numbers(origin.get("rpy") if origin is not None else None, (0., 0., 0.))
                i = inertial.find("inertia")
                a = {k: float(i.get(k, 0.)) if i is not None else 0. for k in
                     ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
                tensor = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]],
                                   [a["ixz"], a["iyz"], a["izz"]]])
                r = quat_to_matrix(quat_from_rpy(rpy))
                link.inertia = r @ tensor @ r.T
            for kind, out in (("collision", link.collision_shapes), ("visual", link.visual_shapes)):
                out += [s for s in (_shape(e, self.directory) for e in element.findall(kind)) if s]
            links[link.name] = link
        joints = []
        for element in root.findall("joint"):
            joint = Joint(element.get("name"), element.get("type"), element.find("parent").get("link"),
                          element.find("child").get("link"))
            if joint.type == "ball":
                joint.type = "spherical"
            if joint.type not in ("revolute", "continuous", "prismatic", "spherical", "fixed"):
                raise ValueError("%s: joint %s is %s; robots have revolute, continuous, prismatic, spherical and "
                                 "fixed joints" % (path, joint.name, joint.type))
            origin = element.find("origin")
            if origin is not None:
                joint.position = np.array(_numbers(origin.get("xyz"), (0., 0., 0.)))
                joint.rotation = quat_from_rpy(_numbers(origin.get("rpy"), (0., 0., 0.)))
            axis = element.find("axis")
            if axis is not None:
                joint.axis = np.array(_numbers(axis.get("xyz"), (1., 0., 0.)))
                length = np.linalg.norm(joint.axis)
                if length < 1e-12:
                    raise ValueError("%s: joint %s has a zero axis" % (path, joint.name))
                joint.axis = joint.axis / length
            limit = element.find("limit")
            if limit is not None:
                for key in ("lower", "upper", "effort", "velocity"):
                    if limit.get(key) is not None:
                        setattr(joint, key, float(limit.get(key)))
            mimic = element.find("mimic")
            if mimic is not None and joint.movable:
                if not mimic.get("joint"):
                    raise ValueError("%s: joint %s's <mimic> names no joint" % (path, joint.name))
                joint.mimic = (mimic.get("joint"), float(mimic.get("multiplier", 1.)), float(mimic.get("offset", 0.)))
            if joint.type == "spherical":
                elements = element.findall("axis")
                if elements:
                    for k, e in enumerate(elements):
                        a = np.array(_numbers(e.get("xyz"), (1., 0., 0.)))
                        joint.axes.append((e.get("name") or "%s_%d" % (joint.name, k), a / np.linalg.norm(a)))
                else:
                    joint.axes = [("%s_%s" % (joint.name, c), np.eye(3)[k]) for k, c in enumerate("xyz")]
                vectors = np.array([a for _, a in joint.axes])
                if len(vectors) > 3 or np.abs(vectors @ vectors.T - np.eye(len(vectors))).max() > 1e-4:
                    raise ValueError("%s: spherical joint %s has one to three orthonormal axes" % (path, joint.name))
            joints.append(joint)
        children = {j.child for j in joints}
        roots = [name for name in links if name not in children]
        if len(roots) != 1:
            raise ValueError("%s: a robot needs exactly one root link, not %s" % (path, roots))
        #   depth first, the children in the order of their joints in the file
        self.links, self.joints = [links[roots[0]]], []

        def visit(name):
            for joint in joints:
                if joint.parent == name:
                    self.links.append(links[joint.child])
                    self.joints.append(joint)
                    visit(joint.child)
        visit(roots[0])
        if len(self.links) != len(links):
            raise ValueError("%s: links not connected to the root: %s" %
                             (path, sorted(set(links) - {l.name for l in self.links})))
        self.root_link = roots[0]
        self.link_index = {l.name: k for k, l in enumerate(self.links)}
        # (for link_shapes)
        self.collision_shapes = {l.name: l.collision_shapes for l in self.links}
        self.visual_shapes = {l.name: l.visual_shapes for l in self.links}

    @property
    def movable_joints(self):
        return [j for j in self.joints if j.movable]


def load_urdf(path, directories=()):
    """The RobotModel of a URDF file (a relative path is searched with find_file)."""
    return RobotModel(find_file(path, directories))


# --- meshes and shapes ------------------------------------------------------------


def load_mesh(path):
    """The vertices of a mesh file (STL or OBJ), a list of (n, 3) arrays: one
    per object of an OBJ file (such as the convex pieces of a V-HACD
    decomposition), one for an STL file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stl":
        with open(path, "rb") as f:
            data = f.read()
        if len(data) >= 84:
            count = struct.unpack("<I", data[80:84])[0]
            if 84 + 50 * count == len(data):
                records = np.frombuffer(data, dtype=np.dtype([
                    ("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")
                ]), count=count, offset=84)
                return [records["v"].reshape(-1, 3).astype(np.float64)]
        vertices = [[float(x) for x in line.split()[1:4]]
                    for line in data.decode("ascii", "ignore").splitlines()
                    if line.strip().startswith("vertex")]
        return [np.array(vertices, dtype=np.float64).reshape(-1, 3)]
    if ext == ".obj":
        objects, current = [], []
        with open(path) as f:
            for line in f:
                if line.startswith("o ") and current:
                    objects.append(current)
                    current = []
                elif line.startswith("v "):
                    current.append([float(x) for x in line.split()[1:4]])
        if current:
            objects.append(current)
        return [np.array(o, dtype=np.float64) for o in objects if len(o) >= 4]
    raise ValueError("cannot read the mesh %s (STL and OBJ only)" % path)


def _fibonacci_directions(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1. - 2. * i / n)
    theta = math.pi * (1. + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def support_points(vertices, num_directions=192):
    """The vertices that are extreme in num_directions directions: the corners
    of an approximation of their convex hull, for a small hull."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) <= num_directions:
        return np.unique(vertices, axis=0)
    directions = np.concatenate([_fibonacci_directions(num_directions),
                                 np.eye(3), -np.eye(3)])
    index = np.unique(np.argmax(vertices @ directions.T, axis=0))
    return vertices[index]


def quat_from_rpy(rpy):
    """The quaternion (x, y, z, w) of URDF roll, pitch, yaw (fixed axes x, y,
    z)."""
    r, p, y = [0.5 * a for a in rpy]
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])


def quat_rotate(q, v):
    """v rotated by q; v a vector or (n, 3) vectors."""
    x, y, z, w = q
    u = np.array([x, y, z])
    t = 2. * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


# The convex hulls of URDF cylinders and capsules: points on rings of CAPSULE_SEGMENTS, with CAPSULE_CAP_RINGS rings
# on each hemisphere of a capsule. Coarser hulls make the narrowphase's convex-convex tests (separating axes over
# their faces, edges and vertices) much cheaper.
CAPSULE_SEGMENTS = 16
CAPSULE_CAP_RINGS = 3
# URDF capsules as Metamorphysics' capsules (World.register_capsule_shape: closed-form contacts with planes, spheres,
# capsules, hulls and triangle meshes) rather than hulls, where the module has them.
NATIVE_CAPSULES = True
# the shapes that stay what they are in a link of several shapes (compound children); the others become one hull
PRIMITIVES = ("sphere", "capsule")


def _cylinder_points(radius, length, segments=16, caps=0):
    """Points of a cylinder along z (caps > 0: hemispheres of that many rings,
    for a capsule)."""
    angles = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles),
                     np.zeros(segments)], axis=1)
    points = [ring + [0., 0., 0.5 * length], ring - [0., 0., 0.5 * length]]
    for k in range(1, caps + 1):
        a = 0.5 * math.pi * k / (caps + 1)
        r, h = radius * math.cos(a), radius * math.sin(a)
        small = np.stack([r * np.cos(angles), r * np.sin(angles),
                          np.zeros(segments)], axis=1)
        points += [small + [0., 0., 0.5 * length + h],
                   small - [0., 0., 0.5 * length + h]]
    if caps:
        points.append(np.array([[0., 0., 0.5 * length + radius],
                                [0., 0., -0.5 * length - radius]]))
    return np.concatenate(points)


def link_shapes(urdf_info, link, collision, visual_hulls=True,
                mesh_pieces=False):
    """The collision shapes of a URDF link in its frame: a list of
    ("box", half extents) / ("sphere", radius) / ("capsule", (radius, half
    length along z)) / ("hull", points) with a position and quaternion
    (capsules are hulls without NATIVE_CAPSULES). collision is the body's "collision" settings of
    the world (links, spheres). A mesh is one convex hull, or with mesh_pieces
    one per object of an OBJ file (such as a V-HACD decomposition: more
    faithful, but every piece is a pair with the ground)."""
    links = collision.get("links", "all")
    if links == "all":
        keep = True
    elif links == "none":
        keep = False
    else:
        keep = any(p == link or re.fullmatch(p, link) for p in links)
    shapes = []
    if keep:
        for s in urdf_info.collision_shapes.get(link, []):
            shapes += _urdf_shape(s, mesh_pieces)
        if not shapes and visual_hulls:
            for s in urdf_info.visual_shapes.get(link, []):
                if s["type"] == "mesh":
                    shapes += _urdf_shape(s, mesh_pieces)
    for sphere in collision.get("spheres", []):
        # "" is the base
        if (sphere.get("link") or urdf_info.root_link) == link:
            shapes.append(("sphere", float(sphere["radius"]),
                           np.array(sphere.get("position", (0., 0., 0.)),
                                    dtype=np.float64), np.array([0., 0., 0., 1.])))
    return shapes


def _urdf_shape(s, mesh_pieces=False):
    position = np.array(s["xyz"], dtype=np.float64)
    orientation = quat_from_rpy(s["rpy"])
    kind = s["type"]
    if kind == "box":
        return [("box", 0.5 * np.array(s["size"], dtype=np.float64), position,
                 orientation)]
    if kind == "sphere":
        return [("sphere", s["radius"], position, orientation)]
    if kind == "capsule" and NATIVE_CAPSULES:
        # (radius, half the length of its segment), along z
        return [("capsule", (float(s["radius"]), 0.5 * float(s["length"])), position, orientation)]
    if kind in ("cylinder", "capsule"):
        points = _cylinder_points(s["radius"], s["length"], segments=CAPSULE_SEGMENTS,
                                  caps=CAPSULE_CAP_RINGS if kind == "capsule" else 0)
        return [("hull", points, position, orientation)]
    if kind == "mesh":
        if not os.path.exists(s["filename"]):
            return []
        scale = np.array(s["scale"], dtype=np.float64)
        # all the vertices: ShapeCache reduces them to the corners of a hull
        pieces = load_mesh(s["filename"])
        if not mesh_pieces:
            pieces = [np.concatenate(pieces)]
        return [("hull", v * scale, position, orientation) for v in pieces]
    return []


def _sphere_points(radius, levels=2):
    """Points on a sphere: the corners of a subdivided octahedron."""
    points = [np.array(v, dtype=np.float64) for v in
              ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    directions = _fibonacci_directions(6 * 4 ** levels)
    return radius * np.concatenate([np.array(points), directions])


def shape_points(shape):
    """Points of a shape (link_shapes) in the link frame, whose convex hull is
    the shape (spheres approximately)."""
    kind, size, position, orientation = shape
    if kind == "box":
        half = np.asarray(size)
        local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                          for z in (-1, 1)]) * half
    elif kind == "sphere":
        local = _sphere_points(float(size))
    elif kind == "capsule":
        local = _cylinder_points(size[0], 2. * size[1], segments=CAPSULE_SEGMENTS, caps=CAPSULE_CAP_RINGS)
    else:
        local = np.asarray(size, dtype=np.float64)
    return quat_rotate(orientation, np.asarray(local, dtype=np.float64).reshape(-1, 3)) + position


class ShapeCache:
    """Registers the shapes of links with a Metamorphysics world, once per
    distinct link. merge: the shapes of a link other than spheres become one
    convex hull (a box at the link's origin stays one), with its spheres as a
    compound; else a compound of all of them, whose hull children are each a
    pair in the narrowphase (with the ground too), which is slow."""

    def __init__(self, world, merge=True):
        self.world = world
        self.merge = merge
        self._shapes = {}

    def _register(self, shape):
        kind, size, _, _ = shape
        w = self.world
        if kind == "box":
            index = w.register_box_shape(*[float(x) for x in size])
        elif kind == "sphere":
            index = w.register_sphere_shape(float(size))
        elif kind == "capsule":
            if hasattr(w, "register_capsule_shape"):
                index = w.register_capsule_shape(float(size[0]), float(size[1]))
            else:
                index = self._register_hull(shape_points((kind, size, np.zeros(3), np.array([0., 0., 0., 1.]))))
        else:
            index = self._register_hull(np.asarray(size, dtype=np.float64))
        if index < 0:
            raise RuntimeError(
                "the Metamorphysics world has no room for more shapes: it has room "
                "for max_bodies + 10 of them, so create it with a larger max_bodies "
                "(%d shapes so far)" % (len(self._shapes) + 1))
        return index

    def _register_hull(self, vertices):
        """A hull of the support points of the vertices, its faces of at most
        32 vertices, which a flat cap of a fine mesh exceeds: then fewer
        directions, and at last the box around them. (Metamorphysics' hull faces
        had at most 32 vertices; they may have more now, but every hull pair's
        clipping scratch takes twice the largest face's, and these are the links'
        hulls the robots' policies were trained with.)"""
        import metamorphysics as mmp

        for directions in (128, 64, 32, 16):
            points = np.asarray(support_points(vertices, directions), dtype=np.float32).reshape(-1).tolist()
            try:
                #   (a module without convex_hull_faces refuses faces of more than 32 vertices itself)
                if hasattr(mmp, "convex_hull_faces") and max(len(f) for f in mmp.convex_hull_faces(points)[1]) > 32:
                    continue
                return self.world.register_convex_hull_shape(points, [1., 1., 1.])
            except ValueError as e:
                if "at most" not in str(e):
                    raise
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])
        return self.world.register_convex_hull_shape(
            corners.astype(np.float32).reshape(-1).tolist(), [1., 1., 1.])

    def link_shape(self, key, shapes):
        """The shape index of a link with the given shapes (link_shapes), None
        without shapes: the shape itself if it is one at the link's origin, else a
        compound."""
        if key in self._shapes:
            return self._shapes[key]
        if not shapes:
            index = None
        elif (len(shapes) == 1 and np.allclose(shapes[0][2], 0.) and
              np.allclose(shapes[0][3], [0., 0., 0., 1.])):
            index = self._register(shapes[0])
        elif self.merge and all(s[0] not in PRIMITIVES for s in shapes):
            index = self._register_hull(
                np.concatenate([shape_points(s) for s in shapes]))
        elif self.merge:
            # the spheres and capsules stay what they are (such as a foot's contact
            # spheres: a thin hull around them stands worse), the other shapes become
            # one hull
            others = [s for s in shapes if s[0] not in PRIMITIVES]
            children = [(self._register(s), [float(x) for x in s[2]],
                         [float(x) for x in s[3]])
                        for s in shapes if s[0] in PRIMITIVES]
            if others:
                hull = self._register_hull(
                    np.concatenate([shape_points(s) for s in others]))
                children.insert(0, (hull, [0., 0., 0.], [0., 0., 0., 1.]))
            index = self.world.register_compound_shape(children)
            if index < 0:
                raise RuntimeError("the Metamorphysics world has no room for more "
                                   "shapes, create it with a larger max_bodies")
        else:
            children = [(self._register(s), [float(x) for x in s[2]],
                         [float(x) for x in s[3]]) for s in shapes]
            index = self.world.register_compound_shape(children)
            if index < 0:
                raise RuntimeError("the Metamorphysics world has no room for more "
                                   "shapes, create it with a larger max_bodies")
        self._shapes[key] = index
        return index


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array([[1. - 2. * (y * y + z * z), 2. * (x * y - z * w), 2. * (x * z + y * w)],
                     [2. * (x * y + z * w), 1. - 2. * (x * x + z * z), 2. * (y * z - x * w)],
                     [2. * (x * z - y * w), 2. * (y * z + x * w), 1. - 2. * (x * x + y * y)]])


def quat_from_axis_angle(axis, angle):
    s = math.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])


def _matches(pattern, name):
    return pattern == name or re.fullmatch(pattern, name) is not None


# --- reduced coordinates -------------------------------------------------------------

# the joints of World.add_robot_model (a ball joint: a body per axis, BALL then BALL_AXIS)
BASE, REVOLUTE, PRISMATIC, BALL, BALL_AXIS = 0, 1, 2, 3, 4


def quat_from_rotation_vector(v):
    """The unit quaternion x y z w of a rotation vector (axis times angle)."""
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.array([0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1.]) / np.sqrt(1. + 0.25 * angle * angle)
    return np.concatenate([np.sin(0.5 * angle) / angle * v, [np.cos(0.5 * angle)]])


def rotation_vector(q):
    """The rotation vector (axis times angle, the angle in [0, pi]) of a quaternion x y z w."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q) * (-1. if q[3] < 0. else 1.)
    s = np.linalg.norm(q[:3])
    return q[:3] * (2. * math.atan2(s, q[3]) / s if s > 1e-12 else 2.)


class Articulation:
    """A RobotModel in reduced coordinates, for the articulated body algorithm (World.add_robot_model): the
    base, fixed or floating, and a body per movable joint, which carries the links fixed to it (their
    inertias merged), depth first, so that joint j moves body j + 1. A ball joint (spherical) is a body per
    axis, its links on the last one, and joints (degrees of freedom) named after its axes; its quaternion is at
    position_index[j] of each of them in q (balls: the ball joints, see their dictionaries).

    base_position, base_orientation: the base's initial pose in the robot's frame (a fixed base stays there).
    joint_positions: {joint name: initial position}, a ball joint's {name: quaternion x y z w} or {axis name:
    coordinate} (the ball's rotation exp(sum q a)). kp, kd: the PD gains of all joints, overridden by gains:
    {joint name regex: (kp, kd)}. armature: added to each joint's inertia. effort_limits: None, "urdf" (the
    URDF's positive effort limits) or {joint name: max torque}. joint_ranges: None, "urdf" (the URDF's revolute and
    prismatic joints' limits) or {joint name: (lower, upper)}: the joints stop there. top_speeds: None, "urdf" (the
    URDF's velocity limits) or {joint name: speed}: DC motors, whose torque along the motion falls linearly with
    speed, from the effort limit to none at the top speed, braking beyond it (joints with an effort limit only). collision: which
    links collide, as tds_bake's settings: {"links": "all", "none" or [link name regex], "spheres": [{"link",
    "radius", "position"}]}.

    mimic: the URDF's mimic joints (<mimic joint= multiplier= offset=>) as couplings of the model ("coupled" and
    the "coupling_*" arrays; a chain of mimics resolved to the joint at its end): "constraint" (default) - each a
    constraint solved with the robot's contacts that acts on both joints, so that a load on a mimic joint (a
    gripper's pad on a part) reaches the joint it follows and that joint's actuator (a gripper's driver, with its
    effort limit, stops when the pads meet the part), rigid with mimic_stiffness <= 0, else an implicit spring of
    mimic_stiffness and mimic_damping; "spring" - a spring of mimic_stiffness and mimic_damping on the mimic joint
    alone, which the joint it follows does not feel; None - none (the mimic joints are free). See
    MMP_RobotDynamicsCUDA.h. Mimic joints keep their own PD gains (default kp = kd = 0, as the model's mimic joints
    are not actuated) and effort limits. mimics: [(joint, followed joint, multiplier, offset)] as resolved.

    loops: loop closures, joints between two links that the URDF's tree does not have (a closed kinematic chain:
    a four-bar linkage's rod, a parallel leg's second chain meeting the foot), as PyBullet's createConstraint
    between two links of a multibody: [{"link_a", "link_b": link names, "anchor_a", "anchor_b": the joint's point in
    each link's frame, "axis_a", "axis_b": a hinge's axis in each link's frame, "kind": "hinge" (default: the
    anchors meet and the axes stay aligned, five rows), "point" (the anchors meet, three rows) or "planar" (the hinge
    of a planar linkage - all its joints' axes parallel, as a four-bar's - which needs only the two rows across its
    axis: the other three would be nearly zero and nearly dependent)}], solved with the
    robot's contacts (MMP_RobotDynamicsCUDA.h, robot::Loop). The two links never collide with each other.
    excluded_pairs: [(link name, link name)] that never collide, even with self-collision. pd_clamp_implicit: a
    PD clamped at its effort limit keeps the implicit PD's term in the joint's armature (MMP_RobotDynamicsCUDA.h):
    for servos whose own link is light but which drive heavy linkages through loops.
    """

    def __init__(self, model, floating=True, base_position=(0., 0., 0.), base_orientation=(0., 0., 0., 1.),
                 joint_positions=None, kp=0., kd=0., gains=None, armature=0., effort_limits=None,
                 joint_ranges=None, top_speeds=None, collision=None, mimic="constraint", mimic_stiffness=0.,
                 mimic_damping=0., loops=None, excluded_pairs=None, pd_clamp_implicit=False):
        if isinstance(model, str):
            model = load_urdf(model)
        self.model = model
        self.floating = bool(floating)
        self.base_position = np.array(base_position, dtype=np.float64)
        orientation = np.array(base_orientation, dtype=np.float64)
        self.base_orientation = orientation / np.linalg.norm(orientation)
        self.collision = dict(collision or {"links": "all"})
        links = model.links
        nl = len(links)
        #   each link's body and pose in it; the joint frame of each body in its parent's
        self.link_body = np.zeros(nl, dtype=np.int32)
        self.link_position = np.zeros((nl, 3))
        self.link_rotation = np.tile([0., 0., 0., 1.], (nl, 1))
        parent, kind = [-1], [BASE]
        rotation, translation, axis = [np.array([0., 0., 0., 1.])], [np.zeros(3)], [np.array([1., 0., 0.])]
        self.joints, self.balls = [], []
        for k in range(1, nl):
            joint = model.joints[k - 1]
            p = model.link_index[joint.parent]
            r = quat_mul(self.link_rotation[p], joint.rotation)
            t = self.link_position[p] + quat_rotate(self.link_rotation[p], joint.position)
            if not joint.movable:
                self.link_body[k] = self.link_body[p]
                self.link_rotation[k] = r
                self.link_position[k] = t
                continue
            if joint.type == "spherical":
                #   a body per axis, each the only child of the one before, the link on the last
                self.balls.append({"name": joint.name, "first": len(self.joints), "axes": len(joint.axes)})
                for a, (name, vector) in enumerate(joint.axes):
                    parent.append(int(self.link_body[p]) if a == 0 else len(parent) - 1)
                    kind.append(BALL if a == 0 else BALL_AXIS)
                    rotation.append(r if a == 0 else np.array([0., 0., 0., 1.]))
                    translation.append(t if a == 0 else np.zeros(3))
                    axis.append(vector)
                    dof = Joint(name, "spherical", joint.parent, joint.child)
                    dof.axis, dof.effort, dof.velocity = vector, joint.effort, joint.velocity
                    self.joints.append(dof)
                self.link_body[k] = len(parent) - 1
                continue
            self.link_body[k] = len(parent)
            parent.append(int(self.link_body[p]))
            kind.append(PRISMATIC if joint.type == "prismatic" else REVOLUTE)
            rotation.append(r)
            translation.append(t)
            axis.append(joint.axis)
            self.joints.append(joint)
        nb = len(parent)
        #   the bodies' merged inertias
        mass, com, inertia = np.zeros(nb), np.zeros((nb, 3)), np.zeros((nb, 3, 3))
        for b in range(nb):
            members = [k for k in range(nl) if self.link_body[k] == b]
            total = sum(links[k].mass for k in members)
            if total <= 0.:
                continue
            centres = [self.link_position[k] + quat_rotate(self.link_rotation[k], links[k].com) for k in members]
            c = sum(links[k].mass * centres[i] for i, k in enumerate(members)) / total
            for i, k in enumerate(members):
                r = quat_to_matrix(self.link_rotation[k])
                d = centres[i] - c
                inertia[b] += r @ links[k].inertia @ r.T + links[k].mass * (d @ d * np.eye(3) - np.outer(d, d))
            mass[b], com[b] = total, c
        self.num_bodies, self.num_links, self.num_joints = nb, nl, nb - 1
        self.num_dofs = self.num_joints + (6 if self.floating else 0)
        self.joint_names = [j.name for j in self.joints]
        self.link_names = [l.name for l in links]
        #   where each joint's position is in q (a ball's quaternion: four floats)
        self.position_index = np.zeros(self.num_joints, dtype=np.int64)
        offset = self.q_offset
        for j in range(self.num_joints):
            if kind[j + 1] == BALL_AXIS:
                self.position_index[j] = self.position_index[j - 1]
                continue
            self.position_index[j] = offset
            offset += 4 if kind[j + 1] == BALL else 1
        self.num_positions = offset
        for ball in self.balls:
            ball["position"] = int(self.position_index[ball["first"]])
            ball["vectors"] = np.array(axis[ball["first"] + 1:ball["first"] + 1 + ball["axes"]], dtype=np.float64)
        #   mimic joints, each resolved to the joint at the end of its chain of mimics: (joint, followed, m, o)
        if mimic not in (None, "constraint", "spring"):
            raise ValueError("mimic: 'constraint', 'spring' or None")
        self.mimics = []
        by_name = {j.name: j for j in self.joints if j.type != "spherical"}
        for joint in self.joints:
            if joint.mimic is None or joint.type == "spherical":
                continue
            name, multiplier, offset = joint.mimic
            seen = {joint.name}
            while name in by_name and by_name[name].mimic is not None:
                if name in seen:
                    raise ValueError("%s: mimic joints in a loop: %s" % (model.name, sorted(seen)))
                seen.add(name)
                m2, o2 = by_name[name].mimic[1], by_name[name].mimic[2]
                name, multiplier, offset = by_name[name].mimic[0], multiplier * m2, multiplier * o2 + offset
            if name not in by_name:
                raise ValueError("%s: joint %s mimics %s, which is no revolute or prismatic joint of the robot" %
                                 (model.name, joint.name, name))
            self.mimics.append((joint.name, name, float(multiplier), float(offset)))
        #   control: PD targets (the initial positions), gains, effort limits
        positions = dict(joint_positions or {})
        unknown = set(positions) - set(self.joint_names) - {b["name"] for b in self.balls}
        if unknown:
            raise ValueError("%s has no joints %s" % (model.name, sorted(unknown)))
        #   (a mimic joint's initial position from the joint it follows, unless given)
        for name, followed, multiplier, offset in self.mimics:
            if name not in positions and followed in positions:
                positions[name] = multiplier * float(positions[followed]) + offset
        coordinates = np.array([positions.get(name, 0.) for name in self.joint_names], dtype=np.float64)
        self.default_q = np.zeros(self.num_positions)
        if self.floating:
            self.default_q[:7] = np.concatenate([self.base_position, self.base_orientation])
        for j in range(self.num_joints):
            if kind[j + 1] in (REVOLUTE, PRISMATIC):
                self.default_q[self.position_index[j]] = coordinates[j]
        for ball in self.balls:
            first, n = ball["first"], ball["axes"]
            if ball["name"] in positions:
                quat = np.asarray(positions[ball["name"]], dtype=np.float64)
                quat = quat / np.linalg.norm(quat)
            else:
                quat = quat_from_rotation_vector(coordinates[first:first + n] @ ball["vectors"])
            self.default_q[ball["position"]:ball["position"] + 4] = quat
            coordinates[first:first + n] = ball["vectors"] @ rotation_vector(quat)
        self.default_control = np.zeros((self.num_joints, 4))
        self.default_control[:, 0] = coordinates
        self.default_control[:, 1] = kp
        self.default_control[:, 2] = kd
        for j, name in enumerate(self.joint_names):
            for pattern, (pk, pd) in (gains or {}).items():
                if _matches(pattern, name):
                    self.default_control[j, 1:3] = pk, pd
                    break
        limits = np.full(nb, -1.)
        for j, joint in enumerate(self.joints):
            if effort_limits == "urdf":
                if joint.effort is not None and joint.effort > 0.:
                    limits[j + 1] = joint.effort
            elif effort_limits:
                limits[j + 1] = float(effort_limits.get(joint.name, -1.))
        #   (no range: lower > upper; no top speed: 0)
        lower, upper, speeds = np.ones(nb), -np.ones(nb), np.zeros(nb)
        for j, joint in enumerate(self.joints):
            if joint_ranges == "urdf":
                if joint.type in ("revolute", "prismatic") and joint.lower is not None and joint.upper is not None:
                    lower[j + 1], upper[j + 1] = joint.lower, joint.upper
            elif joint_ranges and joint.name in joint_ranges:
                lower[j + 1], upper[j + 1] = joint_ranges[joint.name]
            if top_speeds == "urdf":
                if joint.velocity is not None and joint.velocity > 0.:
                    speeds[j + 1] = joint.velocity
            elif top_speeds:
                speeds[j + 1] = float(top_speeds.get(joint.name, 0.))
        self.arrays = {
            "floating": self.floating,
            "parent": np.array(parent, dtype=np.int32),
            "joint": np.array(kind, dtype=np.int32),
            "rotation": np.array(rotation, dtype=np.float32),
            "translation": np.array(translation, dtype=np.float32),
            "axis": np.array(axis, dtype=np.float32),
            "armature": np.array([0.] + [float(armature)] * (nb - 1), dtype=np.float32),
            "effort_limit": limits.astype(np.float32),
            "lower_limit": lower.astype(np.float32),
            "upper_limit": upper.astype(np.float32),
            "top_speed": speeds.astype(np.float32),
            "mass": mass.astype(np.float32),
            "com": com.astype(np.float32),
            "inertia": np.array([[i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]] for i in inertia],
                                dtype=np.float32),
            "link_body": self.link_body,
            "link_rotation": self.link_rotation.astype(np.float32),
            "link_translation": self.link_position.astype(np.float32),
            "base_position": [float(x) for x in self.base_position],
            "base_rotation": [float(x) for x in self.base_orientation],
        }
        if mimic and self.mimics:
            #   (joint j moves body j + 1)
            coupled, multipliers, offsets = np.zeros(nb, np.int32), np.ones(nb, np.float32), np.zeros(nb, np.float32)
            for name, followed, multiplier, offset in self.mimics:
                b = self.joint_index(name) + 1
                coupled[b], multipliers[b], offsets[b] = self.joint_index(followed) + 1, multiplier, offset
            on = coupled > 0
            self.arrays.update({
                "coupled": coupled,
                "coupling_stiffness": np.where(on, mimic_stiffness, 0.).astype(np.float32),
                "coupling_damping": np.where(on, mimic_damping, 0.).astype(np.float32),
                "coupling_multiplier": multipliers,
                "coupling_offset": offsets,
                "coupling_constraint": (on if mimic == "constraint" else np.zeros(nb, bool)).astype(np.int32),
            })
        #   loop closures and excluded pairs, by link index (the links' frames are the model's links')
        self.loops = []
        for loop in loops or []:
            kind = loop.get("kind", "hinge")
            if kind not in ("hinge", "point", "planar"):
                raise ValueError("a loop's kind: 'hinge', 'point' or 'planar'")
            a, b = self.link_names.index(loop["link_a"]), self.link_names.index(loop["link_b"])
            frame = np.concatenate([np.asarray(loop["anchor_a"], np.float64), np.asarray(loop["anchor_b"], np.float64),
                                    np.asarray(loop.get("axis_a", (1., 0., 0.)), np.float64),
                                    np.asarray(loop.get("axis_b", (1., 0., 0.)), np.float64)])
            self.loops.append((a, b, frame, {"hinge": 5, "point": 3, "planar": 2}[kind]))
        if self.loops:
            self.arrays.update({
                "loop_links": np.array([[a, b] for a, b, _, _ in self.loops], np.int32).ravel(),
                "loop_frames": np.array([f for _, _, f, _ in self.loops], np.float32).ravel(),
                "loop_rows": np.array([rows for _, _, _, rows in self.loops], np.int32),
            })
        if pd_clamp_implicit:
            self.arrays["pd_clamp_implicit"] = True
        if excluded_pairs:
            self.arrays["excluded_link_pairs"] = np.array(
                [[self.link_names.index(x), self.link_names.index(y)] for x, y in excluded_pairs], np.int32).ravel()

    @property
    def q_offset(self):
        """Where the joints start in q."""
        return 7 if self.floating else 0

    @property
    def dof_offset(self):
        """Where the joints start in qd."""
        return 6 if self.floating else 0

    def joint_index(self, name):
        return self.joint_names.index(name)

    def link_poses(self, q=None):
        """The poses of the links (position, quaternion x y z w) in the robot's frame at the positions q
        (default: the initial ones), on the host."""
        q = self.default_q if q is None else np.asarray(q, dtype=np.float64)
        a = self.arrays
        nb = self.num_bodies
        rotation, position = np.zeros((nb, 4)), np.zeros((nb, 3))
        if self.floating:
            position[0], rotation[0] = q[:3], q[3:7] / np.linalg.norm(q[3:7])
        else:
            position[0], rotation[0] = self.base_position, self.base_orientation
        for i in range(1, nb):
            p = a["parent"][i]
            if a["joint"][i] == BALL_AXIS:
                rotation[i], position[i] = rotation[p], position[p]
                continue
            r = quat_mul(rotation[p], a["rotation"][i])
            t = position[p] + quat_rotate(rotation[p], a["translation"][i])
            at = self.position_index[i - 1]
            if a["joint"][i] == REVOLUTE:
                r = quat_mul(r, quat_from_axis_angle(a["axis"][i], q[at]))
            elif a["joint"][i] == BALL:
                r = quat_mul(r, q[at:at + 4] / np.linalg.norm(q[at:at + 4]))
            else:
                t = t + quat_rotate(r, a["axis"][i]) * q[at]
            rotation[i], position[i] = r, t
        poses = np.zeros((self.num_links, 7))
        for l in range(self.num_links):
            b = self.link_body[l]
            poses[l, :3] = position[b] + quat_rotate(rotation[b], self.link_position[l])
            poses[l, 3:] = quat_mul(rotation[b], self.link_rotation[l])
        return poses


# --- robots in a Metamorphysics world --------------------------------------------------

# the control channels of a joint, for RobotGroup.play: the control array's four and the target velocity (the PD
# kp (target - q) + kd (velocity - qd), implicit; the target_velocity array)
CHANNELS = {"target": 0, "kp": 1, "kd": 2, "torque": 3, "velocity": 4}


def with_velocities(table, columns, row_dt):
    """A table of controls for RobotGroup.play with a "velocity" column (the target's rate of change: central
    differences of the rows, one-sided at the ends) after the columns, for each "target" column that has none:
    (table, columns). Played, the PD tracks the moving targets without the lag kd / kp x their speed of a PD that
    damps toward zero speed. table (rows, columns) or (copies, rows, columns)."""
    table = np.asarray(table, dtype=np.float64)
    columns = list(columns)
    have = {j for j, c in columns if c == "velocity"}
    extra = [k for k, (j, c) in enumerate(columns) if c == "target" and j not in have]
    if not extra:
        return table, columns
    rows = table.shape[-2]
    targets = table[..., extra]
    velocity = (np.gradient(targets, row_dt, axis=-2) if rows > 1 else np.zeros_like(targets))
    return (np.concatenate([table, velocity], axis=-1),
            columns + [(columns[k][0], "velocity") for k in extra])


def sample(table, row_dt, time, loop_start=None):
    """A row of a table of controls at a time (seconds after its start), as the robots play it: interpolated,
    held after the last row, or repeating the rows from loop_start."""
    table = np.asarray(table, dtype=np.float64)
    x = time / row_dt
    last = len(table) - 1
    if loop_start is not None and x >= last:
        loop = loop_start / row_dt
        if last > loop:
            x = loop + math.fmod(x - loop, last - loop)
    x = min(max(x, 0.), last)
    i0 = min(int(x), last)
    i1 = min(i0 + 1, last)
    return table[i0] + (x - i0) * (table[i1] - table[i0])


class RobotGroup:
    """num_copies copies of an Articulation in a Metamorphysics world, made by Coupling.add_robots. Their
    arrays are on the GPU (get, set); the group keeps the control on the host too, so that set_targets and
    set_gains upload it at once."""

    def __init__(self, coupling, articulation, num_copies, origins, worlds, friction, link_mass, visual_hulls,
                 mesh_pieces):
        self.coupling = coupling
        self.articulation = articulation
        self.num_copies = int(num_copies)
        self.origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        if len(self.origins) != self.num_copies:
            raise ValueError("origins needs one position per copy")
        self.worlds = np.asarray(worlds, dtype=np.int64)
        world = coupling.world
        model = articulation.model
        poses = articulation.link_poses()
        shapes = []
        for name in articulation.link_names:
            key = (model.path, name, repr(articulation.collision), visual_hulls, mesh_pieces)
            shapes.append(coupling.shapes.link_shape(
                key, link_shapes(model, name, articulation.collision, visual_hulls, mesh_pieces)))
        self.body_links = np.full((self.num_copies, articulation.num_links), -1, dtype=np.int32)
        for i in range(self.num_copies):
            for l, shape in enumerate(shapes):
                if shape is None:
                    continue
                b = world.add_body(float(link_mass), (poses[l, :3] + self.origins[i]).tolist(), poses[l, 3:].tolist(),
                                   shape, friction=float(friction))
                coupling._body_world(b, int(self.worlds[i]))
                self.body_links[i, l] = b
        self.index = None
        self._control = np.tile(articulation.default_control, (self.num_copies, 1, 1)).astype(np.float32)

    @property
    def frame_dt(self):
        return self.coupling.frame_dt

    @property
    def joint_names(self):
        return self.articulation.joint_names

    def joint_index(self, name):
        return self.articulation.joint_index(name)

    def link_bodies(self):
        """The bodies of the links, (copies, links), -1 for links without collision shapes."""
        return self.body_links

    def _start(self, colours):
        world = self.coupling.world
        model = self.coupling._model(self.articulation)
        colour = np.array([colours(int(w)) for w in self.worlds], dtype=np.int32)
        self.index = world.add_robot_group(model, self.body_links, colour, self.origins.astype(np.float32))
        self.reset()

    def get(self, name):
        """A copy of an array (q, qd, qdd, control, axis, links) as numpy (copies, per robot)."""
        return self.coupling.world.get_robot_array(self.index, name)

    def set(self, name, values):
        self.coupling.world.set_robot_array(self.index, name, np.ascontiguousarray(values, dtype=np.float32))
        if name == "control":
            self._control = np.array(values, dtype=np.float32).reshape(self._control.shape)

    def pointer(self, name):
        """The device pointer of an array, float32 (copies, per robot)."""
        return self.coupling.world.robot_array_ptr(self.index, name)

    def _joints(self, joints):
        if joints is None:
            return slice(None)
        return np.array([self.joint_index(j) if isinstance(j, str) else int(j) for j in joints], dtype=np.int64)

    def _upload_control(self):
        self.coupling.world.set_robot_array(self.index, "control", self._control)

    def set_targets(self, targets, joints=None):
        """PD targets of the joints (default all; names or indices), (copies, joints) or broadcast."""
        self._control[:, self._joints(joints), 0] = targets
        self._upload_control()

    def set_velocities(self, velocities, joints=None):
        """The PD's target velocities of the joints (default all; names or indices), (copies, joints) or broadcast:
        kd damps toward them instead of toward zero (velocity feed-forward), see CHANNELS."""
        v = self.get("target_velocity").reshape(self.num_copies, -1)
        v[:, self._joints(joints)] = velocities
        self.set("target_velocity", v)

    def set_gains(self, kp=None, kd=None, joints=None):
        index = self._joints(joints)
        if kp is not None:
            self._control[:, index, 1] = kp
        if kd is not None:
            self._control[:, index, 2] = kd
        self._upload_control()

    def play(self, table, columns, row_dt, start_time=None, loop_start=None):
        """The robots play a table of controls on the GPU, in the world's step - no work on the host per frame
        (World.set_robot_trajectory): table (rows, columns), columns per column a (joint name or index,
        channel) with the channels "target", "kp", "kd", "torque" and "velocity" (the target velocity: see
        with_velocities); row r at start_time (default: now, the
        world's robot_time) + r row_dt, interpolated, held after the last row or, with loop_start (seconds
        after the start), repeating the rows from there on (the last row the same as the loop's first).
        A table per copy: table (copies, rows, columns), and start_time a number or one per copy (then update()
        replaces some copies' tables and starts while the others play on)."""
        columns = list(columns)
        joints = np.array([self.joint_index(j) if isinstance(j, str) else int(j) for j, _ in columns], dtype=np.int32)
        channels = np.array([CHANNELS[c] for _, c in columns], dtype=np.int32)
        world = self.coupling.world
        table = np.ascontiguousarray(table, dtype=np.float32)
        if table.ndim != 3:
            table = table.reshape(len(table), -1)
        if start_time is None:
            start = world.robot_time
        elif np.ndim(start_time):
            start = np.ascontiguousarray(start_time, dtype=np.float32).reshape(-1)
        else:
            start = float(start_time)
        loop = -1. if loop_start is None else float(np.min(start)) + float(loop_start)
        world.set_robot_trajectory(self.index, table, joints, channels, float(row_dt), start, loop)

    def update(self, copies, tables, start_time=None):
        """Replaces the tables (copies, rows, columns) and starts (None: now, a number, or one per copy) of some
        copies playing a table per copy (play with a table and a start per copy); the others play on."""
        copies = np.ascontiguousarray(copies, dtype=np.int32).reshape(-1)
        tables = np.ascontiguousarray(tables, dtype=np.float32).reshape(len(copies), *np.shape(tables)[-2:])
        start = (None if start_time is None else
                 np.ascontiguousarray(start_time, dtype=np.float32).reshape(-1) if np.ndim(start_time) else
                 float(start_time))
        self.coupling.world.update_robot_trajectory(self.index, copies, tables, start)

    def stop(self):
        """Stops playing a table (the controls stay as it left them)."""
        self.coupling.world.clear_robot_trajectory(self.index)
        self._control = self.get("control").reshape(self._control.shape)

    def set_torques(self, torques, joints=None):
        self._control[:, self._joints(joints), 3] = torques
        self._upload_control()

    def coupling_torques(self):
        """The coupling constraints' forces (torques of revolute joints) on their mimic joints in the last sub-step,
        (copies, constraints) in the order of their joints (Articulation.mimics'; the joint followed gets
        -multiplier times it)."""
        a = self.articulation
        coupled = np.asarray(a.arrays.get("coupled", 0))
        n = int(np.count_nonzero((coupled > 0) & (np.asarray(a.arrays.get("coupling_constraint", 0)) != 0)))
        if n == 0:
            return np.zeros((self.num_copies, 0))
        rows = self.get("coupling").reshape(self.num_copies, n, a.num_dofs + 2)
        return rows[:, :, -1].astype(np.float64) * (self.coupling.substeps / self.coupling.frame_dt)

    @property
    def targets(self):
        return self._control[:, :, 0].copy()

    @property
    def q(self):
        return self.get("q")

    @property
    def qd(self):
        return self.get("qd")

    def base_position(self):
        """The base positions (copies, 3) in the robots' frames."""
        if not self.articulation.floating:
            return np.tile(self.articulation.base_position, (self.num_copies, 1))
        return self.get("q")[:, :3].astype(np.float64)

    def base_orientation(self):
        if not self.articulation.floating:
            return np.tile(self.articulation.base_orientation, (self.num_copies, 1))
        return self.get("q")[:, 3:7].astype(np.float64)

    def joint_positions(self):
        """q after the base (copies, num_positions - q_offset): ball joints as quaternions, see position_index."""
        return self.get("q")[:, self.articulation.q_offset:].astype(np.float64)

    def reset(self):
        """The initial positions, zero velocities and the initial control; call Coupling.sync() after resetting
        groups of a started world."""
        a = self.articulation
        self.set("q", np.tile(a.default_q, (self.num_copies, 1)))
        self.set("qd", np.zeros((self.num_copies, a.num_dofs)))
        self.set("control", np.tile(a.default_control, (self.num_copies, 1, 1)))
        try:
            self.set("target_velocity", np.zeros((self.num_copies, a.num_joints)))
        except ValueError:
            pass  # a module built before the target velocities: there are none to clear
        if a.arrays.get("coupling_constraint") is not None and np.any(a.arrays["coupling_constraint"]):
            #   (the coupling constraints' accumulated impulses: no warm start from before the reset)
            self.set("coupling", np.zeros_like(self.get("coupling")))


class Coupling:
    """Robots (Articulations) in a Metamorphysics world, see the module documentation: add the robots
    (add_robots) and the other bodies, finalize the world, then start(). Each frame_dt is one step of the
    world with substeps sub-steps, the robots' time step. merge_link_shapes: see ShapeCache.
    response_every_substep: rebuild the robots' contact responses at every sub-step (default once per step,
    see MMP_GpuArticulationsCUDA.h). speculative_spheres: spheres (robots' feet) touch the ground from
    sphere_speculative_distance on (World.set_speculative_contacts), so that a foot coming down between two
    steps is caught at the surface; False leaves the world's setting."""

    def __init__(self, world, frame_dt=1. / 60., substeps=4, self_collision=False, merge_link_shapes=True,
                 response_every_substep=False, speculative_spheres=True):
        self.world = world
        self.frame_dt = float(frame_dt)
        self.substeps = int(substeps)
        self.groups = []
        self.shapes = ShapeCache(world, merge_link_shapes)
        self._worlds = {}
        self._models = {}
        self._started = False
        world.set_self_collision(bool(self_collision))
        world.set_robot_response_every_substep(bool(response_every_substep))
        if speculative_spheres:
            world.set_speculative_contacts(sphere=True)

    def add_robots(self, articulation, num_copies=1, origins=None, spacing=None, columns=None, worlds=None,
                   friction=1., link_mass=1., visual_hulls=True, mesh_pieces=False):
        """Adds num_copies copies of an Articulation. origins: their frames' positions (num_copies, 3), default a
        grid of the given spacing around the origin. worlds: the world of each copy for the pair filter
        (default 0, 1, ...; -1: collides with all). Robots of one world are solved one after the other
        (colours), robots of different worlds at once; dynamic bodies that robots touch should be in their
        world (set_body_world). friction: of the links. visual_hulls: links without collision shapes get the
        convex hulls of their visual meshes. mesh_pieces: see link_shapes. link_mass: the mass of the link
        bodies in Metamorphysics (only so that its narrowphase sees them as moving)."""
        if self._started:
            raise RuntimeError("add the robots before start()")
        if origins is None:
            origins = grid_origins(num_copies, 2. if spacing is None else spacing, columns)
        if worlds is None:
            worlds = np.arange(num_copies)
        group = RobotGroup(self, articulation, num_copies, origins, worlds, friction, link_mass, visual_hulls,
                           mesh_pieces)
        self.groups.append(group)
        return group

    def _model(self, articulation):
        key = id(articulation)
        if key not in self._models:
            a = articulation.arrays
            self._models[key] = (self.world.add_robot_model(**a), articulation)
        return self._models[key][0]

    def _body_world(self, body, world):
        self._worlds[int(body)] = int(world)

    def set_body_world(self, body, world):
        """Puts a body (not a robot link) into a world of the pair filter: it collides only with bodies of that
        world and of world -1 (the default)."""
        self._body_world(body, world)
        if self._started:
            self._apply_worlds()

    def _apply_worlds(self):
        n = max(self._worlds) + 1 if self._worlds else 0
        worlds = np.full(n, -1, dtype=np.int32)
        for b, w in self._worlds.items():
            worlds[b] = w
        self.world.set_body_worlds(worlds)

    def start(self):
        """Registers the robots with the world (after world.finalize()), sets the sub-steps and moves the link
        bodies to the robots' links."""
        if not self.groups:
            raise RuntimeError("no robots")
        #   Robots solved at the same time must not touch the same body: robots of a world get colours 0, 1,
        #   ..., a robot of world -1 (all worlds) a colour of its own.
        used = {}
        serial = sum(g.num_copies for g in self.groups if (g.worlds < 0).any())
        counter = [0]

        def colours(w):
            if w < 0:
                counter[0] += 1
                return counter[0] - 1
            used[w] = used.get(w, -1) + 1
            return serial + used[w]

        for g in self.groups:
            g._start(colours)
        self._apply_worlds()
        self.world.set_pgs(substeps=self.substeps)
        self._started = True
        self.sync()

    def sync(self):
        """Moves the link bodies to the robots' links, after reset()."""
        self.world.sync_articulations()

    def step(self, num_frames=1):
        """Advances the world (and the robots) by num_frames frames of frame_dt."""
        for _ in range(num_frames):
            self.world.step(self.frame_dt)


def grid_origins(num, spacing, columns=None):
    """num positions on a square grid in the xy plane around the origin."""
    if columns is None:
        columns = int(math.ceil(math.sqrt(num)))
    rows = int(math.ceil(num / columns))
    index = np.arange(num)
    origins = np.zeros((num, 3))
    origins[:, 0] = (index % columns - (columns - 1) / 2.) * spacing
    origins[:, 1] = (index // columns - (rows - 1) / 2.) * spacing
    return origins


# --- the robots of the examples (as tds_bake's g1_external, laikago_external and piper_external) --------

# standing pose of the Laikago, as Tiny Differentiable Simulator's laikago_environment.h: abduction 0.2,
# hip 0, knee -0.7 on every leg, the base 0.48 m above the ground
LAIKAGO_POSE = {}
for _leg in ("FR", "FL", "RR", "RL"):
    LAIKAGO_POSE[_leg + "_hip_motor_2_chassis_joint"] = 0.2
    LAIKAGO_POSE[_leg + "_upper_leg_2_hip_motor_joint"] = 0.
    LAIKAGO_POSE[_leg + "_lower_leg_2_upper_leg_joint"] = -0.7
LAIKAGO_POSE_HEIGHT = 0.48

# the real Laikago's joints, which the URDF (continuous joints, 100 Nm, 100 rad/s) leaves out: their ranges (Bullet's
# laikago_toes_limits.urdf, as Unitree's laikago_description) and motors (Unitree's laikago_description: peak
# torque in Nm, top speed in rad/s), by the joint's kind (abduction, hip, knee)
LAIKAGO_JOINT_KINDS = ("hip_motor_2_chassis", "upper_leg_2_hip_motor", "lower_leg_2_upper_leg")
LAIKAGO_RANGES = {"hip_motor_2_chassis": (-0.873, 1.0472), "upper_leg_2_hip_motor": (-1.3, 3.4),
                  "lower_leg_2_upper_leg": (-2.164, 0.)}
LAIKAGO_MOTORS = {"hip_motor_2_chassis": (18.954, 27.), "upper_leg_2_hip_motor": (40., 12.794),
                  "lower_leg_2_upper_leg": (40., 12.794)}


def laikago_joint_table(table):
    """{joint name: value} of a table by joint kind (LAIKAGO_RANGES, LAIKAGO_MOTORS)."""
    return {"%s_%s_joint" % (leg, kind): value for leg in ("FR", "FL", "RR", "RL") for kind, value in table.items()}

# the AgileX Piper above the cube, with the open gripper pointing down (the tool point at (0.25, 0, 0.12))
PIPER_HOVER_POSE = {
    "joint1": 0.0,
    "joint2": 1.4607,
    "joint3": -1.0159,
    "joint4": 0.0,
    "joint5": 1.2126,
    "joint6": 0.0,
    "joint7": 0.035,
    "joint8": -0.035,
}
PIPER_GAINS = {
    "joint[123]": (500., 25.),
    "joint[456]": (100., 5.),
    "joint[78]": (500., 10.),
}


def g1(kp=1000., kd=10., collision=None):
    """The Unitree G1 standing (zero joint pose, stiff PD), with all its links colliding (or as collision says,
    see Articulation); 360 Hz in the examples."""
    return Articulation(load_urdf(G1_URDF), base_position=(0., 0., 0.793), kp=kp, kd=kd, armature=0.01,
                        collision=collision)


def laikago(kp=200., kd=4.):
    """The Laikago quadruped standing (LAIKAGO_POSE) with all its links colliding; 240 Hz in the examples."""
    return Articulation(load_urdf(LAIKAGO_URDF), base_position=(0., 0., LAIKAGO_POSE_HEIGHT),
                        joint_positions=LAIKAGO_POSE, kp=kp, kd=kd, armature=0.01)


def piper():
    """The AgileX Piper arm on a fixed base, hovering above where the cube goes, with the URDF's effort limits;
    its links collide with the convex hulls of their visual meshes (the URDF has no collision shapes)."""
    return Articulation(load_urdf(PIPER_URDF), floating=False, joint_positions=PIPER_HOVER_POSE, gains=PIPER_GAINS,
                        armature=0.01, effort_limits="urdf")
