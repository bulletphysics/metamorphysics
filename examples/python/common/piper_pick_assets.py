"""Pinned, cached upstream assets and URDF kinematics for piper_pick.py.

Piper: AgileX piper_ros (MIT). Table: Bullet data/table (see table/license.txt).
The first run downloads only these files; subsequent runs work offline.
Uses native metamorphysics.Rotation and pure-NumPy STL/OBJ + Gauss-Newton IK
so scipy and trimesh are not required.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import struct
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from example_viewer import asset

PIPER_REV = "ac41fcbcdda598f01b51cf6175ed9a24d0dacadc"
BULLET_REV = "63c4d67e337017f9d8b298c900e9aabdb69296e7"
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "metamorphysics" / "piper_pick_v1"
VISUAL_ASSETS = asset("piper")


def _rotation():
    return importlib.import_module("metamorphysics").Rotation


class SimpleMesh:
    """Minimal triangle mesh (vertices + faces) loaded without trimesh."""

    def __init__(self, vertices, faces=None):
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = None if faces is None else np.asarray(faces, dtype=np.int32).reshape(-1, 3)

    def copy(self):
        return SimpleMesh(self.vertices.copy(), None if self.faces is None else self.faces.copy())

    def apply_transform(self, matrix):
        m = np.asarray(matrix, dtype=np.float64)
        self.vertices = self.vertices @ m[:3, :3].T + m[:3, 3]


def load_stl_mesh(path):
    """Load binary or ASCII STL into a SimpleMesh."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n_tris = struct.unpack_from("<I", raw, 80)[0]
        if 84 + n_tris * 50 == len(raw):
            dt = np.dtype([("normal", "<3f4"), ("v", "<(3,3)f4"), ("attr", "<u2")])
            data = np.frombuffer(raw, dtype=dt, count=n_tris, offset=84)
            verts = data["v"].reshape(-1, 3).astype(np.float64)
            faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
            return SimpleMesh(verts, faces)
    verts = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
    return SimpleMesh(verts, faces)


def load_obj_render_mesh(path):
    """Load Wavefront OBJ with normals and UVs into (verts9_float32, indices_int32)."""
    pos, nrm, uv = [], [], []
    out_v, out_i = [], []
    cache = {}
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        head = parts[0]
        if head == "v":
            pos.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif head == "vn":
            nrm.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif head == "vt":
            uv.append((float(parts[1]), float(parts[2])))
        elif head == "f":
            poly = []
            for tok in parts[1:]:
                if tok in cache:
                    poly.append(cache[tok])
                    continue
                vals = tok.split("/")
                vi = int(vals[0]) - 1 if vals[0] else 0
                ti = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else -1
                ni = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else -1
                p = pos[vi]
                n = nrm[ni] if 0 <= ni < len(nrm) else (0.0, 0.0, 1.0)
                t = uv[ti] if 0 <= ti < len(uv) else (0.0, 0.0)
                idx = len(out_v)
                out_v.append((p[0], p[1], p[2], 0.0, n[0], n[1], n[2], t[0], t[1]))
                cache[tok] = idx
                poly.append(idx)
            for k in range(1, len(poly) - 1):
                out_i.extend((poly[0], poly[k], poly[k + 1]))
    return np.asarray(out_v, dtype=np.float32), np.asarray(out_i, dtype=np.int32)


def assets(directory=None):
    bundled = VISUAL_ASSETS / "pick"
    if directory is None and (bundled / "piper.urdf").is_file():
        return bundled
    root = Path(directory or DEFAULT_CACHE).expanduser()
    sources = {
        "piper.urdf": f"agilexrobotics/piper_ros/{PIPER_REV}/src/piper_description/urdf/piper_description.urdf",
        "PIPER_LICENSE": f"agilexrobotics/piper_ros/{PIPER_REV}/LICENSE",
    }
    for name in ["base_link", *[f"link{i}" for i in range(1, 9)], "gripper_base"]:
        sources[f"{name}.STL"] = f"agilexrobotics/piper_ros/{PIPER_REV}/src/piper_description/meshes/{name}.STL"
    for name in ("table.obj", "table.mtl", "table.png", "table.urdf", "license.txt"):
        sources[f"table/{name}"] = f"bulletphysics/bullet3/{BULLET_REV}/data/table/{name}"

    def fetch(item):
        name, source = item
        dest = root / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {name}", flush=True)
            data = urllib.request.urlopen("https://raw.githubusercontent.com/" + source, timeout=60).read()
            tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, sources.items()))
    return root


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    t = np.eye(4)
    if any(rpy):
        t[:3, :3] = _rotation().from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


def origin(element):
    if element is None:
        return np.eye(4)
    return transform(
        [float(v) for v in element.get("xyz", "0 0 0").split()],
        [float(v) for v in element.get("rpy", "0 0 0").split()],
    )


def pose(t):
    return t[:3, 3].tolist(), _rotation().from_matrix(t[:3, :3]).as_quat().tolist()


class PiperModel:
    """URDF link/COM frames, principal inertia, mesh visuals and convex hulls."""

    def __init__(self, root):
        self.root = root
        tree = ET.parse(root / "piper.urdf").getroot()
        self.links = {}
        for element in tree.findall("link"):
            name = element.get("name")
            if name == "dummy_link":
                continue
            inertial = element.find("inertial")
            tensor = inertial.find("inertia")
            vals = {k: float(v) for k, v in tensor.attrib.items()}
            matrix = np.array([
                [vals["ixx"], vals["ixy"], vals["ixz"]],
                [vals["ixy"], vals["iyy"], vals["iyz"]],
                [vals["ixz"], vals["iyz"], vals["izz"]],
            ])
            diagonal, principal = np.linalg.eigh(matrix)
            if np.linalg.det(principal) < 0:
                principal[:, 0] *= -1
            com = origin(inertial.find("origin"))
            com[:3, :3] = com[:3, :3] @ principal
            visual = element.find("visual")
            filename = Path(visual.find("geometry/mesh").get("filename")).name
            mesh = load_stl_mesh(root / filename)
            mesh.apply_transform(np.linalg.inv(com) @ origin(visual.find("origin")))
            color = [float(v) for v in visual.find("material/color").get("rgba").split()][:3]
            self.links[name] = dict(
                com=com, inertia=diagonal, mass=float(inertial.find("mass").get("value")), mesh=mesh, color=color
            )
        # Merge the 7 g flange (link6) with the 450 g gripper_base housing.
        parts = [self.links[n] for n in ("link6", "gripper_base")]
        mass = sum(l["mass"] for l in parts)
        center = sum(l["mass"] * l["com"][:3, 3] for l in parts) / mass
        tensor = np.zeros((3, 3))
        merged_verts = []
        for l in parts:
            r = l["com"][:3, :3]
            d = l["com"][:3, 3] - center
            tensor += r @ np.diag(l["inertia"]) @ r.T + l["mass"] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
            mesh = l["mesh"].copy()
            mesh.apply_transform(l["com"])
            merged_verts.append(mesh.vertices)
        diagonal, principal = np.linalg.eigh(tensor)
        if np.linalg.det(principal) < 0:
            principal[:, 0] *= -1
        com = np.eye(4)
        com[:3, :3], com[:3, 3] = principal, center
        mesh = SimpleMesh(np.vstack(merged_verts))
        mesh.apply_transform(np.linalg.inv(com))
        self.links["link6"] = dict(
            com=com, mass=mass, inertia=diagonal, mesh=mesh, color=self.links["gripper_base"]["color"]
        )
        del self.links["gripper_base"]
        self.joints = []
        for j in tree.findall("joint"):
            if j.get("name") == "base_to_dummy":
                continue
            limit = j.find("limit")
            self.joints.append(
                dict(
                    name=j.get("name"),
                    kind=j.get("type"),
                    parent=j.find("parent").get("link"),
                    child=j.find("child").get("link"),
                    origin=origin(j.find("origin")),
                    axis=(
                        np.array([float(x) for x in j.find("axis").get("xyz").split()])
                        if j.find("axis") is not None
                        else np.zeros(3)
                    ),
                    limits=(float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else (0, 0),
                )
            )
        self.arm = [j for j in self.joints if j["kind"] == "revolute"]
        self.lower = np.array([j["limits"][0] for j in self.arm])
        self.upper = np.array([j["limits"][1] for j in self.arm])

    def fk(self, angles, opening=0.025):
        rot_cls = _rotation()
        values = dict(zip([j["name"] for j in self.arm], angles))
        values.update(joint7=opening, joint8=-opening)
        poses = {"base_link": np.eye(4)}
        for j in self.joints:
            motion = np.eye(4)
            if j["kind"] == "revolute":
                motion[:3, :3] = rot_cls.from_rotvec(j["axis"] * values[j["name"]]).as_matrix()
            elif j["kind"] == "prismatic":
                motion[:3, 3] = j["axis"] * values[j["name"]]
            poses[j["child"]] = poses[j["parent"]] @ j["origin"] @ motion
        return poses

    def ik(self, target, seed):
        """6-DOF damped Gauss-Newton IK placing fingertips (0.1358 along gripper z) at target."""
        rot_cls = _rotation()
        desired = rot_cls.from_euler("y", np.pi).as_matrix()
        tip = transform([0, 0, 0.1358])

        def error(q):
            t = self.fk(q)["gripper_base"] @ tip
            rot = rot_cls.from_matrix(desired.T @ t[:3, :3]).as_rotvec()
            return np.r_[t[:3, 3] - target, 0.15 * rot]

        q = np.clip(np.asarray(seed, dtype=np.float64).copy(), self.lower, self.upper)
        eps = 1e-6
        lam = 1e-4
        for _ in range(80):
            r = error(q)
            err = float(np.linalg.norm(r))
            if err < 1e-10:
                break
            jac = np.empty((6, len(q)), dtype=np.float64)
            for k in range(len(q)):
                q_eps = q.copy()
                q_eps[k] += eps
                jac[:, k] = (error(q_eps) - r) / eps
            dq = np.linalg.solve(jac.T @ jac + lam * np.eye(len(q)), -jac.T @ r)
            cand = np.clip(q + dq, self.lower, self.upper)
            if float(np.linalg.norm(error(cand))) < err:
                q = cand
                lam = max(1e-9, lam * 0.3)
            else:
                lam = min(1e2, lam * 5.0)
        if np.linalg.norm(error(q)) > 1e-4:
            raise RuntimeError(f"Piper IK failed for {target}: residual {error(q)}")
        return q
