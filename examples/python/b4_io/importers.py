"""Import / Export converters for Metamorphysics Studio: MuJoCo XML (.xml), URDF (.urdf), and Bullet 4 (.b4).

Supports local paths AND `github:owner/repo/branch/path/to/model.xml` or `https://...` URLs
(same URL convention as live.mujoco.org!).
"""
from __future__ import annotations

import math
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .scene_io import load_b4, save_b4

_CACHE_DIR = Path.home() / ".cache" / "metamorphysics" / "imports"


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _mat3_to_quat_xyzw(m: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to (x, y, z, w) float32 quaternion."""
    m = np.asarray(m, dtype=np.float64).reshape(3, 3)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float32)
    n = np.linalg.norm(q)
    return q / n if n > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _rpy_to_mat3(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


# ---------------------------------------------------------------------------
# URL & GitHub path resolver (matches live.mujoco.org `github:` syntax!)
# ---------------------------------------------------------------------------

def resolve_source_path(path_or_url: str) -> Path:
    """Resolve a local path, `https://...` URL, or `github:org/repo/branch/path.xml` to a local file."""
    s = path_or_url.strip()
    if s.startswith("github:"):
        # github:google-deepmind/mujoco/main/model/welcome/welcome.xml
        rest = s[len("github:") :].lstrip("/")
        parts = rest.split("/", 3)
        if len(parts) < 4:
            raise ValueError(f"Expected github:owner/repo/branch/path, got: {s}")
        owner, repo, branch, rel = parts
        base_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/"
        dst = _CACHE_DIR / "github" / owner / repo / branch / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            urllib.request.urlretrieve(base_url + rel, dst)
        # Also fetch referenced relative XML includes / asset files if it's an XML model
        if dst.suffix.lower() == ".xml":
            _prefetch_xml_assets(dst, base_url, Path(rel).parent)
        return dst

    if s.startswith("http://") or s.startswith("https://"):
        name = Path(s.split("?")[0]).name or "downloaded_model.xml"
        dst = _CACHE_DIR / "url" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(s, dst)
        return dst

    p = Path(os.path.expanduser(s)).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    return p


def _prefetch_xml_assets(xml_file: Path, raw_base_url: str, rel_dir: Path) -> None:
    """Best-effort download of relative <include file=...>, meshdir/file=... assets for GitHub MJCF models."""
    try:
        text = xml_file.read_text(errors="ignore")
    except Exception:
        return
    meshdir = ""
    m = re.search(r'meshdir\s*=\s*"([^"]+)"', text)
    if m:
        meshdir = m.group(1)
    texturedir = ""
    m2 = re.search(r'texturedir\s*=\s*"([^"]+)"', text)
    if m2:
        texturedir = m2.group(1)

    for attr_file in re.findall(r'file\s*=\s*"([^"]+)"', text):
        if attr_file.startswith(("http://", "https://", "/")):
            continue
        candidates = [rel_dir / attr_file]
        if meshdir:
            candidates.append(rel_dir / meshdir / attr_file)
        if texturedir:
            candidates.append(rel_dir / texturedir / attr_file)
        for cand in candidates:
            rel_norm = Path(os.path.normpath(str(cand)))
            local = xml_file.parents[len(rel_dir.parts)] / rel_norm if len(rel_dir.parts) > 0 else xml_file.parent / rel_norm
            if local.is_file():
                break
            try:
                local.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(raw_base_url + rel_norm.as_posix(), local)
                if local.suffix.lower() == ".xml":
                    _prefetch_xml_assets(local, raw_base_url, rel_norm.parent)
                break
            except Exception:
                continue


# ---------------------------------------------------------------------------
# MuJoCo XML (.xml / .mjcf) Importer & Exporter
# ---------------------------------------------------------------------------

def extract_mujoco_scene_dict(mjm, mjd, *, name: str = "MuJoCo Scene") -> dict[str, Any]:
    """Extract textures, PBR materials, shapes (with UVs), poses, lights, and metadata from (MjModel, MjData)."""
    import mujoco

    # 1. Extract MuJoCo 2D textures (tex_data)
    textures: list[dict[str, Any]] = []
    mj_tex_to_b4: dict[int, int] = {}
    for t in range(mjm.ntex):
        if int(mjm.tex_type[t]) != int(mujoco.mjtTexture.mjTEXTURE_2D):
            continue
        w = int(mjm.tex_width[t])
        h = int(mjm.tex_height[t])
        ch = int(mjm.tex_nchannel[t]) if hasattr(mjm, "tex_nchannel") else 3
        adr = int(mjm.tex_adr[t])
        nbytes = w * h * ch
        if w > 0 and h > 0 and ch in (3, 4) and adr + nbytes <= len(mjm.tex_data):
            pix = np.array(mjm.tex_data[adr : adr + nbytes], dtype=np.uint8)
            textures.append(
                {
                    "name": mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, t) or f"tex_{t}",
                    "width": w,
                    "height": h,
                    "channels": ch,
                    "codec": "rgba" if ch == 4 else "rgb",
                    "pixels": pix,
                    "flip_y": False,
                }
            )
            mj_tex_to_b4[t] = len(textures) - 1

    # 2. Extract MuJoCo materials
    materials: list[dict[str, Any]] = []
    for m in range(mjm.nmat):
        rgba = mjm.mat_rgba[m]
        texid = -1
        if hasattr(mjm, "mat_texid"):
            raw_tid = mjm.mat_texid[m]
            t_idx = int(raw_tid[0]) if np.ndim(raw_tid) > 0 else int(raw_tid)
            texid = mj_tex_to_b4.get(t_idx, -1)
        spec = float(mjm.mat_specular[m]) if hasattr(mjm, "mat_specular") else 0.3
        shin = float(mjm.mat_shininess[m]) if hasattr(mjm, "mat_shininess") else 0.5
        rep = float(mjm.mat_texrepeat[m, 0]) if hasattr(mjm, "mat_texrepeat") else 1.0
        materials.append(
            {
                "name": mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, m) or f"mat_{m}",
                "kind": "metal" if spec > 0.7 else "lambertian",
                "albedo": (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
                "roughness": max(0.05, min(1.0, 1.0 - 0.85 * shin)),
                "metallic": 0.85 if spec > 0.7 else 0.0,
                "texture_index": texid,
                "texture_scale": max(1.0, rep),
            }
        )

    shapes: list[dict[str, Any]] = []
    positions: list[list[float]] = []
    orientations: list[list[float]] = []
    masses: list[float] = []
    shape_ids: list[int] = []
    frictions: list[float] = []
    colors: list[list[float]] = []
    geom_indices: list[int] = []

    has_plane = False
    mesh_shape_cache: dict[tuple[int, int], int] = {}

    for g in range(mjm.ngeom):
        gtype = int(mjm.geom_type[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            has_plane = True
            continue
        matid = int(mjm.geom_matid[g])
        size = mjm.geom_size[g]
        sid = -1
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            shapes.append({"kind": "box", "half": (float(size[0]), float(size[1]), float(size[2])), "material_index": matid})
            sid = len(shapes) - 1
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            shapes.append({"kind": "sphere", "radius": float(size[0]), "material_index": matid})
            sid = len(shapes) - 1
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            shapes.append({"kind": "capsule", "radius": float(size[0]), "half_height": float(size[1]), "up_axis": 2, "material_index": matid})
            sid = len(shapes) - 1
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            shapes.append({"kind": "cylinder", "radius": float(size[0]), "half_height": float(size[1]), "up_axis": 2, "material_index": matid})
            sid = len(shapes) - 1
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            r = float(np.mean(size[:3]))
            shapes.append({"kind": "sphere", "radius": max(r, 0.01), "material_index": matid})
            sid = len(shapes) - 1
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(mjm.geom_dataid[g])
            if mid >= 0:
                key = (mid, matid)
                if key not in mesh_shape_cache:
                    v0 = int(mjm.mesh_vertadr[mid])
                    nv = int(mjm.mesh_vertnum[mid])
                    f0 = int(mjm.mesh_faceadr[mid])
                    nf = int(mjm.mesh_facenum[mid])
                    verts = np.array(mjm.mesh_vert[v0 : v0 + nv], dtype=np.float32)
                    faces = np.array(mjm.mesh_face[f0 : f0 + nf], dtype=np.int32).ravel()
                    sdict: dict[str, Any] = {
                        "kind": "triangle_mesh",
                        "vertices": verts,
                        "indices": faces,
                        "double_sided": False,
                        "material_index": matid,
                    }
                    # Preserve per-vertex UVs when mesh texcoords match vertex count
                    if hasattr(mjm, "mesh_texcoordnum") and int(mjm.mesh_texcoordnum[mid]) == nv:
                        tc0 = int(mjm.mesh_texcoordadr[mid])
                        sdict["uvs"] = np.array(mjm.mesh_texcoord[tc0 : tc0 + nv], dtype=np.float32).ravel()
                    shapes.append(sdict)
                    mesh_shape_cache[key] = len(shapes) - 1
                sid = mesh_shape_cache[key]
        if sid < 0:
            continue

        pos = mjd.geom_xpos[g]
        quat = _mat3_to_quat_xyzw(mjd.geom_xmat[g].reshape(3, 3))
        rgba = mjm.mat_rgba[matid] if matid >= 0 else mjm.geom_rgba[g]
        if float(rgba[3]) <= 0.01:
            continue

        body_id = int(mjm.geom_bodyid[g])
        mass = float(mjm.body_mass[body_id]) if body_id > 0 else 0.0

        positions.append([float(pos[0]), float(pos[1]), float(pos[2])])
        orientations.append(quat.tolist())
        masses.append(mass)
        shape_ids.append(sid)
        frictions.append(float(mjm.geom_friction[g, 0]))
        colors.append([float(rgba[0]), float(rgba[1]), float(rgba[2])])
        geom_indices.append(g)

    lights = [
        {
            "name": "studio_sun",
            "kind": "directional",
            "position": (12.0, -14.0, 26.0),
            "direction": (-0.4, 0.4, -0.85),
            "color": (1.0, 0.96, 0.90),
            "intensity": 1.2,
            "cast_shadows": True,
        }
    ]
    grav = tuple(float(v) for v in mjm.opt.gravity)
    return {
        "name": name,
        "source_engine": "mujoco_xml",
        "up_axis": 2,  # MuJoCo is Z-up
        "gravity": grav,
        "marble_floor": has_plane or True,
        "textures": textures,
        "materials": materials,
        "lights": lights,
        "sky": {
            "zenith": (0.09, 0.15, 0.29),
            "horizon": (0.32, 0.39, 0.52),
            "ground": (0.18, 0.21, 0.24),
            "background": (0.70, 0.79, 0.90),
            "exposure": 1.0,
        },
        "shapes": shapes,
        "positions": np.asarray(positions, dtype=np.float32).reshape(-1, 3),
        "orientations": np.asarray(orientations, dtype=np.float32).reshape(-1, 4),
        "masses": np.asarray(masses, dtype=np.float32),
        "shape_ids": np.asarray(shape_ids, dtype=np.int32),
        "frictions": np.asarray(frictions, dtype=np.float32),
        "colors": np.asarray(colors, dtype=np.float32).reshape(-1, 3),
        "geom_indices": geom_indices,
    }


def import_mujoco_xml(path_or_url: str) -> tuple[Path, dict[str, Any]]:
    """Compile a MuJoCo XML model and extract its canonical scene dictionary."""
    import mujoco

    local_path = resolve_source_path(path_or_url)
    mjm = mujoco.MjModel.from_xml_path(str(local_path))
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    scene = extract_mujoco_scene_dict(mjm, mjd, name=local_path.stem)
    return local_path, scene


def export_mujoco_xml(path: str | os.PathLike, scene: dict[str, Any]) -> Path:
    """Export a canonical scene dict (from .b4 / SceneSpec / Studio) to a clean MuJoCo XML (.xml) file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gx, gy, gz = scene.get("gravity", (0.0, -9.81, 0.0))
    up_axis = int(scene.get("up_axis", 1))
    shapes = scene["shapes"]
    pos = np.asarray(scene["positions"], dtype=np.float32).reshape(-1, 3)
    orn = np.asarray(scene["orientations"], dtype=np.float32).reshape(-1, 4)
    masses = np.asarray(scene.get("masses", np.ones(len(pos))), dtype=np.float32)
    sids = np.asarray(scene.get("shape_ids", np.zeros(len(pos))), dtype=np.int32)
    cols = np.asarray(scene.get("colors", np.full((len(pos), 3), 0.5)), dtype=np.float32).reshape(-1, 3)

    lines = [
        f'<mujoco model="{scene.get("name", "b4_export")}">',
        f'  <option gravity="{gx:.4f} {gy:.4f} {gz:.4f}" timestep="{1.0 / max(float(scene.get("fps", 60.0)), 1.0):.6f}"/>',
        "  <asset>",
        '    <texture name="marble_tex" type="2d" builtin="checker" rgb1="0.68 0.78 0.94" rgb2="0.87 0.96 1.0" width="512" height="512"/>',
        '    <material name="marble_mat" texture="marble_tex" texrepeat="12 12" reflectance="0.15"/>',
    ]
    mesh_names: dict[int, str] = {}
    for i, s in enumerate(shapes):
        if s["kind"] in ("convex_hull", "triangle_mesh") and s.get("vertices") is not None:
            v = np.asarray(s["vertices"], dtype=np.float32).reshape(-1, 3)
            vstr = " ".join(f"{x:.5g}" for x in v.ravel())
            mname = f"mesh_{i}"
            mesh_names[i] = mname
            if s.get("indices") is not None and len(s["indices"]) > 0:
                fstr = " ".join(str(int(k)) for k in np.asarray(s["indices"]).ravel())
                lines.append(f'    <mesh name="{mname}" vertex="{vstr}" face="{fstr}"/>')
            else:
                lines.append(f'    <mesh name="{mname}" vertex="{vstr}"/>')
    lines.append("  </asset>")
    lines.append("  <worldbody>")
    lines.append('    <light pos="6 -6 12" dir="-0.4 0.4 -1" diffuse="0.9 0.9 0.9"/>')
    if scene.get("marble_floor", True):
        if up_axis == 1:
            c = math.sqrt(0.5)
            lines.append(f'    <geom name="ground" type="plane" size="40 40 0.1" quat="{c:.6f} {-c:.6f} 0 0" material="marble_mat"/>')
        else:
            lines.append('    <geom name="ground" type="plane" size="40 40 0.1" material="marble_mat"/>')

    for i in range(len(pos)):
        p = pos[i]
        q = orn[i]  # xyzw -> MuJoCo wxyz
        col = cols[i] if i < len(cols) else (0.4, 0.65, 0.9)
        s = shapes[int(sids[i])]
        mass = float(masses[i]) if i < len(masses) else 1.0
        g_attr = ""
        if s["kind"] == "box":
            hx, hy, hz = s["half"]
            g_attr = f'type="box" size="{hx:.5g} {hy:.5g} {hz:.5g}"'
        elif s["kind"] == "sphere":
            g_attr = f'type="sphere" size="{s["radius"]:.5g}"'
        elif s["kind"] == "capsule":
            g_attr = f'type="capsule" size="{s["radius"]:.5g} {s["half_height"]:.5g}"'
        elif s["kind"] == "cylinder":
            g_attr = f'type="cylinder" size="{s["radius"]:.5g} {s["half_height"]:.5g}"'
        elif int(sids[i]) in mesh_names:
            g_attr = f'type="mesh" mesh="{mesh_names[int(sids[i])]}"'
        else:
            g_attr = 'type="box" size="0.3 0.3 0.3"'

        rgba = f"{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1"
        if mass <= 0.0:
            lines.append(
                f'    <geom name="static_{i}" {g_attr} pos="{p[0]:.5g} {p[1]:.5g} {p[2]:.5g}" '
                f'quat="{q[3]:.5g} {q[0]:.5g} {q[1]:.5g} {q[2]:.5g}" rgba="{rgba}"/>'
            )
        else:
            lines.append(
                f'    <body name="body_{i}" pos="{p[0]:.5g} {p[1]:.5g} {p[2]:.5g}" '
                f'quat="{q[3]:.5g} {q[0]:.5g} {q[1]:.5g} {q[2]:.5g}">'
            )
            lines.append('      <freejoint/>')
            lines.append(f'      <geom {g_attr} mass="{mass:.5g}" rgba="{rgba}"/>')
            lines.append("    </body>")

    lines.append("  </worldbody>")
    lines.append("</mujoco>\n")
    out.write_text("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# URDF (.urdf) Importer & Exporter (pure Python XML — zero external deps!)
# ---------------------------------------------------------------------------

def _load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with path.open("r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                toks = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(toks) - 1):
                    faces.extend([toks[0], toks[k], toks[k + 1]])
    return np.asarray(verts, dtype=np.float32).reshape(-1, 3), np.asarray(faces, dtype=np.int32)


def import_urdf(path_or_url: str) -> tuple[Path, dict[str, Any]]:
    """Parse a URDF file (links, origins, forward kinematics, visual/collision primitives & OBJ meshes)."""
    local_path = resolve_source_path(path_or_url)
    tree = ET.parse(local_path)
    root = tree.getroot()
    base_dir = local_path.parent

    # Named global materials
    mat_colors: dict[str, list[float]] = {}
    for m in root.findall("material"):
        mname = m.attrib.get("name", "")
        cel = m.find("color")
        if mname and cel is not None and "rgba" in cel.attrib:
            vals = [float(x) for x in cel.attrib["rgba"].split()[:3]]
            if len(vals) == 3:
                mat_colors[mname] = vals

    # Build joint parent->child transform tree for initial link FK
    children: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    has_parent: set[str] = set()
    for j in root.findall("joint"):
        par = j.find("parent")
        chi = j.find("child")
        if par is None or chi is None:
            continue
        pname = par.attrib["link"]
        cname = chi.attrib["link"]
        has_parent.add(cname)
        orig = j.find("origin")
        xyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()], dtype=np.float64) if orig is not None else np.zeros(3)
        rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        children.setdefault(pname, []).append((cname, xyz, _rpy_to_mat3(*rpy)))

    links = {l.attrib["name"]: l for l in root.findall("link") if "name" in l.attrib}
    link_tf: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def walk(lname: str, p: np.ndarray, r: np.ndarray) -> None:
        link_tf[lname] = (p, r)
        for cname, cxyz, cr in children.get(lname, []):
            walk(cname, p + r @ cxyz, r @ cr)

    for lname in links:
        if lname not in has_parent:
            walk(lname, np.array([0.0, 0.0, 1.2], dtype=np.float64), np.eye(3))

    shapes: list[dict[str, Any]] = []
    positions, orientations, masses, shape_ids, colors = [], [], [], [], []
    palette = [(0.24, 0.58, 0.90), (0.90, 0.50, 0.24), (0.30, 0.78, 0.52), (0.72, 0.48, 0.88)]

    for idx_l, (lname, link_el) in enumerate(links.items()):
        lp, lr = link_tf.get(lname, (np.zeros(3), np.eye(3)))
        mass = 1.0
        inert = link_el.find("inertial")
        if inert is not None and inert.find("mass") is not None:
            mass = float(inert.find("mass").attrib.get("value", "1.0"))

        elems = link_el.findall("visual") or link_el.findall("collision")
        for el in elems:
            geom = el.find("geometry")
            if geom is None:
                continue
            orig = el.find("origin")
            oxyz = np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()], dtype=np.float64) if orig is not None else np.zeros(3)
            orpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            wp = lp + lr @ oxyz
            wr = lr @ _rpy_to_mat3(*orpy)

            col = list(palette[idx_l % len(palette)])
            mat = el.find("material")
            if mat is not None:
                cel = mat.find("color")
                if cel is not None and "rgba" in cel.attrib:
                    vals = [float(x) for x in cel.attrib["rgba"].split()[:3]]
                    if len(vals) == 3:
                        col = vals
                elif mat.attrib.get("name", "") in mat_colors:
                    col = mat_colors[mat.attrib["name"]]

            sid = -1
            box = geom.find("box")
            sph = geom.find("sphere")
            cyl = geom.find("cylinder")
            cap = geom.find("capsule")
            msh = geom.find("mesh")
            if box is not None:
                sz = [float(x) * 0.5 for x in box.attrib.get("size", "0.2 0.2 0.2").split()]
                shapes.append({"kind": "box", "half": tuple(sz[:3])})
                sid = len(shapes) - 1
            elif sph is not None:
                shapes.append({"kind": "sphere", "radius": float(sph.attrib.get("radius", "0.1"))})
                sid = len(shapes) - 1
            elif cap is not None:
                r = float(cap.attrib.get("radius", "0.08"))
                hh = float(cap.attrib.get("length", "0.3")) * 0.5
                shapes.append({"kind": "capsule", "radius": r, "half_height": hh, "up_axis": 2})
                sid = len(shapes) - 1
            elif cyl is not None:
                r = float(cyl.attrib.get("radius", "0.08"))
                hh = float(cyl.attrib.get("length", "0.3")) * 0.5
                shapes.append({"kind": "capsule", "radius": r, "half_height": hh, "up_axis": 2})
                sid = len(shapes) - 1
            elif msh is not None and "filename" in msh.attrib:
                mpath = base_dir / msh.attrib["filename"].replace("package://", "")
                if mpath.is_file() and mpath.suffix.lower() == ".obj":
                    verts, faces = _load_obj_mesh(mpath)
                    if "scale" in msh.attrib:
                        sc = np.array([float(x) for x in msh.attrib["scale"].split()[:3]], dtype=np.float32)
                        verts = verts * sc[None, :]
                    if len(verts) > 0 and len(faces) >= 3:
                        shapes.append({"kind": "triangle_mesh", "vertices": verts, "indices": faces, "double_sided": False})
                        sid = len(shapes) - 1

            if sid >= 0:
                positions.append(wp.astype(np.float32).tolist())
                orientations.append(_mat3_to_quat_xyzw(wr).tolist())
                masses.append(mass)
                shape_ids.append(sid)
                colors.append(col)

    scene = {
        "name": root.attrib.get("name", local_path.stem),
        "source_engine": "urdf",
        "up_axis": 2,
        "gravity": (0.0, 0.0, -9.81),
        "marble_floor": True,
        "shapes": shapes,
        "positions": np.asarray(positions, dtype=np.float32).reshape(-1, 3),
        "orientations": np.asarray(orientations, dtype=np.float32).reshape(-1, 4),
        "masses": np.asarray(masses, dtype=np.float32),
        "shape_ids": np.asarray(shape_ids, dtype=np.int32),
        "frictions": np.full(len(positions), 0.65, dtype=np.float32),
        "colors": np.asarray(colors, dtype=np.float32).reshape(-1, 3),
    }
    return local_path, scene


def export_urdf(path: str | os.PathLike, scene: dict[str, Any]) -> Path:
    """Export a canonical scene dict into a clean URDF XML file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shapes = scene["shapes"]
    pos = np.asarray(scene["positions"], dtype=np.float32).reshape(-1, 3)
    masses = np.asarray(scene.get("masses", np.ones(len(pos))), dtype=np.float32)
    sids = np.asarray(scene.get("shape_ids", np.zeros(len(pos))), dtype=np.int32)
    cols = np.asarray(scene.get("colors", np.full((len(pos), 3), 0.5)), dtype=np.float32).reshape(-1, 3)

    lines = [f'<robot name="{scene.get("name", "b4_export")}">', '  <link name="world"/>']
    for i in range(len(pos)):
        p = pos[i]
        col = cols[i] if i < len(cols) else (0.4, 0.65, 0.9)
        mass = float(masses[i]) if i < len(masses) else 1.0
        s = shapes[int(sids[i])]
        if s["kind"] == "box":
            hx, hy, hz = s["half"]
            g_xml = f'<box size="{2*hx:.5g} {2*hy:.5g} {2*hz:.5g}"/>'
        elif s["kind"] == "sphere":
            g_xml = f'<sphere radius="{s["radius"]:.5g}"/>'
        elif s["kind"] in ("capsule", "cylinder"):
            g_xml = f'<cylinder radius="{s["radius"]:.5g}" length="{2*s["half_height"]:.5g}"/>'
        else:
            g_xml = '<box size="0.4 0.4 0.4"/>'
        lines.extend(
            [
                f'  <link name="link_{i}">',
                "    <inertial>",
                f'      <mass value="{max(mass, 0.001):.5g}"/>',
                '      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>',
                "    </inertial>",
                "    <visual>",
                f"      <geometry>{g_xml}</geometry>",
                f'      <material name="m_{i}"><color rgba="{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1"/></material>',
                "    </visual>",
                f"    <collision><geometry>{g_xml}</geometry></collision>",
                "  </link>",
                f'  <joint name="joint_{i}" type="floating">',
                '    <parent link="world"/>',
                f'    <child link="link_{i}"/>',
                f'    <origin xyz="{p[0]:.5g} {p[1]:.5g} {p[2]:.5g}" rpy="0 0 0"/>',
                "  </joint>",
            ]
        )
    lines.append("</robot>\n")
    out.write_text("\n".join(lines))
    return out


def convert_to_b4(src_path_or_url: str, dst_b4_path: str | os.PathLike) -> Path:
    """Import a MuJoCo .xml or .urdf and save it as a self-describing .b4 FlatBuffers file."""
    local = resolve_source_path(src_path_or_url)
    ext = local.suffix.lower()
    if ext == ".b4":
        doc = load_b4(local)
        raise ValueError(f"{local} is already a .b4 file ({doc['body_count']} bodies)")
    if ext == ".xml":
        _, sc = import_mujoco_xml(str(local))
    elif ext == ".urdf":
        _, sc = import_urdf(str(local))
    else:
        raise ValueError(f"Unsupported import extension: {ext}")
    return save_b4(
        dst_b4_path,
        name=sc["name"],
        description=f"Imported from {local.name}",
        source_engine=sc["source_engine"],
        up_axis=sc["up_axis"],
        gravity=sc["gravity"],
        marble_floor=sc["marble_floor"],
        shapes=sc["shapes"],
        positions=sc["positions"],
        orientations=sc["orientations"],
        masses=sc["masses"],
        shape_ids=sc["shape_ids"],
        frictions=sc["frictions"],
        colors=sc["colors"],
        embed_dna=True,
    )
