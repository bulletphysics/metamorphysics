"""Python reader/writer for Bullet 4 .b4 FlatBuffers scene & StateFrame dumps (Newton Physics aligned).

- Pure FlatBuffers (file_identifier "B4F0") with 64-byte-aligned SoA vectors
- Uses Newton Physics naming & binary layouts:
    body_q = (N, 7) float32 Transform (bit-for-bit wp.transform!)
    body_qd = (N, 6) float32 SpatialVector (bit-for-bit wp.spatial_vector!)
    rigid_contact_point0 / rigid_contact_normal / rigid_contact_depth
- Embeds the .bfbs binary DNA schema so every .b4 file is self-describing
- Zero physics-engine dependency to read, inspect, or convert
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import flatbuffers
import numpy as np

_FB_ROOT = str(Path(__file__).resolve().parent / "fb")
if _FB_ROOT not in sys.path:
    sys.path.insert(0, _FB_ROOT)

from b4.io import (  # noqa: E402
    CameraPreset,
    GeoShape,
    GeoType,
    Light,
    LightKind,
    Material,
    MaterialKind,
    ModelData,
    SceneFile,
    SkyConfig,
    SolverConfig,
    StateFrame,
    Texture,
    TextureCodec,
    Vec3,
    Vec4,
)

_DEFAULT_BFBS_PATH = Path(__file__).resolve().parents[4] / "bullet4" / "src" / "bullet4_io" / "b4_scene.bfbs"


def _create_aligned_vec_bytes(builder: flatbuffers.Builder, arr: np.ndarray, elem_size: int, align: int = 64) -> int:
    """Write a contiguous NumPy array as a FlatBuffers vector with guaranteed `align`-byte payload alignment."""
    raw = np.ascontiguousarray(arr).tobytes()
    count = len(raw) // elem_size
    if count == 0:
        return 0
    builder.StartVector(elem_size, count, align)
    builder.head = builder.head - len(raw)
    builder.Bytes[builder.head : builder.head + len(raw)] = raw
    return builder.EndVector()


def _pack_body_q(positions: np.ndarray, orientations: np.ndarray) -> np.ndarray:
    """Pack (N,3) positions + (N,4) xyzw quaternions into Newton/Warp (N,7) float32 Transform (`body_q`)."""
    p = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
    q = np.ascontiguousarray(orientations, dtype=np.float32).reshape(-1, 4)
    return np.ascontiguousarray(np.concatenate([p, q], axis=1), dtype=np.float32)


def _load_bfbs_bytes() -> Optional[bytes]:
    if _DEFAULT_BFBS_PATH.is_file():
        return _DEFAULT_BFBS_PATH.read_bytes()
    return None


def save_b4(
    path: str | os.PathLike,
    *,
    name: str = "Bullet 4 Scene",
    description: str = "",
    source_engine: str = "bullet4",
    world_count: int = 1,
    up_axis: int = 1,
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
    marble_floor: bool = True,
    floor_half_extent: float = 40.0,
    floor_tile_period: float = 4.0,
    background_color: tuple[float, float, float] = (0.74, 0.83, 0.93),
    shadow_map_world_size: float = 25.0,
    camera: Optional[dict[str, Any]] = None,
    textures: Optional[list[dict[str, Any]]] = None,
    materials: Optional[list[dict[str, Any]]] = None,
    lights: Optional[list[dict[str, Any]]] = None,
    sky: Optional[dict[str, Any]] = None,
    shapes: list[dict[str, Any]],
    positions: Optional[np.ndarray] = None,
    orientations: Optional[np.ndarray] = None,
    body_q: Optional[np.ndarray] = None,
    masses: Optional[np.ndarray] = None,
    shape_ids: Optional[np.ndarray] = None,
    frictions: Optional[np.ndarray] = None,
    colors: Optional[np.ndarray] = None,
    frames: Optional[list[dict[str, Any]]] = None,
    fps: float = 60.0,
    task_description: str = "",
    robot_type: str = "",
    embed_dna: bool = True,
) -> Path:
    """Serialize a Newton-aligned scene snapshot and/or multi-frame StateFrame dump into a 64B-aligned .b4 file."""
    b = flatbuffers.Builder(128 * 1024)

    # 0. Textures, Materials, Lights, Sky
    textures_vec = 0
    if textures:
        codec_map = {
            "rgb": TextureCodec.TextureCodec.RawRGB,
            "rgba": TextureCodec.TextureCodec.RawRGBA,
            "png": TextureCodec.TextureCodec.Png,
            "marble": TextureCodec.TextureCodec.MarbleProcedural,
        }
        tex_offs = []
        for t in textures:
            tname = b.CreateString(t["name"]) if t.get("name") else 0
            pix_off = _create_aligned_vec_bytes(b, np.asarray(t["pixels"], dtype=np.uint8).ravel(), 1, 64) if t.get("pixels") is not None else 0
            Texture.Start(b)
            if tname:
                Texture.AddName(b, tname)
            Texture.AddWidth(b, int(t.get("width", 0)))
            Texture.AddHeight(b, int(t.get("height", 0)))
            Texture.AddChannels(b, int(t.get("channels", 3)))
            Texture.AddCodec(b, codec_map.get(t.get("codec", "rgb"), TextureCodec.TextureCodec.RawRGB))
            if pix_off:
                Texture.AddPixels(b, pix_off)
            Texture.AddFlipY(b, bool(t.get("flip_y", False)))
            tex_offs.append(Texture.End(b))
        SceneFile.StartTexturesVector(b, len(tex_offs))
        for off in reversed(tex_offs):
            b.PrependUOffsetTRelative(off)
        textures_vec = b.EndVector()

    materials_vec = 0
    if materials:
        mat_kind_map = {
            "lambertian": MaterialKind.MaterialKind.Lambertian,
            "metal": MaterialKind.MaterialKind.Metal,
            "dielectric": MaterialKind.MaterialKind.Dielectric,
            "emissive": MaterialKind.MaterialKind.Emissive,
        }
        mat_offs = []
        for m in materials:
            mname = b.CreateString(m["name"]) if m.get("name") else 0
            alb = m.get("albedo", (1.0, 1.0, 1.0, 1.0))
            if len(alb) == 3:
                alb = (alb[0], alb[1], alb[2], 1.0)
            Material.Start(b)
            if mname:
                Material.AddName(b, mname)
            Material.AddKind(b, mat_kind_map.get(m.get("kind", "lambertian"), MaterialKind.MaterialKind.Lambertian))
            Material.AddAlbedo(b, Vec4.CreateVec4(b, float(alb[0]), float(alb[1]), float(alb[2]), float(alb[3])))
            Material.AddRoughness(b, float(m.get("roughness", 0.35)))
            Material.AddMetallic(b, float(m.get("metallic", 0.0)))
            Material.AddTextureIndex(b, int(m.get("texture_index", -1)))
            Material.AddTextureScale(b, float(m.get("texture_scale", 1.0)))
            Material.AddClearcoat(b, float(m.get("clearcoat", 0.0)))
            Material.AddClearcoatRoughness(b, float(m.get("clearcoat_roughness", 0.05)))
            Material.AddOpacity(b, float(m.get("opacity", 1.0)))
            mat_offs.append(Material.End(b))
        SceneFile.StartMaterialsVector(b, len(mat_offs))
        for off in reversed(mat_offs):
            b.PrependUOffsetTRelative(off)
        materials_vec = b.EndVector()

    lights_vec = 0
    if lights:
        lkind_map = {
            "directional": LightKind.LightKind.Directional,
            "point": LightKind.LightKind.Point,
            "spot": LightKind.LightKind.Spot,
        }
        l_offs = []
        for l in lights:
            lname = b.CreateString(l["name"]) if l.get("name") else 0
            lp = l.get("position", (10.0, 20.0, 10.0))
            ld = l.get("direction", (-0.4, -0.8, -0.4))
            lc = l.get("color", (1.0, 1.0, 1.0))
            Light.Start(b)
            if lname:
                Light.AddName(b, lname)
            Light.AddKind(b, lkind_map.get(l.get("kind", "directional"), LightKind.LightKind.Directional))
            Light.AddPosition(b, Vec3.CreateVec3(b, float(lp[0]), float(lp[1]), float(lp[2])))
            Light.AddDirection(b, Vec3.CreateVec3(b, float(ld[0]), float(ld[1]), float(ld[2])))
            Light.AddColor(b, Vec3.CreateVec3(b, float(lc[0]), float(lc[1]), float(lc[2])))
            Light.AddIntensity(b, float(l.get("intensity", 1.0)))
            Light.AddCastShadows(b, bool(l.get("cast_shadows", True)))
            l_offs.append(Light.End(b))
        SceneFile.StartLightsVector(b, len(l_offs))
        for off in reversed(l_offs):
            b.PrependUOffsetTRelative(off)
        lights_vec = b.EndVector()

    sky_off = 0
    if sky:
        z = sky.get("zenith", (0.09, 0.15, 0.29))
        h = sky.get("horizon", (0.32, 0.39, 0.52))
        g = sky.get("ground", (0.18, 0.21, 0.24))
        bg = sky.get("background", background_color)
        SkyConfig.Start(b)
        SkyConfig.AddZenith(b, Vec3.CreateVec3(b, float(z[0]), float(z[1]), float(z[2])))
        SkyConfig.AddHorizon(b, Vec3.CreateVec3(b, float(h[0]), float(h[1]), float(h[2])))
        SkyConfig.AddGround(b, Vec3.CreateVec3(b, float(g[0]), float(g[1]), float(g[2])))
        SkyConfig.AddBackground(b, Vec3.CreateVec3(b, float(bg[0]), float(bg[1]), float(bg[2])))
        SkyConfig.AddExposure(b, float(sky.get("exposure", 1.0)))
        sky_off = SkyConfig.End(b)

    # 1. GeoShapes
    geo_map = {
        "plane": GeoType.GeoType.Plane,
        "hfield": GeoType.GeoType.Hfield,
        "sphere": GeoType.GeoType.Sphere,
        "capsule": GeoType.GeoType.Capsule,
        "ellipsoid": GeoType.GeoType.Ellipsoid,
        "cylinder": GeoType.GeoType.Cylinder,
        "box": GeoType.GeoType.Box,
        "mesh": GeoType.GeoType.Mesh,
        "triangle_mesh": GeoType.GeoType.Mesh,
        "convex_mesh": GeoType.GeoType.ConvexMesh,
        "convex_hull": GeoType.GeoType.ConvexMesh,
        "cone": GeoType.GeoType.Cone,
    }
    shape_offs = []
    for s in shapes:
        slabel = b.CreateString(s["name"]) if s.get("name") else (b.CreateString(s["label"]) if s.get("label") else 0)
        verts_off = _create_aligned_vec_bytes(b, np.asarray(s["vertices"], np.float32).reshape(-1, 3), 12, 64) if s.get("vertices") is not None else 0
        norms_off = _create_aligned_vec_bytes(b, np.asarray(s["normals"], np.float32).reshape(-1, 3), 12, 64) if s.get("normals") is not None else 0
        uvs_off = _create_aligned_vec_bytes(b, np.asarray(s["uvs"], np.float32).ravel(), 4, 64) if s.get("uvs") is not None else 0
        idx_off = _create_aligned_vec_bytes(b, np.asarray(s["indices"], np.int32).ravel(), 4, 64) if s.get("indices") is not None else 0

        GeoShape.Start(b)
        if slabel:
            GeoShape.AddLabel(b, slabel)
        GeoShape.AddGeoType(b, geo_map[s["kind"]])
        if s["kind"] == "box":
            hx, hy, hz = s["half"]
            GeoShape.AddHalfExtents(b, Vec3.CreateVec3(b, float(hx), float(hy), float(hz)))
        elif s["kind"] == "sphere":
            GeoShape.AddRadius(b, float(s["radius"]))
        elif s["kind"] in ("capsule", "cylinder"):
            GeoShape.AddRadius(b, float(s["radius"]))
            GeoShape.AddHalfHeight(b, float(s["half_height"]))
            GeoShape.AddUpAxis(b, int(s.get("up_axis", 2)))
        if "material_index" in s and int(s["material_index"]) >= 0:
            GeoShape.AddMaterialIndex(b, int(s["material_index"]))
        GeoShape.AddDoubleSided(b, bool(s.get("double_sided", False)))
        if verts_off:
            GeoShape.AddVertices(b, verts_off)
        if norms_off:
            GeoShape.AddNormals(b, norms_off)
        if uvs_off:
            GeoShape.AddUvs(b, uvs_off)
        if idx_off:
            GeoShape.AddIndices(b, idx_off)
        shape_offs.append(GeoShape.End(b))

    SceneFile.StartShapesVector(b, len(shape_offs))
    for off in reversed(shape_offs):
        b.PrependUOffsetTRelative(off)
    shapes_vec = b.EndVector()

    # 2. Batched SoA ModelData (Newton `body_q` = (N,7) Transform!)
    bq_arr = (
        np.ascontiguousarray(body_q, dtype=np.float32).reshape(-1, 7)
        if body_q is not None
        else _pack_body_q(positions, orientations)
    )
    n_bodies = len(bq_arr)
    bq_off = _create_aligned_vec_bytes(b, bq_arr, 28, 64)
    mass_off = _create_aligned_vec_bytes(b, np.asarray(masses, np.float32), 4, 64) if masses is not None else 0
    sid_off = _create_aligned_vec_bytes(b, np.asarray(shape_ids, np.int32), 4, 64) if shape_ids is not None else 0
    mu_off = _create_aligned_vec_bytes(b, np.asarray(frictions, np.float32), 4, 64) if frictions is not None else 0
    col_off = _create_aligned_vec_bytes(b, np.asarray(colors, np.float32).reshape(-1, 3), 12, 64) if colors is not None else 0

    ModelData.Start(b)
    ModelData.AddBodyCount(b, n_bodies)
    if bq_off:
        ModelData.AddBodyQ(b, bq_off)
    if mass_off:
        ModelData.AddBodyMass(b, mass_off)
    if sid_off:
        ModelData.AddShapeIndex(b, sid_off)
    if mu_off:
        ModelData.AddShapeMaterialMu(b, mu_off)
    if col_off:
        ModelData.AddShapeColor(b, col_off)
    model_off = ModelData.End(b)

    # 3. Optional StateFrames (Newton `body_q`, `rigid_contact_*`)
    states_vec = 0
    if frames:
        state_offs = []
        for fr in frames:
            fbq = (
                np.ascontiguousarray(fr["body_q"], dtype=np.float32).reshape(-1, 7)
                if "body_q" in fr
                else _pack_body_q(fr["positions"], fr["orientations"])
            )
            fbq_off = _create_aligned_vec_bytes(b, fbq, 28, 64)
            fcp = _create_aligned_vec_bytes(b, np.asarray(fr["contact_points"], np.float32).reshape(-1, 3), 12, 64) if fr.get("contact_points") is not None and len(fr["contact_points"]) > 0 else 0
            fcn = _create_aligned_vec_bytes(b, np.asarray(fr["contact_normals"], np.float32).reshape(-1, 3), 12, 64) if fr.get("contact_normals") is not None and len(fr["contact_normals"]) > 0 else 0
            fcd = _create_aligned_vec_bytes(b, np.asarray(fr["contact_depths"], np.float32).ravel(), 4, 64) if fr.get("contact_depths") is not None and len(fr["contact_depths"]) > 0 else 0
            fobs = _create_aligned_vec_bytes(b, np.asarray(fr["obs_state"], np.float32).ravel(), 4, 64) if fr.get("obs_state") is not None and len(fr["obs_state"]) > 0 else 0
            fact = _create_aligned_vec_bytes(b, np.asarray(fr["action"], np.float32).ravel(), 4, 64) if fr.get("action") is not None and len(fr["action"]) > 0 else 0

            StateFrame.Start(b)
            StateFrame.AddSimTime(b, float(fr.get("sim_time", 0.0)))
            StateFrame.AddStepIndex(b, int(fr.get("step_index", 0)))
            if fbq_off:
                StateFrame.AddBodyQ(b, fbq_off)
            if fcp:
                StateFrame.AddRigidContactPoint0(b, fcp)
            if fcn:
                StateFrame.AddRigidContactNormal(b, fcn)
            if fcd:
                StateFrame.AddRigidContactDepth(b, fcd)
            if fobs:
                StateFrame.AddObsState(b, fobs)
            if fact:
                StateFrame.AddAction(b, fact)
            StateFrame.AddReward(b, float(fr.get("reward", 0.0)))
            state_offs.append(StateFrame.End(b))

        SceneFile.StartStatesVector(b, len(state_offs))
        for off in reversed(state_offs):
            b.PrependUOffsetTRelative(off)
        states_vec = b.EndVector()

    # 4. Camera & SolverConfig
    cam = camera or {}
    tgt = cam.get("target", (0.0, 1.8, 0.0))
    CameraPreset.Start(b)
    CameraPreset.AddTarget(b, Vec3.CreateVec3(b, float(tgt[0]), float(tgt[1]), float(tgt[2])))
    CameraPreset.AddDistance(b, float(cam.get("distance", 12.0)))
    CameraPreset.AddYawDeg(b, float(cam.get("yaw_deg", 38.0)))
    CameraPreset.AddPitchDeg(b, float(cam.get("pitch_deg", -24.0)))
    CameraPreset.AddUpAxis(b, int(cam.get("up_axis", up_axis)))
    cam_off = CameraPreset.End(b)

    sol_name = b.CreateString(source_engine)
    SolverConfig.Start(b)
    SolverConfig.AddSolverName(b, sol_name)
    SolverConfig.AddDt(b, float(1.0 / max(fps, 1.0)))
    SolverConfig.AddGravity(b, Vec3.CreateVec3(b, float(gravity[0]), float(gravity[1]), float(gravity[2])))
    SolverConfig.AddUpAxis(b, int(up_axis))
    solver_off = SolverConfig.End(b)

    # 5. Embedded .bfbs DNA
    dna_off = 0
    if embed_dna:
        bfbs = _load_bfbs_bytes()
        if bfbs:
            dna_off = b.CreateByteVector(bfbs)

    name_off = b.CreateString(name)
    desc_off = b.CreateString(description) if description else 0
    src_off = b.CreateString(source_engine)
    task_off = b.CreateString(task_description) if task_description else 0
    robot_off = b.CreateString(robot_type) if robot_type else 0

    SceneFile.Start(b)
    SceneFile.AddFormatMajor(b, 1)
    SceneFile.AddFormatMinor(b, 0)
    SceneFile.AddName(b, name_off)
    if desc_off:
        SceneFile.AddDescription(b, desc_off)
    SceneFile.AddSourceEngine(b, src_off)
    SceneFile.AddWorldCount(b, int(world_count))
    SceneFile.AddUpAxis(b, int(up_axis))
    SceneFile.AddGravity(b, Vec3.CreateVec3(b, float(gravity[0]), float(gravity[1]), float(gravity[2])))
    SceneFile.AddMarbleFloor(b, bool(marble_floor))
    SceneFile.AddFloorHalfExtent(b, float(floor_half_extent))
    SceneFile.AddFloorTilePeriod(b, float(floor_tile_period))
    SceneFile.AddBackgroundColor(b, Vec3.CreateVec3(b, float(background_color[0]), float(background_color[1]), float(background_color[2])))
    SceneFile.AddShadowMapWorldSize(b, float(shadow_map_world_size))
    SceneFile.AddCamera(b, cam_off)
    SceneFile.AddSolver(b, solver_off)
    if textures_vec:
        SceneFile.AddTextures(b, textures_vec)
    if materials_vec:
        SceneFile.AddMaterials(b, materials_vec)
    SceneFile.AddShapes(b, shapes_vec)
    SceneFile.AddModel(b, model_off)
    if states_vec:
        SceneFile.AddStates(b, states_vec)
    SceneFile.AddFps(b, float(fps))
    if task_off:
        SceneFile.AddTaskDescription(b, task_off)
    if robot_off:
        SceneFile.AddRobotType(b, robot_off)
    if dna_off:
        SceneFile.AddSchemaBfbs(b, dna_off)
    if lights_vec:
        SceneFile.AddLights(b, lights_vec)
    if sky_off:
        SceneFile.AddSky(b, sky_off)

    root = SceneFile.End(b)
    b.Finish(root, file_identifier=b"B4F0")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(b.Output()))
    return out_path


def _struct_vec_to_numpy(buf: memoryview, tab, field_offset: int, dtype, cols: int) -> np.ndarray:
    o = flatbuffers.number_types.UOffsetTFlags.py_type(tab.Offset(field_offset))
    if o == 0:
        return np.zeros((0, cols) if cols > 1 else (0,), dtype=dtype)
    n = tab.VectorLen(o)
    start = tab.Vector(o)
    arr = np.frombuffer(buf, dtype=dtype, count=n * cols, offset=start)
    return arr.reshape(n, cols) if cols > 1 else arr


def load_b4(path: str | os.PathLike) -> dict[str, Any]:
    """Zero-physics loader returning Newton-aligned NumPy arrays (`body_q`, `positions`, `orientations`, `frames`)."""
    data = Path(path).read_bytes()
    if len(data) < 8 or data[4:8] != b"B4F0":
        raise ValueError(f"Not a valid .b4 (B4F0) file: {path}")
    mv = memoryview(data)
    sf = SceneFile.SceneFile.GetRootAs(data, 0)

    out: dict[str, Any] = {
        "name": (sf.Name() or b"").decode("utf-8"),
        "description": (sf.Description() or b"").decode("utf-8"),
        "source_engine": (sf.SourceEngine() or b"").decode("utf-8"),
        "format_version": (sf.FormatMajor(), sf.FormatMinor()),
        "world_count": sf.WorldCount(),
        "up_axis": sf.UpAxis(),
        "fps": sf.Fps(),
        "task_description": (sf.TaskDescription() or b"").decode("utf-8"),
        "robot_type": (sf.RobotType() or b"").decode("utf-8"),
        "dna_bytes": sf.SchemaBfbsLength(),
    }

    md = sf.Model()
    if md is not None:
        mtab = md._tab
        out["body_count"] = md.BodyCount()
        bq = _struct_vec_to_numpy(mv, mtab, 8, np.float32, 7).copy()
        out["body_q"] = bq
        out["positions"] = bq[:, 0:3]
        out["orientations"] = bq[:, 3:7]
        out["body_mass"] = md.BodyMassAsNumpy().copy() if md.BodyMassLength() else np.zeros(0, np.float32)
        out["masses"] = out["body_mass"]
        out["shape_index"] = md.ShapeIndexAsNumpy().copy() if md.ShapeIndexLength() else np.zeros(0, np.int32)
        out["shape_ids"] = out["shape_index"]
        out["shape_color"] = _struct_vec_to_numpy(mv, mtab, 24, np.float32, 3).copy()
        out["colors"] = out["shape_color"]

    frames = []
    for i in range(sf.StatesLength()):
        fr = sf.States(i)
        ft = fr._tab
        bq = _struct_vec_to_numpy(mv, ft, 8, np.float32, 7).copy()
        frames.append(
            {
                "sim_time": fr.SimTime(),
                "step_index": fr.StepIndex(),
                "body_q": bq,
                "positions": bq[:, 0:3],
                "orientations": bq[:, 3:7],
                "rigid_contact_point0": _struct_vec_to_numpy(mv, ft, 16, np.float32, 3).copy(),
                "rigid_contact_normal": _struct_vec_to_numpy(mv, ft, 18, np.float32, 3).copy(),
                "rigid_contact_depth": fr.RigidContactDepthAsNumpy().copy() if fr.RigidContactDepthLength() else np.zeros(0, np.float32),
                "obs_state": fr.ObsStateAsNumpy().copy() if fr.ObsStateLength() else np.zeros(0, np.float32),
                "action": fr.ActionAsNumpy().copy() if fr.ActionLength() else np.zeros(0, np.float32),
                "reward": fr.Reward(),
            }
        )
    out["frames"] = frames
    out["states"] = frames
    return out


def record_episode_to_b4(
    backend,
    spec,
    hull_meshes: dict[int, tuple[np.ndarray, np.ndarray]],
    path: str | os.PathLike,
    *,
    num_steps: int = 120,
    dt: float = 1.0 / 60.0,
    name: str = "Recorded Episode",
    task_description: str = "",
    robot_type: str = "rigid_bodies",
    record_contacts: bool = True,
) -> Path:
    """Run any PhysicsBackend / MixedPipeline for `num_steps` and dump the episode to a Newton-aligned .b4 file."""
    spec.finalize()
    shapes_list = []
    for idx, s in enumerate(spec.shapes):
        d = {"kind": s.kind, **s.params}
        if s.kind == "convex_hull" and idx in hull_meshes:
            v, ix = hull_meshes[idx]
            d["vertices"] = v
            d["indices"] = ix
        shapes_list.append(d)

    off = 1 if spec.ground_plane else 0
    frames = []
    for k in range(num_steps):
        backend.step(dt)
        pos, orn = backend.get_transforms()
        dp = pos[off : off + spec.num_dynamic].copy()
        dq = orn[off : off + spec.num_dynamic].copy()
        bq = _pack_body_q(dp, dq)
        fr: dict[str, Any] = {
            "sim_time": (k + 1) * dt,
            "step_index": k + 1,
            "body_q": bq,
            "obs_state": bq.ravel().astype(np.float32),
            "action": np.zeros(min(6, len(dp)), dtype=np.float32),
            "reward": 0.0,
        }
        if record_contacts:
            cp, cn, cd = backend.get_contact_debug(max_contacts=512)
            fr["contact_points"] = cp
            fr["contact_normals"] = cn
            fr["contact_depths"] = cd
        frames.append(fr)

    return save_b4(
        path,
        name=name,
        description=f"Recorded {num_steps} steps from {getattr(backend, 'name', 'physics')}",
        source_engine=getattr(backend, "name", "bullet4"),
        up_axis=spec.up_axis,
        gravity=spec.gravity,
        marble_floor=spec.ground_plane,
        shapes=shapes_list,
        positions=spec.positions,
        orientations=spec.orientations,
        masses=spec.masses,
        shape_ids=spec.shape_ids,
        frictions=spec.frictions,
        colors=spec.colors,
        frames=frames,
        fps=round(1.0 / dt),
        task_description=task_description or name,
        robot_type=robot_type,
        embed_dna=True,
    )
