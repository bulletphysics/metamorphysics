"""Fit pytinyopengl3's directional shadow volume without a renderer rebuild."""

import contextlib
import math
import re

_RECEIVER_PLANE = """
    vec3 shadowPosition = ShadowCoord.xyz / ShadowCoord.w;
    vec3 shadowDx = dFdx(shadowPosition);
    vec3 shadowDy = dFdy(shadowPosition);
    float shadowDet = shadowDx.x * shadowDy.y - shadowDx.y * shadowDy.x;
    vec2 shadowGradient = vec2(0.0);
    if (abs(shadowDet) > 1e-12)
        shadowGradient = vec2(shadowDy.y * shadowDx.z - shadowDx.y * shadowDy.z,
                              shadowDx.x * shadowDy.z - shadowDy.x * shadowDx.z) / shadowDet;
    vec2 shadowTexel = 1.0 / vec2(textureSize(shadowMap, 0));
    float receiverBias = dot(abs(shadowGradient), shadowTexel) + 2e-7;
"""
_RECEIVER_SHADOW = _RECEIVER_PLANE + """
    float visibility = texture(shadowMap, vec3(shadowPosition.xy, shadowPosition.z - receiverBias));
"""
_PCF_TAP = "vec3(ShadowCoord.xy + vec2(x, y) * shadowStep, shadowDepth)"
_PLANE_TAP = """vec3(shadowPosition.xy + vec2(x, y) * shadowStep,
                     shadowPosition.z + dot(shadowGradient, vec2(x, y) * shadowStep) - receiverBias)"""


def receiver_shadow_shader(source):
    depth = "float shadowDepth = ShadowCoord.z / ShadowCoord.w;"
    if source.count(depth) == 1 and source.count(_PCF_TAP) == 1:
        return source.replace(depth, _RECEIVER_PLANE).replace(_PCF_TAP, _PLANE_TAP)
    shader, count = re.subn(
        r"float\s+visibility\s*=\s*texture\(shadowMap,\s*vec3\(ShadowCoord\.xy,\s*"
        r"\(ShadowCoord\.z\)\s*/\s*ShadowCoord\.w\)\);",
        _RECEIVER_SHADOW,
        source,
    )
    if count != 1:
        raise RuntimeError("Unsupported pytinyopengl3 shadow shader: rebuild the renderer used by this example")
    return shader


def fit_vertex_shader(source, matrix, position, center, extent, *, biased=False):
    """Apply the same light-space remapping when casting and sampling shadows."""
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("shadow extent must be finite and positive")
    xyz = ", ".join(f"{float(v):.9e}" for v in center)
    row_lengths = ",\n        ".join(
        f"length(vec3({matrix}[0][{i}], {matrix}[1][{i}], {matrix}[2][{i}]))" for i in range(3)
    )
    remap = f"""
    vec4 sceneShadowCenter = {matrix} * vec4({xyz}, 1.0);
    vec3 sceneShadowScale = vec3({row_lengths});
    {position}.xyz = ({position}.xyz - sceneShadowCenter.xyz * {position}.w)
        / ({extent * (2 if biased else 1):.9e} * sceneShadowScale);
"""
    if biased:
        remap += f"    {position}.xyz += vec3(0.5 * {position}.w);\n"
    pattern = rf"\b{position}\s*=\s*{matrix}\s*\*[^;]+;"
    result, count = re.subn(pattern, lambda match: match[0] + remap, source)
    if count != 1:
        raise RuntimeError(f"Unsupported pytinyopengl3 shadow shader: cannot locate {position}")
    return result


@contextlib.contextmanager
def fitted_shaders(p, center, extent):
    shaders = (
        ("create_shadowmap_instancing_vertex_shader", "depthMVP", "vertexPos", False),
        ("use_shadowmap_instancing_vertex_shader", "DepthBiasModelViewProjectionMatrix", "ShadowCoord", True),
    )
    originals = []
    try:
        for name, matrix, position, biased in shaders:
            setter = getattr(p, "set_" + name)
            original = getattr(p, "get_" + name)()
            originals.append((setter, original))
            setter(fit_vertex_shader(original, matrix, position, center, extent, biased=biased))
        original = p.get_use_shadowmap_instancing_fragment_shader()
        originals.append((p.set_use_shadowmap_instancing_fragment_shader, original))
        p.set_use_shadowmap_instancing_fragment_shader(receiver_shadow_shader(original))
        yield
    finally:
        for setter, original in reversed(originals):
            setter(original)


def create_app(p, title, *, shadow_center, shadow_extent, **kwargs):
    """Compile scene-sized shadow shaders, restoring module defaults afterward."""
    with fitted_shaders(p, shadow_center, shadow_extent):
        app = p.TinyOpenGL3App(title, **kwargs)
        app.renderer.init()
        return app
